"""Measure the frozen INT8 export on labelled splits without changing RTL or calibration.

Float64 convolutions sum integer products exactly (bounds < 2**53); requantization
uses int64. An independent NumPy integer convolution checks every layer first.
This is a correctness reference, not a native INT8 CPU speed benchmark.
"""
import hashlib
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'models'), str(ROOT / 'rtl/tools')]
from advanced_utils import load_split, decode
from export_int8 import NAMES, SOURCES, integer_conv, prepare
from evaluate_advanced import metrics
from post_reference import postprocess

OUT = ROOT / 'report/measurements'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def readhex(path, bits):
    a = np.array([int(s, 16) for s in path.read_text().split()], dtype=np.int64)
    return np.where(a >= 1 << (bits - 1), a - (1 << bits), a)


class Reference:
    def __init__(self, generated):
        self.manifest = json.loads((generated / 'manifest.json').read_text())
        m = self.manifest
        assert sha(ROOT / m['checkpoint']) == m['checkpoint_sha256']
        w = readhex(generated / 'weights.hex', 8)
        b = readhex(generated / 'bias.hex', 32)
        mult = readhex(generated / 'requant.hex', 32)
        self.layers = []
        self.stats = {}
        for layer in m['layers']:
            d = layer['descriptor']; co, ci, k = d[11], d[7] + d[8], d[12]
            weights = w[d[3]:d[3] + co*ci*k*k].reshape(co, ci, k, k)
            bias = b[d[4]:d[4]+co]
            multiplier = mult[d[4]:d[4]+co]
            bound = np.abs(bias) + np.abs(weights).sum((1, 2, 3))*128
            rq_bound = bound * np.abs(multiplier) + (1 << 23)
            assert bound.max() < 1 << 31 and rq_bound.max() < 1 << 63
            self.layers.append((layer, torch.from_numpy(weights).double(),
                                torch.from_numpy(bias).double(), torch.from_numpy(multiplier)))
            self.stats[layer['name']] = dict(conservative_accumulator_bound=int(bound.max()),
                                            conservative_requant_bound=int(rq_bound.max()),
                                            observed_accumulator_max=0, clipped=0, values=0)
        self.scales = torch.tensor(m['head_scales'])[None, :, None, None]

    @torch.inference_mode()
    def run(self, pixels, independent=False, collect=True):
        acts = {'input': ((pixels.long()*127+127)//255).to(torch.int8)}
        for (layer, w, b, multiplier), (src, skip) in zip(self.layers, SOURCES):
            d = layer['descriptor']; name = layer['name']; x = acts[src]
            if skip:
                x = torch.cat([x.repeat_interleave(2, 2).repeat_interleave(2, 3), acts[skip]], 1)
            a = F.conv2d(x.double(), w, b, stride=d[13], padding=d[12]//2)
            assert torch.equal(a, a.round())
            acc = a.long()
            if independent:
                expected = integer_conv(x[0].numpy(), w.numpy().astype(np.int64),
                                        b.numpy().astype(np.int64), d[13], d[12]//2)
                assert np.array_equal(expected, acc[0].numpy()), name
            q = (acc * multiplier[None, :, None, None] + (1 << 23)) >> 24
            low = 0 if d[15] else -128
            if collect:
                s = self.stats[name]
                s['observed_accumulator_max'] = max(s['observed_accumulator_max'], int(acc.abs().max()))
                # ReLU negatives are intentional, not saturation.
                s['clipped'] += int(((q > 127) | ((q < -128) if not d[15] else torch.zeros_like(q, dtype=torch.bool))).sum())
                s['values'] += q.numel()
            acts[name] = q.clamp(low, 127).to(torch.int8)
        raw = torch.cat([acts[n] for n in NAMES[9:]], 1)
        return raw.float() * self.scales, raw


def audit_sram(m, rtl_summary):
    components = dict(input_frame=9216, activations=m['activation_depth'], weights=m['weight_depth'],
                      bias_int32=4*m['parameter_depth'], requant_int32=4*m['parameter_depth'],
                      descriptors=4*m['descriptor_depth'])
    post_source = (ROOT/'rtl/bbox_overlay.v').read_text()
    post_arrays = re.findall(r'reg\s+\[(\d+):0\]\s+(\w+_mem)\s*\[0:(\d+)\]',post_source)
    for bits, name, end in post_arrays:
        components[name] = (int(bits)+1)*(int(end)+1)//8
    logical_bytes = sum(components.values())
    assert logical_bytes == 220332
    assert all(r['total_sram_bytes']==logical_bytes for r in rtl_summary['results'])
    return dict(components_bytes=components,logical_bytes=logical_bytes,limit_bytes=300000,
                          remaining_bytes=300000-logical_bytes,
                          evidence='Exported NPU depths + declared postprocessor arrays; agrees with all 12 existing RTL verification records',
                          scope='Logical SRAM payload only; standard-cell registers and physical macro capacity rounding are separate',
                          source_sha256={p:sha(ROOT/p) for p in ['rtl/npu_core.v','rtl/bbox_overlay.v']})


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(8)
    torch.set_num_interop_threads(1)
    generated = ROOT / 'rtl/generated'
    reference = Reference(generated)
    cfg = json.loads((ROOT / 'inference/config.json').read_text())
    model_path = ROOT / cfg['model']
    model = torch.jit.load(str(model_path)).eval()
    m = reference.manifest
    selected = torch.from_numpy(prepare(ROOT / m['image']).copy())[None, None]
    _, q = reference.run(selected, independent=True, collect=False)
    assert np.array_equal(q[0].numpy(), np.load(generated / 'golden_output.npy'))
    print('PASS independent NumPy accumulation: 13 layers; exported golden: 3456/3456 bytes', flush=True)
    lut = [int(s,16) for s in (generated/'post_lut.hex').read_text().split()]
    rtl_summary = json.loads((ROOT/'rtl/results/dualclock_image_summary.json').read_text())
    for record in rtl_summary['results']:
        pixels = torch.from_numpy(prepare(ROOT/record['image']).copy())[None,None]
        _, raw = reference.run(pixels, collect=False)
        boxes = postprocess(raw[0].flatten().tolist(), lut, threshold=record['threshold_q16'])
        actual = [b['xyxy']+[b['score']] for b in boxes]
        assert actual == record['boxes_xyxy_score_q16'], record['image']
    result = dict(model_sha256=sha(model_path), manifest_sha256=sha(generated/'manifest.json'),
                  threshold=cfg['threshold'], calibration_changed=False,
                  method='Frozen exported INT8 weights/activations, INT32 bias, fixed Q24 requant; float decode after dequantization',
                  reference='Float64 exact integer-product summation; INT64 requant; all 13 layers checked against NumPy INT64',
                  scope='INT8 software reference with both float decode and RTL-equivalent LUT/Q8/NMS postprocessing. Dataset RTL simulation is not rerun.',
                  independent_check=dict(layers=13, golden_bytes=3456, mismatches=0, rtl_image_boxes_matched=len(rtl_summary['results'])), metrics={}, datasets={})
    for split in ('val', 'test'):
        x, rows = load_split(ROOT/'data/processed/advanced_detection', split)
        result['datasets'][split] = dict(images=len(x), sha256=sha(ROOT/f'data/processed/advanced_detection/{split}.npz'))
        fp_predictions, qp_predictions, fixed_predictions = [], [], []
        sqerr = 0.; maxerr = 0.; values = 0; fp_seconds = 0.; qp_seconds = 0.
        with (OUT/f'{split}_comparison.jsonl').open('w') as f:
            for start in range(0, len(x), 16):
                batch = x[start:start+16]
                with torch.inference_mode():
                    tick = time.perf_counter(); fp = model(batch.float()/255); fp_seconds += time.perf_counter()-tick
                    tick = time.perf_counter(); qp, raw = reference.run(batch); qp_seconds += time.perf_counter()-tick
                err = (fp.double()-qp.double())
                sqerr += float(err.square().sum()); maxerr = max(maxerr, float(err.abs().max())); values += err.numel()
                pf, pq = decode(fp), decode(qp)
                fp_predictions.extend(pf); qp_predictions.extend(pq)
                fixed = []
                for raw_image in raw:
                    bb=postprocess(raw_image.flatten().tolist(),lut,threshold=656)
                    # Q8 continuous xyxy for IoU, not inclusive pixel-outline endpoints.
                    fixed.append(np.array([[v/256 for v in b['q8']]+[b['score']/65536] for b in bb],dtype=np.float32).reshape(-1,5))
                fixed_predictions.extend(fixed)
                for row, a, b, c in zip(rows[start:start+16], pf, pq, fixed):
                    f.write(json.dumps(dict(source_id=row['source_id'],dataset=row['dataset'],float_candidates=a.tolist(),int8_candidates=b.tolist(),fixed_post_candidates=c.tolist()))+'\n')
                print(f'{split}: {min(start+16,len(x))}/{len(x)}', flush=True)
        for dataset in ('crowdhuman', 'mot17'):
            ids = [i for i, r in enumerate(rows) if r['dataset']==dataset]
            rr = [rows[i] for i in ids]
            a = metrics(rr, [fp_predictions[i] for i in ids], cfg['threshold'])
            b = metrics(rr, [qp_predictions[i] for i in ids], cfg['threshold'])
            c = metrics(rr, [fixed_predictions[i] for i in ids], 21299/65536)
            result['metrics'][f'{dataset}_{split}'] = dict(float32=a, int8=b, int8_fixed_post=c,
                accuracy_loss_pp=100*(a['presence']['accuracy']-b['presence']['accuracy']),
                ap50_loss_pp=100*(a['ap50']-b['ap50']),
                fixed_accuracy_loss_pp=100*(a['presence']['accuracy']-c['presence']['accuracy']),
                fixed_ap50_loss_pp=100*(a['ap50']-c['ap50']))
        result['datasets'][split].update(logit_rmse=(sqerr/values)**.5, logit_max_abs_error=maxerr,
                                         float_forward_seconds=fp_seconds, integer_reference_seconds=qp_seconds)
    result['layers'] = reference.stats
    result['sram'] = audit_sram(m, rtl_summary)
    # Native Float32 batch-one latency only; integer reference is not a native INT8 benchmark.
    sample=x[:1].float()/255
    with torch.inference_mode():
        for _ in range(20): model(sample)
        times=[]
        for _ in range(200):
            tick=time.perf_counter(); model(sample); times.append((time.perf_counter()-tick)*1000)
    result['latency'] = dict(threads=8, warmup=20, iterations=200,
                            mean_ms=float(np.mean(times)), median_ms=float(np.median(times)),p95_ms=float(np.percentile(times,95)))
    (OUT/'quantization.json').write_text(json.dumps(result,indent=2,ensure_ascii=False)+'\n')
    print(json.dumps({k:dict(accuracy_loss_pp=v['accuracy_loss_pp'],ap50_loss_pp=v['ap50_loss_pp']) for k,v in result['metrics'].items()},indent=2), flush=True)


if __name__ == '__main__':
    main()
