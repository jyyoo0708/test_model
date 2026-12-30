"""Portable integer comparison model. NumPy INT64 reference, NCHW tensors.

Both input sizes run the full backbone and share trained weights.
No floating point arithmetic is used by run() or postprocess().
"""
import json
from pathlib import Path
import numpy as np

NAMES = ['c1', 'c2', 'c3', 'c4', 'context', 'fuse1', 'fuse2', 'head',
         'regression', 'heatmap', 'offset', 'size', 'quality']
SOURCES = [('input', None), ('c1', None), ('c2', None), ('c3', None),
           ('c4', None), ('context', 'c3'), ('fuse1', 'c2'),
           ('fuse2', None), ('head', None), ('head', None),
           ('regression', None), ('regression', None), ('regression', None)]


def readhex(path, bits):
    u = np.array([int(s, 16) for s in Path(path).read_text().split()], dtype=np.int64)
    return np.where(u >= 1 << (bits-1), u-(1 << bits), u)


def quantize_pixels(pixels):
    if pixels.dtype != np.uint8:
        raise ValueError('pixels must be uint8')
    return ((pixels.astype(np.int32)*127+127)//255).astype(np.int8)


def conv(x, w, b, stride, padding):
    x = np.pad(x.astype(np.int64), ((0, 0), (padding, padding), (padding, padding)))
    k = w.shape[-1]
    windows = np.lib.stride_tricks.sliding_window_view(x, (k, k), axis=(1, 2))
    return (np.einsum('cyxij,ocij->oyx', windows[:, ::stride, ::stride],
                      w.astype(np.int64), optimize=True) + b[:, None, None])


class IntegerDetector:
    def __init__(self, package):
        self.base = Path(package)
        self.network = json.loads((self.base/'network/network.json').read_text())
        self.size = self.network['input_size']
        if self.size not in (96,224):
            raise ValueError('unsupported input size')
        self.grid = self.size//4
        p = self.base/'params'
        self.weights = np.load(p/'weights_int8.npy', allow_pickle=False)
        self.bias = np.load(p/'bias_int32.npy', allow_pickle=False).astype(np.int64)
        self.mult = np.load(p/'multiplier_int32.npy', allow_pickle=False).astype(np.int64)
        self.lut = np.load(p/'post_lut_uint16.npy', allow_pickle=False).astype(np.int64)
        shifts = np.load(p/'shift_int8.npy',allow_pickle=False)
        if shifts.shape != (274,) or np.any(shifts != 24):
            raise ValueError('this model requires fixed Q24 requantization')
        if (self.weights.dtype != np.int8 or self.weights.shape != (89820,) or
                self.bias.shape != (274,) or self.mult.shape != (274,) or self.lut.shape != (1536,)):
            raise ValueError('invalid parameter dtype/size')
        for layer in self.network['layers']:
            d = layer['descriptor']; co, ci, k = d[11], d[7]+d[8], d[12]
            w = self.weights[d[3]:d[3]+co*ci*k*k].reshape(co, ci, k, k)
            b = self.bias[d[4]:d[4]+co]; mult = self.mult[d[4]:d[4]+co]
            bound = np.abs(b) + np.abs(w.astype(np.int64)).sum((1,2,3))*128
            if np.any(mult <= 0) or np.any(bound >= 1 << 31) or np.any(bound*mult+(1 << 23) >= np.iinfo(np.int64).max):
                raise ValueError('unsafe arithmetic range')

    def run(self, tensor, capture=False):
        if tensor.dtype != np.int8 or tensor.shape != (1, self.size, self.size):
            raise ValueError(f'expected INT8 CHW (1,{self.size},{self.size})')
        outputs = {'external_input': tensor.copy()} if capture else {}
        acts = {'input': tensor}
        for layer, (src, skip) in zip(self.network['layers'], SOURCES):
            name = layer['name']; d = layer['descriptor']; x = acts[src]
            if skip:
                up = np.repeat(np.repeat(x, 2, 1), 2, 2)
                x = np.concatenate([up, acts[skip]], 0)
                if capture:
                    suffix = '1' if name == 'fuse1' else '2'
                    outputs['up'+suffix] = up
                    outputs['concat'+suffix] = x
            co, ci, k = d[11], d[7]+d[8], d[12]
            w = self.weights[d[3]:d[3]+co*ci*k*k].reshape(co, ci, k, k)
            b = self.bias[d[4]:d[4]+co]; mult = self.mult[d[4]:d[4]+co]
            acc = conv(x, w, b, d[13], k//2)
            if np.any(np.abs(acc) >= 1 << 31):
                raise OverflowError(name)
            q = ((acc*mult[:, None, None]+(1 << 23)) >> 24)
            acts[name] = np.clip(q, 0 if d[15] else -128, 127).astype(np.int8)
            if capture:
                outputs[name] = acts[name].copy()
        raw = np.concatenate([acts[n] for n in NAMES[9:]], 0)
        if capture:
            outputs['packed_output'] = raw
        return raw, outputs

    def postprocess(self, raw, threshold=21299):
        if raw.shape != (6,self.grid,self.grid) or raw.dtype != np.int8:
            raise ValueError('invalid output shape or dtype')
        if not isinstance(threshold, int) or not 0 <= threshold <= 65535:
            raise ValueError('threshold must be integer Q16 in [0,65535]')
        prob = self.lut.reshape(6,256)[np.arange(6)[:,None], raw.reshape(6,self.grid*self.grid).astype(np.int64)&255]
        candidates=[]
        for cell in range(self.grid*self.grid):
            x,y=cell%self.grid,cell//self.grid; heat=int(prob[0,cell])
            if any(int(prob[0,ny*self.grid+nx]) > heat for ny in range(max(0,y-1),min(self.grid,y+2))
                   for nx in range(max(0,x-1),min(self.grid,x+2))):
                continue
            score=int(prob[0,cell])*int(prob[5,cell]) >> 16
            if score < threshold:
                continue
            # Decode directly in input pixel coordinates using a stride-four output grid.
            cx=x*262144+int(prob[1,cell])*8-131072
            cy=y*262144+int(prob[2,cell])*8-131072
            w,h=int(prob[3,cell])*self.size,int(prob[4,cell])*self.size
            native=[max(0,min(self.size << 16,v)) >> 8 for v in (cx-w//2,cy-h//2,cx+w//2,cy+h//2)]
            candidates.append(dict(cell=cell,score_q16=score,native_q8=native))
        candidates.sort(key=lambda b:(-b['score_q16'],b['cell']))
        kept=[]
        for candidate in candidates[:50]:
            a=candidate['native_q8']
            if (a[2]-a[0])*96 < 8*self.size*256 or (a[3]-a[1])*96 < 24*self.size*256:
                continue
            suppressed=False
            for previous in kept:
                b=previous['native_q8']
                inter=max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))
                union=(a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-inter
                if inter*65536 > union*32768:
                    suppressed=True;break
            if not suppressed:
                candidate['xyxy_q8']=list(a)
                kept.append(candidate)
        return dict(person_present=bool(kept),threshold_q16=threshold,
                    max_score_q16=max((b['score_q16'] for b in kept),default=0),boxes=kept)
