#!/usr/bin/env python3
"""Package frozen INT8 parameters and real labelled golden examples for both sizes.

Does not retrain, recalibrate, modify historical exports, or develop RTL.
"""
import argparse
import hashlib
import io
import json
from pathlib import Path
import shutil
import sys
import zipfile
import numpy as np
from PIL import Image

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'models'),str(ROOT/'scripts')]
from comparison_integer import IntegerDetector, readhex, quantize_pixels, NAMES, SOURCES
from infer_comparison import prepare_image, verify


def dump(path,value):
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n')


def source_view(row):
    if row['dataset']=='crowdhuman':
        with zipfile.ZipFile(ROOT/'data/raw/crowdhuman/CrowdHuman_val.zip') as archive:
            data=archive.read(row['zip_member'])
        image=Image.open(io.BytesIO(data)).convert('L')
        return image,dict(archive='CrowdHuman_val.zip',member=row['zip_member'])
    with zipfile.ZipFile(ROOT/'data/raw/MOT17.zip') as archive:
        suffix=f"{row['sequence']}/img1/{row['frame']:06}.jpg"
        member=next(n for n in archive.namelist() if n.endswith(suffix))
        data=archive.read(member)
    image=Image.open(io.BytesIO(data)).convert('L')
    x,y,w,h=row['source_crop_xywh']
    return image.crop((x,y,x+w,y+h)),dict(archive='MOT17.zip',member=member,crop_xywh=[x,y,w,h])


def graph(manifest,size):
    ops=[]
    def op(name,kind,inputs,shape,**kwargs):
        ops.append(dict(index=len(ops),name=name,op=kind,inputs=inputs,output_chw=shape,
                        macs=0,weights=0,biases=0,**kwargs))
    for layer,(src,skip) in zip(manifest['layers'],SOURCES):
        name=layer['name'];d=layer['descriptor'];src='external_input' if src=='input' else src
        if skip:
            suffix='1' if name=='fuse1' else '2'
            op('up'+suffix,'NearestUpsample',[src],[d[7],d[10],d[9]],factor=2,
               output_scale=layer['input_scale'],zero_point=0)
            op('concat'+suffix,'Concat',['up'+suffix,skip],[d[7]+d[8],d[10],d[9]],axis=0,
               output_scale=layer['input_scale'],zero_point=0)
            src='concat'+suffix
        op(name,'Conv',[src],layer['shape'],kernel=[d[12],d[12]],stride=[d[13],d[13]],
           padding=[d[12]//2]*4,dilation=[1,1],groups=1,
           activation='ReLU after requantization' if d[15] else 'none',
           input_scale=layer['input_scale'],output_scale=layer['output_scale'],zero_point=0)
        ops[-1].update(macs=layer['macs'],weights=d[11]*(d[7]+d[8])*d[12]**2,biases=d[11])
    op('packed_output','Concat',NAMES[9:],[6,size//4,size//4],axis=0,channel_scales=manifest['head_scales'],zero_point=0)
    shapes={'external_input':[1,size,size]}
    for operation in ops:
        operation['input_shapes_chw']=[shapes[name] for name in operation['inputs']]
        operation['input_shapes_hwc']=[[v[1],v[2],v[0]] for v in operation['input_shapes_chw']]
        c,h,w=operation['output_chw'];operation['output_shape_hwc']=[h,w,c]
        shapes[operation['name']]=operation['output_chw']
    return ops


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=ROOT/'report/comparison_submission')
    args=parser.parse_args();out=args.out.resolve()
    if out.exists():
        parser.error('output already exists; use a new --out to preserve earlier exports')
    frozen=ROOT/'rtl/generated';m=json.loads((frozen/'manifest.json').read_text())
    for path,expected in [(ROOT/m['checkpoint'],m['checkpoint_sha256'])]:
        if hashlib.sha256(path.read_bytes()).hexdigest()!=expected:
            raise ValueError('checkpoint checksum mismatch')
    rows=[json.loads(s) for s in (ROOT/'data/processed/advanced_detection/val.jsonl').read_text().splitlines()]
    positive=next(r for r in rows if r['boxes'])
    negative=next(r for r in rows if not r['boxes'])
    camera=next(r for r in rows if r['source_id']=='273271,128e30009deaa60c')
    examples=[('positive_001',positive),('negative_camera_001',camera),('negative_001',None),('negative_002',negative)]
    out.mkdir(parents=True)
    ref=out/'reference';ref.mkdir()
    for src,name in [('models/comparison_integer.py','comparison_integer.py'),('scripts/infer_comparison.py','infer.py'),
                     ('models/comparison_model.py','comparison_model.py'),('models/advanced_model.py','advanced_model.py'),
                     ('models/comparison_metrics.py','comparison_metrics.py'),('scripts/evaluate_comparison.py','evaluate.py')]:
        shutil.copy2(ROOT/src,ref/name)
    for name in ['model_float32.pt','model_float32.ts','best.pt']:
        shutil.copy2(ROOT/'models/student_kd'/name,ref/name)
    for source,name in [('models/student_kd/config.json','training_config.json'),
                        ('models/student_kd/training_result.json','training_result.json'),
                        ('models/student_kd/threshold_validation.json','threshold_validation.json'),
                        ('rtl/generated/quantization_report.json','calibration_report.json')]:
        shutil.copy2(ROOT/source,ref/name)
    (ref/'requirements.txt').write_text('numpy==2.2.6\nPillow==11.3.0\n')
    (ref/'requirements-evaluation.txt').write_text('--extra-index-url https://download.pytorch.org/whl/cpu\n-r requirements.txt\ntorch==2.5.1+cpu\n')
    dataset=ref/'datasets';dataset.mkdir()
    for split in ['train','val','test']:
        source=ROOT/f'data/processed/advanced_detection/{split}.jsonl'
        listing=[]
        for line in source.read_text().splitlines():
            r=json.loads(line)
            listing.append({k:r[k] for k in ['source_id','group_id','dataset','split','zip_member','sequence','frame','source_crop_xywh'] if k in r})
        (dataset/f'{split}_images.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in listing))
    shutil.copy2(ROOT/'data/processed/advanced_detection/config.json',dataset/'label_policy.json')
    shutil.copy2(ROOT/'data/processed/advanced_detection/test.jsonl',dataset/'test_annotations.jsonl')
    checks=[]
    for size in [96,224]:
        base=out/f'{size}x{size}'
        for folder in ['network','params','golden']:(base/folder).mkdir(parents=True)
        sized=json.loads(json.dumps(m))
        cursor=size*size; bases={'input':0}
        for layer in sized['layers']:
            name=layer['name'];d=layer['descriptor']
            layer.pop('max_accumulator',None);layer.pop('saturation',None)
            for index in [5,6,9,10]:d[index]=d[index]*size//96
            layer['shape']=[layer['shape'][0],layer['shape'][1]*size//96,layer['shape'][2]*size//96]
            layer['macs']=layer['macs']*size*size//(96*96)
            d[2]=cursor;bases[name]=cursor;cursor+=int(np.prod(layer['shape']))
        for layer,(src,skip) in zip(sized['layers'],SOURCES):
            layer['descriptor'][0]=bases[src]
            layer['descriptor'][1]=bases[skip] if skip else 0
        payload=size*size+cursor+89820+1096+1096+832+3072+12*(size//4)**2
        network=dict(format_version=1,input_size=size,input_shape_chw=[1,size,size],layout='NCHW',
            input_scale=m['input_scale'],input_zero_point=0,input_transform='floor((127*p+127)/255)',
            weight_layout='OIHW',shared_checkpoint_sha256=m['checkpoint_sha256'],
            weights_shared_across_resolutions=True,internal_input_size=size,output_shape_chw=[6,size//4,size//4],
            head_scales=m['head_scales'],layers=sized['layers'],operations=graph(sized,size),
            threshold_q16=21299,requant_shift=24,
            memory=dict(logical_payload_bytes=payload,limit_bytes=300000 if size==96 else None,
                        assumptions=['Input frame and all INT8 layer buffers retained; includes LUT and Q16 candidate memory.',
                        '224 SRAM limit waived by user; no internal input resizing.',
                        'INT32 partial sums held in PE registers; no full INT32 intermediate SRAM.',
                        'Physical macro rounding, PE registers and host reference allocations are excluded.']))
        dump(base/'network/network.json',network)
        p=base/'params'
        np.save(p/'weights_int8.npy',readhex(frozen/'weights.hex',8).astype(np.int8))
        np.save(p/'bias_int32.npy',readhex(frozen/'bias.hex',32).astype('<i4'))
        np.save(p/'multiplier_int32.npy',readhex(frozen/'requant.hex',32).astype('<i4'))
        np.save(p/'shift_int8.npy',np.full(m['parameter_depth'],24,dtype=np.int8))
        np.save(p/'post_lut_uint16.npy',np.array([int(s,16) for s in (frozen/'post_lut.hex').read_text().split()],dtype='<u2'))
        quant=[]
        for l in m['layers']:
            d=l['descriptor'];quant.append(dict(name=l['name'],weight_offset=d[3],channel_offset=d[4],
              weight_shape_oihw=[d[11],d[7]+d[8],d[12],d[12]],input_scale=l['input_scale'],
              output_scale=l['output_scale'],weight_scales=l['weight_scales'],
              bias_scales=[l['input_scale']*w for w in l['weight_scales']],
              input_zero_point=0,weight_zero_point=0,bias_zero_point=0,output_zero_point=0,shift=24))
        dump(p/'quantization.json',dict(layout='OIHW',flatten_order='C',byte_order='little',layers=quant))
        model=IntegerDetector(base)
        for name,row in examples:
            folder=base/'golden'/name;(folder/'layers').mkdir(parents=True)
            if row is None:
                image=Image.new('L',(640,480),114)
                provenance=dict(synthetic=True,description='Uniform grayscale image, no objects or people')
            else:
                image,provenance=source_view(row)
            if name=='negative_camera_001':
                # Reviewed source-image background crop; reject annotation overlap.
                crop=[0,0,600,200];t=row['transform']
                for key in ['boxes','ignore_boxes','negative_people']:
                    for item in row[key]:
                        a,b,c,d=item['bbox_xyxy']
                        box=[(a-t['pad_left'])/t['scale_x'],(b-t['pad_top'])/t['scale_y'],
                             (c-t['pad_left'])/t['scale_x'],(d-t['pad_top'])/t['scale_y']]
                        if min(crop[2],box[2])>max(crop[0],box[0]) and min(crop[3],box[3])>max(crop[1],box[1]):
                            raise ValueError('background crop intersects annotation')
                image=image.crop(crop)
                provenance.update(derived_crop_xyxy=crop,reviewed_no_people=True,annotation_overlap=False)
            image.save(folder/'original.png')
            pixels=prepare_image(folder/'original.png',size)
            np.save(folder/'pixels_uint8.npy',pixels)
            tensor=quantize_pixels(pixels);np.save(folder/'input_int8.npy',tensor)
            raw,layers=model.run(tensor,capture=True)
            for layer,value in layers.items():np.save(folder/'layers'/f'{layer}.npy',value)
            result=model.postprocess(raw)
            result.update(label_person_present=bool(row and row['boxes'] and name!='negative_camera_001'),source_id=row['source_id'] if row else 'synthetic_uniform_gray',
                          dataset=row['dataset'] if row else 'synthetic',split='val' if row else 'synthetic',provenance=provenance,
                          label_policy='Original 96-view eligibility policy; minimum dimensions scale with input resolution. Synthetic negative contains no people.',
                          golden_shapes={k:list(v.shape) for k,v in layers.items()})
            dump(folder/'result.json',result)
            checks.append(dict(resolution=size,**verify(model,folder)))
        if size==96:
            shutil.copy2(ROOT/'report/measurements/quantization.json',base/'network/historical_96_evaluation.json')
        evaluation=ROOT/f'report/measurements/comparison_{size}'
        for name in ['test_evaluation.json','test_predictions.jsonl']:
            if not (evaluation/name).is_file():
                raise FileNotFoundError('Run evaluate_comparison.py for each resolution before final export')
            shutil.copy2(evaluation/name,base/'network'/name)
    readme=(ROOT/'report/COMPARISON_MODEL.md').read_text()
    (out/'README.md').write_text(readme)
    dump(out/'validation.json',dict(checks=checks,scope='Four examples per resolution, including reviewed camera background and synthetic negative; full test results supplied separately'))
    hashes={str(p.relative_to(out)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(out.rglob('*')) if p.is_file() and '__pycache__' not in p.parts}
    dump(out/'SHA256SUMS.json',hashes)
    print(json.dumps(dict(output=str(out),checks=checks),indent=2))


if __name__=='__main__':main()
