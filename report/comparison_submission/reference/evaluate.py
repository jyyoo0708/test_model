#!/usr/bin/env python3
"""Evaluate full-resolution shared-weight models on original held-out source views.

Keeps the original eligible/ignore/negative annotation categories and transforms
coordinates via each source view's original letterbox transform. No retraining,
threshold selection, calibration or test-based model changes are performed.
"""
import argparse
import hashlib
import io
import zipfile
import json
from pathlib import Path
import sys
import time
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'models'),str(ROOT/'scripts')]
from comparison_integer import IntegerDetector,quantize_pixels
from comparison_model import load_comparison
from comparison_metrics import metrics,ious


def source_view(row,data_root):
    if row['dataset']=='crowdhuman':
        with zipfile.ZipFile(data_root/'raw/crowdhuman/CrowdHuman_val.zip') as archive:
            data=archive.read(row['zip_member'])
        return Image.open(io.BytesIO(data)).convert('L')
    with zipfile.ZipFile(data_root/'raw/MOT17.zip') as archive:
        suffix=f"{row['sequence']}/img1/{row['frame']:06}.jpg"
        member=next(name for name in archive.namelist() if name.endswith(suffix))
        data=archive.read(member)
    image=Image.open(io.BytesIO(data)).convert('L')
    x,y,w,h=row['source_crop_xywh']
    return image.crop((x,y,x+w,y+h))


def prepare_view(image,size):
    scale=size/max(image.size)
    nw,nh=[max(1,round(v*scale)) for v in image.size]
    left,top=(size-nw)//2,(size-nh)//2
    canvas=Image.new('L',(size,size),114)
    canvas.paste(image.resize((nw,nh),Image.Resampling.LANCZOS),(left,top))
    return np.asarray(canvas,dtype=np.uint8).copy()[None],dict(
        scale_x=nw/image.width,scale_y=nh/image.height,pad_left=left,pad_top=top)


def remap_labels(row,transform):
    old=row['transform'];new=dict(row)
    for key in ('boxes','ignore_boxes','negative_people'):
        new[key]=[]
        for item in row[key]:
            box=item['bbox_xyxy'];out=[]
            for index,value in enumerate(box):
                axis='x' if index%2==0 else 'y'
                pad='pad_left' if axis=='x' else 'pad_top'
                out.append((value-old[pad])/old['scale_'+axis]*transform['scale_'+axis]+transform[pad])
            new[key].append({**item,'bbox_xyxy':out})
    new['transform']=transform
    return new


@torch.inference_mode()
def decode_float(raw,size):
    grid=size//4
    heat=raw[:,0:1].sigmoid()
    score=heat*raw[:,5:6].sigmoid().sqrt()
    peaks=(heat==F.max_pool2d(heat,3,1,1))[0,0].numpy()
    scores=score[0,0].numpy()
    values=raw[0,1:5].sigmoid().numpy()
    cells=[y*grid+x for y,x in zip(*np.nonzero(peaks)) if scores[y,x]>=.01]
    cells.sort(key=lambda cell:(-float(scores.flat[cell]),cell))
    keep=[]
    for cell in cells[:50]:
        y,x=divmod(cell,grid)
        ox,oy=2*values[0,y,x]-.5,2*values[1,y,x]-.5
        cx,cy=(x+ox)*4,(y+oy)*4
        w,h=values[2,y,x]*size,values[3,y,x]*size
        box=np.clip([cx-w/2,cy-h/2,cx+w/2,cy+h/2],0,size)
        if box[2]-box[0]<8*size/96 or box[3]-box[1]<24*size/96:continue
        if keep and np.any(ious(box,np.array(keep)[:,:4])>.5):continue
        keep.append([*box,float(scores[y,x])])
    return np.asarray(keep,dtype=np.float32).reshape(-1,5)


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--size',type=int,choices=[96,224],default=224)
    parser.add_argument('--split',choices=['val','test'],default='test')
    parser.add_argument('--package',type=Path,default=ROOT/'report/comparison_submission')
    parser.add_argument('--data-root',type=Path,default=ROOT/'data')
    parser.add_argument('--annotations',type=Path)
    parser.add_argument('--output',type=Path,default=ROOT/'report/measurements/comparison_224')
    args=parser.parse_args();args.output.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(1)
    base=args.package/f'{args.size}x{args.size}';model=IntegerDetector(base)
    fp=load_comparison(args.package/'reference/model_float32.pt',args.size)
    annotations=(args.annotations or args.package/f'reference/datasets/{args.split}_annotations.jsonl')
    if not annotations.is_file():
        annotations=args.data_root/f'processed/advanced_detection/{args.split}.jsonl'
    rows=[json.loads(s) for s in annotations.read_text().splitlines()]
    executed_source=Path(__file__).read_bytes()
    remapped=[];integer_predictions=[];fp_predictions=[];tick=time.perf_counter()
    prediction_path=args.output/f'{args.split}_predictions.jsonl'
    with prediction_path.open('w') as stream:
        for index,row in enumerate(rows):
            image=source_view(row,args.data_root)
            pixels,transform=prepare_view(image,args.size)
            rr=remap_labels(row,transform);remapped.append(rr)
            raw,_=model.run(quantize_pixels(pixels))
            boxes=model.postprocess(raw,threshold=656)['boxes']
            pred=np.asarray([[v/256 for v in b['xyxy_q8']]+[b['score_q16']/65536] for b in boxes],dtype=np.float32).reshape(-1,5)
            integer_predictions.append(pred)
            with torch.inference_mode():
                float_raw=fp(torch.from_numpy(pixels.copy())[None].float()/255)
            fp_pred=decode_float(float_raw,args.size);fp_predictions.append(fp_pred)
            stream.write(json.dumps(dict(source_id=row['source_id'],dataset=row['dataset'],
                 label_person_present=bool(rr['boxes']),int8_candidates=pred.tolist(),float32_candidates=fp_pred.tolist()))+'\n')
            if (index+1)%32==0 or index+1==len(rows):
                print(f'{args.size} {args.split}: {index+1}/{len(rows)} ({time.perf_counter()-tick:.1f}s)',flush=True)
    result=dict(input_size=args.size,split=args.split,images=len(rows),retrained=False,
        recalibrated=False,weights_shared_with_96=True,threshold_q16=21299,float_threshold=.325,
        label_policy='Preserve original 96-view eligible/ignore/negative categories; map boxes to source-view coordinates then actual rounded letterbox dimensions at requested resolution. Minimum predicted dimensions scale by size/96.',
        preprocessing='Original grayscale source view, LANCZOS letterbox at target size, padding pixel 114; q=(127*p+127)//255',
        ap_score_floor_q16=656,ap_score_floor_float=.01,
        integer_reference='NumPy INT64 convolution reproducing bounded INT32 sums; Q24 requant and integer LUT/Q8/Q16 decode; NMS before metric confidence filter',
        datasets={},evaluation_seconds=time.perf_counter()-tick,
        source_annotation_sha256=sha(annotations),
        network_sha256=sha(base/'network/network.json'),
        parameter_sha256={p.name:sha(p) for p in sorted((base/'params').glob('*.npy'))},
        fp32_checkpoint_sha256=sha(args.package/'reference/model_float32.pt'),
        versions=dict(python=sys.version.split()[0],numpy=np.__version__,torch=torch.__version__),
        evaluation_script_sha256=hashlib.sha256(executed_source).hexdigest(),
        source_code_sha256={name:sha(Path(sys.modules[name].__file__)) for name in ['comparison_integer','comparison_model','comparison_metrics']})
    for dataset in ('crowdhuman','mot17'):
        indices=[i for i,r in enumerate(rows) if r['dataset']==dataset]
        rr=[remapped[i] for i in indices]
        result['datasets'][dataset]=dict(images=len(rr),positive_images=sum(bool(r['boxes']) for r in rr),
            negative_images=sum(not r['boxes'] for r in rr),eligible_people=sum(len(r['boxes']) for r in rr),
            float32=metrics(rr,[fp_predictions[i] for i in indices],.325),
            int8_fixed_post=metrics(rr,[integer_predictions[i] for i in indices],21299/65536))
    path=args.output/f'{args.split}_evaluation.json'
    path.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps({name:{'images':r['images'],'float32_accuracy':r['float32']['presence']['accuracy'],
            'int8_accuracy':r['int8_fixed_post']['presence']['accuracy'],
            'int8_ap50':r['int8_fixed_post']['ap50']} for name,r in result['datasets'].items()},indent=2),flush=True)


if __name__=='__main__':main()
