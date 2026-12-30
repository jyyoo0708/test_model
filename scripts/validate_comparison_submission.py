#!/usr/bin/env python3
"""Audit request sections 1/2.1-2.6/3 without changing the submitted model.

Writes an evidence report outside the package; performance is not inferred from
bit-exact golden reproduction. Requires NumPy and Pillow, not PyTorch.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'models'), str(ROOT/'scripts')]
from comparison_integer import IntegerDetector, quantize_pixels
from infer_comparison import prepare_image, verify
from comparison_metrics import metrics


def require(condition, description):
    if not condition:
        raise AssertionError(description)


def audit(package):
    checksum = json.loads((package/'SHA256SUMS.json').read_text())
    for name, expected in checksum.items():
        require(hashlib.sha256((package/name).read_bytes()).hexdigest() == expected,
                'checksum mismatch: '+name)
    result = dict(package=str(package.relative_to(ROOT)) if package.is_relative_to(ROOT) else str(package),
                  file_integrity=dict(status='PASS',files=len(checksum)), resolutions={},
                  payload_bytes=sum((package/name).stat().st_size for name in checksum)
                                +(package/'SHA256SUMS.json').stat().st_size)
    annotation_path=package/'reference/datasets/test_annotations.jsonl'
    source_rows=[json.loads(line) for line in annotation_path.read_text().splitlines()]
    model_params=[]
    for size in (96,224):
        base=package/f'{size}x{size}'
        require(all((base/folder).is_dir() for folder in ('network','params','golden')),
                'missing resolution folder')
        model=IntegerDetector(base);m=model.network;ops=m['operations']
        require(m['input_shape_chw']==[1,size,size], 'input shape')
        require(m['output_shape_chw']==[6,size//4,size//4], 'output shape')
        require(m['input_zero_point']==0 and m['input_scale']==1/127, 'input quantization')
        require(m['internal_input_size']==size and m['weights_shared_across_resolutions'], 'full resolution')
        require(len(ops)==18, 'complete graph operation count')
        shapes={'external_input':[1,size,size]}
        for index,op in enumerate(ops):
            require(op['index']==index,'operation index')
            require(op['input_shapes_chw']==[shapes[name] for name in op['inputs']], 'graph connections')
            require(op['input_shapes_hwc']==[[s[1],s[2],s[0]] for s in op['input_shapes_chw']], 'input HWC')
            c,h,w=op['output_chw']
            require(op['output_shape_hwc']==[h,w,c], 'output HWC')
            if op['op']=='Conv':
                ci,hi,wi=op['input_shapes_chw'][0];kh,kw=op['kernel'];sy,sx=op['stride']
                require(op['groups']==1 and op['dilation']==[1,1],'Conv attributes')
                require(op['padding']==[kh//2]*4,'explicit symmetric zero padding')
                require(h==(hi+2*(kh//2)-kh)//sy+1 and w==(wi+2*(kw//2)-kw)//sx+1, 'Conv output size')
                require(op['macs']==c*h*w*ci*kh*kw and op['weights']==c*ci*kh*kw and op['biases']==c,'MACs and parameters')
                require(op['activation'] in ('none','ReLU after requantization'),'activation location')
            shapes[op['name']]=op['output_chw']
        params=base/'params'
        for name,dtype,count in [('weights_int8.npy','int8',89820),('bias_int32.npy','int32',274),
                                 ('multiplier_int32.npy','int32',274),('shift_int8.npy','int8',274),
                                 ('post_lut_uint16.npy','uint16',1536)]:
            a=np.load(params/name,allow_pickle=False)
            require(a.dtype==np.dtype(dtype) and a.shape==(count,), 'parameter type/shape: '+name)
        quant=json.loads((params/'quantization.json').read_text())
        require(quant['layout']=='OIHW' and quant['flatten_order']=='C' and quant['byte_order']=='little','parameter layout')
        for layer,q in zip(m['layers'],quant['layers']):
            require(layer['name']==q['name'],'quantization layer order')
            require(all(q[k]==0 for k in ('input_zero_point','weight_zero_point','bias_zero_point','output_zero_point')),'zero points')
            require(q['shift']==24,'requant shift')
            d=layer['descriptor'];co,ci,k=d[11],d[7]+d[8],d[12]
            require(q['weight_offset']==d[3] and q['channel_offset']==d[4], 'parameter offsets')
            require(q['weight_shape_oihw']==[co,ci,k,k], 'weight OIHW shape')
            require(q['input_scale']==layer['input_scale'] and q['output_scale']==layer['output_scale'],'activation scale')
            require(q['weight_scales']==layer['weight_scales'] and len(q['weight_scales'])==co, 'per-channel weight scales')
            require(q['bias_scales']==[q['input_scale']*v for v in q['weight_scales']], 'bias scale rule')
        require(len(quant['layers'])==len(m['layers'])==13,'Conv layer count')
        require(model.weights.min()>=-127 and model.weights.max()<=127,'symmetric weight range')
        model_params.append([model.weights,model.bias,model.mult,model.lut])
        evaluated=json.loads((base/'network/test_evaluation.json').read_text())
        require(evaluated['input_size']==size and evaluated['split']=='test' and evaluated['images']==591, 'full evaluation resolution and counts')
        require(evaluated['network_sha256']==hashlib.sha256((base/'network/network.json').read_bytes()).hexdigest(), 'evaluation model identity')
        for filename,expected in evaluated['parameter_sha256'].items():
            require(hashlib.sha256((params/filename).read_bytes()).hexdigest()==expected, 'evaluation parameter identity')
        require(evaluated['threshold_q16']==21299 and not evaluated['retrained'] and not evaluated['recalibrated'],'frozen test protocol')
        for dataset,count,pos,neg in [('crowdhuman',437,261,176),('mot17',154,57,97)]:
            value=evaluated['datasets'][dataset]
            require((value['images'],value['positive_images'],value['negative_images'])==(count,pos,neg),'evaluation dataset counts')
            for variant in ['float32','int8_fixed_post']:
                c=value[variant]['presence']['confusion_true_rows_pred_columns']
                require(sum(c[0])==neg and sum(c[1])==pos,'evaluation confusion counts')
                require(abs((c[0][0]+c[1][1])/count-value[variant]['presence']['accuracy'])<1e-12,'evaluation accuracy formula')
        predictions=[json.loads(line) for line in (base/'network/test_predictions.jsonl').read_text().splitlines()]
        require(len(predictions)==591,'full evaluation candidate count')
        mapped=[]
        for row,prediction in zip(source_rows,predictions):
            require(row['source_id']==prediction['source_id'] and row['dataset']==prediction['dataset'],'evaluation image order')
            require(bool(row['boxes'])==prediction['label_person_present'],'evaluation labels')
            width,height=row['original_width'],row['original_height']
            nw,nh=max(1,round(width*size/max(width,height))),max(1,round(height*size/max(width,height)))
            new=dict(row)
            for key in ['boxes','ignore_boxes','negative_people']:
                new[key]=[]
                for item in row[key]:
                    coordinates=[]
                    for index,value in enumerate(item['bbox_xyxy']):
                        old=row['transform'];horizontal=index%2==0
                        pad='pad_left' if horizontal else 'pad_top'
                        axis='scale_x' if horizontal else 'scale_y'
                        scale=nw/width if horizontal else nh/height
                        offset=(size-nw)//2 if horizontal else (size-nh)//2
                        coordinates.append((value-old[pad])/old[axis]*scale+offset)
                    new[key].append({**item,'bbox_xyxy':coordinates})
            mapped.append(new)
        for dataset in ['crowdhuman','mot17']:
            ids=[i for i,row in enumerate(mapped) if row['dataset']==dataset]
            selected=[mapped[i] for i in ids]
            for variant,field,confidence in [('float32','float32_candidates',.325),
                                              ('int8_fixed_post','int8_candidates',21299/65536)]:
                pp=[np.asarray(predictions[i][field],dtype=np.float32).reshape(-1,5) for i in ids]
                recomputed=metrics(selected,pp,confidence)
                require(recomputed==evaluated['datasets'][dataset][variant], 'metrics recomputation from all saved predictions')

        examples=[];labels=[];reviewed_camera_negative=False
        for folder in sorted((base/'golden').iterdir()):
            if not folder.is_dir():continue
            metadata=json.loads((folder/'result.json').read_text())
            pixels=np.load(folder/'pixels_uint8.npy',allow_pickle=False)
            require(np.array_equal(pixels,prepare_image(folder/'original.png',size)), 'original image preprocessing')
            require(np.array_equal(quantize_pixels(pixels),np.load(folder/'input_int8.npy',allow_pickle=False)), 'input quantization bytes')
            checked=verify(model,folder)
            expected_names={'external_input'}|{op['name'] for op in ops}
            require({p.stem for p in (folder/'layers').glob('*.npy')}==expected_names, 'all operation golden files')
            for name in expected_names:
                a=np.load(folder/'layers'/f'{name}.npy',allow_pickle=False)
                require(a.dtype==np.int8 and list(a.shape)==shapes[name], 'golden dtype/shape')
            labels.append(metadata['label_person_present'])
            if (not metadata['label_person_present'] and metadata['provenance'].get('reviewed_no_people')
                    and metadata['provenance'].get('annotation_overlap') is False):reviewed_camera_negative=True
            examples.append(dict(**checked,label_person_present=metadata['label_person_present'],
                                 predicted_person_present=metadata['person_present'],
                                 max_score_q16=metadata['max_score_q16'],
                                 synthetic=metadata['provenance'].get('synthetic',False)))
        require(any(labels) and not all(labels),'positive and negative examples')
        require(reviewed_camera_negative,'reviewed real camera negative')
        result['resolutions'][str(size)]=dict(status='PASS',operations=len(ops),examples=examples,
                    macs=sum(op['macs'] for op in ops),logical_sram_bytes=m['memory']['logical_payload_bytes'])
    require(all(np.array_equal(a,b) for a,b in zip(*model_params)), 'shared weight/quantization arrays')
    lists={}
    for split in ('train','val','test'):
        listing=package/f'reference/datasets/{split}_images.jsonl'
        rows=[json.loads(line) for line in listing.read_text().splitlines()]
        require(all('source_id' in row and 'group_id' in row for row in rows),'source image listing')
        lists[split]=len(rows)
    result['image_lists']=lists
    annotation=package/'reference/datasets/test_annotations.jsonl'
    require(annotation.is_file(),'evaluation annotations')
    for size in (96,224):
        evaluation=json.loads((package/f'{size}x{size}/network/test_evaluation.json').read_text())
        require(hashlib.sha256(annotation.read_bytes()).hexdigest()==evaluation['source_annotation_sha256'],'evaluation annotation identity')
        require(hashlib.sha256((package/'reference/evaluate.py').read_bytes()).hexdigest()==evaluation['evaluation_script_sha256'],'evaluation script identity')
        for module,expected in evaluation['source_code_sha256'].items():
            require(hashlib.sha256((package/f'reference/{module}.py').read_bytes()).hexdigest()==expected,'evaluation source identity')
    checkpoint=package/'reference/model_float32.pt'
    m=json.loads((package/'96x96/network/network.json').read_text())
    require(hashlib.sha256(checkpoint.read_bytes()).hexdigest()==m['shared_checkpoint_sha256'],'FP32 checkpoint hash')
    # An isolated copy proves that no original repository/data directory is needed.
    with tempfile.TemporaryDirectory(prefix='submission-audit-') as tmp:
        standalone=Path(tmp)/'team'
        shutil.copytree(package,standalone,ignore=shutil.ignore_patterns('__pycache__'))
        env=os.environ.copy();env.pop('LD_LIBRARY_PATH',None);env['PYTHONDONTWRITEBYTECODE']='1'
        for size in (96,224):
            completed=subprocess.run([sys.executable,'reference/infer.py','--model',f'{size}x{size}',
                                      '--verify-golden'],cwd=standalone,env=env,check=True,
                                      text=True,capture_output=True)
            require(all(r['status']=='PASS' for r in json.loads(completed.stdout)), 'standalone execution')
    result['standalone_inference']='PASS'
    result['sections']={
        '1':dict(status='PASS',scope='Both resolutions, documented alternate INT8 input mapping, shared weights; INT64 reference reproduces bounded INT32 accumulation'),
        '2.1':dict(status='PASS',scope='18 operations per resolution, HWC/CHW graph and Conv attributes'),
        '2.2':dict(status='PASS',scope='Packed .npy arrays with per-layer offsets/shapes and complete quantization metadata'),
        '2.3':dict(status='PASS',scope='Integer reference provided; formulas/rounding/layout/postprocessing documented in README'),
        '2.4':dict(status='PASS',scope='Q16 threshold 21299, integer decision, validation selection documented'),
        '2.5':dict(status='PASS',scope='Four examples per resolution; includes a reviewed real camera no-person crop'),
        '2.6':dict(status='PASS',scope='Inference/versions/FP32/image lists and full 591-view FP32+integer evaluation available for both resolutions'),
        '3':dict(status='PASS',scope='README, both resolution folders and reference provided'),
        '4':dict(status='ORGANIZER',scope='Hardware measurements/common test accuracy are organizer responsibilities')}
    result['overall']='PASS_SUBMISSION_AND_REPRODUCTION'
    result['accuracy_target']='NOT_MET_FOR_ALL_DATASETS_AT_224'
    result['limitations']=['224 full-dataset evaluation is supplied; low detection accuracy is a remaining model limitation.',
        '224 positive_001 is a false negative; bit-exact reproduction does not imply correct classification.',
        'negative_camera_001 is a reviewed real camera crop; negative_001 is synthetic and negative_002 only means no eligible annotated person.',
        'Golden reproduction verifies software output, not hardware simulation or FPGA/ASIC implementation.']
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--package',type=Path,default=ROOT/'report/comparison_submission')
    parser.add_argument('--output',type=Path,default=ROOT/'report/REQUEST_COMPLIANCE.json')
    args=parser.parse_args()
    result=audit(args.package.resolve())
    args.output.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(result,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
