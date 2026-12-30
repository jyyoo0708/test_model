#!/usr/bin/env python3
"""Run the portable integer model, or verify all submitted golden tensors."""
import argparse
import json
import sys
from pathlib import Path
import numpy as np
from PIL import Image, ImageOps
models = Path(__file__).resolve().parents[1]/'models'
if (models/'comparison_integer.py').is_file():
    sys.path.insert(0,str(models))
from comparison_integer import IntegerDetector, quantize_pixels


def prepare_image(path, size):
    with Image.open(path) as source:
        source = ImageOps.exif_transpose(source).convert('L')
        scale = size/max(source.size)
        w,h = [max(1,round(v*scale)) for v in source.size]
        canvas = Image.new('L',(size,size),114)
        canvas.paste(source.resize((w,h),Image.Resampling.LANCZOS),((size-w)//2,(size-h)//2))
    return np.asarray(canvas,dtype=np.uint8).copy()[None]


def verify(model, folder):
    folder=Path(folder)
    raw,outputs=model.run(np.load(folder/'input_int8.npy',allow_pickle=False),capture=True)
    expected=json.loads((folder/'result.json').read_text())
    for name,value in outputs.items():
        golden=np.load(folder/'layers'/f'{name}.npy',allow_pickle=False)
        if not np.array_equal(value,golden):
            raise AssertionError(f'{folder.name}: layer mismatch: {name}')
    actual=model.postprocess(raw,expected['threshold_q16'])
    if actual != {key:expected[key] for key in actual}:
        raise AssertionError(f'{folder.name}: final decision mismatch')
    return dict(example=folder.name,layers=len(outputs),status='PASS')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model',type=Path,required=True,help='96x96 or 224x224 folder')
    parser.add_argument('--input',type=Path,help='image or CHW INT8 .npy')
    parser.add_argument('--verify-golden',action='store_true')
    parser.add_argument('--threshold-q16',type=int,default=21299)
    args=parser.parse_args()
    model=IntegerDetector(args.model)
    if args.verify_golden:
        folders=sorted(p for p in (args.model/'golden').iterdir() if p.is_dir())
        if not folders:
            parser.error('no golden examples')
        print(json.dumps([verify(model,p) for p in folders],indent=2))
    elif args.input:
        tensor=(np.load(args.input,allow_pickle=False) if args.input.suffix=='.npy'
                else quantize_pixels(prepare_image(args.input,model.size)))
        raw,_=model.run(tensor)
        print(json.dumps(model.postprocess(raw,args.threshold_q16),indent=2))
    else:
        parser.error('provide --input or --verify-golden')


if __name__=='__main__':
    main()
