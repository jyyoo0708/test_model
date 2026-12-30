"""Contract tests for shared-weight, full-resolution integer submission models."""
import json
from pathlib import Path
import sys
import unittest
import numpy as np
import torch
import torch.nn.functional as F

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'models'),str(ROOT/'rtl/tools'),str(ROOT/'scripts')]
from comparison_integer import IntegerDetector, quantize_pixels, SOURCES
from comparison_model import load_comparison
from export_int8 import prepare
from evaluate_comparison import prepare_view,remap_labels
from PIL import Image
from post_reference import postprocess

PACKAGE=ROOT/'report/comparison_submission'


class ComparisonTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(4)

    def test_legacy_96_bytes_and_postprocess(self):
        model=IntegerDetector(PACKAGE/'96x96')
        manifest=json.loads((ROOT/'rtl/generated/manifest.json').read_text())
        pixels=prepare(ROOT/manifest['image'])[None]
        raw,_=model.run(quantize_pixels(pixels))
        np.testing.assert_array_equal(raw,np.load(ROOT/'rtl/generated/golden_output.npy'))
        old=postprocess(raw.flatten().tolist(),model.lut.tolist())
        new=model.postprocess(raw)
        self.assertEqual([(b['cell'],b['score'],b['q8']) for b in old],
                         [(b['cell'],b['score_q16'],b['native_q8']) for b in new['boxes']])

    def test_full_224_independent_accumulation_and_graph(self):
        model=IntegerDetector(PACKAGE/'224x224')
        tensor=np.load(PACKAGE/'224x224/golden/positive_001/input_int8.npy')
        raw,outputs=model.run(tensor,capture=True)
        self.assertEqual(raw.shape,(6,56,56))
        self.assertFalse(any(op['op']=='NearestResize' for op in model.network['operations']))
        self.assertEqual(sum(l['macs'] for l in model.network['layers']),110638080)
        acts={'input':torch.from_numpy(tensor[None])}
        for layer,(source,skip) in zip(model.network['layers'],SOURCES):
            name=layer['name'];d=layer['descriptor'];x=acts[source]
            if skip:
                x=torch.cat([x.repeat_interleave(2,2).repeat_interleave(2,3),acts[skip]],1)
            co,ci,k=d[11],d[7]+d[8],d[12]
            w=torch.from_numpy(model.weights[d[3]:d[3]+co*ci*k*k].reshape(co,ci,k,k)).double()
            b=torch.from_numpy(model.bias[d[4]:d[4]+co]).double()
            a=F.conv2d(x.double(),w,b,stride=d[13],padding=k//2)
            self.assertTrue(torch.equal(a,a.round()),name)
            mult=torch.from_numpy(model.mult[d[4]:d[4]+co])[None,:,None,None]
            q=((a.long()*mult+(1<<23))>>24).clamp(0 if d[15] else -128,127).to(torch.int8)
            np.testing.assert_array_equal(q[0].numpy(),outputs[name],err_msg=name)
            acts[name]=q

    def test_fp32_shared_weights_and_output_sizes(self):
        checkpoint=ROOT/'models/student_kd/model_float32.pt'
        with torch.inference_mode():
            for size,grid in [(96,24),(224,56)]:
                model=load_comparison(checkpoint,size)
                out=model(torch.zeros(1,1,size,size))
                self.assertEqual(tuple(out.shape),(1,6,grid,grid))
                self.assertTrue(torch.isfinite(out).all())
        a=IntegerDetector(PACKAGE/'96x96');b=IntegerDetector(PACKAGE/'224x224')
        for field in ['weights','bias','mult','lut']:
            np.testing.assert_array_equal(getattr(a,field),getattr(b,field))

    def test_224_decode_uses_full_input_coordinates(self):
        model=IntegerDetector(PACKAGE/'224x224')
        raw=np.full((6,56,56),-128,dtype=np.int8)
        raw[:,20,20]=0
        raw[0,20,20]=127
        raw[5,20,20]=127
        result=model.postprocess(raw)
        self.assertTrue(result['person_present'])
        self.assertEqual(len(result['boxes']),1)
        box=result['boxes'][0]
        self.assertEqual(box['cell'],20*56+20)
        self.assertEqual(box['xyxy_q8'],[26*256,26*256,138*256,138*256])

    def test_evaluation_coordinates_follow_actual_letterbox_rounding(self):
        image=Image.new('L',(101,67),114)
        pixels,transform=prepare_view(image,224)
        self.assertEqual(pixels.shape,(1,224,224))
        self.assertEqual(transform['scale_x'],224/101)
        self.assertEqual(transform['scale_y'],149/67)
        old={'scale_x':96/101,'scale_y':64/67,'pad_left':0,'pad_top':16}
        row={'transform':old,'boxes':[{'bbox_xyxy':[0,16,96,80]}],
             'ignore_boxes':[],'negative_people':[]}
        updated=remap_labels(row,transform)
        np.testing.assert_allclose(updated['boxes'][0]['bbox_xyxy'],[0,37,224,186])
        self.assertEqual(row['boxes'][0]['bbox_xyxy'],[0,16,96,80])

    def test_quantization_rounding_and_input_contract(self):
        pixels=np.arange(256,dtype=np.uint8)
        actual=quantize_pixels(pixels)
        self.assertEqual((int(actual[0]),int(actual[-1])),(0,127))
        for p in range(256):self.assertEqual(int(actual[p]),(p*127+127)//255)
        # Runtime ties go toward +infinity, including negative values.
        self.assertEqual(((1<<23)+(1<<23))>>24,1)
        self.assertEqual((-(1<<23)+(1<<23))>>24,0)
        self.assertEqual((-(1<<23)-1+(1<<23))>>24,-1)
        model=IntegerDetector(PACKAGE/'224x224')
        with self.assertRaises(ValueError):model.run(np.zeros((1,96,96),dtype=np.int8))
        with self.assertRaises(ValueError):model.run(np.zeros((1,224,224),dtype=np.uint8))


if __name__=='__main__':unittest.main()
