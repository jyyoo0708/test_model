#!/usr/bin/env python3
"""Build request-ordered submission documentation from the frozen package and evaluations."""
import hashlib
import html
import json
from pathlib import Path
import re

ROOT=Path(__file__).resolve().parents[1]
REPORT=ROOT/'report'
PACKAGE=REPORT/'comparison_submission'


def render_html(markdown):
    """Render the tables, paragraphs, lists and fenced code used by this report."""
    def inline(text):
        escaped=html.escape(text)
        escaped=re.sub(r'`([^`]+)`',r'<code>\1</code>',escaped)
        return re.sub(r'\*\*([^*]+)\*\*',r'<strong>\1</strong>',escaped)
    lines=markdown.splitlines();out=[];i=0
    while i<len(lines):
        line=lines[i]
        if not line.strip():i+=1;continue
        if line.startswith('```'):
            block=[];i+=1
            while i<len(lines) and not lines[i].startswith('```'):
                block.append(lines[i]);i+=1
            out.append('<pre><code>'+html.escape('\n'.join(block))+'</code></pre>');i+=1;continue
        if line.startswith('|'):
            rows=[]
            while i<len(lines) and lines[i].startswith('|'):
                cells=[v.strip() for v in lines[i].strip('|').split('|')]
                if not all(re.fullmatch(r':?-+:?',v) for v in cells):rows.append(cells)
                i+=1
            out.append('<div class="table"><table>')
            for n,row in enumerate(rows):
                tag='th' if n==0 else 'td'
                out.append('<tr>'+''.join(f'<{tag}>{inline(v)}</{tag}>' for v in row)+'</tr>')
            out.append('</table></div>');continue
        heading=re.match(r'^(#{1,4}) (.+)$',line)
        if heading:
            n=len(heading[1]);out.append(f'<h{n}>{inline(heading[2])}</h{n}>');i+=1;continue
        if line.startswith('- '):
            out.append('<ul>')
            while i<len(lines) and lines[i].startswith('- '):
                out.append('<li>'+inline(lines[i][2:])+'</li>');i+=1
            out.append('</ul>');continue
        paragraph=[line];i+=1
        while i<len(lines) and lines[i].strip() and not lines[i].startswith(('#','|','```','- ')):
            paragraph.append(lines[i]);i+=1
        out.append('<p>'+inline(' '.join(paragraph))+'</p>')
    css='body{max-width:1200px;margin:36px auto;padding:0 24px;color:#183044;font:16px/1.8 system-ui,sans-serif}h1,h2{border-bottom:2px solid #dce4ed}table{border-collapse:collapse;font-size:14px;min-width:650px}td,th{padding:8px 12px;border:1px solid #dce4ed;text-align:left;vertical-align:top}th{background:#eaf2f6}.table,pre{overflow-x:auto}pre{background:#f1f5f8;padding:18px}code{font-family:monospace;overflow-wrap:anywhere}@media print{body{font-size:10pt}table{font-size:8pt;min-width:0}tr{break-inside:avoid}}'
    return '<!doctype html><html lang="ko"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Student KD 네트워크 비교자료</title><style>'+css+'</style><body>'+'\n'.join(out)+'</body></html>\n'


def main():
    networks={size:json.loads((PACKAGE/f'{size}x{size}/network/network.json').read_text()) for size in (96,224)}
    evaluation={size:json.loads((PACKAGE/f'{size}x{size}/network/test_evaluation.json').read_text()) for size in (96,224)}
    parts=[]
    def add(text):parts.append(text.strip())
    def table(headers,rows):
        add('| '+' | '.join(headers)+' |\n| '+' | '.join(['---']*len(headers))+' |\n'+'\n'.join('| '+' | '.join(map(str,row))+' |' for row in rows))
    add('''# 사람 유무 검출 네트워크 비교자료 — Student KD

기준: 저장소 루트 `네트워크_비교자료_요청.md`의 1~4장. 제출 폴더는 `report/comparison_submission/`이며, **이하 파일 경로는 제출 폴더 기준**이다. 이 Markdown은 제출 폴더의 README.md와 같은 내용이다.

96×96·224×224 구조, INT8/INT32 파라미터, 정수 참조, 층별 golden, FP32 체크포인트, 학습 이미지 목록 및 **두 해상도의 전체 자체 테스트 평가 결과**를 제공한다. 공유 가중치를 다시 학습하거나 보정·임계값을 변경하지 않고 평가했다. 문서·파일 제공 충족, 비트 일치, 분류 정확도는 별도 결과로 보고한다.

## 1. 공통 조건''')
    table(['항목','96×96 모델','224×224 모델'],[
    ['입력 H×W×C','96×96×1','224×224×1'],
    ['입력 자료형','signed INT8, CHW [1,96,96]','signed INT8, CHW [1,224,224]'],
    ['픽셀 변환','q=(127p+127)//255, scale=1/127, zero point=0','같음'],
    ['Weight','INT8, 출력 채널별 대칭 scale, zero point=0','동일 가중치 공유'],
    ['Bias','INT32, scale=S_in×S_weight[o], zero point=0','동일 bias 공유'],
    ['중간 활성값 / 누산','INT8 / signed INT32 의미의 정확한 누산','같음'],
    ['재양자화','채널별 INT32 multiplier, shift=24; 곱셈 INT64','동일 계수 공유'],
    ['Backbone 입력 / 출력 CHW','96×96 / 6×24×24','224×224 전체 / 6×56×56'],
    ['별도 학습·재보정','없음: 기존 FP32 학습 후 고정 PTQ','없음: 96 학습 가중치·계수 공유'],
    ['사용자 SRAM 조건','논리 220,332B, 300,000B 이하','논리 773,292B; 사용자 지시로 300KB 제한 해제']])
    add('''입력의 실제 값 범위는 0~127이며 복원 실수는 q/127이다. 요청서의 `p−128`은 권장 방식이므로 위 대체 변환과 scale·zero point를 명시한다. 이를 임의로 `p−128`로 바꾸면 기존 파라미터·golden과 일치하지 않는다.

원본 전처리: EXIF 방향 보정 → grayscale(L) → 긴 변이 입력 크기가 되도록 Pillow LANCZOS resize → 중앙 letterbox(픽셀 114). 크기는 Python round, 왼쪽·위 padding은 남는 크기의 정수 나눗셈 //2다. Conv의 zero padding은 별도로 정수 0이다. 입력 바이트 비교는 제공된 input_int8.npy부터 시작할 수 있다.

INT32 누산 결과를 검증하기 위해 SW 참조는 NumPy INT64로 정확한 정수 합을 계산하고 모든 고정 파라미터의 보수적 INT32 범위를 검사한다. 결과는 넘침 없는 INT32 누산과 동일하며 재양자화 곱셈은 INT64다. native INT8 CPU 처리량 측정 코드는 아니다.

## 2. 보내 드리는 자료

### 2.1 네트워크 구조 — 해상도별

각 해상도의 `network/network.json`에 18개 전체 연산의 번호·이름·연결·입출력 CHW/HWC·MAC·파라미터 수를 기록했다. 13개 Conv는 BN folding 후이며 모두 dilation=(1,1), groups=1이다. 3×3은 상하좌우 padding=1, 1×1은 padding=0이다. stride 2도 명시적 대칭 padding이므로 다른 SAME 규칙으로 대체하지 않는다.

아래 입출력 크기는 **H×W×C**다. W/B는 weight/bias 개수이며 MAC은 Conv의 곱셈·누산 한 쌍을 1회로 센다. 복사·후처리는 제외한다.''')
    rows=[]
    for a,b in zip(networks[96]['operations'],networks[224]['operations']):
        dims=lambda v:'×'.join(map(str,v))
        ins=lambda op:' + '.join(dims(s) for s in op['input_shapes_hwc'])
        spec=(f"{a['kernel'][0]}×{a['kernel'][1]}/s{a['stride'][0]}/p{a['padding'][0]}" if a['op']=='Conv' else ('nearest×2' if a['op']=='NearestUpsample' else 'channel concat'))
        activation=' + ReLU' if a.get('activation','none')!='none' else ''
        rows.append([a['index'],a['name'],','.join(a['inputs']),a['op']+activation+'; '+spec,
                     ins(a)+' → '+dims(a['output_shape_hwc']),ins(b)+' → '+dims(b['output_shape_hwc']),
                     f"{a['weights']:,}/{a['biases']}",f"{a['macs']:,}",f"{b['macs']:,}"])
    table(['번호','이름','입력 연결','연산·설정','96 입력 → 출력 HWC','224 입력 → 출력 HWC','W/B','96 MAC','224 MAC'],rows)
    add('''합계는 두 모델 모두 weight 89,820개 + bias 274개 = 90,094개다. MAC은 96에서 20,321,280, 224에서 110,638,080이다. 224 입력을 96으로 내부 축소하지 않는다. 학습 전용 교사·feature adapter는 추론에 포함되지 않는다.

### 2.2 양자화된 파라미터''')
    table(['각 해상도의 params/ 파일','dtype / 원소 수','배열 규칙'],[
    ['weights_int8.npy','INT8 / 89,820','층별 [Cout,Cin,Kh,Kw], OIHW, Kw 최속'],
    ['bias_int32.npy','INT32 / 274','층별 출력 채널 순서'],
    ['multiplier_int32.npy','INT32 / 274','bias와 동일 순서'],
    ['shift_int8.npy','INT8 / 274','모두 24, 실행 시 전역 상수로 사용'],
    ['post_lut_uint16.npy','UINT16 / 1,536','[6,256] 평탄화'],
    ['quantization.json','JSON','층별 offset·OIHW shape·input/weight/output/bias scale·zero point·shift']])
    add('''NumPy 배열은 C 연속 순서이며 다바이트 정수는 little endian이다. 파라미터는 c1,c2,c3,c4,context,fuse1,fuse2,head,regression,heatmap,offset,size,quality 순서로 하나의 배열에 이어 붙였다. 층별 분리는 quantization.json의 weight_offset/channel_offset 및 weight_shape_oihw로 한다. offset은 바이트가 아닌 원소 단위다.

모든 zero point는 0이다. 활성값은 Conv별 tensor scale, weight는 출력 채널별 scale이며 bias scale은 S_in×S_weight[o]다. float scale 전체 자릿수와 bias scale 배열은 quantization.json에 있으며, 최종 6채널의 개별 scale은 network.json의 head_scales에 있다. 두 해상도의 weight·bias·multiplier·LUT 배열이 동일함을 확인한다.

파라미터 생성 규칙(재생성 대신 동봉 원값 사용):

```text
S_w[o] = max(max(abs(W_fp[o]))/127, 1e-12)
W_q[o] = clip(rint(W_fp[o]/S_w[o]), -127, 127)
B_q[o] = rint(B_fp[o]/(S_in*S_w[o]))
M[o]   = rint(S_in*S_w[o]/S_out * 2^24)
shift  = 24
```

여기서 rint는 nearest, ties-to-even이다. 실행 시 재양자화 반올림과 다르다. 저장된 정수 원값을 기준으로 구현한다.

### 2.3 정수 연산 규칙

```text
A[o,y,x] = B_q[o] + sum(W_q[o,i,ky,kx] * X_q[i,y*S+ky-P,x*S+kx-P])
T[o,y,x] = (int64(A[o,y,x]) * M[o] + 2^23) >> 24
Y_q = clip(T, 0, 127)       # c1~regression, ReLU 통합
Y_q = clip(T, -128, 127)    # heatmap/offset/size/quality, 선형
```

Conv는 kernel을 뒤집지 않는 cross-correlation이다. A는 INT32 범위, 재양자화 곱셈은 INT64이며 누산 중간 clamp/wrap은 없다. `>>24`는 signed 산술 우측 shift, 즉 floor 방향 나눗셈이다. 반올림은 nearest, ties toward +∞로 +0.5→1, −0.5→0이다. 최종 INT8 포화만 수행한다. Conv padding 값은 정수 0, ReLU clamp는 [0,127]이다. ReLU6·Add·AveragePool은 사용하지 않는다.

Upsample은 `Y[c,y,x]=X[c,y//2,x//2]`다. skip Concat은 `[up(context),c3]`, `[up(fuse1),c2]` 순서다. 각각 source scale을 같게 보정했으므로 추가 재양자화 없이 복사한다. 마지막 Concat은 head별 scale을 유지하며 `[heatmap,offset_x,offset_y,width,height,quality]` 순서로 포장한다.

실제 메모리는 NCHW(배치 제외 CHW), flat offset=(c×H+y)×W+x다. Weight offset=((o×Cin+i)×Kh+ky)×Kw+kx다. JSON의 HWC는 구조 설명용이며 파일을 NHWC로 읽으면 안 된다.

기본 연산 밖의 후처리는 LUT 조회, sigmoid/sqrt 근사, 점수 곱, 3×3 peak, 정렬/top-k, 정수 bbox decode와 NMS다. 실행 기준은 `reference/comparison_integer.py`의 postprocess다.

- LUT 주소는 c×256+(q&255)다. 채널 0~4는 sigmoid(q×S_c), 채널 5는 sqrt(sigmoid(q×S_c))를 `min(65535,floor(value×65536+0.5))`로 저장했다. 추론 중 실수 exp/sqrt 대신 동봉 UINT16 원값을 조회한다.
- 유효한 3×3 이웃에 더 큰 heat LUT 값이 있으면 제외한다. 경계 밖은 순회하지 않으며 동률 peak는 모두 유지한다.
- Q16 점수는 `(heat_LUT×quality_LUT)>>16`이다. threshold 미만 후보를 제외하고 `(-score,cell)`로 정렬한 상위 50개를 먼저 선택한다. 동점은 cell 번호가 작은 순서다.
- 입력 한 변을 S, 격자를 G=S/4, cell=y×G+x라 한다. 중심 Q16은 cx=x×262144+offset_x_LUT×8−131072, cy도 같다. 폭·높이는 size_LUT×S다. 모서리는 center±size//2를 [0,S×65536]로 clamp 후 >>8해 Q8로 만든다.
- Q8 폭 w와 높이 h에 대해 w×96<8×S×256 또는 h×96<24×S×256이면 제외한다. 최소 크기는 96에서 8×24px, 224에서 약 18.67×56px다.
- Q8 박스 교집합 I, 합집합 U에 대해 I×65536>U×32768이면 NMS 억제한다. IoU=0.5는 유지한다. 면적 곱과 비교는 넘침 없는 충분한 정수 폭으로 수행한다.

### 2.4 출력과 판정''')
    table(['출력 채널','의미','실수 해석 참고'],[['0','중심 heatmap','sigmoid(logit)'],['1~2','offset_x, offset_y','2×sigmoid(logit)−0.5'],['3~4','박스 폭·높이','sigmoid(logit)×입력 크기'],['5','박스 quality','sigmoid(logit)']])
    add('''출력은 INT8 logit 맵으로 96에서 [6,24,24], 224에서 [6,56,56]이다. 최종 사람 있음은 Q16 점수 **21299 이상**인 박스가 위 최소 크기·NMS를 거쳐 하나 이상 남는 경우다. 최종 이미지 점수는 채택된 박스 점수의 최댓값, 없으면 0이다. 반환 native_q8과 xyxy_q8은 모두 해당 입력 해상도의 같은 Q8 연속 좌표다.

임계값은 CrowdHuman 자체 validation 437장의 **FP32 박스 검출 F1**으로 선택한 0.325를 Q16으로 반올림한 21299다. 두 해상도에 같은 값을 고정했으며 test 결과로 재조정하지 않았다. 224에 대한 별도 임계값 최적화도 하지 않았다.

### 2.5 검증용 기대값 — 해상도별

각 golden 예제에 원본 뷰 original.png, 전처리 UINT8 CHW pixels_uint8.npy, 입력 INT8 CHW input_int8.npy, 입력 및 모든 18개 연산의 INT8 CHW layers/*.npy, 최종 정수 점수·박스·판정·정답·출처 result.json을 제공한다. .npy는 C 연속 순서이며 batch는 제외했다.

positive_001은 실제 validation 양성, negative_camera_001은 사람 annotation과 겹치지 않는 실제 실내 영상 crop으로 사람이 없음을 시각 확인했다. negative_001은 추가 합성 단색 음성, negative_002는 적격 사람 정답이 없는 실제 뷰이며 작은/가려진 사람이 존재할 수 있다. crop·원본 archive member·라벨 기준을 result.json에 구분한다.''')
    rows=[]
    for size in (96,224):
        for folder in sorted((PACKAGE/f'{size}x{size}/golden').iterdir()):
            if not folder.is_dir():continue
            r=json.loads((folder/'result.json').read_text())
            rows.append([size,folder.name,'있음' if r['label_person_present'] else '없음',
                         '있음' if r['person_present'] else '없음',r['max_score_q16'],'입력+18개 연산'])
    table(['입력','예제','정답','정수 모델 판정','최종 점수 Q16','제공 층'],rows)
    add('''Golden의 PASS는 저장된 층 출력과 최종 결과의 **비트 일치**다. 양성을 놓친 224 positive_001도 기대값을 그대로 제공한다. 분류 정답 일치와 구분한다.

### 2.6 참고 자료

#### 추론 코드·실행 방법·버전

정수 실행은 NumPy 2.2.6, Pillow 11.3.0, Python 3.11에서 검증했다. PyTorch 없이 실행할 수 있다. 아래 명령은 **제출 폴더 루트**에서 실행한다.

```bash
python -m pip install -r reference/requirements.txt
python reference/infer.py --model 96x96 --verify-golden
python reference/infer.py --model 224x224 --verify-golden
python reference/infer.py --model 224x224 --input image.png
python reference/infer.py --model 96x96 --input 96x96/golden/positive_001/input_int8.npy
```

원래 저장소와 원본 데이터가 없는 임시 폴더에 제출 패키지만 복사해서 두 해상도의 golden 검증을 실행한다. INT64 convolution 임시 배열·golden capture의 PC RAM은 HW SRAM 추정치와 다르다.

#### FP32 모델·체크포인트

`reference/best.pt`는 BN을 포함한 학습 체크포인트, `reference/model_float32.pt`는 BN folding 후 FP32 state_dict, `model_float32.ts`는 기존 96 TorchScript다. `reference/comparison_model.py`의 load_comparison(checkpoint,size)는 96/224 전체 크기의 eager FP32 모델을 만든다. 정의는 advanced_model.py에 있다. FP32 평가에는 PyTorch 2.5.1+cpu와 requirements-evaluation.txt를 사용한다. 기존 96 TorchScript의 평가값을 224 성능으로 사용하지 않는다.

#### 학습 데이터셋·이미지 목록·정답 정책

CrowdHuman 공식 validation 4,370장을 자체 train/validation/test=3,496/437/437장으로 나누고 MOT17-02·04(train),09(validation),10(test)를 추가했다. MOT17은 30프레임 간격에서 전체 화면과 6개 타일을 추출했다. 같은 프레임의 타일은 같은 split에 속한다. MOT17 test 154뷰는 한 영상의 22프레임에서 나온다. 공식 CrowdHuman benchmark test 결과가 아니다.

`reference/datasets/{train,val,test}_images.jsonl`에 source_id·group_id·archive member·영상 프레임·crop 목록이 있다. train 3,881(적격 양성 2,313 / 음성 1,568), validation 563(304 / 259), test 591(318 / 273)개다. `test_annotations.jsonl`은 재평가용 테스트 정답과 변환 정보다. 원본 데이터셋 archive 전체는 복사하지 않으며 평가 재현 시 별도로 제공해야 한다.

정답은 가시율·이미지 내 유지율 각각 80% 이상, 원본 폭≥12px·높이≥48px, 96 입력 기준 폭≥8px·높이≥24px다. 작은 사람·source ignore는 ignore, 충분히 크지만 가시율·유지율 미달이면 negative supervision으로 구분한다. 정책은 label_policy.json이다. 학습 설정·best epoch·threshold 검증·보정 입력 기록은 reference/training_config.json, training_result.json, threshold_validation.json, calibration_report.json에 제공한다. 가시율은 면적 기반 기준이며 신체 부위 비율을 직접 측정한 것은 아니다. 사용자 조건 70%보다 엄격한 80%를 사용한다.

224 평가도 적격/ignore/negative 분류를 유지하고 박스를 기존 96 letterbox의 역변환으로 원본 뷰에 복원한 후, **실제 반올림된 224 letterbox 크기**로 옮긴다. 따라서 이미지·적격 사람 수는 두 해상도에서 같으며, 작은 사람을 224에서 새 양성으로 추가하지 않았다.

#### 두 해상도 전체 자체 테스트 평가

테스트 591뷰(CrowdHuman 437 + MOT17-10 154)에 대해 FP32와 고정 INT8+정수 후처리를 새로 실행했다. 자체 평가 결과는 각 해상도의 network/test_evaluation.json, 이미지별 후보는 network/test_predictions.jsonl이다. INT8 존재 판정은 21299/65536, FP32는 0.325로 고정했다. AP 후보는 INT8 656/65536, FP32 0.01까지 수집한 뒤 점수 내림차순 NMS 후 지표 임계값을 적용한다.''')
    rows=[]
    for size in (96,224):
        for dataset,label in [('crowdhuman','CrowdHuman 자체 test'),('mot17','MOT17-10 test')]:
            ds=evaluation[size]['datasets'][dataset]
            for variant,vl in [('float32','FP32'),('int8_fixed_post','INT8+정수 후처리')]:
                v=ds[variant];c=v['presence']['confusion_true_rows_pred_columns']
                rows.append([size,label,vl,ds['images'],ds['positive_images'],ds['negative_images'],
                    f"{v['presence']['accuracy']*100:.2f}%",f"{v['presence']['balanced_accuracy']*100:.2f}%",f"{v['ap50']*100:.2f}%",
                    f'{c[0][0]}/{c[0][1]}/{c[1][0]}/{c[1][1]}'])
    table(['입력','평가셋','연산 경로','뷰 수','양성','음성','존재 정확도','Balanced accuracy','박스 AP50','TN/FP/FN/TP'],rows)
    a=evaluation[224]['datasets']['crowdhuman']
    delta=100*(a['float32']['presence']['accuracy']-a['int8_fixed_post']['presence']['accuracy'])
    add(f'224 CrowdHuman에서 FP32 존재 정확도는 {100*a["float32"]["presence"]["accuracy"]:.2f}%, INT8은 {100*a["int8_fixed_post"]["presence"]["accuracy"]:.2f}%로 차이는 {delta:.2f}%p다. 양자화 전부터 성능이 낮으므로 양자화만으로 저하를 설명할 수 없다. 같은 영상에서 인물의 픽셀 폭·높이는 224/96≈2.33배가 되지만 필터·층 수는 그대로여서 상대적인 특징·문맥 범위가 달라지는 것이 유력한 원인이다. 크기만의 영향이라고 확정한 실험은 아니며 score·회귀 출력 변화도 함께 고려해야 한다. 최종 224 모델은 224 학습/validation으로 미세조정·보정·임계값 선택을 한 뒤 별도 시험하는 것이 적절하다. 이번 결과는 미세조정 전 가중치 공유 기준선이다.')
    add('''존재 정확도=(TP+TN)/전체 이미지다. Balanced accuracy는 양성 recall과 음성 recall의 평균이다. AP50은 IoU=0.5 박스 검출 지표다. 양성은 적격 정답이 있는 이미지이며 음성이 실제 사람이 전혀 없는 이미지와 항상 같지는 않다. 표의 값은 이번 전체 재평가 결과이며 기존 historical_96_evaluation.json과 구분한다.

이 평가는 기존 96에서 학습한 모델을 두 크기에 그대로 적용한 결과다. 성능이 낮은 경우에도 구조·파라미터·golden을 임의로 바꾸거나 test에 맞춰 조정하지 않았다. 높은 음성 비율 때문에 존재 정확도만으로 판단하면 안 되며 balanced accuracy·TP/FN·AP50도 함께 본다. 반복 학습 편차나 다른 카메라로의 일반화는 측정하지 않았다.

평가 재현은 원본 CrowdHuman_val.zip과 MOT17.zip을 제공한 뒤 다음처럼 실행한다. `<데이터루트>/raw/crowdhuman/CrowdHuman_val.zip`, `<데이터루트>/raw/MOT17.zip` 배치를 사용한다.

```bash
python -m pip install -r reference/requirements-evaluation.txt
python reference/evaluate.py --package . --data-root /path/to/data --size 96 --output evaluation_96
python reference/evaluate.py --package . --data-root /path/to/data --size 224 --output evaluation_224
```

## 3. 제출 폴더 구조

```text
comparison_submission/
  README.md
  SHA256SUMS.json
  validation.json
  96x96/
    network/
      network.json
      test_evaluation.json
      test_predictions.jsonl
    params/
      weights_int8.npy
      bias_int32.npy
      multiplier_int32.npy
      shift_int8.npy
      post_lut_uint16.npy
      quantization.json
    golden/
      positive_001/
      negative_camera_001/
      negative_001/
      negative_002/
  224x224/                        # 위와 동일한 구성
  reference/
    infer.py
    comparison_integer.py
    evaluate.py
    comparison_metrics.py
    comparison_model.py
    advanced_model.py
    best.pt
    model_float32.pt
    model_float32.ts
    training_config.json
    training_result.json
    threshold_validation.json
    calibration_report.json
    requirements.txt
    requirements-evaluation.txt
    datasets/
      train_images.jsonl
      val_images.jsonl
      test_images.jsonl
      test_annotations.jsonl
      label_policy.json
```

Golden 폴더마다 original.png, pixels_uint8.npy, input_int8.npy, layers/, result.json이 있다. 추가 감사·기존 평가 파일이 포함될 수 있다. SHA256SUMS.json은 자기 자신과 Python cache를 제외한 제출 대상 파일의 SHA-256이다. 제출 파일 용량은 이 파일 목록의 디스크 크기로, SRAM과 다르다.

요청서 항목별 제출·재현 검사 결과는 **1장과 2.1~2.6, 3장 모두 PASS**이며 4장은 주관 측 산출 범위다. 이 판정은 분류 정확도 목표 달성 판정과 다르다. 검증 결과는 저장소의 report/REQUEST_COMPLIANCE.json에 기록한다. 파일 무결성, 구조 연결·HWC 크기·MAC·파라미터 수, dtype·scale·offset, 이미지→입력 변환, 모든 층 golden과 최종 결과, 실제 카메라 음성·양성 존재, 패키지 단독 실행, 두 해상도 자체 평가의 파일·수량·정답 합계를 확인한다.

저장소에서 문서 재생성: `python3 scripts/build_network_summary.py`. 요청서 감사: `env -u LD_LIBRARY_PATH .venv/bin/python scripts/validate_comparison_submission.py`. 모델 테스트: `env -u LD_LIBRARY_PATH .venv/bin/python -m unittest discover -s tests -p test_comparison_model.py`. 새 제출 패키지는 기존 결과를 보호하도록 export_comparison.py의 --out에 새 경로를 지정한다.

## 4. 주관 측 산출 항목

50MHz 기준 FPS, ASIC 게이트 수, 물리 온칩 SRAM 및 공통 시험셋 정확도는 주관 측이 같은 구현·측정 기준으로 산출한다. 이 제출은 RTL 개발·HW 측정값을 요구하지 않는 요청서 범위에 맞춘 자료다.

논리 저장 계획은 96=220,332B, 224=773,292B다. 입력·activation·weight·bias·multiplier·descriptor·후처리 LUT·결과 버퍼를 포함한다. Upsample·skip Concat은 source buffer 주소 생성으로 연결해 별도 full tensor를 저장하지 않는 계획이다. 최종 head 포장도 기존 버퍼를 순서대로 읽고 별도 full tensor를 추가 저장하지 않는다. PE INT32 누산 레지스터, 물리 macro 반올림, PC 참조 RAM은 제외한다. 96은 사용자 SRAM 300,000B 조건 내이며 224 제한은 사용자 지시로 해제했다. 이 논리 합계는 주관 측 물리 SRAM 산출값을 대신하지 않는다.''')
    text='\n\n'.join(parts)+'\n'
    for path in (REPORT/'NETWORK_SUMMARY.md',REPORT/'COMPARISON_MODEL.md',PACKAGE/'README.md'):
        path.write_text(text)
    (REPORT/'NETWORK_SUMMARY.html').write_text(render_html(text))
    hashes={str(p.relative_to(PACKAGE)):hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(PACKAGE.rglob('*')) if p.is_file()
            and p.name!='SHA256SUMS.json' and '__pycache__' not in p.parts}
    (PACKAGE/'SHA256SUMS.json').write_text(json.dumps(hashes,ensure_ascii=False,indent=2)+'\n')
    print('Updated request-ordered NETWORK_SUMMARY.md/.html, COMPARISON_MODEL.md and submission README.md')


if __name__=='__main__':main()
