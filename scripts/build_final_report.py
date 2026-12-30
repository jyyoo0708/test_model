"""Build a standalone report of the current person detector implementation."""
from pathlib import Path
import base64
from datetime import datetime, timedelta, timezone
import html
import json
import re

ROOT = Path(__file__).resolve().parents[1]


def read(path):
    return json.loads((ROOT / path).read_text())


def esc(value):
    return html.escape(str(value))


def table(headers, rows):
    return '<div class="wrap"><table class="tbl"><thead><tr>' + ''.join(
        f'<th>{esc(h)}</th>' for h in headers
    ) + '</tr></thead><tbody>' + ''.join(
        '<tr>' + ''.join(f'<td>{esc(c)}</td>' for c in row) + '</tr>' for row in rows
    ) + '</tbody></table></div>'


def image(path, caption, cls=''):
    p = ROOT / path
    mime = 'image/png' if p.suffix == '.png' else 'image/jpeg'
    data = base64.b64encode(p.read_bytes()).decode()
    return (f'<figure><img class="{cls}" src="data:{mime};base64,{data}" '
            f'alt="{esc(caption)}" loading="lazy"><figcaption>{esc(caption)}</figcaption></figure>')


def link(path, label=None):
    return f'<a href="../{esc(path)}">{esc(label or path)}</a>'


def pct(value):
    return f'{value * 100:.2f}%'


def build():
    reference = (ROOT / 'inference/final_report_claude.html').read_text()
    css = re.search(r'<style>(.*?)</style>', reference, re.S).group(1)
    css += '''
    a{color:var(--accent)} img{max-width:100%;height:auto}
    .tools{display:flex;gap:8px;flex-wrap:wrap;margin:16px 0}
    button,.tools a{font:inherit;border:1px solid var(--line);border-radius:6px;padding:5px 12px;background:var(--surface);color:var(--ink);cursor:pointer}
    nav{display:flex;flex-wrap:wrap;gap:6px 18px;font-size:13px;margin:22px 0}
    h2{scroll-margin-top:16px}.ex-row{grid-template-columns:repeat(2,minmax(0,256px));justify-content:center}
    .ex-row img{image-rendering:pixelated}.bytes{white-space:pre-wrap}
    main{min-width:0;overflow-wrap:anywhere}
    .kpis{grid-template-columns:repeat(auto-fit,minmax(min(100%,170px),1fr))}
    .grid2{grid-template-columns:repeat(auto-fit,minmax(min(100%,300px),1fr))}
    .grid2>*,.ex-row>*,.kpis>*{min-width:0}
    .wrap{max-width:100%;min-width:0}
    .tbl{overflow:visible}
    figure>svg{display:block;width:100%;height:auto}
    @media(max-width:600px){
      main{padding:24px 12px 48px}
      .ex-row{grid-template-columns:repeat(2,minmax(0,1fr))}
      .kpis>.kpi:last-child:nth-child(odd){grid-column:1 / -1}
      .tbl th,.tbl td{padding:7px 8px}
      .ex,.card{padding:12px}
    }
    @media print{
      @page{size:A4;margin:14mm}
      :root,:root:not([data-theme="light"]),:root[data-theme]{--bg:white;--surface:white;--ink:#111;--muted:#555;--line:#ccc;--accent:#24527a;--accent-soft:#eee}
      .tools,nav{display:none}body{background:white;color:black}main{max-width:none;padding:0}
      .card,.ex,figure{break-inside:avoid}h2,h3{break-after:avoid}
      .wrap{overflow:visible}.tbl{table-layout:fixed;font-size:11px}
      .tbl th,.tbl td{overflow-wrap:anywhere;padding:5px}
      thead{display:table-header-group}tr{break-inside:avoid}
      .grid2{grid-template-columns:1fr}
    }
    '''
    kd = read('models/student_kd/results.json')
    mem = read('models/student_kd/memory.json')
    metadata = read('report/network_structure/network_metadata.json')
    summary = read('result/summary.json')
    measured = read('report/measurements/quantization.json')
    rtl = read('rtl/results/dualclock_image_summary.json')
    loss = measured['metrics']['crowdhuman_test']['fixed_accuracy_loss_pp']
    parts = []
    add = parts.append
    date = datetime.now(timezone(timedelta(hours=9))).strftime('%Y-%m-%d')
    add(f'<p class="meta">최종 보고 · {date} (Asia/Seoul) · advance_network · Float32 / INT8 재평가 및 기존 RTL 검증 결과</p>')
    add('<h1>96×96 사람 검출 네트워크 — 최종 보고</h1><p class="sub">96×96 grayscale · Float32 교사·학생 학습 · Student KD · INT8 SRAM 예산 300 KB</p>')
    add('<div class="tools"><button type="button" id="theme">테마 전환</button><button type="button" id="print">인쇄 / PDF 저장</button></div>')
    add('<div class="verdict"><p><strong>결론: Float32 존재 정확도는 CrowdHuman 73.91%, MOT17 81.82%이며, 기존 RTL의 논리 SRAM은 220,332 B입니다.</strong></p><p>목표 70~80%는 사람 존재 정확도 기준입니다. 아래에 같은 독립 test에서 다시 측정한 Float32·INT8 성능을 함께 제시합니다. 예제는 RTL 시뮬레이션의 실제 입력·빨간 박스 출력입니다. 기존 모델·RTL은 수정하지 않았습니다.</p></div>')
    add('<div class="kpis">')
    for label, value, note in [
        ('CrowdHuman 존재 정확도', '73.91%', '독립 test 437장 · Float32'),
        ('MOT17 존재 정확도', '81.82%', '영상 10 · 154개 뷰'),
        ('기존 RTL 논리 SRAM', '220.3 KB', '220,332 B / 300,000 B'),
        ('연산량', '20.32M', 'MAC/frame · Conv2D 13개'),
        ('INT8 존재 정확도 손실', f'{loss:+.2f} pp', 'CrowdHuman test · 정수 후처리 포함')]:
        add(f'<div class="kpi"><div class="l">{label}</div><div class="v">{value}</div><div class="n">{note}</div></div>')
    add('</div>')
    headings = ['요구사항 대비 결과', '최종 네트워크 Student KD', '성능', '입력과 출력 예제', '데이터와 학습 방법', '추론 및 실행 방법', '남은 한계와 원인', '검증', '산출물', '다음 단계']
    add('<nav aria-label="목차">' + ''.join(f'<a href="#s{i}">{i}. {t}</a>' for i, t in enumerate(headings, 1)) + '</nav>')

    def section(i):
        add(f'<h2 id="s{i}">{i}. {headings[i-1]}</h2>')

    section(1)
    add(table(['요구', '결과', '판정'], [
        ('96×96 grayscale 입력', '종횡비 유지 resize + padding 114, 1×96×96, 0~1 float32', '충족'),
        ('네트워크 개발·학습 floating point', 'CPU / PyTorch 2.5.1+cpu / float32, 배포 TorchScript', '충족'),
        ('향후 activation·weight INT8, bias INT32', '기존 INT8 export를 고정하고 검증 563장·test 591장 재평가', '소프트웨어 정수 기준 모델 검증'),
        ('내부 SRAM ≤300 KB', '입력·activation·계수·descriptor·LUT·후처리 합계 220,332 B', '논리 SRAM 충족 (잔여 79,668 B)'),
        ('사람 70% 이상 포함', '학습·증강 후 가시율/유지율 80% 기준 적용', '더 엄격한 기준 적용'),
        ('매우 작은 사람 정답 제외', '입력 기준 최소 폭 8px · 높이 24px', '충족'),
        ('정확도 목표 0.7~0.8', '존재 정확도 0.7391 / 0.8182, AP50 0.5397 / 0.6930', '존재 기준 목표 수준'),
        ('이번 작업에서 RTL 개발 제외', '기존 RTL 결과 인용·검사와 소프트웨어 평가만 수행', 'RTL 수정 없음')]))
    add('<p class="note">KB는 1,000 B로 표기합니다. 현재 RTL의 논리 SRAM 검산과 bank 재사용을 가정한 네트워크 제안을 아래에서 구분합니다.</p>')
    section(2)
    add('<p>AdvancedDetector(width=1). 12→24→32→48 채널 backbone과 두 단계 upsample·skip concat으로 24×24 격자를 복원합니다. 분류와 회귀 경로를 나누고 IoU quality 점수를 함께 예측합니다. 학습 시 Conv→BN→ReLU, Float32 추론 시 BN folding을 적용합니다.</p>')
    add('<div class="pipe">' + '<span class="arw">→</span>'.join(f'<div class="blk"><b>{a}</b>{b}</div>' for a,b in [('입력','1×96×96'),('backbone','12→24→32→48'),('context','48×6×6'),('up + concat','80×12×12'),('fuse1','32×12×12'),('up + concat','56×24×24'),('head / regression','24×24×24'),('출력','6×24×24')]) + '</div>')
    conv = {x['name']: x for x in metadata['convolutions']}
    rows = []
    for x in metadata['logical_operations']:
        c = conv.get(x['name'], {})
        rows.append((x['name'], ' + '.join(x['sources']), x['kernel'] + ' / ' + x['stride'], '×'.join(map(str,x['output'][1:])), f'{x["weights"]:,}', f'{c.get("macs",0):,}'))
    add(table(['레이어', '입력 연결', 'kernel / stride', '출력 C×H×W', 'weight 수', 'MAC'], rows))
    add('<p class="note">비합성 연산(upsample·concat 등)의 MAC는 0으로 집계합니다. Conv 합계 89,820 weights / 274 biases / 20,321,280 MAC. 출력 순서: heatmap, offset_x, offset_y, width, height, quality.</p>')
    add('<h3>SRAM 구성 (정적 계산)</h3>')
    rows = [('Activation bank A',32256),('Activation bank B',32256),('Weight INT8',89820),('Bias INT32',1096),('네트워크 합계',155428),('제안 requant 계수 (INT32 multiplier + INT8 shift)',1370),('계수 포함 합계',156798),('네트워크 제안 기준 잔여 예산',143202)]
    add(table(['항목','Bytes'],[(a,f'{b:,}') for a,b in rows]))
    add('<figure><svg viewBox="0 0 720 110" role="img" aria-label="SRAM 예산 300000 바이트 중 추정 사용량 156798 바이트">')
    start=0
    for size,color in [(64512,'var(--s1)'),(89820,'var(--s2)'),(2466,'var(--s3)')]:
        width=size/300000*720
        add(f'<rect x="{start:.2f}" y="22" width="{width:.2f}" height="32" fill="{color}"/>')
        start+=width
    add(f'<rect x="{start:.2f}" y="22" width="{720-start:.2f}" height="32" fill="none" stroke="var(--muted)" stroke-dasharray="4 3"/><text x="0" y="16" font-size="13">네트워크 제안 156,798 B (52.27%)</text><text x="720" y="16" text-anchor="end" font-size="13">한도 300,000 B</text><text x="0" y="78" font-size="13">Activation 64,512 B · Weight 89,820 B · Bias + 계수 2,466 B</text><text x="0" y="101" font-size="12">현재 RTL의 전체 논리 SRAM은 아래 별도 검산표 참고</text></svg></figure>')
    add('<p class="note">네트워크 제안은 배치1, 두 bank 재사용과 concat 목적지에 직접 upsample 기록을 가정한 정적 계산입니다. 현재 RTL의 저장 구조와 구분합니다.</p>')
    add('<h3>기존 RTL의 실제 선언 깊이 기준 SRAM 검산</h3>')
    add(table(['메모리','Bytes'], [(k,f'{v:,}') for k,v in measured['sram']['components_bytes'].items()] + [('합계',f'{measured["sram"]["logical_bytes"]:,}'),('300 KB까지 잔여',f'{measured["sram"]["remaining_bytes"]:,}')]))
    add('<p class="note">위 156,798 B는 bank 재사용을 가정한 네트워크 제안입니다. 현재 RTL은 activation 108,288 B를 사용하며, 고정 Q24 multiplier·descriptor·후처리를 포함한 논리 SRAM은 220,332 B입니다. export 깊이와 RTL의 후처리 배열 선언을 검산해 기존 12개 verification.json과 일치함을 확인했습니다. 표준셀 register와 물리 SRAM macro 용량 반올림은 논리 SRAM에 포함하지 않습니다.</p>')
    add('<h3>출력 해석 및 연산 규약</h3><p><code>score = sigmoid(heatmap) × sqrt(sigmoid(quality))</code>, <code>offset = 2×sigmoid−0.5</code>, <code>size = sigmoid×96</code>. 3×3 peak filter, score threshold 0.325, NMS IoU 0.5, top-k 50, 최소 예측 크기 8×24px를 사용합니다. 추가 정수 평가는 기존 export의 <code>clip((acc×mult + 2^23) &gt;&gt; 24)</code>, INT8 포화, LUT 및 Q8 bbox·Q16 점수 규약을 적용합니다.</p>')
    section(3)
    add('<p>존재 정확도는 threshold를 넘는 bbox가 하나 이상 있는지로 계산합니다. AP50/AP75는 박스 IoU 기준 검출 지표이며 AP score floor는 0.01입니다. 존재 판정에서 GT ignore 영역으로 예측을 제거하지 않습니다.</p>')
    for split, title in [('crowdhuman_test','CrowdHuman 독립 test · 437장 / 적격 사람 1,060명'),('mot17_test','MOT17 영상 10 · 154개 뷰 / 적격 사람 74명')]:
        add(f'<h3>{title}</h3>')
        m=kd['metrics'][split]
        add(table(['지표','측정값'], [
            ('존재 정확도',pct(m['presence']['accuracy'])),
            ('존재 precision',pct(m['presence']['precision'])),
            ('존재 recall',pct(m['presence']['recall'])),
            ('존재 F1',pct(m['presence']['f1'])),
            ('박스 AP50',pct(m['ap50'])),
            ('박스 AP75',pct(m['ap75'])),
            ('박스 mAP50:95',pct(m['map50_95'])),
            ('검출 precision',pct(m['detection']['precision'])),
            ('검출 recall',pct(m['detection']['recall'])),
            ('검출 F1',pct(m['detection']['f1']))]))
    add('<div class="grid2">')
    for split,title in [('crowdhuman_test','CrowdHuman'),('mot17_test','MOT17')]:
        m=kd['metrics'][split]['presence']; cm=m['confusion_true_rows_pred_columns']
        add(f'<div class="card"><h3>{title} 존재 혼동행렬</h3>'+table(['정답 / 예측','없음','있음'], [('없음',*cm[0]),('있음',*cm[1])])+f'<p class="note">Balanced accuracy {pct(m["balanced_accuracy"])}</p></div>')
    add('</div><h3>사람 크기·위치별 검출 recall (Student KD, CrowdHuman test)</h3>')
    add(table(['구간','매칭 / 정답','Recall'],[(name,f'{v["matched"]} / {v["gt"]}',pct(v['recall'])) for name,v in kd['slices']['crowdhuman_test']['recall_slices'].items()]))
    add('<h3>추가 실측: 동일 데이터의 Float32 / INT8 비교</h3>')
    add('<p>기존 INT8 가중치·activation scale·Q24 multiplier·threshold를 고정하고 validation 563장 및 독립 test 591장을 재평가했습니다. INT8+float decode는 양자화 자체의 영향, INT8+정수 후처리는 RTL과 같은 LUT·Q8 좌표·NMS 규약의 영향을 함께 보여줍니다. 검증·test 결과로 재보정하거나 threshold를 변경하지 않았습니다.</p>')
    rows=[]
    for key,title in [('crowdhuman_val','CrowdHuman val'),('mot17_val','MOT17 val'),('crowdhuman_test','CrowdHuman test'),('mot17_test','MOT17 test')]:
        v=measured['metrics'][key]
        for field,label in [('float32','Float32'),('int8','INT8 + float decode'),('int8_fixed_post','INT8 + 정수 후처리')]:
            r=v[field]
            rows.append((title,label,r['images'],pct(r['presence']['accuracy']),pct(r['ap50']),pct(r['detection']['f1'])))
    add(table(['평가셋','경로','이미지 수','존재 정확도','AP50','검출 F1'],rows))
    add(table(['독립 test','존재 정확도 손실 (pp)','AP50 손실 (pp)'],[(key,f'{measured["metrics"][key]["fixed_accuracy_loss_pp"]:+.3f}',f'{measured["metrics"][key]["fixed_ap50_loss_pp"]:+.3f}') for key in ['crowdhuman_test','mot17_test']]))
    add('<p class="note">손실 = Float32 − INT8+정수 후처리. 음수는 해당 평가셋에서 개선됨을 뜻하며 일반적 성능 향상을 보장하지 않습니다. 정수 후처리는 SW reference이며, 전체 평가셋에 대한 RTL 시뮬레이션 실행 결과와 구분합니다. reference는 기존 RTL 예제 12장의 박스 좌표·Q16 점수와 일치합니다. MOT17 test는 단일 영상의 파생 뷰입니다.</p>')
    add('<p class="note">재현: 프로젝트 루트에서 <code>env -u LD_LIBRARY_PATH .venv/bin/python scripts/measure_report.py</code>. 평가 archive, 기존 rtl/generated의 고정 export와 학습 checkpoint가 필요합니다. 결과·데이터 hash·예측 목록은 report/measurements/에 저장합니다.</p>')
    section(4)
    add('<p>rtl/results/에 저장된 실제 RTL 시뮬레이션 결과 12장입니다. 왼쪽은 96×96 grayscale 입력, 오른쪽은 RTL이 빨간 박스를 그린 RGB 출력입니다. pixel 27 MHz / NPU·후처리 100 MHz 조건에서 실행한 기존 결과를 그대로 포함했습니다. 정답 라벨이 없어 예제의 검출 정확도는 산정하지 않습니다.</p>')
    for i,r in enumerate(rtl['results'],1):
        name=Path(r['image']).name
        base='rtl/results/'+Path(name).stem+'/'
        boxes=r['boxes_xyxy_score_q16']
        add(f'<div class="ex"><div class="ex-h"><b>예제 {i}. {esc(name)}</b><span>RTL 검출 {len(boxes)}개</span><span>threshold Q16={r["threshold_q16"]}</span><span class="badge b-ok">정수 기준 일치</span></div><div class="ex-row">')
        add(image(base+'rtl_input96.png','① RTL 입력 · 96×96 grayscale'))
        add(image(base+'rtl_overlay.png','② 실제 RTL 출력 · 빨간 bbox · 96×96 RGB'))
        add('</div><div class="bytes">bbox [x1, y1, x2, y2, score] (inclusive 픽셀 좌표, score=Q16/65536):\n'+esc(json.dumps([b[:4]+[round(b[4]/65536,5)] for b in boxes]))+'</div>')
        add(f'<p class="note">raw {r["npu_output_bytes_checked"]:,} bytes · overlay {r["output_pixels_checked"]:,} pixels 검증 · NPU+post {r["inference_post_cycles"]:,} cycles</p>')
        add('<div class="src">'+link(base+'verification.json','출처: RTL 검증 JSON')+' · '+link(base+'simulation.log','시뮬레이션 로그')+'</div></div>')
    section(5)
    add('<p>CrowdHuman 공식 validation 원본 4,370장을 자체 train 3,496 / val 437 / test 437로 분리했습니다. MOT17 영상 02·04의 385개 뷰를 train에 추가해 최종 train은 3,881개 뷰·적격 사람 8,489명입니다. MOT17 영상 09의 126개 뷰는 validation, 영상 10의 154개 뷰는 test에만 사용합니다.</p>')
    add('<h3>전처리와 정답 정책</h3><p>원본 종횡비를 유지해 96×96으로 축소하고 남는 부분을 회색 114로 채웁니다. 가시율과 이미지 내 유지율이 각각 80% 이상이며 입력에서 폭 8px·높이 24px 이상인 사람을 적격 정답으로 사용합니다. MOT17은 공식 visibility에서 잘린 면적 비율을 차감한 하한 <code>max(0, visibility − (1 − retained))</code>으로 판정합니다. 작은 사람·원본 ignore와 가시율 미달 사람은 준비 코드에서 구분해 관리합니다.</p>')
    add('<p>MOT17 프레임은 30장 간격으로 추출하며, 전체 화면과 한 변이 원본 짧은 변의 60%인 고정 격자 타일 6개를 생성합니다. 원본·유사 이미지 그룹 및 영상 단위로 분리하고 같은 프레임의 타일을 다른 split에 배정하지 않습니다.</p>')
    add('<h3>데이터 증강</h3>')
    add(table(['변환','설정'],[
        ('크기·이동·반전','scale 0.85~1.18, x/y 이동 ±10px, 좌우 반전 확률 0.5'),
        ('명암·감마','밝기·대비 0.7~1.3, gamma 0.8~1.2'),
        ('흐림·노이즈','Gaussian blur 확률 0.12 / 반경 0.1~0.4; batch Gaussian noise 확률 0.25 / 표준편차 0.012'),
        ('정답 재판정','변환 후 가시율·유지율 80%와 최소 입력 크기를 다시 검사')]))
    add(image('report/augmentation_preview.jpg','증강 정답 예시: 초록 적격, 노랑 ignore, 빨강 가시율·유지율 미달'))
    add('<h3>타깃 할당과 손실 함수</h3><p>출력 stride는 4입니다. 사람 중심 셀에 heatmap 정점을 두고, 회귀 표현이 가능한 인접 셀에도 박스 정답을 할당합니다. 셀 충돌은 중심 셀을 우선합니다. 회귀는 중심 offset과 폭·높이로 표현하며 별도 회귀 tower에서 quality를 함께 예측합니다.</p>')
    add('<p>검출 손실은 <code>center focal + 0.5×offset Smooth L1 + 5×size Smooth L1 + 3×DIoU + 0.5×quality BCE</code>입니다. Quality 정답은 gradient를 끊은 예측 박스와 GT의 IoU이며 배경 quality BCE도 학습합니다.</p>')
    add('<h3>교사·학생 지식 증류</h3><p>교사는 width=2로 모든 채널을 2배 확장한 AdvancedDetector입니다. 교사를 먼저 학습하고 가중치를 동결한 뒤 학생 width=1을 학습합니다. 적격 GT 주변 heatmap과 정규화 feature, 교사 quality가 0.35를 넘는 할당 셀의 bbox를 모방합니다. 24→48 feature adapter는 학습에만 사용하며 annotation 없는 영역에 pseudo-positive를 추가하지 않습니다.</p>')
    add('<p>증류 항은 <code>2×heatmap MSE + bbox L1 + 2×feature MSE</code>이며 계수는 <code>min(1, epoch/15)</code>로 증가시킵니다. 교사와 adapter는 배포 모델에서 제외합니다.</p>')
    add('<h3>최적화와 모델 선택</h3><p>AdamW(lr=0.002, weight_decay=0.0001), cosine learning rate(최소 0.00002), gradient norm clipping 10을 사용합니다. 원래 CrowdHuman validation AP50이 가장 높은 체크포인트를 저장합니다. 최소 50 epoch 후 best epoch로부터 patience 20 epoch 동안 개선이 없으면 조기 종료하며, 학생 학습 상한은 120 epoch입니다. Score threshold 0.325는 validation 검출 F1으로 선택하고 test는 선택에 사용하지 않습니다.</p>')
    rows=[]
    for name in ['teacher','student_kd']:
        r=read(f'models/{name}/training_result.json')
        rows.append((name,r['best_epoch'],r['epochs_run'],f'{r["train_seconds"]:.1f}s',pct(r['validation_ap50'])))
    add(table(['학습','Best epoch','실행 epochs','학습 시간 (JSON)','선택 val AP50'],rows))
    add('<p class="note">시간은 training_result.json의 저장값을 우선합니다. 기존 Markdown 문서의 시간 요약과 소폭 차이가 있습니다. 실제 환경 CPU / float32 / threads 8 / batch 128 / seed 20261105. 단일 seed 실험입니다.</p>')
    section(6)
    add('<div class="pipe">' + '<span class="arw">→</span>'.join(f'<div class="blk"><b>{a}</b>{b}</div>' for a,b in [('이미지 로드','폴더 / 단일 파일'),('전처리','96×96 grayscale'),('Float32 모델','BN folded TorchScript'),('decode','score·좌표·크기'),('후처리','peak·threshold·NMS'),('저장','PNG + JSON')]) + '</div>')
    add('<p>기본 실행은 프로젝트 루트에서 <code>python3 infer.py --threshold 0.325</code>입니다. <code>image/</code>의 입력을 처리해 <code>result/</code>에 저장합니다. 시스템 Python으로 실행하면 프로젝트의 가상환경을 자동으로 사용합니다. 모델 경로와 디코딩 설정은 <code>inference/config.json</code>에서 읽습니다.</p>')
    add('<p>개별 입력은 <code>python3 infer.py --input image/test2.jfif --output result_single --threshold 0.4</code>로 지정합니다. 출력 디렉터리는 프로젝트 내부로 제한합니다.</p>')
    add(table(['출력 파일','내용'],[
        ('원본파일명_input96.png','모델에 실제 전달한 96×96 단일 채널 이미지'),
        ('원본파일명_bbox96.png','입력 픽셀에 흑백 bbox를 그린 96×96 단일 채널 이미지'),
        ('원본파일명.json','bbox 좌표·score·threshold·존재 여부'),
        ('summary.json','전체 입력 처리 결과·오류 목록')]))
    add('<p>기존 학습 환경의 동작 검사는 <code>./run_env.sh scripts/check_advanced.py</code>로 실행합니다. 재학습에는 <code>scripts/train_advanced.py</code>를 사용하며 새 output 디렉터리를 지정해야 합니다. 교사 학습 후 해당 체크포인트를 학생의 <code>--teacher</code> 인자로 전달합니다.</p>')
    section(7)
    add('<div class="grid2">')
    for title,body in [
        ('작은 입력과 정답 범위','96×96에서 작은 사람은 정보가 적습니다. 최소 8×24px 및 가시율/유지율 80% 미만 정답은 제외하므로, 화면에 보이는 모든 사람을 검출하는 기준과 다릅니다.'),
        ('오검출·미검출 잔존','정성 결과에는 회의실 의자 주변 오검출과 일부 CCTV 사람 미검출이 남습니다. CrowdHuman test의 존재 판정 FP 84장 / FN 30장입니다.'),
        ('존재 판정과 박스 품질의 차이','존재 정확도는 이미지 단위 판정이고 AP는 박스 위치까지 평가합니다. 현재 CrowdHuman 존재 정확도는 73.91%, AP50은 53.97%로 각 지표를 따로 해석해야 합니다.'),
        ('양자화와 배포 환경','고정 INT8 export의 독립 test 성능을 실측했습니다. 논리 SRAM 220,332 B를 검산했으며 물리 macro 용량·배치배선 timing은 별도 구현 검증 영역입니다.')]:
        add(f'<div class="card"><h3>{title}</h3><p>{body}</p></div>')
    add('</div>')
    section(8)
    add(table(['항목','저장된 검증 결과 / 상태'],[
        ('학습 동작 검사','좌표 표현·인접 할당·증강 정답 재판정·빈 정답 batch·유한 gradient·교사 동결 검사 통과 (기존 기록)'),
        ('BN folding',f'최대 절대 오차 {kd["export_validation"]["bn_fold_max_abs_error"]:.8g}'),
        ('TorchScript 저장·재로드',f'최대 절대 오차 {kd["export_validation"]["reload_max_abs_error"]:g}'),
        ('CPU Float32 배치1 재측정',f'평균 {measured["latency"]["mean_ms"]:.3f} ms · 중앙값 {measured["latency"]["median_ms"]:.3f} ms · p95 {measured["latency"]["p95_ms"]:.3f} ms / threads 8, warmup 20, 반복 200'),
        ('추론 이미지 처리',f'{summary["processed"]}장 처리, {summary["failed"]}장 오류 (result/summary.json)'),
        ('평가 독립성','원본·유사 이미지 그룹 및 영상 단위 split; validation에서 체크포인트·threshold 선택'),
        ('INT8 누산 독립 검증','13개 convolution을 NumPy INT64와 전수 비교, golden 출력 3,456 bytes 일치'),
        ('RTL 예제 일치','12장 박스 좌표·Q16 점수 일치, 기존 raw 41,472 bytes / overlay 110,592 pixels 검증 기록'),
        ('이번 보고서 작업','검증 563장·test 591장 Float32/INT8 재평가, SRAM 검산; 재학습·RTL 수정 없음')]))
    add('<h3>레이어별 정수 범위·클리핑 실측 (validation + test)</h3>')
    add(table(['레이어','보수적 누산 상한','관측 최대 |누산|','클리핑 수 / 출력 수'],[(n,f'{s["conservative_accumulator_bound"]:,}',f'{s["observed_accumulator_max"]:,}',f'{s["clipped"]:,} / {s["values"]:,}') for n,s in measured['layers'].items()]))
    add('<p class="note">모든 레이어에서 INT32 누산 및 INT64 requant 곱의 보수적 상한을 검사했습니다. ReLU에 의한 음수 제거는 클리핑에서 제외합니다. 정수 기준 모델은 정수 곱의 합을 정확하게 표현하는 Float64 convolution과 INT64 requant로 실행했으며, native INT8 CPU 성능 측정과 구분합니다.</p>')
    add(table(['출력 오차 (logit)','RMSE','최대 절대 오차'],[(split,f'{v["logit_rmse"]:.6f}',f'{v["logit_max_abs_error"]:.6f}') for split,v in measured['datasets'].items()]))
    section(9)
    add('<div class="wrap"><table class="tbl"><thead><tr><th>경로 (advance_network 기준)</th><th>내용</th></tr></thead><tbody>')
    for path,desc in [
        ('models/student_kd/model_float32.ts','최종 배포 Float32 TorchScript (Git 포함)'),
        ('report/measurements/quantization.json','추가 실측: Float32/INT8 정확도·범위·오차·latency·SRAM'),
        ('scripts/measure_report.py','고정 INT8 export의 재현 가능한 소프트웨어 평가'),
        ('rtl/results/dualclock_image_summary.json','본문 예제의 실제 RTL 시뮬레이션 검증 요약'),
        ('inference/config.json','입력·score·NMS·최소 bbox 크기 설정'),
        ('models/student_kd/results.json','정량 성능·구간별 진단·export 검증'),
        ('models/student_kd/memory.json','레이어별 MAC·INT8 SRAM·bank 재사용 가정'),
        ('models/student_kd/config.json','학습 설정·seed·소스 및 데이터 hash'),
        ('models/student_kd/training_result.json','학습 epoch·시간·validation 성능'),
        ('report/TRAINING_RESULTS.md','학습·평가 방법과 제약 상세'),
        ('report/network_structure/person_detector_network.pdf','네트워크 구조 및 레이어 문서'),
        ('report/augmentation_preview.jpg','증강 전후 정답 예시'),
        ('result/summary.json','본 보고서에 사용한 12장 추론 요약'),
        ('models/advanced_model.py','네트워크·BN folding·SRAM 프로파일 구현'),
        ('models/advanced_utils.py','증강·정답 할당·손실·decode·평가 구현'),
        ('scripts/train_advanced.py','교사·학생 학습 및 체크포인트 선택'),
        ('scripts/prepare_extra.py','MOT17 전처리·가시율 판정·영상별 분할'),
        ('infer.py','사용자 이미지 추론 진입점'),
        ('scripts/build_final_report.py','이 HTML 재생성 스크립트')]:
        add(f'<tr><td>{link(path)}</td><td>{esc(desc)}</td></tr>')
    add('</tbody></table></div><p class="note">그림은 HTML 내부에 포함되어 단일 파일로 열 수 있습니다. 출처 링크는 프로젝트 디렉터리 구조를 유지할 때 동작합니다. 학습 checkpoint·평가 원본 데이터·일부 생성 파라미터는 로컬 산출물입니다.</p>')
    section(10)
    add('<ol><li><b>제품 지표 확정:</b> 존재 정확도와 검출 AP/recall 중 우선 지표를 정하고 실제 카메라의 정답 있는 독립 평가셋을 준비합니다.</li><li><b>데이터 보강 실험:</b> 의자·사람 유사 배경의 hard negative와 미검출 환경을 학습에 추가한 뒤, 기존 독립 test의 성능 변화를 확인합니다.</li><li><b>하드웨어 배포 검토:</b> 이번 INT8 소프트웨어 재평가와 논리 SRAM 검산을 근거로, 제품 대상 SRAM macro와 물리 timing을 확인합니다.</li></ol>')
    add('<footer>추가 측정은 report/measurements/quantization.json에 저장했습니다. 예제는 기존 RTL 시뮬레이션 결과이며, 데이터셋 INT8 성능은 소프트웨어 정수 기준 모델의 평가입니다. 재학습·RTL 수정은 수행하지 않았습니다.</footer>')
    script = '''<script>
    document.getElementById('theme').addEventListener('click',()=>{
      const root=document.documentElement;
      const dark=root.dataset.theme ? root.dataset.theme==='dark' : matchMedia('(prefers-color-scheme: dark)').matches;
      root.dataset.theme=dark?'light':'dark';
    });
    document.getElementById('print').addEventListener('click',()=>window.print());
    </script>'''
    output = ROOT / 'inference/final_report_codex.html'
    output.write_text('<!doctype html>\n<html lang="ko"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>96×96 사람 검출 네트워크 — 최종 보고</title><style>'+css+'</style></head><body><main>'+ '\n'.join(parts)+'</main>'+script+'</body></html>\n')
    print(f'Created {output.relative_to(ROOT)} ({output.stat().st_size:,} bytes)')


if __name__ == '__main__':
    build()
