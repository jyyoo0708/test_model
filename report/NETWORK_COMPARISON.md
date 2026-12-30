# 참고 자료 p80과 현재 Student KD 네트워크 비교

작성일: 2026-11-10. 참고 자료는 보고서 작성에 사용한 [final_report_claude.html](../inference/final_report_claude.html)의 **p80 K1**, 현재 모델은 **AdvancedDetector(width=1), Student KD**로 정의한다.

**현재 요구사항인 96×96 grayscale 입력, 내부 SRAM 300 KB 이하, 사람 bbox 검출을 기준으로는 현재 Student KD가 더 적합하다.** p80은 더 적은 MAC과 단순한 순차 구조가 장점이다. 정확도는 평가 데이터·정답 정책이 달라 어느 네트워크가 더 높다고 판정할 수 없다. 아래 p80 수치는 참고 자료의 보고값이며 이번에 p80을 재실행한 결과는 아니다.

## 구조와 자원 비교

| 비교 항목 | 참고 자료: p80 K1 | 현재: Student KD | 어느 쪽이 유리한가 / 판단 근거 |
|---|---|---|---|
| 주 기능 | 사람 존재 여부 + 대략적인 위치 heatmap | 사람 존재 여부 + 여러 사람의 bbox·점수 | **현재 모델**: 박스 좌표·크기까지 필요한 경우 |
| 입력 | 256×256 grayscale, UINT8 | 96×96 grayscale; 학습·Float32 추론 시 0~1 | **현재 모델**: 현재의 96×96 입력 조건 충족. p80을 96×96에 사용하려면 구조·학습·평가를 다시 검토해야 함 |
| 입력 정보량 | 65,536 pixels; 먼저 avgpool2로 128×128 축소 | 9,216 pixels; 별도 입력 평균 pooling 없음 | **p80은 더 큰 입력 정보량**. 다만 작은 사람 검출의 실제 우위는 같은 영상에서 확인 필요 |
| Backbone | 일반 Conv stem + depthwise / pointwise Conv | 일반 3×3 Conv, 12→24→32→48 채널 | **p80**: MAC 절감에 유리. **현재**: 일반 Conv 중심의 연산기 구성에 적합 |
| Decoder / 연결 | 순차 실행, skip·concat 없음 | nearest upsample 2단계, skip concat 2개, fuse Conv | **p80**: 주소·버퍼·명령 제어가 단순. **현재**: 여러 깊이의 feature를 결합해 고해상도 검출 격자 구성 |
| 최종 출력 | 1×8×8, UINT8 점수 64 B | 6×24×24, INT8 raw logit 3,456 B | **p80**: 출력 저장·전송량이 작음. **현재**: bbox 회귀와 quality 표현 가능. raw 출력 크기는 54배 차이 |
| 출력 격자 | 8×8, 입력 대비 stride 32 | 24×24, 입력 대비 stride 4 | **현재**: 화면을 정규화하면 각 축의 격자가 3배 촘촘함. 회귀 offset도 사용. 실제 위치 정확도가 3배라는 의미는 아님 |
| 출력 head | 사람 heatmap 1채널 | heatmap 1 + offset 2 + size 2 + quality 1 | **현재**: 위치·크기·박스 품질을 함께 예측 |
| 여러 사람 표현 | 서로 다른 격자의 점수로 대략적인 위치 표현; bbox 크기 없음 | 최대 50개 후보, 크기 필터·NMS 후 여러 bbox | **현재**: 여러 사람의 박스 검출에 적합. 동일 셀 충돌·가림 문제는 여전히 존재 |
| Conv weight 수 | 168,384 | 89,820 | **현재**: 78,564개, **46.66% 감소** |
| Conv MAC / frame | 15,863,808 | 20,321,280 | **p80**: 더 적음. 현재 모델은 **28.10% 증가**. 평균 pooling·후처리 등은 별도 비용 |
| SRAM 총량 | 361,857 B: activation + parameter image + scratch | 220,332 B: 입력 frame + activation + weight·bias·requant·descriptor + LUT·후처리 배열 | **현재**: 논리 payload 총량 기준 **39.11% 감소**. 구현·저장 형식이 달라 네트워크 구조만의 효과로 해석하지 않음 |
| 현재 300,000 B 상한 | **61,857 B 초과** | **79,668 B 잔여** | **현재 모델만 충족**. p80 자료의 원래 상한은 400,000 B였음 |
| SRAM 근거 | 참고 자료의 정적 계산 | 기존 export 깊이와 RTL 메모리 선언을 검산하고, 12개 검증 기록과 일치 확인 | **현재**: 이 프로젝트에서 근거를 직접 확인. 양쪽 모두 물리 SRAM macro 반올림·ECC·표준셀 register와 구분 |
| Activation 정수 형식 | hidden activation UINT8 / ReLU6, weight INT8, bias INT32 | activation INT8, weight INT8, bias INT32; ReLU 출력은 0~127 | **현재**: 명시된 activation INT8 규약과 일치. p80은 같은 8bit라도 부호·scale·포화 규약이 다름 |
| 후처리 | LUT 점수 + threshold로 존재·격자 판정 | heatmap peak + quality score + bbox decode + 크기 필터 + NMS + overlay | **p80**: 존재 여부만 필요하면 더 단순. **현재**: 박스를 제공하는 대신 후처리 비용 증가 |
| 파라미터 교체 확장 | K≤8 계약, 사람·얼굴·어깨 K3 모델 실증 보고 | 현재는 사람 1종 bbox 검출용으로 고정 | **p80**: 기존 계약 안에서 다중 부위 확장 근거가 더 많음. 현재 모델도 확장 가능성은 있으나 재설계·재평가 필요 |
| 기존 RTL 검증 | 자료에 RTL 착수 전으로 기재. bit-exact SW·binary 검증 보고 | 기존 RTL 12장, raw 41,472 B·overlay 110,592 pixels 일치 기록 | **현재**: 실제 RTL 결과가 있음. 이번 비교 작업에서 RTL을 새로 개발하지 않음 |
| 처리속도 근거 | 50 MHz / 5 fps 목표. 4 MAC 이상 엔진이면 가능하다는 추정 | 기존 RTL NPU+post 약 40.98M cycles @100 MHz, 약 409.84 ms, 상한 약 2.44 fps | **직접 우열 판정 불가**: p80은 목표·가정, 현재는 특정 scalar RTL의 시뮬레이션 값. 같은 연산기 비교가 아님 |
| 전력·실리콘 면적 | 같은 조건의 비교 측정 없음 | 같은 조건의 비교 측정 없음 | **판정 보류**: MAC·SRAM만으로 실제 전력·면적 우위를 확정하지 않음 |

현재 모델의 **156,798 B**는 두 activation bank 재사용과 제안 requant 형식을 가정한 별도 네트워크 예산이다. 위 표는 기존 RTL의 실제 저장 구조와 후처리까지 포함한 **220,332 B**를 사용했다. p80의 총량과 현재 모델의 네트워크 예산만을 비교해 절감률을 부풀리지 않았다. KB는 1,000 B 기준이다.

## 정확도와 검출 품질 비교

| 평가 항목 | 참고 자료: p80 K1 | 현재: Student KD | 해석 |
|---|---|---|---|
| 대표 평가 데이터 | COCO 기반 person_validation_1000, 명목상 사람 500 / 없음 500 | CrowdHuman 독립 test 437장 + MOT17 영상 10의 154개 뷰 | 데이터·장면·정답 정책이 달라 단순 순위 불가 |
| 사람 정답 정책 | YOLO11x 정답지가 주 기준, COCO 원 라벨은 보조; 자료에 작은 사람·부분 노출 사례 포함 | 가시율·유지율 각각 80% 이상, 96×96 기준 최소 폭 8·높이 24px | 현재 정책은 이번 요구의 70% 이상 포함 조건보다 엄격. 서로 다른 양성 범위로 정확도 직접 비교 불가 |
| INT8 사람 존재 정확도 | val1000 **83.20%** | CrowdHuman **72.77%**, MOT17 **82.47%** | p80의 숫자가 높다는 이유만으로 네트워크가 더 우수하다고 판단할 수 없음 |
| Float32 사람 존재 정확도 | 참고 자료에서 별도 정확한 수치 확인하지 않음 | CrowdHuman **73.91%**, MOT17 **81.82%** | p80 Float32 수치를 양자화 손실에서 역산하지 않음 |
| 양자화에 따른 존재 정확도 손실 | **0.02 pp**, 참고 자료 보고값 | CrowdHuman **+1.14 pp**, MOT17 **−0.65 pp** | 손실=Float32−INT8. p80은 해당 실험의 양자화 안정성이 장점. 데이터가 달라 일반적인 우열은 미확정 |
| INT8 박스 AP50 | bbox를 출력하지 않아 해당 없음 | CrowdHuman **55.36%**, MOT17 **71.75%** | **현재 모델**만 bbox IoU 평가 가능 |
| INT8 박스 AP75 | bbox를 출력하지 않아 해당 없음 | CrowdHuman **22.10%**, MOT17 **27.34%** | 정밀한 박스 위치에는 개선 여지 존재 |
| 실제 설치 카메라 성능 | uxf 정확도 **99.2%**, 존재 F1 **84.6%** 보고. 양성 비율 약 2.5% | 제공된 예제 12장은 정답 라벨이 없어 정확도 산정하지 않음 | 현재 모델이 실제 설치 환경에서 p80보다 좋은지는 확인되지 않음. 99.2%도 클래스 불균형과 함께 해석 필요 |
| 평가 독립성 | val1000은 학습·calibration·선택에 미사용으로 보고하나, 이전 회차 분석이 가설에 반영됐다는 제한 명시 | 원본·유사 이미지 및 영상 단위 split, validation에서 모델·threshold 선택 | 각자의 평가 절차를 확인한 결과이며 서로 같은 난이도라는 뜻은 아님 |

현재 INT8 수치는 고정 export를 사용한 **소프트웨어 정수 기준 모델 + RTL과 같은 LUT/Q8/NMS 후처리**의 추가 평가값이다. Validation 563장과 test 591장을 실행했고 calibration·threshold는 변경하지 않았다. 기존 RTL 예제 12장의 bbox 좌표·Q16 점수와 일치했지만, 데이터셋 591장 전체를 RTL 시뮬레이터에서 실행한 것은 아니다. MOT17 수치는 한 영상에서 생성한 파생 뷰의 결과다.

## 용도별 선택

| 목적 / 제약 | 선택 | 이유 |
|---|---|---|
| **이번 요구: 96×96 grayscale + 내부 SRAM 300 KB 이하** | **현재 Student KD** | 입력 규격에 맞고, 기존 RTL 논리 SRAM 220,332 B로 예산 충족 |
| **여러 사람의 bbox 위치·크기를 출력** | **현재 Student KD** | box regression·quality·NMS 및 RTL overlay 결과가 있음 |
| **존재 여부와 대략적인 격자 위치만 출력**, 256 입력·약 362 KB 허용 | **p80이 유리한 후보** | 순차 구조, 적은 MAC, 작은 출력. 동일 데이터에서 성능을 확인한 뒤 선택 |
| **instruction 기반 가속기와 주소·버퍼 제어 단순화** | **p80 구조가 유리** | skip·concat·upsample 없이 순차 실행. depthwise/pointwise 지원 필요 |
| **네트워크 고정 상태에서 사람·얼굴·어깨 확장** | **p80의 기존 확장 경로가 유리** | K3 실증과 K≤8 계약이 자료에 있음. bbox 검출 확장과는 기능이 다름 |
| **실제 카메라에서 가장 높은 인식률** | **공통 평가 후 결정** | 같은 촬영 그룹·사람 정답 정책·독립 test로 두 모델을 비교해야 함 |
| **최저 지연·최저 전력** | **동일 HW 조건에서 결정** | p80의 적은 MAC과 현재의 적은 SRAM이 각각 장점이며, 구현에 따라 결과가 달라짐 |

현 단계의 선택은 **현재 모델 유지**다. p80에서 가져올 만한 개선 방향은 depthwise/pointwise를 통한 MAC 절감과 순차 구조의 단순함이다. 다만 현재의 24×24 bbox 출력과 300 KB 조건을 유지한 상태에서 대체 구조를 학습·평가하기 전에는 성능 개선으로 간주하지 않는다.

근거 자료:

- [참고 p80 보고서](../inference/final_report_claude.html): 구조·weight·MAC·SRAM, val1000/uxf 성능, 확장 계약 및 검증 범위.
- [현재 모델 구현](../models/advanced_model.py), [네트워크 메타데이터](network_structure/network_metadata.json): 구조·출력·MAC·weight.
- [추가 측정 JSON](measurements/quantization.json): Float32/INT8 정확도·AP·오차·범위·SRAM 검산.
- [기존 RTL 검증 요약](../rtl/results/DUALCLOCK_VALIDATION.md), [이미지별 수치](../rtl/results/dualclock_image_summary.json): SRAM·cycles·raw/overlay 검증.
- [학습·데이터 설명](TRAINING_RESULTS.md): 정답 정책·split·학습 방법. 이 문서의 초기 SRAM 추정과 INT8 미평가 문구는 추가 측정 전 기록이므로 최신 수치는 위 추가 측정 JSON을 우선한다.
