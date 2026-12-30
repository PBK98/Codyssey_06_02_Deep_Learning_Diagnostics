# 6-2 전이학습과 시계열 성능 진단

CIFAR-10 few-shot 분류와 GRU 일별 예측을 실험하고, Validation 기준 모델 선택과 Test 오류 분석을 적용합니다.

## 설치 및 실행

Python 3.10 이상을 사용합니다. 프로젝트 루트에서 실행합니다.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

```sh
mkdir -p local_data
curl -fL https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz -o local_data/cifar.tar.gz
tar -xzf local_data/cifar.tar.gz -C local_data
python -m src.transfer local_data --epochs 5
curl -fL https://raw.githubusercontent.com/vega/vega-datasets/main/data/seattle-weather.csv -o local_data/weather.csv
python -m src.forecast --csv local_data/weather.csv --value-column temp_max --epochs 20
```

전이는 ImageNet MobileNetV3 가중치를 처음 실행할 때 다운로드합니다. 직접 확보한 모델 가중치는 `--weights`로 제공할 수 있습니다. 금융 일봉으로 바꾸려면 `python -m src.forecast --ticker AAPL`을 실행합니다.

## 실험 결과와 한계

클래스당 40장 Train, 30장 Validation, 공식 Test에서 클래스당 80개를 사용했습니다. 선택 모델은 Validation 교차 엔트로피가 가장 낮은 linear probing입니다.

| 분류 | Test 정확도 |
|---|---:|
| Scratch | 10.00% |
| Linear probing | 65.00% |
| Fine-tuning | 62.50% |
| Fine-tuning + 증강 | 61.75% |

Linear probing의 최종 Train/Validation 손실은 0.556/1.079입니다. Train 손실이 낮아도 Validation 격차가 커서 과적합 경향이 보입니다. 밝기와 좌우반전 증강을 적용한 fine-tuning은 이번 설정에서 개선되지 않았습니다.

시계열 실행은 공개 Seattle 날씨의 2012~2015 일별 최고기온을 사용했습니다.

| 모델 | MAE | RMSE | MAPE |
|---|---:|---:|---:|
| Naive | 2.356 | 3.063 | 14.98% |
| SMA(20) | 2.970 | 3.657 | 19.88% |
| EMA(.3) | 2.575 | 3.245 | 16.14% |
| GRU | 2.252 | 2.856 | 14.50% |

GRU MAE는 Naive 대비 4.41%, SMA 대비 24.17%, EMA 대비 12.54% 감소했습니다. Dropout 0.25와 weight decay 0.001을 함께 적용한 GRU의 Validation 손실은 기본 GRU보다 높았습니다. 두 요인의 개별 효과는 이 비교에서 식별할 수 없습니다. 섭씨 기온에서 MAPE는 0점 선택에 민감하므로 MAE와 RMSE를 주 지표로 해석했습니다. Train/Validation 손실의 절대 수준과 데이터 구간 차이를 함께 확인해야 합니다.

[전이 손실](outputs/transfer_loss.png) · [시계열 손실](outputs/forecast_loss.png) · [예측과 실제](outputs/predictions.png) · [비교 그래프](outputs/baseline.png) · [오차 태깅](data/reviewed_errors.csv)

원본 Test 이미지는 로컬에서 `outputs/gallery_*.png`로 재생성됩니다. 앞 3페이지에서 항공기와 자동차 오류 36건을 시각 판독했습니다. 태그별 건수는 구도 7, 배경 9, 저대비 7, 흐림 5, 어두운 조명 4, 유사 차종 4건입니다. 태그는 보이는 단서에 대한 가설입니다. 제출 전 직접 확인할 수 있도록 CIFAR Test 인덱스를 남겼습니다.

### 데이터 누수 점검

목표 시점을 시간순 70/10/20으로 나눕니다. 평균과 표준편차는 Train 구간만 사용합니다. 모든 모델은 시점 t를 예측할 때 t-1까지 관측한 값을 사용합니다. 창이 분할 경계를 넘을 때도 과거 관측만 참조합니다. MAE, RMSE, MAPE는 공통 Test 날짜에서 측정합니다.

[학습 노트](doc/학습_가이드.md) · [교차 검증 기록](PROJECT_REVIEW.md)
