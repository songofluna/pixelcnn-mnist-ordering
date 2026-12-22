# PixelCNN은 왜 왼쪽 위부터 이미지를 생성할까?

MNIST의 왼쪽 위 픽셀은 거의 항상 검다. 그렇다면 숫자의 획이 모여 있는 중앙부터 그리는 편이 다음 픽셀을 예측하는 데 더 유리할까?

PixelCNN의 생성 순서를 바꿔 보니 **원본 MNIST에서는 중앙부터 시작하는 Spiral-Out이, 숫자의 위치를 옮긴 MNIST에서는 왼쪽 위부터 시작하는 Raster가 더 낮은 Test NLL을 기록했다.**

[실험 과정과 인터랙티브 마스크 보기](https://songofluna.github.io/academic-notes/#/articles/pixel-ordering-mnist) · [3층 모델](01_raster_vs_spiral.ipynb) · [7층 모델과 Shifted MNIST](02_ordering_and_shift.ipynb)

## 숫자의 위치를 바꾸면 어떻게 될까?

| 7-layer PixelCNN | Raster | Spiral-Out | Spiral-In | Raster − Spiral-Out |
|---|---:|---:|---:|---:|
| MNIST | 75.141 | **71.664** | 73.581 | +3.477 |
| Shifted MNIST | **76.354** | 77.346 | 미실험 | −0.992 |

Test NLL의 단위는 nats/image다. 모델이 실제 이미지에 높은 확률을 줄수록 값이 작아진다. 마지막 열은 표에 표시한 두 값의 차이다.

처음에는 각 숫자를 상하좌우로 최대 6픽셀씩 옮겼다. 그런데 검증 데이터에서 흰 픽셀의 2.67%가 잘려 나갔다. 이렇게 되면 숫자의 위치와 모양이 함께 바뀐다. 그래서 이미지마다 획이 차지하는 범위를 먼저 구하고, 획이 화면 안에 남는 범위에서만 이동량을 뽑았다. 검증 이미지의 99.08%가 이동했고 잘린 획은 없었다.

이동한 데이터에서도 두 모델을 처음부터 다시 학습했다. 순위가 뒤집힌 점은 흥미롭지만, 7층 실험은 seed 42에서 한 번씩 진행했다. 숫자를 옮기면 이미지 경계와 획 사이의 거리도 변하므로 중앙에 획이 모여 있는 효과만 분리하기는 어렵다.

## 중앙부터 그리면 중앙을 더 잘 맞힐까?

Spiral-Out은 중앙에서 바깥으로, Spiral-In은 같은 경로를 역순으로 따라간다. 나선이 방향을 바꿀 때마다 이미 생성된 이웃의 위치도 달라진다. 그래서 각 픽셀에 생성 순위를 매긴 뒤 [LMConv](https://github.com/ajayjain/lmconv)로 위치별 마스크를 적용했다.

![생성 순서별로 3×3 영역 안에서 먼저 생성된 이웃의 개수](results/mask_geometry.png)

첫 층에서 Spiral-Out이 볼 수 있는 이웃은 두 대각선을 따라 줄어든다. 아래 그림에서 같은 자리에 X자 모양으로 높은 손실이 나타난다.

![원본 MNIST 검증 데이터에서 위치별 NLL과 생성 순서 간 차이](results/pixelwise_nll_heatmap.png)

왼쪽 아래 그림은 Raster의 NLL에서 Spiral-Out의 NLL을 뺀 값이다. 붉은 곳은 Spiral-Out이, 푸른 곳은 Raster가 유리했다.

오히려 중앙에서는 Spiral-Out의 NLL이 Raster보다 **3.449 nats** 높았다. 대신 중간 영역과 바깥에서 각각 4.621, 1.998 nats를 만회했다. 반올림 전 값을 합치면 검증 이미지 한 장당 3.169 nats의 차이가 난다.

## 실험 설정

- 이진화한 MNIST를 훈련 55,000장, 검증 5,000장, 테스트 10,000장으로 나눴다. 픽셀값이 0.5를 넘으면 1로 두었다.
- 3×3 LMConv와 ReLU를 쌓고 마지막 1×1 convolution으로 위치별 logit을 구했다. 첫 층은 앞선 픽셀만, 이후 층은 현재 위치의 은닉 상태까지 사용한다. 현재와 미래 픽셀을 바꾸고 해당 위치의 출력이 달라지는지 검사했다.
- 같은 seed에서 모델 간 초기 가중치와 미니배치 순서를 맞췄다. 은닉 채널은 32개, 배치 크기는 64, Adam의 학습률은 0.001이다.

| 모델 | 학습 및 평가 | 원본 MNIST에서의 결과 |
|---|---|---|
| 3층 | 5 epochs, 마지막 모델, seeds 42·123·456 | 세 번 모두 Spiral-Out 우세. 평균 차이 1.565 ± 0.278 nats/image |
| 7층 | 10 epochs, 검증 NLL 최소 시점, seed 42 | Test NLL이 가장 낮은 순서는 Spiral-Out이었다. |

[실험별 점수](results/test_nll.csv) · [저장된 평가 출력](results/evaluation.txt)

<details>
<summary>저장된 수치와 반올림에 관한 메모</summary>

원본 MNIST의 7층 Raster 학습 로그에는 검증 NLL이 75.471로, 저장한 체크포인트를 다시 읽은 평가표에는 75.609로 남아 있다. 두 기록의 차이가 생긴 이유는 확인하지 못했다. 그림과 결과표는 체크포인트 평가 출력에 맞췄다.

원본 MNIST의 Test NLL 차이는 반올림 전 점수를 빼면 3.478, 표시된 두 점수를 빼면 3.477이다. 표는 블로그와 같은 기준을 썼다. 3층 실험의 ±는 seed별 차이의 표본 표준편차다.

</details>

## 실행

| 노트북 | 내용 | Colab |
|---|---|---|
| [01 · Raster vs. Spiral](01_raster_vs_spiral.ipynb) | 생성 순서, 마스크 검증, 3층 모델 비교, 조건부 숫자 생성 | [열기](https://colab.research.google.com/github/songofluna/pixelcnn-mnist-ordering/blob/main/01_raster_vs_spiral.ipynb) |
| [02 · Ordering and Shift](02_ordering_and_shift.ipynb) | 7층 모델 비교, 위치별 손실, Shifted MNIST 재학습 | [열기](https://colab.research.google.com/github/songofluna/pixelcnn-mnist-ordering/blob/main/02_ordering_and_shift.ipynb) |

두 노트북은 각각 새 커널에서 위부터 실행할 수 있다. 전체 학습에는 GPU를 권장한다. 로컬에서는 Python 3.12 가상환경에서 아래 명령을 실행한다.

```bash
python -m pip install -r requirements.txt
python -m jupyter lab
```

첫 실행에서 MNIST와 [LMConv의 Python 모듈 세 개](https://github.com/ajayjain/lmconv/tree/e00576de5118702c90493e88c6e459b0e45d1290)를 내려받는다. 가중치는 포함하지 않았다. 노트북을 실행하면 체크포인트와 결과 파일이 작업 디렉터리에 저장된다.

저장된 결과는 원래 Colab 실험에서 얻었다. 공개용 노트북에서는 Colab 전용 경로를 없애고, 두 번째 노트북의 마지막 표가 원본과 이동 데이터의 체크포인트를 모두 평가해 계산되도록 정리했다.

## 참고 문헌

Ajay Jain, Pieter Abbeel, Deepak Pathak. [Locally Masked Convolution for Autoregressive Models](https://proceedings.mlr.press/v124/jain20b.html). UAI 2020.
