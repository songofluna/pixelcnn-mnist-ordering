# [프로젝트: Does Pixel Ordering Matter in Autoregressive Image Generation?](https://songofluna.github.io/academic-notes/#/articles/pixel-ordering-mnist)

## 1. Motivation

PixelCNN은 이미지의 픽셀을 일정한 순서에 따라 하나씩 생성하는 autoregressive generative model이다. 일반적으로는 이미지의 왼쪽 위에서 시작해 오른쪽으로 이동하고, 한 행이 끝나면 다음 행으로 내려가는 Raster Order를 사용한다.

PixelCNN을 공부하면서 한 가지 의문이 생겼다. 왜 굳이 Raster Order로 이미지를 생성할까?

예를 들어 MNIST dataset을 생각해 보면, 손글씨 숫자는 대부분 이미지의 중앙에 위치하고, 왼쪽 위를 비롯한 가장자리 픽셀은 거의 항상 0이다. 그렇다면 어차피 0이 나올 가능성이 매우 높은 픽셀부터 생성하는 것이 얼마나 의미가 있을까?

오히려 막연하게 숫자의 형태와 관련된 정보가 상대적으로 많은 중앙 픽셀부터 생성하는 것이 더 유리할 수도 있겠다는 생각이 들었다. 중앙에서 먼저 숫자의 형태를 결정한다면, 이후 픽셀들은 이미 생성된 정보를 바탕으로 예측할 수 있으므로 전체적인 이미지 생성 품질도 좋아질 수 있지 않을까?

이때 중앙에서 시작해 바깥으로 확장하는 가장 자연스러운 방법으로 떠올린 것이 Spiral Order였다. 이미지의 중앙에서 출발해 나선형으로 주변 픽셀을 차례대로 생성하는 방식이다.

물론 모든 이미지에서 중요한 정보가 중앙에 모여 있는 것은 아니다. 따라서 이 방법이 모든 이미지 생성 문제에 유리할 것이라고 생각한 것은 아니다. 다만 MNIST처럼 객체가 중앙에 집중된 데이터에서는 Raster Order보다 나은 결과를 보일 가능성이 있지 않을까 싶었다.

한편 생성 순서를 바꾸면 PixelCNN에서 다루었던 blind spot이 어떤 형태로 나타날지도 궁금했다. 기존 PixelCNN의 구조는 Raster Order를 전제로 설계되어 있는데, 픽셀을 생성하는 방향 자체가 달라지면 모델이 참조할 수 있는 정보의 범위도 달라질 것이기 때문이다.

이러한 생각에서 두 가지 질문이 생겼다.

1. PixelCNN에서 Raster Order 대신 Spiral Order를 사용하는 것이 가능할까? 가능하다면 어떻게 구현할 수 있을까?
2. Spiral Order를 사용하면 실제로 이미지 생성 성능이 개선될까?

먼저 첫 번째 질문부터 살펴보고자 한다.

## 2.Initial Approach

### 2.1. 기존 PixelCNN의 mask를 그대로 사용할 수 있을지에 대한 여부

Spiral Order를 구현하기 위해 먼저 생각해 본 것은 기존 PixelCNN의 masked convolution을 어떻게 수정할 것인가였다.

PixelCNN은 생성 순서상 현재 픽셀보다 앞에 있는 픽셀만 참조하도록 mask를 적용한다. 일반적인 Raster Order에서는 위쪽과 왼쪽 픽셀이 먼저 생성되므로, 첫 번째 layer에서 다음과 같은 Mask A를 사용한다.

```math
M_A=
\begin{pmatrix}
1&1&1\\
1&0&0\\
0&0&0
\end{pmatrix}
```

하지만 Spiral Order에서는 상황이 다르다.

예를 들어 3×3 이미지를 중앙부터 시계방향으로 생성하면 순서는 다음과 같다.

```math
\begin{pmatrix}7&8&9\\6&1&2\\5&4&3\end{pmatrix}
```

이때 4번 픽셀을 예측한다면 이미 생성된 1, 2, 3번 픽셀은 모두 3×3 kernel 안에 있으므로 참조할 수 있어야 한다.

그러나 기존 Raster mask를 그대로 사용하면 아직 생성하지 않은 5, 6번 픽셀을 참조할 수 있고, 반대로 이미 생성한 3번 픽셀은 참조하지 못한다.

즉, 두 가지 문제가 발생한다.

* information leakage: 생성 순서상 미래에 해당하는 픽셀의 정보를 사용한다.
* 과거 정보의 차단: 이미 생성한 픽셀인데도 기존 mask에 의해 참조할 수 없다.

따라서 생성 순서를 변경하려면 mask도 함께 변경해야 한다.

### 2.2. 생성 순서를 이용한 mask 설계

가장 먼저 떠올린 방법은 positional encoding처럼 각 픽셀의 생성 순서를 나타내는 정보를 별도로 정의하고, 이를 이용해 mask를 만드는 것이었다.

픽셀의 공간적 위치를 기준으로 참조 여부를 결정하는 대신, 해당 픽셀이 몇 번째로 생성되는지를 기준으로 결정하는 방법이다.

이를 위해 각 픽셀 $`i`$의 생성 순위를 나타내는 함수 $`s(i)`$를 정의하자.

```math
s(i)\in\{1,\ldots,D\}
```

그러면 현재 픽셀 $`i`$를 예측할 때, 이웃 픽셀 $`j`$가 먼저 생성되는 픽셀인 경우에만 참조를 허용하면 된다.

첫 번째 layer의 Mask A는 다음과 같이 정의할 수 있다.

```math
M_A(i,j)=\mathbf{1}\{s(j)<s(i)\}
```

여기서 $`i`$는 현재 출력 위치, $`j`$는 kernel 범위에 있는 입력 위치이다.

이렇게 하면 생성 순서가 Raster인지 Spiral인지에 관계없이 동일한 원칙으로 mask를 구성할 수 있다.

생성 순서를 나타내는 배열만 바꾸면 이에 대응하는 mask도 자동으로 생성할 수 있는 것이다.

### 2.3. 여러 layer를 쌓는 경우

다음으로 고민했던 부분은 여러 convolution layer를 쌓았을 때의 문제였다.

기존 PixelCNN에서는 첫 번째 layer에 Mask A를 사용하고, 이후 layer에는 Mask B를 사용한다.

Mask B는 현재 위치의 hidden feature까지 참조하도록 허용한다.

Spiral Order에서도 마찬가지로 생각할 수 있다. 첫 번째 layer에서 현재 픽셀의 원본 값을 차단했다면, 이후 layer에서는 해당 위치에 이미 계산되어 있는 hidden feature를 사용해도 될 것이다.

따라서 이후 layer의 mask는 다음과 같이 정의할 수 있다.

```math
M_B(i,j)=\mathbf{1}\{s(j)\le s(i)\}
```

다만 여기서 한 가지 의문이 있었다.

layer가 깊어지면 여러 hidden feature를 거쳐 정보가 전달되는데, 단순히 생성 순위만 비교하는 규칙으로 information leakage를 계속 방지할 수 있을까?

처음에는 layer마다 정보가 전달되는 경로가 복잡해질 것이므로 mask를 어떻게 구성해야 할지 직관적으로 명확하지 않았다.

이를 확인하기 위해 정보 전달 경로를 생각해 보았다.

첫 번째 layer에서 위치 $`j`$의 hidden feature는 생성 순위가 $`s(j)`$보다 작은 원본 픽셀의 정보만 포함한다.

이후 위치 $`i`$가 Mask B를 통해 위치 $`j`$의 hidden feature를 참조한다면 다음 조건을 만족해야 한다.

```math
s(j)\le s(i)
```

위치 $`j`$에 포함된 원본 픽셀 $`k`$의 정보는

```math
s(k)<s(j)
```

를 만족하므로,

```math
s(k)<s(j)\le s(i)
```

가 성립한다.

따라서 위치 $`i`$는 여전히 자신보다 먼저 생성된 원본 픽셀의 정보만 참조한다.

이러한 관계는 여러 layer에 걸쳐 유지된다. 즉, 각 layer의 모든 정보 전달 경로가 생성 순위 조건을 만족하도록 설계하면 여러 layer를 쌓은 구조에서도 causality를 유지할 수 있다.

물론 다른 위치의 정보를 mask 없이 섞는 연산이 존재하지 않는다는 조건이 필요하다.

[위치별 Mask 탐색](https://songofluna.github.io/academic-notes/demos/pixel-ordering-mask-inspector.html)

*3×3 단일 layer의 위치별 mask. 격자 숫자는 생성 순위, M은 mask 값이다.*

### 2.4. 실제 convolution 연산에는 어떻게 적용할까?

mask 규칙을 정의하더라도 이를 실제 신경망에 적용하는 문제는 남는다.

기존 PixelCNN에서는 모든 위치에서 동일한 Mask A 또는 Mask B를 사용하므로 convolution kernel의 weight에 mask를 곱하면 된다.

하지만 Spiral Order에서는 출력 위치마다 참조할 수 있는 픽셀의 방향이 달라진다.

따라서 모든 위치에서 동일한 mask를 사용하는 일반적인 Conv2d를 그대로 사용할 수는 없다.

처음 생각한 방법은 기존 convolution 모듈의 동작을 수정해, 직접 새로운 masked convolution 모듈을 만드는 것이었다.

핵심은 weight를 공유하면서 위치별로 다른 mask를 적용하는 것이다.

입력 channel과 출력 channel이 하나씩인 경우를 생각하면 일반적인 convolution은 다음과 같다.

```math
\sum_{a,b}W_{a,b}x_{r+a,c+b}
```

여기에 출력 위치에 따라 달라지는 mask를 적용하면

```math
\sum_{a,b}
W_{a,b}M_{r,c,a,b}x_{r+a,c+b}
```

로 표현할 수 있다.

mask $`M`$에 현재 출력 위치를 나타내는 인덱스 $`(r,c)`$가 추가된 것이다.

이 연산을 구현하려면 각 출력 위치의 주변 입력을 추출하고, 해당 위치에 맞는 mask를 적용한 뒤 공유된 weight로 계산해야 한다.

예를 들어 PyTorch의 unfold를 이용해 각 위치의 입력 영역을 펼친 다음 mask를 곱하는 방법을 생각할 수 있다.

이 방법이라면 새로운 convolution 모듈을 만들 수 있을 것으로 보인다. 다만 기존 Conv2d보다 메모리 사용량과 연산 비용이 커질 가능성이 있다.

따라서 수학적으로 정의할 수 있다는 사실과 실제로 효율적으로 구현할 수 있다는 사실은 구분해야 한다.

### 2.5. 구현한 mask는 어떻게 검증할까?

마지막으로 생각한 것은 mask가 올바르게 작동하는지 검증하는 방법이다.

먼저 떠올린 방법은 각 layer에서 특정 출력이 어떤 입력 픽셀을 참조할 수 있는지 확인하는 것이었다.

예를 들어 4번 픽셀의 최종 예측값이 1, 2, 3번 픽셀에만 의존하고, 4번 이후 픽셀에는 의존하지 않는지 정보 전달 경로를 추적하는 것이다.

이때 단순히 각 layer의 mask를 개별적으로 확인하는 것을 넘어, 여러 layer를 통과하는 전체 경로를 검사해야 한다.

추가적으로 미래 픽셀의 값을 변경했을 때 현재 픽셀의 예측 확률이 변하지 않는지 테스트할 수 있다.

이 조건을 연속적인 입력에 대한 함수로 표현하면 다음과 같다. 실제로는 입력을 변경했을 때 출력이 달라지는지를 수치적으로 검사한다.

```math
\frac{\partial f_\theta(x)_i}{\partial x_j}=0
\quad\text{for }s(j)\ge s(i)
```

이러한 수치적 검사는 구현 오류를 발견하는 데 유용하지만, 모든 입력에서 causality가 보장된다는 사실을 증명하는 것은 아니다. 따라서 구조적인 정보 전달 경로 분석과 함께 사용하는 것이 적절하다.

### 2.6. 남아 있는 문제

여기까지의 검토를 통해 생성 순서를 나타내는 order map을 정의하고, 이를 이용해 위치별 mask를 구성하면 Spiral Order를 사용하는 PixelCNN을 이론적으로 구현할 수 있음을 확인했다.

그러나 아직 몇 가지 문제가 남아 있다.

첫째, 위치마다 다른 mask를 적용하는 convolution을 기존 연산만큼 효율적으로 구현할 수 있을까?

둘째, information leakage를 방지하더라도 생성 순서상 과거에 해당하는 모든 픽셀의 정보를 충분히 활용할 수 있을까? 특히 기존 PixelCNN에서 발생하는 blind spot은 Spiral Order에서 어떤 형태로 나타날까?

셋째, 이러한 구조를 실제 MNIST에 적용한다면 기존 Raster Order보다 나은 생성 결과를 얻을 수 있을까?

우선 이러한 문제를 다룬 선행연구가 있는지 찾아보고, 기존 연구에서는 임의의 생성 순서를 지원하는 masked convolution을 어떤 방식으로 구현했는지 살펴볼 필요가 있다.

## 3. 선행연구 — Locally Masked Convolution

Spiral PixelCNN을 구현할 방법을 고민하다가 Jain, Abbeel, Pathak(2020)의 Locally Masked Convolution for Autoregressive Models를 발견했다. 이 논문은 PixelCNN의 생성 순서를 임의로 변경할 수 있도록 convolution 연산을 수정한 연구이다.

### 3.1. 논문의 동기

내가 생성 순서를 바꾸려 했던 이유는 MNIST 이미지의 중앙에 숫자 정보가 집중되어 있지 않을까 하는 생각 때문이었다. 

반면 LMConv 논문의 출발점은 Image Completion이다. 기존 Raster Order에서는 이미지의 위쪽이 사라졌을 때 아래쪽에 이미 관측된 픽셀들을 직접적인 context로 활용하기 어렵다. 저자들은 관측된 영역을 먼저 방문하도록 생성 순서를 선택하면 이 문제를 완화할 수 있다고 보았다.

![그림 3-1](https://raw.githubusercontent.com/songofluna/academic-notes/2f9478be3f2bff9858ea3369e1d7f969752fab06/assets/pixel-ordering-mnist/03-01-paper-mnist-completion.png)

*그림 3-1. MNIST 상단이 가려진 경우의 복원 예시. Jain et al. (2020), [Figure 1](https://proceedings.mlr.press/v124/jain20b/jain20b.pdf#page=1)의 MNIST 행 발췌. [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).*

즉, 나는 특정 생성 순서의 성능에 관심이 있었지만, 저자들은 문제 상황에 따라 생성 순서를 바꿀 수 있는 모델 자체를 만들려고 했다.

### 3.2. 생성 순서를 임의로 변경하고 구현하는 방법

기존 PixelCNN은 convolution weight에 고정된 mask를 적용한다. 그러나 Spiral처럼 생성 순서가 달라지면 같은 kernel 안에서도 위치에 따라 참조할 수 있는 픽셀이 달라진다.

일반적인 Raster Order에서는 어떤 픽셀을 예측하든 현재 위치의 위쪽과 왼쪽에 있는 픽셀만 참조하면 된다. 따라서 이미지의 모든 위치에 동일한 형태의 mask를 적용할 수 있다.

하지만 Spiral Order에서는 그렇지 않다. 예를 들어 다음과 같은 3×3 생성 순서를 생각해 보자.

```math
\begin{pmatrix}7&8&9\\6&1&2\\5&4&3\end{pmatrix}
```

숫자는 픽셀값이 아니라 생성 순서이다.

4번 픽셀을 예측할 때는 1, 2, 3번 픽셀의 정보를 사용할 수 있지만, 5, 6번 픽셀은 아직 생성되지 않았으므로 참조하면 안 된다.

그런데 6번 픽셀을 예측할 때는 상황이 다르다. 이번에는 1~5번 픽셀이 이미 생성된 상태이므로 이 중 kernel 범위에 들어오는 픽셀들을 참조할 수 있다.

결국 두 위치에서는 서로 다른 mask가 필요하다. 기존 PixelCNN처럼 convolution weight에 하나의 고정된 mask를 곱하는 방식으로는 이런 차이를 표현하기 어렵다.

![그림 3-2](https://raw.githubusercontent.com/songofluna/academic-notes/2f9478be3f2bff9858ea3369e1d7f969752fab06/assets/pixel-ordering-mnist/03-02-paper-lmconv.png)

*그림 3-2. 고정 mask와 위치별 mask의 차이. Jain et al. (2020), [Figure 4](https://proceedings.mlr.press/v124/jain20b/jain20b.pdf#page=4) 발췌. [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).*

저자들은 이 문제를 해결하기 위해 mask를 convolution weight가 아니라 입력 patch에 적용하는 방식을 제안했다.

이를 이해하려면 먼저 일반적인 convolution이 어떻게 계산되는지 살펴볼 필요가 있다.

#### im2col: convolution을 행렬곱으로 바꾸기

예를 들어 5×5 이미지에 3×3 convolution을 적용한다고 하자.

출력 이미지의 각 위치에서 값을 계산하려면, 그 위치를 중심으로 3×3 크기의 입력 영역을 가져와야 한다. 일반적인 convolution에서는 kernel을 이미지 위에서 이동시키면서 이 계산을 반복한다.

그런데 각 위치의 3×3 입력 영역을 먼저 추출하고, 각각을 길이가 9인 벡터로 펼칠 수도 있다.

이렇게 각 위치의 입력 patch를 열벡터 형태로 정리하는 과정을 **im2col(image to column)**이라고 한다.

stride가 1이고 padding을 적용해 출력 크기를 유지한다면, 5×5 이미지에는 25개의 출력 위치가 있다. 따라서 단일 channel 이미지의 경우 각 위치에서 추출한 3×3 patch를 모으면 다음 크기의 행렬이 만들어진다.

```math
X\in\mathbb{R}^{9\times25}
```

여기서 9는 patch 하나에 포함되는 픽셀 수이고, 25는 출력 위치의 수이다.

일반적인 경우에도 입력 channel 수가 $`C_{\mathrm{in}}`$, kernel 크기가 $`k\times k`$, 이미지 크기가 $`H\times W`$라면 다음과 같이 표현할 수 있다.

```math
X\in\mathbb{R}^{(C_{\mathrm{in}}k^2)\times HW}
```

이제 convolution weight도 행렬로 펼치면, convolution을 행렬곱으로 계산할 수 있다.

```math
Y=WX+b
```

즉, convolution을 반드시 kernel을 하나씩 움직이는 방식으로 계산해야 하는 것은 아니다. 입력 patch를 미리 펼쳐 놓으면 하나의 행렬곱으로 같은 연산을 수행할 수 있다.

![그림 3-3](https://raw.githubusercontent.com/songofluna/academic-notes/2f9478be3f2bff9858ea3369e1d7f969752fab06/assets/pixel-ordering-mnist/03-03-im2col.png)

*그림 3-3. 3×3 convolution을 행렬곱으로 표현하기 위한 im2col 과정.*

#### LMConv: 위치별 mask 적용하기

여기서 LMConv의 아이디어가 등장한다.

im2col로 만든 행렬에서는 각 열이 서로 다른 출력 위치에 대응한다. 그렇다면 각 열에 서로 다른 mask를 적용하면 되지 않을까?

LMConv는 각 위치의 입력 patch를 im2col로 추출한 뒤, patch마다 서로 다른 mask를 적용한다. 이후 공유된 weight로 행렬곱을 수행한다.

이를 수식으로 나타내면 다음과 같다.

```math
\boxed{Y=W(M\odot X)+b}
```

여기서 $`M`$은 $`X`$와 같은 크기를 가진 mask 행렬이고, $`\odot`$는 원소별 곱을 의미한다.

중요한 것은 mask는 위치마다 다르지만 weight $`W`$는 모든 위치에서 동일하게 사용한다는 점이다.

그러면 mask는 어떤 기준으로 만들어야 할까?

저자들은 생성 순서에 따라 이미 방문한 픽셀들의 집합을 관리하는 방식을 사용했다. 현재 픽셀을 예측할 때 kernel 범위에 있는 이웃 픽셀이 이미 방문한 집합에 포함되어 있다면 해당 위치의 mask를 1로 설정한다. 아직 방문하지 않았다면 0으로 설정한다.

우리가 처음 생각했던 order map을 사용하면 같은 규칙을 다음과 같이 표현할 수도 있다.

```math
M_A(i,j)=\mathbf{1}\{s(j)<s(i)\}
```

여기서 $`s(i)`$는 픽셀 $`i`$의 생성 순위이고, $`j`$는 kernel 범위 안에 있는 이웃 픽셀이다.

즉, 현재 픽셀보다 먼저 생성된 픽셀만 참조하도록 만드는 것이다.

이는 첫 번째 layer에 해당하는 규칙이다. 이후 layer에서는 현재 위치의 이전 layer feature도 사용할 수 있도록 허용한다.

```math
M_B(i,j)=\mathbf{1}\{s(j)\leq s(i)\}
```

기존 PixelCNN에서 사용했던 Mask A와 Mask B를 임의의 생성 순서에 맞게 확장한 셈이다.

여러 layer를 쌓더라도 각 layer에서 현재 위치보다 미래에 해당하는 정보가 들어오지 않도록 제한하므로, 모델의 autoregressive 구조를 유지할 수 있다.

논문의 Algorithm 1과 Algorithm 2는 이러한 과정을 실제 연산으로 구현한 것이다. Algorithm 2에서 생성 순서에 따른 mask를 만들고, Algorithm 1에서 im2col로 추출한 입력 patch에 mask를 적용한 후 행렬곱을 수행한다. 마지막에는 계산된 결과를 다시 이미지의 공간적 형태로 정리한다.

이 방식에서는 생성 순서에 따라 mask를 변경하면서도 신경망의 weight를 그대로 사용할 수 있다. 앞서 구상했던 order map 기반 masking과 기본 원리는 유사하지만, 논문에서는 이를 실제 convolution 연산으로 구현하고 메모리 효율성까지 고려했다.

특히 im2col은 입력 patch가 서로 겹치기 때문에 같은 데이터를 여러 번 저장하게 된다. 저자들은 이로 인한 메모리 사용량을 줄이기 위해 backward 과정에서 필요한 patch를 다시 계산하는 방법도 구현했다. 논문에서는 이 구현으로 메모리 사용량을 약 2.7배 줄이는 대신, 연산 시간은 약 1.3배 늘어났다고 보고했다.

### 3.3. 여러 생성 순서의 학습과 검증

처음에는 Spiral Order 하나만 구현할 생각이었는데, 논문에서는 서로 다른 8개의 S-Curve를 하나의 모델로 학습한다는 점이 인상적이었다.

S-Curve는 예를 들어 한 행을 왼쪽에서 오른쪽으로 방문한 뒤 다음 행에서는 오른쪽에서 왼쪽으로 방문하는 방식이다. 이런 식으로 방향을 번갈아 바꾸면서 이미지를 지그재그로 훑는다.

저자들은 시작하는 모서리와 행·열 방향을 바꿔 8개의 S-Curve를 구성했다. 따라서 완전히 무작위인 8개의 순서가 아니라, 서로 다른 방향으로 이미지를 훑는 동일 계열의 생성 순서들이다.

![그림 3-4](https://raw.githubusercontent.com/songofluna/academic-notes/2f9478be3f2bff9858ea3369e1d7f969752fab06/assets/pixel-ordering-mnist/03-04-paper-s-curves.png)

*그림 3-4. 여덟 가지 S-Curve. Jain et al. (2020), [Supplementary Figure 7](https://proceedings.mlr.press/v124/jain20b/jain20b-supp.pdf#page=11) 발췌. [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).*

저자들은 생성 순서마다 별도의 모델을 만드는 대신, 학습 과정에서 여러 순서를 사용하면서 weight를 공유하도록 했다. 평가할 때는 각 순서에서 계산한 결합확률을 평균하는 ensemble도 사용했다.

구체적으로 학습 과정에서는 mini-batch마다 여러 생성 순서 중 하나를 선택하고, 해당 순서의 mask를 적용해 log-likelihood를 계산한다. 그 결과 하나의 weight 집합이 서로 다른 생성 순서에 따른 조건부분포들을 학습하게 된다.

또한 각 생성 순서에서 계산한 결합확률은 동일한 weight를 사용하더라도 서로 다를 수 있다. 저자들은 이 확률들을 평균해 하나의 ensemble 분포를 구성했다.

실제로 Binarized MNIST에서 단일 S-Curve의 NLL은 78.47 nats였지만, 8개 순서를 사용한 ensemble에서는 77.58 nats로 개선되었다.

| Dataset | 1 order | 8 orders |
|---|---:|---:|
| Binarized MNIST (nats/image) | 78.47 | 77.58 |
| Grayscale MNIST (bpd) | 0.68 | 0.65 |

*Jain et al. (2020), Table 1에서 재구성.*

특히 흥미로웠던 것은 학습하지 않은 생성 순서에 대한 일반화 실험이었다. 저자들은 Binarized MNIST에서 8개의 S-Curve 중 7개만 사용해 학습하고, 남은 하나로 평가했다. 그 결과 학습에 사용한 순서의 NLL은 0.144 bpd였고, 제외했던 순서는 0.151 bpd였다.

반면 CIFAR10에서 S-Curve로 학습한 모델을 구조가 다른 Raster Order로 평가했을 때는 성능 저하가 훨씬 컸다. 이를 통해 임의의 생성 순서를 구현할 수 있다는 사실과, 학습하지 않은 순서에서도 좋은 성능을 얻는다는 사실은 구별해야 함을 알 수 있었다.

### 3.4. 소감

처음에는 단순히 Raster 대신 Spiral을 사용하면 어떨지 생각했는데, 이 논문은 훨씬 넓은 문제를 다루고 있었다. 하나의 순서를 변경하는 데서 그치지 않고, 다양한 생성 순서를 공통된 연산으로 처리할 수 있도록 설계했다는 점이 특히 인상적이었다.

또한 8개 순서로 학습한 결과를 보여주는 데서 끝내지 않고, 하나를 제외하고 학습한 뒤 제외했던 순서에서 성능을 확인한 실험도 기억에 남았다. 모델에서 여러 순서를 사용할 수 있다는 주장을 어떤 식으로 검증할 수 있는지 살펴보려는 접근이었다.

이 논문은 중앙부터 생성하는 것이 유리하다는 내 가설에 직접적인 답을 주지는 않는다. 다만 Spiral PixelCNN을 구현할 수 있는 방법을 제시했고, 생성 순서를 변경하는 것 자체가 하나의 연구 대상이 될 수 있다는 점을 보여주었다.

## 4. Experimental Setup

### 4.1. Experimental Objective

확률의 연쇄법칙에 따르면 결합분포를 어떤 순서로 분해하더라도 정확한 조건부분포를 사용한다면 동일한 결합분포를 얻을 수 있다.

하지만 PixelCNN에서는 조건부분포를 신경망으로 근사하며, 제한된 receptive field로 인해 이미 생성한 모든 픽셀을 참조할 수 있는 것은 아니다. 따라서 생성 순서에 따라 모델이 활용할 수 있는 정보가 달라지고, 이로 인해 성능 차이가 발생할 수 있다.

MNIST는 숫자의 획이 이미지 중앙에 집중되어 있다는 특성을 가진다. 따라서 중앙부터 픽셀을 생성하고, 해당 정보를 활용해 주변 픽셀을 예측하면서 바깥으로 확장하는 방식이 유리할 수 있다고 생각했다.

이번 실험에서는 이러한 가설을 바탕으로 생성 순서에 따른 확률밀도 추정 성능을 비교하고자 한다.

### 4.2. Pixel Ordering

실험에서는 세 가지 생성 순서를 사용했다.

- **Raster:** 이미지의 왼쪽 위에서 시작해 행 단위로 생성하는 방식
- **Spiral-Out:** 이미지의 중앙에서 시작해 시계방향으로 나선형으로 바깥쪽까지 생성하는 방식. 28×28 이미지에서 시작 좌표는 (13, 13)이다(0-based index).
- **Spiral-In:** Spiral-Out의 생성 순서를 정확히 뒤집은 방식

[픽셀 생성 순서 비교](https://songofluna.github.io/academic-notes/demos/pixel-ordering-order-explorer.html)

*그림 4-1. 세 가지 생성 순서의 방문 경로.*

Raster와 Spiral-Out만 비교하면 성능 차이가 중앙부터 생성했기 때문인지, 나선형 경로 자체에서 비롯된 것인지 구분하기 어렵다. 따라서 이후 실험에서는 동일한 나선형 경로를 반대 방향으로 방문하는 Spiral-In도 추가했다.

### 4.3. Dataset

28×28 크기의 MNIST 이미지를 사용했다. 각 픽셀을 [0, 1] 범위로 정규화한 뒤 0.5를 초과하면 1, 그렇지 않으면 0으로 변환했다. 이를 통해 각 픽셀의 조건부분포를 Bernoulli 분포로 모델링했다.

| Dataset | Images |
|---|---:|
| Training | 55,000 |
| Validation | 5,000 |
| Test | 10,000 |

모든 실험에서 동일한 데이터 분할(seed 42)을 사용했다. 고정된 임계값을 이용해 binarization을 적용했으므로 기존 논문의 Binarized MNIST 결과와 직접적인 성능 비교는 하지 않았다.

### 4.4. Model Architecture & Training

Jain et al. (2020)의 공개 [LMConv 구현](https://github.com/ajayjain/lmconv)을 활용해 모델을 구성했다.

처음에는 3-layer 모델로 실험을 진행했다. 이후 관찰된 성능 차이가 얕은 모델에서만 나타나는 현상일 가능성을 고려해 7-layer 모델에서도 실험을 진행했다.

두 모델 모두 첫 번째 LMConv layer에는 Mask A를, 이후 layer에는 Mask B를 적용했다. 마지막에는 1×1 convolution을 사용해 각 픽셀의 logit을 출력했다.

![모델 구조](https://raw.githubusercontent.com/songofluna/academic-notes/2f9478be3f2bff9858ea3369e1d7f969752fab06/assets/pixel-ordering-mnist/04-02-architecture.png)

*그림 4-2. 3-layer 및 7-layer 모델 구조.*

| Configuration | 3-layer | 7-layer |
|---|---:|---:|
| LMConv Layers | 3 | 7 |
| Kernel Size | 3×3 | 3×3 |
| Hidden Channels | 32 | 32 |
| Activation | ReLU | ReLU |
| Maximum Theoretical Receptive Field | 7×7 | 15×15 |
| Optimizer | Adam | Adam |
| Learning Rate | 0.001 | 0.001 |
| Batch Size | 64 | 64 |
| Epochs | 5 | 10 |
| Random Seeds | 42, 123, 456 | 42 |
| Checkpoint Selection | Final Epoch | Best Validation NLL |

실험 코드의 작성과 실행 환경 구성에는 ChatGPT의 도움을 받았으며, 생성 순서에 관한 가설을 설정하고 실험 결과를 비교·해석하는 데 집중했다.

mask가 올바르게 구현되었는지 확인하기 위해 현재 및 미래 픽셀의 값을 변경해도 현재 픽셀에 대한 예측 결과가 변하지 않는지 검사했다. 검사한 위치에서는 information leakage가 발견되지 않았다.

### 4.5. Evaluation Metric

모델의 성능은 Negative Log-Likelihood(NLL)를 이용해 비교했다. 생성 순서를 $`\pi`$, 이미지 수를 $`N`$이라 하면,

```math
\operatorname{NLL}=-\frac{1}{N}\sum_{n=1}^{N}\sum_{t=1}^{784}\log p_\theta(x_{\pi_t}^{(n)}\mid x_{\pi_{<t}}^{(n)})
```

실제 이미지의 과거 픽셀을 조건으로 사용해 각 픽셀의 log-likelihood를 계산하고, 이를 이미지 단위로 합산한 뒤 전체 데이터에 대해 평균을 구했다. 단위는 nats/image이다.

NLL이 낮을수록 모델이 실제 데이터에 평균 로그확률 기준으로 더 높은 확률을 부여한다는 의미이다. 다만 이는 생성된 이미지의 시각적 품질이 더 좋다는 것을 직접적으로 의미하지는 않는다.

## 5. Experimental Results

### 5.1. 3-layer PixelCNN

먼저 3-layer 모델을 이용해 Raster와 Spiral-Out의 성능을 비교했다.

| Seed | Raster | Spiral-Out | Raster − Spiral-Out |
|---|---:|---:|---:|
| 42 | 82.933 | 81.185 | 1.748 |
| 123 | 82.131 | 80.429 | 1.701 |
| 456 | 81.860 | 80.615 | 1.246 |
| Mean | 82.308 | 80.743 | 1.565 |
| Std. | 0.558 | 0.394 | 0.278 |

*Test NLL (nats/image), 표준편차는 세 seed의 표본 표준편차.*

세 가지 random seed에서 모두 Spiral-Out이 더 낮은 Test NLL을 기록했다.

처음에 세웠던 가설이 맞을 가능성이 있다고 생각했지만, 모델의 구조가 단순하고 깊이가 얕기 때문에 나타난 결과일 수도 있다고 생각했다. 따라서 모델을 좀 더 깊게 만들어도 비슷한 결과가 나타나는지 확인하기 위해 다음 실험을 준비했다.

### 5.2. 7-layer PixelCNN

두 번째 실험에서는 LMConv layer를 7개로 늘리고, Spiral-In을 비교 대상에 추가했다.

| Ordering | Best Epoch | Validation NLL | Test NLL |
|---|---:|---:|---:|
| Raster | 10 | 75.609 | 75.141 |
| Spiral-Out | 9 | 72.440 | 71.664 |
| Spiral-In | 9 | 74.029 | 73.581 |

*단위: nats/image.*

![3-layer 및 7-layer 실험 결과](https://raw.githubusercontent.com/songofluna/academic-notes/2f9478be3f2bff9858ea3369e1d7f969752fab06/assets/pixel-ordering-mnist/05-01-original-results.png)

*그림 5-1. 3-layer 모델은 세 seed의 평균, 7-layer 모델은 단일 seed의 결과.*

7-layer 모델에서도 Spiral-Out이 가장 낮은 NLL을 기록했다. 다만 두 실험은 학습 epoch 수와 모델 선택에도 차이가 있으므로, 성능 차이의 변화를 모델 깊이만의 효과로 해석하기는 어렵다.

흥미로웠던 점은 바깥에서 중앙으로 생성하는 Spiral-In 역시 Raster보다 좋은 성능을 보였다는 것이다. 따라서 Spiral-Out의 성능 우위를 단순히 중앙부터 생성했기 때문이라고 설명하기는 어렵다.

하지만 이러한 결과만으로는 왜 Spiral-Out이 더 좋은 성능을 보이는지 해석할 수는 없다.
생성 순서에 따라 구체적으로 어떤 위치에서 성능 차이가 발생했는지 확인하기 위해 각 모델의 mask 구조와 픽셀별 NLL을 비교해 보았다.

## 6. Analysis

### 6.1. Mask Structure

먼저 생성 순서에 따라 각 위치에서 참조할 수 있는 픽셀의 개수가 어떻게 달라지는지 확인했다. 첫 번째 3×3 LMConv layer를 기준으로 비교했다.

![생성 순서별 참조 가능 픽셀 수](https://raw.githubusercontent.com/songofluna/academic-notes/2f9478be3f2bff9858ea3369e1d7f969752fab06/assets/pixel-ordering-mnist/06-01-neighbor-counts-original.png)

*그림 6-1. 첫 번째 3×3 Mask A에서 참조할 수 있는 과거 픽셀 수.*

Raster에서는 이미지의 경계를 제외하면 모든 위치에서 4개의 과거 픽셀을 참조할 수 있었다. 반면 Spiral-Out에서는 X자 형태의 영역에서 참조 가능한 픽셀 수가 감소했고, Spiral-In에서는 반대의 패턴이 나타났다.

![나선의 직선 구간과 모서리 비교](https://raw.githubusercontent.com/songofluna/academic-notes/2f9478be3f2bff9858ea3369e1d7f969752fab06/assets/pixel-ordering-mnist/06-02-spiral-corners.png)

*그림 6-2. 나선형 경로의 직선 구간과 모서리에서 참조 가능한 픽셀 수 비교.*

이는 나선형 생성 순서의 구조적 특성에서 비롯된다. 직선 구간과 달리 나선이 방향을 바꾸는 모서리 부근에서는 주변에 아직 생성하지 않은 픽셀이 상대적으로 많다. 이러한 패턴이 반복되면서 X자 형태의 영역이 나타난다.

물론 참조 가능한 픽셀의 수가 많다고 해서 반드시 예측 성능이 좋은 것은 아니다. 참조하는 픽셀이 현재 픽셀의 예측에 얼마나 유용한지도 중요하기 때문이다.

그렇다면 이러한 mask의 구조적 차이가 실제 픽셀별 NLL에서도 나타나는지 확인해보자.

### 6.2. Pixel-wise NLL

앞선 실험에서는 이미지 전체의 NLL을 비교했지만, 이것만으로는 구체적으로 어느 위치에서 성능 차이가 발생했는지 알기 어렵다.

따라서 Validation 데이터에 대해 각 픽셀 위치의 평균 NLL을 계산하고 이를 시각화했다.

![Pixel-wise NLL 및 차이](https://raw.githubusercontent.com/songofluna/academic-notes/2f9478be3f2bff9858ea3369e1d7f969752fab06/assets/pixel-ordering-mnist/06-03-nll-heatmaps.png)

*그림 6-3. 위: 생성 순서별 Pixel-wise Validation NLL. 아래: 모델 간 픽셀별 NLL 차이.*

Spiral-Out에서는 앞서 mask 구조에서 확인했던 X자 형태의 패턴이 NLL에서도 나타났다. 반면 Spiral-In에서는 해당 영역에서 상대적으로 낮은 NLL이 관찰되었다.

참조할 수 있는 과거 픽셀의 수가 적다는 구조적 특성이 예측 성능에도 영향을 주었을 가능성이 있다.

중요한 부분은 Spiral-Out이 일부 영역에서 불리했음에도 전체 NLL에서는 가장 좋은 성능을 보였다는 것이다. 해당 영역에서 발생한 손해보다 다른 영역에서 얻은 이득이 더 컸기 때문이다.

이를 정량적으로 확인하기 위해 이미지 중앙 (13.5, 13.5)으로부터의 유클리드 거리 $`r`$에 따라 세 영역을 나누었다.

| Region | Pixels | Raster − Spiral-Out |
|---|---:|---:|
| Center ($`r\leq6`$) | 112 | −3.449 |
| Middle ($`6<r\leq11`$) | 272 | +4.621 |
| Outer ($`r>11`$) | 400 | +1.998 |

*Validation NLL 차이 (nats/image). 거리 기준 영역은 mask의 X자 패턴과 동일하지 않다.*

이는 중앙에서 먼저 생성한 픽셀의 정보를 활용해 주변 픽셀을 예측하는 방식이 유리할 수 있다는 내가 처음에 세운 가설과 부합하는 결과이다.

다만 이런 시각화만으로는 중앙 정보의 활용이 실제 성능 개선의 원인이었는지는 확인하기 어렵다. 따라서 Spiral-Out의 성능 개선이 구체적으로 어떤 픽셀에서 발생했는지 추가로 분석했다.

### 6.3. Foreground Frequency Analysis

앞선 분석에서 Spiral-Out이 중앙 이외의 영역에서 큰 이득을 얻는다는 사실을 확인했다. 그렇다면 이러한 이득은 검은색 배경을 더 잘 예측했기 때문일까, 아니면 숫자의 흰색 획을 더 잘 예측했기 때문일까?

먼저 Validation 이미지 5,000장의 평균을 구해 각 픽셀 위치에서 흰색이 등장하는 빈도를 계산했다.

![평균 MNIST 이미지와 NLL 개선량](https://raw.githubusercontent.com/songofluna/academic-notes/2f9478be3f2bff9858ea3369e1d7f969752fab06/assets/pixel-ordering-mnist/06-05-mean-and-gain.png)

*그림 6-4. 위치별 흰색 출현 빈도, Raster − Spiral-Out NLL, 그리고 두 값의 관계.*

이를 기준으로 784개의 픽셀 위치를 네 그룹으로 나누고, 각 그룹에서 Raster와 Spiral-Out의 NLL 차이를 계산했다.

| Foreground Frequency | Pixels | NLL Gain |
|---|---:|---:|
| 0–1% | 326 | +0.560 |
| 1–10% | 157 | +2.633 |
| 10–30% | 125 | +1.924 |
| 30% 이상 | 176 | −1.947 |

NLL Gain은 Raster의 NLL에서 Spiral-Out의 NLL을 뺀 값(nats/image)으로, 양수일수록 Spiral-Out의 성능이 좋다는 의미이다. 각 빈도 구간은 하한을 포함하고 상한을 제외한다(마지막 구간은 100% 포함).

Spiral-Out은 흰색이 자주 나타나는 위치보다 흰색이 가끔 나타나는 위치에서 더 큰 이득을 얻었다.

다만 이 결과만으로는 실제 흰색 픽셀과 검은색 픽셀 중 어느 쪽을 더 잘 예측했는지 알 수 없다. 따라서 실제 관측된 픽셀값을 기준으로 NLL 개선량을 다시 계산했다.

| Pixel Value | NLL Gain (nats/image) | Mean Gain (nats/pixel) |
|---|---:|---:|
| 0 (Background) | +0.811 | +0.00119 |
| 1 (Foreground) | +2.359 | +0.02278 |

전체 NLL 개선량의 약 74%가 실제 흰색 픽셀에서 발생했다. 즉, Spiral-Out의 성능 우위는 단순히 검은색 배경을 잘 예측한 결과만은 아니었다.

마지막으로 두 분석 기준을 결합했다.

| Foreground Frequency | Pixel = 0 | Pixel = 1 | Total Gain |
|---|---:|---:|---:|
| 0–1% | +0.149 | +0.410 | +0.560 |
| 1–10% | +1.508 | +1.125 | +2.633 |
| 10–30% | +1.893 | +0.031 | +1.924 |
| 30% 이상 | −2.740 | +0.793 | −1.947 |

![출현 빈도와 실제 픽셀값에 따른 NLL Gain](https://raw.githubusercontent.com/songofluna/academic-notes/2f9478be3f2bff9858ea3369e1d7f969752fab06/assets/pixel-ordering-mnist/06-06-frequency-gain.png)

*그림 6-5. 위치별 출현 빈도와 실제 픽셀값에 따른 NLL Gain (nats/image).*

특히 흰색 출현 빈도가 1% 미만인 위치에서는 실제 흰색 픽셀 하나당 평균 NLL 개선량이 약 0.972 nats로 나타났다. 이러한 관측은 드물지만, Spiral-Out이 평소 흰색이 잘 나타나지 않는 위치에서 숫자의 획을 예측하는 데 상대적으로 유리했음을 보여준다. 또한 출현 빈도가 1–30%인 위치에서는 검은색 픽셀의 예측 개선도 전체 성능에 상당히 기여했다.

반면 출현 빈도가 30% 이상인 위치에서는 실제 검은색 픽셀에 대한 손해가 흰색 픽셀에서의 이득보다 컸다.

이는 중앙에서 먼저 생성한 정보를 활용해 주변 픽셀을 예측하는 것이 유리할 수 있다는 최초의 가설과 부합한다.

그러나 지금까지의 분석은 성능 차이가 어디에서 발생하는지를 보여줄 뿐, 중앙 정보의 활용이 실제 성능 개선의 원인인지는 설명하지 못한다.

그렇다면 MNIST의 숫자가 중앙에 집중되어 있지 않더라도 Spiral-Out은 여전히 좋은 성능을 보일까?

## 7. Shifted MNIST

### 7.1. Motivation

지금까지의 실험 결과는 중앙에서 먼저 생성한 정보를 활용해 주변 픽셀을 예측하는 것이 유리할 수 있다는 최초의 가설과 부합했다.

그러나 실제로 MNIST의 흰 픽셀이 중앙에 집중된 특성이 Spiral-Out의 성능 우위에 기여했는지는 확인하지 못했다.

따라서 숫자의 위치를 무작위로 이동시켜 중앙 집중 특성을 약화시키고, 이러한 데이터에서도 Spiral-Out이 Raster보다 좋은 성능을 보이는지 확인하고자 했다.

### 7.2. Experimental Setup

각 이미지를 수직 및 수평 방향으로 최대 6픽셀씩 무작위로 평행이동했다. 이동량은 이미지마다 한 번씩 결정한 뒤 학습 과정에서 고정했다.

처음에는 이동 범위를 일괄적으로 설정했다. 아래 그림은 이 초기 평행이동 실험의 평균 이미지이다. 숫자의 위치를 이동시키면 흰색 픽셀의 분포가 넓게 퍼지는 모습을 확인할 수 있다.

![초기 평행이동 실험의 평균 이미지](https://raw.githubusercontent.com/songofluna/academic-notes/2f9478be3f2bff9858ea3369e1d7f969752fab06/assets/pixel-ordering-mnist/07-01-initial-shift-illustration.png)

*그림 7-1. 초기 평행이동 실험(최대 ±6픽셀, Validation 획 손실 2.67%). 최종 성능 비교에는 획이 잘리지 않도록 수정한 데이터를 사용함.*

이 과정에서 일부 숫자의 획이 이미지 밖으로 잘리는 문제가 발생했다. 따라서 각 이미지의 숫자 획이 보존되는 범위 내에서 이동량을 선택하도록 수정했다.

| Configuration | Value |
|---|---:|
| Image Size | 28×28 |
| Maximum Shift | ±6 pixels |
| Mean Absolute Vertical Shift | 2.517 pixels |
| Mean Absolute Horizontal Shift | 2.975 pixels |
| Shifted Images | 99.08% |
| Foreground Pixel Loss | 0.00% |

이동 관련 통계는 최종 방식으로 이동시킨 Validation 데이터를 기준으로 계산했다. 숫자마다 허용되는 이동 범위는 다르다.

기존 실험과 동일한 7-layer 모델 및 학습 조건(10 epochs, seed 42, Best Validation NLL)을 사용해 Raster와 Spiral-Out을 각각 새롭게 학습했다.

### 7.3. Experimental Results

| Dataset | Raster | Spiral-Out | Raster − Spiral-Out |
|---|---:|---:|---:|
| Original MNIST | 75.141 | 71.664 | +3.477 |
| Shifted MNIST | 76.354 | 77.346 | −0.992 |

*Test NLL (nats/image). 차이는 표에 표시된 소수점 셋째 자리 수치로 계산했다.*

![생성 순서의 성능 역전](https://raw.githubusercontent.com/songofluna/academic-notes/2f9478be3f2bff9858ea3369e1d7f969752fab06/assets/pixel-ordering-mnist/07-02-ordering-reversal.png)

*그림 7-2. dataset에 따른 생성 순서별 성능 차이.*

흥미롭게도 숫자의 위치를 무작위로 이동시키자 Spiral-Out의 성능 우위가 사라졌을 뿐만 아니라 Raster가 더 낮은 NLL을 기록했다.

Raster의 NLL은 1.213 증가한 반면, Spiral-Out의 NLL은 5.682 증가했다. 즉, 숫자의 위치 변화에 따라 두 생성 순서의 상대적인 성능 차이가 4.469 nats/image만큼 변화했다.

이는 MNIST의 숫자 획이 중앙에 집중되어 있다는 특성이 Spiral-Out의 성능 우위에 기여했을 가능성을 보여준다.

다만 숫자의 위치를 이동시키는 과정에서 이미지 경계와 mask 구조의 관계도 달라지므로, 중앙 집중 특성만의 효과를 분리한 결과라고 보기는 어렵다.

## 8. Conclusion

PixelCNN을 공부하면서 왜 이미지의 왼쪽 위부터 픽셀을 생성하는지에 대한 의문이 생겼다. 특히 MNIST처럼 숫자의 획이 중앙에 집중된 데이터에서는 중앙부터 생성하는 것이 더 유리할 수 있다고 생각했다.

실제로 3-layer 및 7-layer 모델에서 Spiral-Out은 Raster보다 낮은 NLL을 기록했다. 픽셀별 NLL을 분석한 결과, Spiral-Out은 일부 영역에서 손해를 보았지만 다른 영역에서 더 큰 이득을 얻었다. 특히 평소 흰색이 드물게 나타나는 위치에서 실제 숫자의 획을 예측하는 데 상대적으로 유리했다.

이후 숫자의 형태를 보존하면서 위치를 무작위로 이동시킨 Shifted MNIST에서는 오히려 Raster가 더 좋은 성능을 보였다.

이러한 결과는 제한된 receptive field를 가진 autoregressive 모델에서 유리한 생성 순서가 데이터의 공간적 특성에 따라 달라질 수 있음을 보여준다.

### Limitations & Future Work

이번 실험에는 다음과 같은 한계가 있다.

- MNIST와 이를 변형한 dataset에서만 실험했으므로 다른 이미지 dataset으로 결과를 일반화하기는 어렵다.
- 7-layer 모델과 Shifted MNIST 실험은 하나의 random seed에서만 진행했다.
- 중앙 픽셀이 실제로 이후 픽셀의 예측에 얼마나 유용한 정보를 제공했는지는 직접 측정하지 않았다.


## References

- Jain, A., Abbeel, P., & Pathak, D. (2020). [Locally Masked Convolution for Autoregressive Models](https://proceedings.mlr.press/v124/jain20b.html). UAI, PMLR 124. [Code](https://github.com/ajayjain/lmconv).
- van den Oord, A., Kalchbrenner, N., & Kavukcuoglu, K. (2016). Pixel Recurrent Neural Networks. ICML, PMLR 48.

