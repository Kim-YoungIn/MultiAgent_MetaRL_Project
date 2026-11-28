# 강화학습 팀 프로젝트 통합 연구 분석

작성 기준: 2026년 11월 28일

대상: [memory-MARL](https://github.com/kevinkai1220/memory-MARL), [MultiAgent_MetaRL_Project](https://github.com/Kim-YoungIn/MultiAgent_MetaRL_Project), 초기 프로포절 및 과제 가이드라인.

이 문서는 대화에서 수행한 세 차례의 분석(최초 통합안, 해석 편향 재검토, 초기 프로포절 대비 변화 분석)을 축약하지 않고 순서대로 수록한다. 중복되는 분석도 각각의 논리와 맥락을 보존하기 위해 유지한다. 최초 통합안은 확정안이 아니며, 제2부에서 해당 통합안의 편향을 검토하고 대안을 제시한다. 원래 답변의 그래프와 도식은 표 및 Mermaid로 변환하였다. R3 성능표의 두 수치는 원자료 재확인 결과에 따라 정정하였으며, 해당 위치에 정정 내용을 명시하였다.

---

# 제1부. 최초 통합 연구 방향

두 프로젝트를 하나로 연결하기 위해 동일한 알고리즘이나 동일한 실험 환경을 사용한 연구처럼 구성할 필요는 없다. 오히려 하나의 연구 질문을 서로 다른 수준의 환경에서 분석하고, 독립적으로 발견한 성공 조건과 실패 원인을 연결하는 것이 적절하다.

두 프로젝트에서 공통적으로 발견한 현상은 메타러닝이 경험을 통해 빠르게 적응하는 능력을 학습할 수 있지만, 학습 과정에서 형성된 기존 행동 패턴이 새로운 환경에서의 탐색과 경험 활용을 오히려 방해할 수도 있다는 것이다.

특히 두 프로젝트 모두 다음과 같은 결과에 도달했다.

- 충분한 정보를 얻는 것과 그 정보를 행동에 활용하는 것은 서로 다른 문제다.
- 메타러닝으로 형성된 사전지식은 적응을 가속할 수도, 잘못된 행동에 대한 고착을 유발할 수도 있다.
- 학습 환경에서 높은 성능을 보이는 것이 새로운 환경에서의 빠른 적응을 보장하지 않는다.
- 행동의 절대적 정체성보다 행동 사이의 관계와 환경의 구조를 학습하도록 유도하는 것이 일반화에 유리할 가능성이 있다.

이러한 공통점을 중심으로 연구를 통합하는 것을 제안한다.

## 1. 통합 연구 주제

제안 연구 제목:

> When Does Meta-Reinforcement Learning Improve Exploration and Fast Adaptation?
>
> An Empirical Study of Experience Utilization and Structural Generalization in Repeated Games

메타 강화학습은 언제 탐색과 빠른 적응을 개선하는가? 반복 게임에서의 경험 활용과 구조적 일반화에 대한 실증적 연구.

통합 연구 질문은 다음과 같다.

> Under what conditions does meta-reinforcement learning improve exploration and fast adaptation to unseen environments, and what prevents learned agents from effectively utilizing newly acquired experience?

메타 강화학습은 어떤 조건에서 새로운 환경에 대한 탐색과 빠른 적응을 개선하며, 학습된 에이전트가 새롭게 획득한 경험을 효과적으로 활용하지 못하게 하는 요인은 무엇인가?

초기 프로포절의 연구 질문을 유지하면서, 실제 실험을 통해 발견한 경험 활용과 일반화의 문제까지 포함한 것이다.

### 초기 프로포절과의 관계

초기 프로포절은 다양한 멀티에이전트 게임에 대한 메타러닝이 새로운 규칙과 상대에 대한 빠른 적응을 가능하게 하는지를 연구하려 했다. 두 가지 초기 가설은 다음과 같았다.

| 초기 가설 | 실제 연구를 통한 발전 |
|---|---|
| H1. 규칙 및 상대 정책의 다양성이 적응 능력을 향상시킨다. | 다양성의 효과는 학습 예산, 환경 구조, 학습 분포와 평가 분포의 관계에 의존한다. |
| H2. 단순한 학습 과제의 수보다 재사용 가능한 상호작용 패턴이 중요하다. | 경험 활용, 행동 간 관계, 대칭성, 정보의 신뢰도와 의사결정 가치에 대한 연구로 발전했다. |

프로포절에서도 초기 가설과 실험 방법을 실험 결과에 따라 수정할 수 있도록 명시했다. 따라서 동료의 연구가 단일 에이전트 환경으로 발전하고, 사용자의 연구가 보다 구조화된 멀티에이전트 환경으로 발전한 것은 자연스럽게 설명할 수 있다. (초기 프로포절, §1–5.)

또한 [과제 가이드라인](https://github.com/Kim-YoungIn/MultiAgent_MetaRL_Project/blob/master/docs/course/project_guideline.txt)은 새로운 알고리즘의 발명이나 최고 성능 달성보다 엄밀한 과학적 방법론을 강조하며, 기존 알고리즘이 성공하거나 실패하는 조건을 분석하는 실증적 연구(Empirical Analysis)를 명시적으로 권장한다.

따라서 최종 연구의 성격은 새로운 메타 강화학습 알고리즘의 제안보다는 메타 강화학습의 탐색 및 적응 메커니즘에 관한 실증적 분석으로 정하는 것이 좋다.

## 2. 두 프로젝트의 역할

| 구분 | [memory-MARL](https://github.com/kevinkai1220/memory-MARL) | [MultiAgent_MetaRL_Project](https://github.com/Kim-YoungIn/MultiAgent_MetaRL_Project) |
|---|---|---|
| 연구 환경 | 단일 에이전트의 숨겨진 행동 콤보 | 다양한 2인 반복 게임 |
| 핵심 불확실성 | 보상을 발생시키는 행동 조합 | 게임 규칙, 상대 유형 및 상대 정책 |
| 주요 관심사 | 경험의 저장, 선택 및 활용 | 정보 획득, 탐색 전략 및 적응 |
| 기본 모델 | Recurrent PPO | Recurrent PPO, DRQN |
| 주요 확장 | Explicit Memory, Hypernetwork, Relative Scoring | Auxiliary Prediction, Equivariant DRQN |
| 핵심 실험 방법 | 강제 발견, 메모리 차단 및 교체 | Oracle, Feedback Masking, Restored Evaluation |
| 일반화 실패 | 학습된 행동 조합에 고착 | 학습된 규칙 및 상대 반응에 과도하게 의존 |
| 개선 방향 | 행동 관계에 기반한 메모리 활용 | 환경 구조 및 행동 대칭성을 반영한 학습 |
| 연구상 역할 | 적응의 내부 메커니즘 분석 | 적응이 성립하는 환경적·전략적 조건 분석 |

단일 에이전트 연구를 멀티에이전트 연구의 축소판으로만 취급하는 것은 적절하지 않다. 단일 에이전트 환경에서는 상대의 학습이나 전략적 상호작용이 개입하지 않으므로, 메타러닝을 통해 형성된 경험 활용 능력 자체를 더 명확하게 분석할 수 있다.

반면 멀티에이전트 환경에서는 경험을 활용하는 능력뿐 아니라, 어떤 경험을 획득해야 하는지, 그 경험이 이후에도 유효한지, 상대의 변화에 어떻게 대응해야 하는지가 중요해진다.

두 연구는 빠른 적응을 구성하는 서로 다른 문제를 분석한다는 점에서 상호보완적이다.

## 3. 두 연구를 연결하는 이론적 프레임워크

메타 강화학습에서의 적응 과정을 세 가지 기능으로 분해한다.

```mermaid
flowchart TD
    A["Meta-Training: 다양한 과제로부터 사전지식 학습"] --> B["Unseen Task: 새로운 규칙 또는 상대와 상호작용"]
    B --> C["1. Information Acquisition: 어떤 행동으로 정보를 얻을 것인가?"]
    C --> D["2. Experience Representation: 어떤 경험을 기억하고 해석할 것인가?"]
    D --> E["3. Experience Utilization: 획득한 경험을 어떻게 행동에 반영할 것인가?"]
    E --> F[Fast Adaptation]
    E -. 새로운 경험 .-> C
```

적응은 일회성 순차 과정이 아니라 새로운 행동이 다시 경험을 생성하는 순환 과정이다.

### 공통 수학적 정의

두 환경 모두 숨겨진 과제 변수 $\theta$가 존재하는 부분 관측 환경으로 표현할 수 있다.

$$\theta\sim p_{\mathrm{task}}(\theta)$$

$$h_t=(a_1,o_1,r_1,\ldots,a_{t-1},o_{t-1},r_{t-1})$$

$$a_t\sim\pi_\phi(a_t\mid h_t)$$

메타러닝의 목적은 여러 과제에 걸쳐 학습한 파라미터 $\phi$를 사용하여, 새로운 과제에서 제한된 상호작용만으로 높은 누적 보상을 얻는 것이다.

$$\phi^*=\arg\max_\phi\mathbb E_{\theta,\tau\sim\pi_\phi}\left[\sum_{t=1}^{T}r_t\right]$$

| 변수 | 단일 에이전트 환경 | 멀티에이전트 환경 |
|---|---|---|
| $\theta$ | 숨겨진 콤보 규칙 | 게임 규칙 및 상대 유형 |
| $a_t$ | 자신의 행동 | 자신의 행동 |
| $o_t$ | 관측 가능한 환경 정보 | 상대 행동 등 공개 정보 |
| $r_t$ | 자신의 보상 | 자신의 보상 |
| $h_t$ | 행동과 보상 이력 | 양측 행동과 자신의 보상 이력 |

온라인으로 학습하는 상대는 추가적인 내부 상태를 갖기 때문에, 해당 환경에서는 고정된 $\theta$에 대한 추론만으로 모든 동역학을 설명할 수 없다는 차이가 있다.

중요한 것은 메타러닝을 통한 누적 보상의 증가만으로는 위 세 가지 기능 중 무엇이 개선되었는지 판단할 수 없다는 것이다. 두 프로젝트는 각각 다른 방식의 통제 실험을 통해 이를 분리하고 있다.

## 4. 실제 연구 결과의 연결

전체 연구를 다섯 가지 발견을 중심으로 재구성할 수 있다. 실험을 수행한 시간순서나 저장소별 구분보다 연구 질문이 발전하는 논리적 순서를 따르는 것이다.

### Finding 1. 메타러닝은 빠른 적응을 가능하게 하지만, 탐색 능력의 향상을 보장하지 않는다.

#### 단일 에이전트 연구

동일한 Batch 1, 1,000-trial 학습 조건에서 첫 성공 경험을 저장하고 활용하는 Explicit Memory 모델을 비교했다.

| 모델 | 25–60턴 성공 횟수 (최대 18회) | 12턴 이내 최초 발견률 |
|---|---:|---:|
| GRU | 6.65 | 73.6% |
| Memory + Concat | 6.87 | 76.0% |
| Memory + Hypernetwork | 16.19 | 71.6% |

3개 학습 시드의 validation 결과다.

Hypernetwork는 최초 발견률을 개선하지 않았지만, 발견한 콤보를 재사용하는 능력을 크게 개선했다.

즉, 관측된 적응 성능의 향상은 주로 exploration이 아닌 exploitation의 개선에서 비롯되었다.

충분히 학습한 GRU 역시 후반 평균 17.77회 성공하여 거의 상한에 도달했다. 따라서 명시적 메모리의 이점은 최종 성능보다는 제한된 학습 예산에서의 경험 활용 능력에 있다.

[단일 에이전트 연구 보고서](https://github.com/kevinkai1220/memory-MARL/blob/main/docs/single-agent-combo-world.md)

#### 멀티에이전트 연구

초기의 Teacher–Student 구조를 사용한 실험에서도 메타러닝의 효과를 단순한 평균 수익으로 판단하는 데 문제가 있었다.

| 96턴 평가 | 평가 패널 1 | 평가 패널 2 |
|---|---:|---:|
| Teacher − Student 평균 수익 | +0.446 | +0.428 |
| 중앙값 | −0.144 | −0.142 |
| 승률 | 40.1% | 40.6% |
| Teacher − UCB 평균 수익 | −0.176 | −0.094 |

평균적으로는 성능이 증가했지만, 대부분의 게임에서는 오히려 성능이 낮았다. 특정 reciprocity 계열 게임에서의 높은 수익이 전체 평균을 높였다.

또한 상대 에이전트의 수익도 함께 증가했으므로, 성능 향상이 정보 획득에 의한 것인지 상대를 유리한 상호작용으로 유도한 결과인지 분리할 필요가 있었다.

[초기 15개 연구 종합 분석](https://github.com/Kim-YoungIn/MultiAgent_MetaRL_Project/blob/master/docs/PRIOR_FINDINGS.md)

#### 통합 해석

두 연구 모두 처음에는 메타러닝이 적응 성능을 향상시키는지를 평가했으나, 결과적으로 적응 성능과 탐색 능력을 분리해야 한다는 결론에 도달했다.

이는 이후 연구에서 서로 다른 통제 방법을 개발하게 된 공통의 동기가 된다.

### Finding 2. 정보 획득과 경험 활용은 독립적인 적응의 병목이다.

이 부분이 두 프로젝트를 연결하는 가장 중요한 방법론적 성과다.

#### 멀티에이전트 연구: 정보 획득 자체의 가치

초기 게임에 대한 Oracle 분석 결과는 다음과 같다.

| 탐색의 필요성 | 게임 쌍 수 | 비율 |
|---|---:|---:|
| 첫 번째 보상을 관측하는 것이 유리 | 62/96 | 64.58% |
| 정보를 얻기 위해 첫 행동을 실제로 변경해야 함 | 6/96 | 6.25% |

대부분의 게임에서는 즉각적인 보상을 최대화하는 행동으로도 충분한 정보를 얻을 수 있었다. 이러한 환경에서는 별도의 탐색 전략을 학습할 유인이 작다.

이를 통제하기 위해 R0, R1, R3 환경을 구성했다.

```mermaid
flowchart LR
    subgraph R0["R0 — Passive Information"]
        A[안전 행동] --> B[정보 획득] --> C[최적 행동]
    end
    subgraph R1["R1 — Active Exploration"]
        D[비용 있는 탐색] --> E[정보 획득] --> F[최적 행동]
    end
    subgraph R3["R3 — Adaptive Exploration"]
        G[초기 탐색] -->|관측 0| H[탐색 A]
        G -->|관측 1| I[탐색 B]
        H --> J[최적 행동]
        I --> J
    end
```

R0에서는 별도의 탐색 행동이 필요하지 않다. R1에서는 즉각적인 보상을 희생하는 탐색이 필요하다. R3에서는 앞선 관측 결과에 따라 다음 탐색 행동을 조정해야 한다.

이는 단순히 정보를 얻는 것과 능동적으로 정보를 찾아내는 것을 구분하는 연구 설계다.

#### 단일 에이전트 연구: 정보 획득 이후의 문제

동료의 연구에서는 반대로 정보 획득 문제를 직접 제거했다.

새로운 콤보에 대해 10턴에 올바른 행동을 강제로 실행하여, 성공 경험을 제공한 뒤 에이전트의 행동을 관찰했다.

| Unseen 규칙 강제 발견 실험 | 결과 |
|---|---:|
| 올바른 성공 기억 선택률 | 100% |
| 이후 정답 완료 행동 확률 | 0.35% |
| 학습된 대체 완료 행동 확률 | 99.49% |

16,000 trials 학습, Leave-one-rule-out, 6개 규칙 × 3개 시드.

G Hypernetwork는 정답 경험을 읽고도 학습 과정에서 익힌 다른 행동을 선택했다. 예를 들어 AB를 학습에서 제외했을 때, 모델은 AB의 성공을 직접 경험하고 이를 메모리에 저장했음에도 A 다음에 C를 반복적으로 선택했다.

정보가 없어서 적응하지 못하는 것이 아니라, 획득한 정보를 정책이 적절하게 활용하지 못하는 경우다.

[Unseen 일반화 실패 진단](https://github.com/kevinkai1220/memory-MARL/blob/main/docs/unseen-diagnosis.md)

#### 통합 해석

멀티에이전트 연구에서는 정보 획득의 필요성과 가치를 통제했고, 단일 에이전트 연구에서는 정보 획득에 성공한 이후의 경험 활용 능력을 통제했다.

따라서 빠른 적응을 위해서는 적어도 두 가지 조건이 만족되어야 한다.

$$\underbrace{\text{Useful Experience Acquisition}}_{\text{탐색}}+\underbrace{\text{Effective Experience Utilization}}_{\text{활용}}$$

둘 중 하나의 개선만으로는 빠른 적응이 보장되지 않는다.

### Finding 3. 학습된 사전지식은 적응을 돕는 동시에 방해할 수 있다.

이 발견은 두 프로젝트의 일반화 실패를 하나의 현상으로 연결한다.

#### 단일 에이전트: 학습된 행동 조합에 대한 고착

Seen 규칙에서 높은 성능을 보였던 G Hypernetwork는 Unseen 규칙에서 크게 실패했다.

| 새로운 콤보에 대한 발견률 | 결과 |
|---|---:|
| GRU | 89.6% |
| G Hypernetwork | 11.46% |
| G Hypernetwork — 발견 전 Memory OFF | 58.68% |

동일한 G 모델에서 최초 성공 이전의 메모리 입력을 차단하는 것만으로 발견률이 증가했다.

기존 경험을 읽는 것이 새로운 행동의 탐색 범위를 좁혔다. 학습된 사전지식이 탐색의 효율을 높이는 것이 아니라, 잘못된 후보에 대한 확신을 높인 것이다.

또한 즉시 보상 편향 실험에서는 높은 일회성 보상(+5)과 반복 가능한 낮은 보상(+2.5)을 함께 제공했다.

| 모델 | 정상 기억 선택 | 성공 기억 직접 제공 |
|---|---:|---:|
| G Hypernetwork | 9.63 | 52.34 |
| W4 | 8.15 | 55.97 |
| Relative | 7.57 | 29.48 |
| 최적 참조 정책 | 60.00 | 60.00 |

정상 조건에서 모델은 일회성 보상 기록을 선택했다. 같은 경험 이력에서 읽는 기록만 변경하자 G와 W4의 성능이 크게 회복됐다.

이는 경험을 획득하는 능력과 별개로, 어떤 경험이 미래 의사결정에 유용한지를 판단하는 과정 역시 중요함을 보여준다.

[즉시 보상 편향 실험](https://github.com/kevinkai1220/memory-MARL/blob/main/docs/immediate-reward-bias.md)

#### 멀티에이전트: 학습된 상대 반응에 대한 고착

고정 상대에 대해 학습한 모델은 학습하는 상대나 노이즈가 존재하는 환경에서 성능이 크게 하락했다.

| R3 관측 오염률 0.6 조건 | 수익 |
|---|---:|
| PBVI 달성 가능 하한 | 12.00 |
| Prior-only | 4.80 |
| Online-trained DRQN aux_yr | 0.27 |

DRQN 수치는 Exp 3A, PBVI 하한은 Exp 5A의 후속 정보 가치 분석에서 가져왔다.

정보의 신뢰도가 크게 감소한 상황에서도, 정보를 적절하게 활용할 경우 달성 가능한 수익은 여전히 높았다.

그럼에도 학습된 에이전트는 피드백을 전혀 사용하지 않는 Prior-only 정책보다 낮은 성능을 보였다.

따라서 정보의 가치가 사라진 것이 아니라 학습된 정책이 변화된 정보의 신뢰도를 적절하게 반영하지 못했다는 해석이 가능하다.

[Exp 1–4 종합 결과](https://github.com/Kim-YoungIn/MultiAgent_MetaRL_Project/blob/master/handoff/reports/INTERIM_SYNTHESIS_EXP1_TO_4.md) · [Exp 5A 후속 진단](https://github.com/Kim-YoungIn/MultiAgent_MetaRL_Project/blob/master/handoff/reports/20261128_THREE_AGENT_ROUNDTABLE.md)

#### 통합 해석: Negative Transfer

```mermaid
flowchart TD
    subgraph Positive[Positive Transfer]
        A[학습된 사전지식] --> B[유용한 행동 후보에 집중] --> C[빠른 적응]
    end
    subgraph Negative[Negative Transfer]
        D[학습된 사전지식] --> E[새로운 경험을 과소평가] --> F[잘못된 행동에 고착]
    end
```

메타러닝은 새로운 환경에 대한 모든 가능성을 처음부터 탐색하는 비용을 줄이기 위해 기존 경험으로부터 귀납적 편향(Inductive Bias)을 형성한다.

그 편향이 새로운 환경과 일치하면 적응이 가속된다. 반대로 새로운 환경에 부합하지 않으면 사전지식이 강할수록 잘못된 행동을 수정하기 어려워질 수 있다.

단, 두 연구에서 이러한 실패가 완전히 동일한 내부 메커니즘에 의해 발생했다는 것까지 입증된 것은 아니다. 단일 에이전트에서는 행동 조합에 대한 고착이 직접 확인되었고, 멀티에이전트에서는 상대 모델과 피드백에 대한 과도한 확신이 주요 설명으로 지지된다.

### Finding 4. 적절한 표현 구조는 새로운 환경에 대한 일반화를 개선할 수 있다.

두 연구에서 독립적으로 도출된 개선 방향 중 가장 강하게 연결되는 부분이다.

#### 단일 에이전트: Action-Relative Representation

기존 Hypernetwork에서 AB가 제외되면, A를 C와 연결하는 학습 패턴에 지나치게 의존했다.

하지만 행동의 절대적인 정체성보다 메모리에 기록된 행동과 현재 행동 후보 사이의 관계를 사용하는 구조라면, 기억 속 행동을 새로운 상황에 적용하기 쉬워질 수 있다.

#### 멀티에이전트: Permutation Equivariance

동일한 전략적 관계를 갖는 게임이라도 행동의 이름이나 배열이 달라지면 일반적인 One-Hot 기반 모델은 이를 다른 문제로 인식할 수 있다.

Equivariant DRQN은 행동 순서를 바꾸었을 때 정책의 출력도 대응하는 방식으로 바뀌도록 구조적으로 설계되었다.

```mermaid
flowchart LR
    subgraph O[Original Task]
        A[A] --> B[B] --> C[C] --> A
    end
    subgraph P[Permuted Task]
        X[C] --> Y[A] --> Z[B] --> X
    end
    O -->|Rename| P
```

행동의 이름은 달라져도 행동 간 순환 우위 관계는 동일하다. 관계를 학습한 정책은 이러한 변환에 대응할 수 있다.

일반적으로 행동 순열 $g$에 대한 equivariance는 다음과 같이 표현된다.

$$\pi_\phi(g(a)\mid g(h))=\pi_\phi(a\mid h)$$

이러한 성질은 새로운 행동 배열에 대한 적응을 처음부터 다시 학습할 필요성을 줄인다.

#### 두 연구의 결과

| Single-agent: Unseen 콤보 강제 발견 후 성공 횟수 (6,400-trial 중간 체크포인트) | 결과 |
|---|---:|
| Concat | 0.39 |
| Action-Relative | 5.66 |

| Multi-agent: Equivariant DRQN의 성능 개선 | One-Hot DRQN 대비 Welfare 차이 |
|---|---:|
| In-distribution | +12.63 |
| Unseen Permutation | +13.61 |
| Unseen Parameters | +12.68 |

두 표는 서로 다른 환경과 지표를 사용하므로 수치의 직접 비교는 불가능하다.

멀티에이전트 연구에서는 학습에서 제외한 다섯 번째 게임 계열에서도 Equivariant 모델이 UCB를 상대할 때 Welfare 30.71을 기록했다. UCB끼리의 대결보다 8.02 높았다.

단일 에이전트에서도 Relative 구조는 새로운 완료 행동을 기억에 따라 선택하는 능력을 개선하는 중간 결과를 보였다.

다만 단일 에이전트의 결과는 진행 중인 체크포인트 결과이고, 멀티에이전트 실험은 Equivariant 모델과 One-Hot 모델 사이의 recurrent state 용량 차이가 완전히 통제되지 않았다. 따라서 현시점에서는 행동 대칭성 및 관계적 표현을 반영한 아키텍처의 효과가 유망하다고 주장할 수 있으나, 대칭성 자체가 성능 향상의 유일한 원인이라고 확정할 수는 없다.

[Memory-MARL 후속 연구](https://github.com/kevinkai1220/memory-MARL/blob/main/docs/follow-ups.md) · [Multi-Agent Exp 3B 분석](https://github.com/Kim-YoungIn/MultiAgent_MetaRL_Project/blob/master/handoff/reports/INTERIM_SYNTHESIS_EXP1_TO_4.md)

### Finding 5. 빠른 적응을 위해서는 의사결정에 유용한 정보를 학습해야 한다.

앞선 연구 결과를 한 단계 더 확장하면, 단순히 환경 정보를 많이 학습하거나 기억하는 것이 아니라 미래의 의사결정에 유용한 정보를 학습하는 것이 중요하다는 문제에 도달한다.

#### 멀티에이전트의 Auxiliary Learning

능동적 탐색이 필요한 R3 환경에서 다음과 같은 결과를 얻었다.

| R3 — Adaptive Exploration | 24턴 누적 수익 (5개 학습 시드) |
|---|---:|
| Exact Bayes-Optimal | 17.575 |
| DRQN + Opponent/Reward Prediction | 17.52 |
| Structure-informed Model | 17.50 |
| Vanilla DRQN | 12.93 |
| Recurrent PPO | 4.7998 |
| Masked DRQN | 15.175 |

Recurrent PPO는 DRQN과 학습 예산이 일치하지 않으므로 알고리즘 간 확정적인 우열 비교에서는 제외해야 한다.

> 정정: 최초 답변의 그래프에는 Recurrent PPO 12.72, Masked DRQN 2.345로 기재되어 있었으나, [원자료 methods.csv](https://github.com/Kim-YoungIn/MultiAgent_MetaRL_Project/blob/master/results/core_v3_sealed/tables/methods.csv)의 R3 `total_mean`을 재확인하여 각각 4.7998, 15.175로 정정했다. 2.345는 DRQN aux_yr와 Masked DRQN의 성능 차이이며 절대 수익이 아니다. 원래 PPO 값 역시 성능표 해석 오류였다.

상대 행동과 보상을 예측하도록 학습한 DRQN은 최적 성능의 약 99.7%에 도달했다. 이는 공개된 관측 정보에 대한 보조 예측 학습이 능동적인 탐색과 적응에 도움을 줄 수 있음을 보여준다.

그러나 더 복잡한 22-action Multi-Barrier 환경에서는 모든 신경망 모델이 초기 안전 보상 수준에 고착됐다.

같은 예산으로 수집된 학습 데이터에서 구조를 알고 있는 모델 기반 계획기가 높은 성능을 달성했다는 후속 결과도 있었다. 따라서 이러한 실패를 단순히 탐색 데이터 부족으로만 설명할 수 없다.

#### 단일 에이전트의 Memory 및 Auxiliary Learning

동료의 연구에서도 TD 기반 메모리 저장, Contrastive Learning, Q-value 및 Advantage 예측을 추가했지만 일관된 정책 개선이 나타나지 않았다.

성공 경험을 보존하고 해당 규칙을 표현에서 식별할 수 있게 만드는 것이 실제 정책의 성능 개선으로 반드시 이어지지는 않았다.

이것은 멀티에이전트 연구에서 관찰한 보조 학습의 한계와 연결된다.

#### 통합 해석

빠른 적응을 위해서는 단순한 정보량(Information Gain)보다는 획득한 정보가 이후 의사결정에 얼마나 유용한지(Value of Information)가 중요하다.

이를 다음과 같이 개념화할 수 있다.

$$\mathrm{VoI}=V_{\mathrm{informed}}-V_{\mathrm{uninformed}}$$

메타러닝이 환경에 관한 정보를 효과적으로 표현한다고 하더라도 그 정보를 잘못 선택하거나, 행동 정책이 이를 활용하지 못한다면 실제 적응에는 도움이 되지 않는다.

## 5. 기존 가설의 재구성

초기 프로포절의 가설을 그대로 유지하기보다는 현재까지의 연구를 설명할 수 있는 형태로 발전시키는 것이 좋다.

| 가설 | 통합 연구에서의 내용 | 현재 증거 |
|---|---|---|
| H1. Conditional Exploration | 메타러닝의 탐색 이점은 환경에서 능동적 정보 획득이 얼마나 필요한지에 의존한다. | 지지 |
| H2. Experience Utilization | 새로운 경험을 획득하거나 기억하는 것만으로는 빠른 적응이 보장되지 않는다. | 강하게 지지 |
| H3. Negative Transfer | 학습된 행동 및 환경에 대한 편향이 새로운 과제에 적응하는 것을 방해할 수 있다. | 지지 |
| H4. Structural Generalization | 행동의 관계와 대칭성을 반영한 표현 구조가 새로운 과제로의 일반화를 개선한다. | 유망하나 추가 통제 필요 |
| H5. Task Diversity | 다양한 과제에 대한 학습은 재사용 가능한 구조와 충분한 학습 경험이 확보되었을 때 일반화에 기여한다. | 조건부 지지, 완전한 검증 미완료 |

이 가설들은 최종 연구를 해석하기 위한 정리된 명제다. 실험 이전에 모두 사전등록한 가설처럼 보고해서는 안 된다.

초기 H1과 H2로부터 연구를 시작했고, 실험 결과에 따라 보다 구체적인 질문을 형성하고 검증했다고 설명하면 된다.

## 6. 최종 연구 스토리

연구의 서사를 다음과 같은 순서로 구성하는 것을 권장한다.

```mermaid
flowchart TD
    A["1. Can agents learn to adapt? 여러 환경에서의 학습으로 새로운 과제에 빠르게 적응할 수 있는가?"] --> B["2. What actually improves? 적응 성능의 향상이 탐색 능력 향상과 동일하지 않음을 발견"]
    B --> C["Single-Agent Study: Experience Utilization — 정보를 기억하고 행동에 활용하는 과정의 성공과 실패"]
    B --> D["Multi-Agent Study: Information Acquisition — 능동적 탐색과 상대 변화에 대한 적응"]
    C --> E["3. Why does adaptation fail? 학습된 경험과 행동 편향이 새로운 정보의 탐색 및 활용을 방해"]
    D --> E
    E --> F["4. What enables generalization? 행동 간 관계, 대칭성, 의사결정에 유용한 예측 등 구조적 귀납 편향 조사"]
    F --> G["5. Conditional Fast Adaptation: 정보 구조, 경험 활용 능력, 학습된 표현과 새로운 과제 사이의 관계에 의존"]
```

이렇게 구성하면 두 사람이 각각 실험한 결과를 나열하는 것이 아니라, 동일한 문제에 대해 두 가지 분석 경로를 사용한 하나의 연구가 된다.

## 7. 최종 보고서 구성

저장소의 과제 일정에 따르면 최종 보고서는 NeurIPS 형식 5페이지이고, 발표 영상은 5분이다. 현재 두 프로젝트에 포함된 실험을 모두 본문에서 설명하는 것은 현실적으로 어렵다.

따라서 실험의 수보다 각 실험이 연구 질문에 기여하는 바를 기준으로 선별해야 한다.

### 7.1 보고서 목차

| Section | 분량 | 주요 내용 |
|---|---:|---|
| Abstract | 0.2p | 연구 질문, 두 가지 실험 환경, 핵심 발견 |
| 1. Introduction | 0.6p | 빠른 적응, 탐색과 활용의 구분, 연구 동기 |
| 2. Experimental Framework | 0.7p | 공통 문제 정의, 두 환경, 비교 모델과 평가 방법 |
| 3. Exploration and Experience Utilization | 1.1p | R0/R1/R3, Seen 콤보, 메모리 활용, Oracle |
| 4. Generalization Failures | 1.0p | Unseen 콤보 강제 발견, 행동 고착, 상대 변화 및 노이즈 |
| 5. Structural Inductive Bias | 0.8p | Relative와 Equivariant, 구조적 일반화 |
| 6. Discussion and Conclusion | 0.6p | 결과 종합, 초기 가설 재검토, 한계 |
| 합계 | 5.0p | |

참고문헌이 5페이지 제한에 포함되는지에 따라 본문 분량을 추가 조정해야 한다.

### 7.2 실험 선별

| 실험 | 중요도 | 보고서에서의 역할 |
|---|---|---|
| Single-agent GRU vs Hypernetwork | 핵심 | 경험 활용 능력의 향상 |
| Single-agent Unseen 강제 발견 | 핵심 | 정보 획득과 활용의 분리 |
| Single-agent Memory ON/OFF 및 Swap | 핵심 | 일반화 실패에 대한 직접적인 진단 |
| Single-agent Immediate Reward Bias | 보조 | 경험 선택 과정의 실패 |
| Single-agent Relative | 핵심 후보 | 구조적 일반화 개선 |
| Multi-agent 초기 Oracle 분석 | 핵심 | 능동적 탐색의 필요성 |
| Multi-agent Exp 1 | 핵심 | 정보 구조와 메타 탐색의 성공 |
| Multi-agent Exp 2A/3A/5A | 핵심 | 상대 변화, 정보 신뢰도 및 일반화 실패 |
| Multi-agent Exp 2B | 보조 | 경쟁과 협력에서의 환경별 차이 |
| Multi-agent Exp 3B | 핵심 | 관계적 표현 및 대칭성 |
| Multi-agent Exp 4/4B | 보조 | 표현, 계획, 다단계 탐색의 한계 |
| 기타 초기 및 보조손실 실험 | 부록 | 재현성 및 연구 발전 과정 |

Exp 4와 Exp 4B는 독립적인 연구 주제로 발전할 만큼 내용이 많지만, 현재 통합 연구에서는 주요 서사를 분산시킬 수 있다. 의사결정에 유용한 정보가 존재하더라도 복잡한 환경에서는 이를 활용하지 못할 수 있다는 보조 증거로 사용하는 정도가 적절하다.

## 8. 발표 구성

5분 발표라면 두 사람의 프로젝트를 각각 2분씩 소개하기보다는 하나의 연구 질문을 따라 발표하는 편이 낫다.

| 시간 | 발표 내용 | 설명 |
|---|---|---|
| 0:00–0:35 | Motivation & Research Question | 메타러닝은 무엇을 학습하여 빠르게 적응하는가? |
| 0:35–1:15 | Two Experimental Environments | 단일 에이전트 콤보와 멀티에이전트 반복 게임 |
| 1:15–2:05 | What Meta-Learning Improves | 능동적 탐색의 필요성과 경험 활용의 개선 |
| 2:05–3:15 | Why Generalization Fails | 강제 발견 실험, 기억 고착, 변화된 상대와 노이즈 |
| 3:15–4:20 | Structural Generalization | Relative Memory와 Equivariant DRQN |
| 4:20–5:00 | Conclusion & Limitations | 빠른 적응의 조건과 메타러닝의 한계 |

발표에서 가장 인상적인 결과는 최적 성능을 달성한 모델의 수익이 아니라, 새로운 규칙을 직접 경험하고 올바른 기억을 읽었는데도 모델이 이전에 학습한 오답을 선택한다는 결과다.

이를 멀티에이전트 환경에서 관측된 과도한 확신 및 적응 실패와 연결하고, 두 연구가 독립적으로 관계적 표현 구조에 도달했다는 점을 마지막에 제시하면 연구의 흐름이 명확해진다.

## 9. 추가적인 연결 실험 제안

현재 연구 결과만으로도 통합 보고서를 작성할 수 있다. 다만 두 프로젝트를 더 강하게 연결하고 싶다면 새로운 복잡한 환경을 만드는 것보다 기존 실험에 공통된 분석 방법을 적용하는 것이 효과적이다.

### 9.1 경험의 의사결정 가치와 실제 활용 능력 분리

멀티에이전트 연구의 핵심 평가 방법을 단일 에이전트 환경에도 적용한다.

특정 시점까지 에이전트가 획득한 경험을 $h_K$라고 하자.

$$V^*(h_K)=\max_\pi\mathbb E\left[\sum_{t=K+1}^{T}r_t\mid h_K\right]$$

$$G_{\mathrm{utilization}}=V^*(h_K)-V^\pi(h_K)$$

여기서 $V^*(h_K)$는 해당 경험으로 달성할 수 있는 최적 기대 수익이고, $V^\pi(h_K)$는 실제 학습된 정책의 후속 수익이다.

단일 에이전트 콤보 환경은 숨겨진 규칙의 수가 작기 때문에, 관측 이력으로부터 가능한 규칙 집합과 최적 후속 행동을 계산하는 것이 비교적 용이하다.

공통 평가 지표 개념도에 해당하는 가상의 수치 예시(실제 실험 결과가 아님):

| 환경 | 획득한 정보의 최적 활용 가치 | 실제 정책의 성능 | Gap |
|---|---:|---:|---:|
| Seen | 90 | 70 | 20 |
| Unseen | 90 | 20 | 70 |

이 지표를 사용하면 두 환경에서 공통적으로 다음을 분석할 수 있다.

- 정보 자체가 부족해서 적응하지 못했는가?
- 충분한 정보를 얻고도 적응하지 못했는가?
- 메타러닝은 정보 획득과 정보 활용 중 무엇을 더 많이 개선했는가?

현재 두 연구의 지표는 서로 다르기 때문에 이것이 가장 직접적인 방법론적 연결이 될 수 있다.

### 9.2 Action-Relative와 Equivariant의 공통 가설 검증

두 연구에서 행동의 상대적 관계를 표현하도록 유도했을 때 일반화 성능이 개선되었다는 공통 가설을 설정한다.

| 통제 항목 | Single-agent | Multi-agent |
|---|---|---|
| 일반적인 표현 | Concat / Hypernetwork | One-Hot DRQN |
| 관계적 표현 | Action-Relative | Equivariant DRQN |
| 학습 기반 대조 | Permutation Augmentation | Permutation Augmentation |
| 일반화 테스트 | 제외된 콤보 | 새로운 행동 배열, 파라미터, 게임 계열 |
| 핵심 측정 | 발견 후 재사용률, 정답 행동 확률 | 적응 수익, feedback-conditioning 효과 |

각 연구에서 관계적 표현이 왜 유리한지를 분석하고, 단순히 학습 데이터를 증강하거나 모델의 용량을 키우는 것과 구분할 수 있다면 최종 결론의 설득력이 크게 높아진다.

### 9.3 추가 연구의 우선순위

| 우선순위 | 작업 | 이유 |
|---|---|---|
| 1 | Exp 3B 용량 및 Feedback 통제 | 통합 연구의 핵심 개선 방향에 대한 인과적 근거 강화 |
| 2 | Relative 최종 체크포인트 검증 | 단일 에이전트 일반화 개선의 지속성 확인 |
| 3 | Single-agent Oracle Continuation Gap | 두 연구에 공통된 적응 분해 방법 적용 |
| 4 | 공통 Permutation Augmentation 대조 | 구조적 귀납 편향과 학습 데이터 효과 구분 |
| 5 | 새로운 환경 및 아키텍처 개발 | 현 단계에서는 필요성이 낮음 |

이 중 1번과 2번은 각 저장소의 기존 연구 계획과도 부합한다.

## 10. 통합 Abstract 초안

Meta-reinforcement learning aims to enable agents to rapidly adapt to unfamiliar tasks by learning from previous experiences across diverse environments. However, improved adaptation performance does not necessarily imply improved exploration. We investigate the conditions under which meta-learning improves exploration and fast adaptation through two complementary experimental settings: single-agent hidden-combination tasks and multi-agent repeated games.

In the single-agent setting, we examine how agents acquire, retain, and utilize experience. Explicit memory conditioning improves the reuse of successful experiences in familiar tasks but can hinder both exploration and adaptation to unseen rules, even when correct experiences are explicitly provided. In the multi-agent setting, we use oracle-based analyses and controlled information structures to distinguish active exploration from passive information acquisition. While meta-learned policies achieve near-optimal performance in certain environments, their advantages diminish or reverse under changes in opponents and observation reliability.

Across both settings, we find that acquiring useful information is insufficient unless agents can translate it into appropriate actions. Our results further suggest that representations incorporating structural relationships between actions can improve generalization beyond the training distribution. These findings characterize the benefits and limitations of meta-learning as a mechanism for fast adaptation rather than assuming its universal superiority over conventional reinforcement learning.

## 11. 최종 판단

두 프로젝트의 연결 방식은 크게 세 가지가 가능하다.

| 연결 방식 | 장점 | 한계 |
|---|---|---|
| 탐색과 활용의 분리 | 초기 연구 질문과 직접 연결되며 양측의 통제 실험을 모두 설명 | 공통 평가 지표가 아직 부족 |
| 메타러닝의 일반화 실패 분석 | 강력한 부정적 결과와 직접적인 실패 진단을 활용 가능 | 탐색이 실제로 성공한 조건이 상대적으로 약화됨 |
| 구조적 귀납 편향을 통한 일반화 | 두 프로젝트의 개선 방향을 직접 연결 | Relative의 최종 검증 및 Equivariance 통제가 미완료 |

이 중 탐색과 활용의 분리를 전체 연구의 중심 프레임워크로 삼고, 일반화 실패를 주요 발견으로, 구조적 귀납 편향을 그에 대한 개선 방향으로 배치하는 것이 가장 적절하다.

전체 연구의 결론은 다음 세 문장으로 압축할 수 있다.

> Meta-learning can accelerate adaptation by transferring previously learned knowledge to new tasks.
>
> However, this knowledge can also interfere with the acquisition and utilization of new experience when the environment differs from the training distribution.
>
> Effective fast adaptation therefore depends not only on what agents have learned, but also on how they acquire, represent, and utilize new information.

### 검토 범위 및 주의사항

이번 통합안은 2026년 11월 28일 기준 두 GitHub 저장소의 연구 보고서, 실험 설계 명세, 중간 종합 분석, 초기 프로포절 및 프로젝트 가이드라인을 참조하여 작성했다. 저장소의 코드를 직접 변경하거나 실험을 재실행하지는 않았다.

별도의 `Evaluation_Plan.pdf`는 본문을 확인하지 못했으므로 세부 평가 배점은 반영하지 않았다. 또한 Exp 4B는 오류 수정 이후 재검증이 필요하며, Relative와 Exp 3B의 일부 일반화 주장은 아직 최종 검증이 완료되지 않았다.

두 연구를 동일한 알고리즘의 공동 검증으로 표현하지 않고, 동일한 연구 질문에 대한 상호보완적인 독립 실험으로 구성하는 것은 이번 통합안에서 제안한 주요 편집 방향이다.

---

# 제2부. 사용자 측 프로젝트에 대한 해석 편향 재검토

질문: 내쪽 프로젝트 해석에 편향된것은 아닌가?

그렇다. 앞선 통합안은 두 프로젝트의 결과를 모두 반영했지만, 연구 질문의 설정, 결과의 중요도 판단, 후속 실험의 선정에서 사용자 측 프로젝트의 해석 체계에 편향되어 있다.

특히 `MultiAgent_MetaRL_Project`에서 확립한 탐색과 활용의 분리, Value of Information, 구조적 일반화라는 분석 틀을 중심으로 `memory-MARL`의 결과를 재해석했다. 두 연구에서 독립적으로 출발하여 공통된 결론을 도출했다기보다는, 사용자 측 연구의 문제의식을 확장하여 동료 측 연구를 편입한 측면이 있다.

## 1. 구체적인 편향

| 항목 | 앞선 통합안의 문제 |
|---|---|
| 연구 질문 | 사용자 측 연구의 핵심 질문을 유지하고 동료 측 연구 질문을 하위 문제로 배치했다. |
| 연구 방법 | Oracle과 정보 가치 분석을 중심적인 방법론으로 취급했다. |
| 연구 결과 | 동료 측의 메모리 연구를 주로 exploitation의 문제로 축소했다. |
| 일반화 실패 | 서로 다른 실패 메커니즘을 Negative Transfer라는 개념으로 다소 성급하게 통합했다. |
| 개선 방향 | Relative Memory를 Equivariant DRQN과 연결하는 과정에서 양측 아키텍처의 목적 차이를 충분히 고려하지 않았다. |
| 후속 연구 | 동료 측 환경에 사용자 측의 Oracle 분석을 적용할 것을 제안했지만, 반대 방향의 방법론적 적용은 충분히 고려하지 않았다. |

다만 편향은 분량이나 수치의 인용 횟수보다 해석의 방향에서 더 크게 나타난다.

## 2. 두 프로젝트를 독립적으로 다시 평가

### A. Memory-MARL

이 프로젝트의 독자적인 연구 질문은 다음에 가깝다.

> 강화학습 에이전트는 어떻게 과거의 경험을 선택하고 기억하며, 이를 새로운 의사결정에 효과적으로 활용할 수 있는가?

실제 연구 과정은 단순히 exploitation의 개선을 넘어선다.

- 충분한 학습과 최적화를 통해 기존 recurrent PPO의 성능 한계를 재평가했다.
- 명시적 메모리가 제한된 학습 예산에서 경험 재사용을 가속한다는 것을 확인했다.
- 경험의 저장, 조회, 정책 반영이 서로 다른 문제임을 실험적으로 분리했다.
- 새로운 규칙에서는 정확한 경험을 제공하더라도 학습된 행동 패턴이 이를 압도할 수 있음을 발견했다.
- 높은 즉시 보상을 기록하는 것과 장기적으로 가치 있는 경험을 기록하는 것이 다르다는 것을 확인했다.
- 새로운 경험을 행동으로 변환하는 구조 자체의 개선을 시도하고 있다.

이 연구에서 특히 가치 있는 부분은 학습된 에이전트가 왜 실패하는지를 내부 메커니즘 수준에서 분석했다는 것이다.

강제 발견과 고정 이력에서의 메모리 교체 실험은 상당히 직접적인 진단이다. 경험의 부족, 저장 실패, 조회 실패, 정책의 활용 실패를 각각 구분할 수 있기 때문이다.

따라서 이 프로젝트를 단순히 경험 활용에 관한 연구로 분류하기보다는 **경험 기반 적응 메커니즘에 관한 연구**로 보는 것이 정확하다.

[Memory-MARL 전체 연구 보고서](https://github.com/kevinkai1220/memory-MARL/blob/main/docs/single-agent-combo-world.md)

### B. MultiAgent_MetaRL_Project

사용자 측 프로젝트의 독자적인 연구 질문은 다음에 가깝다.

> 다양한 환경에서 학습된 에이전트는 새로운 게임에서 의사결정에 필요한 정보를 스스로 획득하는 전략을 학습할 수 있으며, 그러한 전략은 어떤 조건에서 일반화되는가?

연구의 주요 발전 과정은 다음과 같다.

- 일반적인 반복 게임에서 메타러닝의 탐색 이점이 제한적이라는 것을 발견했다.
- 정보 획득과 능동적인 탐색의 필요성을 구분했다.
- 능동적 탐색의 가치가 보장된 환경을 구성하고 통제 실험을 진행했다.
- 상대의 학습 및 정보 신뢰도 변화에 따른 성능 저하를 확인했다.
- 행동 대칭성을 반영한 아키텍처를 통해 구조적 일반화를 개선했다.
- 환경의 복잡성과 보조 학습 목표에 따른 탐색의 한계를 분석했다.

이 연구의 강점은 에이전트의 성공과 실패를 판단할 수 있는 환경적 기준을 엄밀하게 설정했다는 것이다.

특히 Oracle 분석은 학습된 에이전트가 실패했을 때, 애초에 탐색할 가치가 없는 환경인지 아니면 에이전트가 탐색 전략을 제대로 학습하지 못했는지를 구분할 수 있게 한다.

반면 실제 신경망 내부에서 어떠한 메커니즘 때문에 적응에 실패했는지에 대해서는 동료 측 연구만큼 직접적으로 확인하지 못한 부분도 있다.

[MultiAgent_MetaRL_Project 실험 종합 분석](https://github.com/Kim-YoungIn/MultiAgent_MetaRL_Project/blob/master/handoff/reports/INTERIM_SYNTHESIS_EXP1_TO_4.md)

## 3. 두 프로젝트의 상대적인 강점

| 연구 차원 | Memory-MARL | MultiAgent_MetaRL |
|---|---|---|
| 환경의 수학적 분석 | 제한된 환경에서 명확한 참조 정책 구성 | 정확한 Oracle과 정보 가치 분석 |
| 내부 메커니즘 분석 | 강제 발견, 메모리 교체 등 직접적인 개입 | Masking, 행동 분석, 표현 진단 |
| 탐색과 활용의 분리 | 성공 경험을 직접 제공하여 분리 | 획득한 정보의 최적 의사결정 가치를 계산하여 분리 |
| 아키텍처 분석 | 저장, 조회, 조건화, 행동 출력의 세부 구조 | 보조 학습, 순열 등변성, 구조적 모델 |
| 일반화 분석 | 제한된 규칙 공간에서 심층적인 분석 | 다양한 게임 계열과 상대에 대한 폭넓은 분석 |
| 멀티에이전트 특수성 | 직접 분석하지 않음 | 상대 학습, 협력, 경쟁, 비정상성 |
| 연구의 성격 | 심층적·기전적 | 포괄적·구조적 |

두 연구의 차이는 탐색과 활용이라는 대상의 차이뿐 아니라, 분석 수준의 차이이기도 하다.

동료 측은 환경의 복잡성을 줄이고 에이전트 내부를 분석했고, 사용자 측은 에이전트와 환경 사이의 관계를 보다 다양하게 구성하여 분석했다.

## 4. 보다 중립적인 통합 프레임워크

탐색과 활용의 분리보다 한 단계 상위에 있는 개념을 중심으로 두 연구를 연결할 수 있다.

바로 **학습을 통해 형성된 사전지식과 새로운 경험 사이의 관계**다.

메타러닝이 일반적인 강화학습과 구별되는 핵심은 여러 과제에서의 학습을 통해 이후 과제에서 경험을 더 효율적으로 활용할 수 있는 능력을 획득한다는 것이다.

그렇다면 근본적인 연구 질문은 다음과 같다.

> 과거의 학습은 새로운 환경에서 경험을 획득하고 활용하는 방식을 어떻게 변화시키며, 이러한 변화는 언제 적응을 가속하거나 방해하는가?

```mermaid
flowchart TD
    A["Learning across Tasks: 여러 환경에서의 사전 학습"] --> B["Learned Inductive Bias: 학습된 지식과 행동 편향"]
    B --> C["Memory-MARL: 경험의 선택과 기억, 경험을 행동으로 변환"]
    B --> D["Multi-Agent Meta-RL: 환경과의 상호작용, 전략적 정보 획득과 적응"]
    C --> E[Interaction with New Experience]
    D --> E
    E --> F[Accelerated Adaptation]
    E --> G[Impaired Adaptation]
```

이 프레임워크에서는 어느 한쪽의 연구 방법이 다른 쪽의 연구를 포괄하지 않는다. 두 프로젝트 모두 과거 학습과 새로운 경험의 상호작용을 분석하되, 서로 다른 측면에서 접근한다.

## 5. 공통된 발견을 다시 도출

### 발견 1. 적응 능력에는 여러 독립적인 병목이 존재한다.

동료 측에서는 경험의 저장과 조회에 성공해도 정책이 이를 활용하지 못하는 현상을 발견했다.

사용자 측에서는 정보의 가치가 존재하고 이를 얻을 수 있는 환경에서도 에이전트가 적절한 전략을 학습하지 못하는 현상을 발견했다.

공통점은 적응에 필요한 조건 중 일부를 만족하는 것만으로는 전체적인 적응 능력이 보장되지 않는다는 것이다.

### 발견 2. 학습된 지식이 새로운 경험보다 우선될 수 있다.

동료 측에서는 올바른 성공 경험보다 기존에 학습한 행동 조합이 우선되었다.

사용자 측에서는 새로운 상대와 변화된 관측 신뢰도에도 기존에 학습한 전략이 유지되면서 성능이 하락했다.

여기서 중요한 것은 단순한 분포 외 일반화(OOD Generalization) 실패가 아니다. 메타러닝은 원래 새로운 경험을 통해 적응하도록 설계되었는데도, 학습된 지식이 새로운 경험에 대한 반응을 억제한다는 것이다.

이는 두 연구가 공유하는 상당히 흥미로운 역설이다.

### 발견 3. 경험에 대한 학습과 경험을 사용하는 방법에 대한 학습은 다르다.

Memory-MARL에서 메모리와 보조 학습은 경험을 보존하거나 표현하는 능력을 개선했지만, 실제 의사결정 개선으로 항상 이어지지는 않았다.

MultiAgent_MetaRL에서도 보조 예측 목표가 특정 환경에서는 큰 성능 개선을 가져왔지만, 다른 환경에서는 효과가 제한되었다.

따라서 좋은 표현을 학습하는 것과 그 표현을 적절하게 사용하는 정책을 학습하는 것은 구분할 필요가 있다.

### 발견 4. 과제의 구체적 해답보다 재사용 가능한 구조를 학습하는 것이 중요하다.

동료 측의 Action-Relative 구조와 사용자 측의 Equivariant 구조는 이러한 문제에 대한 독립적인 접근으로 해석할 수 있다.

두 모델이 같은 방법을 사용한다는 의미는 아니다.

- Action-Relative는 기억에 포함된 행동과 현재 후보 행동의 관계를 이용하여 경험을 재사용하는 문제에 집중한다.
- Equivariant DRQN은 행동 이름의 변환에 대해 일관적인 정책을 형성하는 문제에 집중한다.

하지만 둘 모두 과제별로 구체적인 행동을 암기하는 것보다 여러 과제에 적용할 수 있는 관계적 구조를 학습하도록 유도한다는 공통점이 있다.

이는 초기 프로포절의 H2와도 직접 연결된다.

## 6. 연구 스토리의 대안 비교

| 중심 주제 | 장점 | 단점 |
|---|---|---|
| 탐색과 활용의 분리 | 실험 결과를 명확하게 분류할 수 있음 | 사용자 측의 분석 체계에 편향되기 쉬움 |
| 메모리와 경험 기반 적응 | 동료 측의 기전적 성과를 충분히 반영 | 멀티에이전트 환경의 전략적 특수성이 약해짐 |
| 사전지식과 새로운 경험의 상호작용 | 양측의 성공과 실패를 대등하게 설명 가능 | 공통 개념의 엄밀한 정의가 필요 |
| 관계적 구조와 일반화 | 양측의 개선 방향을 강하게 연결 | 아직 완료되지 않은 실험에 대한 의존도가 높음 |

세 번째 방향을 중심으로 구성하는 것이 가장 균형적이다.

## 7. 수정된 통합 연구 구성

수정된 연구 제목:

> Learning to Adapt: When Prior Experience Helps or Hinders Fast Adaptation
>
> An Empirical Study of Meta-Reinforcement Learning in Single- and Multi-Agent Environments

| Section | 내용 |
|---|---|
| 1. Learning to Adapt | 메타러닝의 목적과 초기 연구 질문 |
| 2. Two Complementary Experimental Settings | 단일 에이전트 및 멀티에이전트 연구의 독립적인 문제 설정 |
| 3. Benefits of Learned Experience | 메모리 기반 재사용의 가속과 능동적 탐색 전략의 학습 |
| 4. Failure to Adapt | 정확한 경험을 무시하는 현상과 새로운 환경에서의 전략적 고착 |
| 5. Diagnosing Adaptation Failures | 메모리 개입 실험과 Oracle 기반 분석의 상호보완적 적용 |
| 6. Learning Transferable Structure | Relative Memory, Equivariance, 보조 학습 및 일반화 |
| 7. Discussion | 적응을 가속하거나 방해하는 조건과 연구의 한계 |

이 구성에서는 양측의 긍정적 결과, 실패, 실패에 대한 진단, 개선 시도가 각각 대응한다.

## 8. 최종적으로 강조해야 할 연구 성과

두 프로젝트에서 공통적으로 메타러닝의 성능 향상을 확인했다는 것이 가장 중요한 결과는 아니다.

오히려 다음의 연구 과정이 핵심이다.

1. 메타러닝을 통해 빠른 적응 능력을 학습하고자 했다.
2. 실제로 특정 조건에서는 적응 능력이 개선되었다.
3. 그러나 새로운 환경에서는 과거에 학습한 지식이 적응을 방해하기도 했다.
4. 양측은 서로 다른 통제 실험을 통해 이러한 실패가 발생하는 지점을 분석했다.
5. 두 연구 모두 구체적인 행동이나 해답을 학습하는 것보다 재사용 가능한 구조를 학습하는 방향으로 발전했다.

이는 초기 프로포절에서 제시한 두 번째 가설, 즉 단순한 학습 과제의 수보다 재사용 가능한 상호작용 패턴이 중요하다는 주장과도 자연스럽게 연결된다.

다만 현재 결과만으로 두 프로젝트의 실패 원인이 동일하다거나, 관계적 표현이 일반화 문제를 근본적으로 해결했다고 주장할 수는 없다. 두 연구의 공통 결론은 독립적인 증거에 기반한 종합적 해석이어야 한다.

앞선 통합안이 탐색과 활용을 구분하는 연구였다면, 수정된 통합안은 **메타러닝이 적응 능력을 형성하는 과정에서 무엇을 학습하며, 그렇게 학습된 것이 왜 새로운 경험의 활용을 돕거나 방해하는지를 연구하는 것**이다. 후자가 두 프로젝트의 독자적인 성과를 보다 충실하게 포괄한다.

---

# 제3부. 초기 프로포절과 각 프로젝트의 연구 방향 변화

질문: 프로포절과는 각각 어떻게 달라졌는가?

초기 프로포절과 비교하면, 두 프로젝트는 동일한 연구 질문에서 출발했지만 서로 다른 문제를 발견하면서 연구 방향이 분화되었다.

- Memory-MARL은 메타러닝을 통해 경험을 활용하는 능력이 어떻게 형성되는지에 대한 연구로 발전했다.
- MultiAgent_MetaRL_Project는 메타러닝이 어떤 환경에서 유효한 탐색 및 적응 전략을 형성할 수 있는지에 대한 연구로 발전했다.

## 1. 초기 프로포절

초기 프로포절의 핵심은 다양한 멀티에이전트 게임에서의 사전 학습이 새로운 규칙과 상대에 대한 빠른 적응을 가능하게 하는지 확인하는 것이었다.

| 구분 | 초기 계획 |
|---|---|
| 연구 목적 | 새로운 규칙과 상대에 대한 빠른 적응 |
| 연구 환경 | A/B/C 행동을 사용하는 2인 반복 게임 |
| 불확실성 | 게임 규칙과 상대 정책 |
| 관측 | 직전 양측 행동과 자신의 보상 |
| 학습 방법 | RL², Recurrent PPO |
| H1 | 규칙과 상대 정책의 다양성이 적응 능력을 개선한다. |
| H2 | 과제 수 자체보다 재사용 가능한 상호작용 패턴이 중요하다. |
| 통제 실험 | Feedforward, Memory-reset recurrent, 다양성 및 학습 예산 통제 |
| 평가 | 적응 곡선, Early AUC, 초기·후기 수익, 표본 효율성, Oracle regret |

초기 계획은 메타러닝의 효과와 그 효과를 결정하는 학습 환경의 특성을 조사하는 데 초점을 맞추고 있었다. 에이전트의 내부 아키텍처나 능동적 탐색의 필요성 자체는 아직 주요 연구 대상이 아니었다. (초기 프로포절, §1–5.)

## 2. Memory-MARL의 연구 방향 변화

### 연구 과정

```mermaid
flowchart TD
    A["초기 프로포절: Recurrent Meta-RL을 통한 새로운 규칙에 대한 적응"] --> B["환경 단순화: 상대 에이전트를 제거하고 숨겨진 행동 콤보를 갖는 단일 에이전트 환경 구성"]
    B --> C["메모리 아키텍처 연구: GRU의 경험 활용 능력과 Explicit Memory의 효과 비교"]
    C --> D["일반화 실패 발견: Seen 규칙에서의 높은 성능이 Unseen 규칙으로 전이되지 않음"]
    D --> E["실패 메커니즘 분석: 경험의 획득, 저장, 조회, 행동 반영을 개별적으로 조사"]
    E --> F["현재 연구 방향: 새로운 경험을 적절하게 선택하고 행동에 반영할 수 있는 일반화 가능한 구조 연구"]
```

### 무엇이 달라졌는가?

첫째, 연구 환경이 멀티에이전트에서 단일 에이전트로 변경되었다.

상대의 전략이나 학습에 따른 영향을 제거하고, 숨겨진 행동 조합을 발견하여 반복적으로 활용하는 환경을 구성했다. 그 결과 전략적 상호작용에 대한 연구는 제외되었지만, 경험 기반 적응 자체를 보다 세밀하게 분석할 수 있게 되었다.

둘째, 독립변수가 학습 환경의 다양성에서 에이전트의 내부 구조로 이동했다.

초기 프로포절에서는 어떤 환경들에서 학습하는지가 중요했다면, 현재 연구에서는 다음과 같은 문제가 중요해졌다.

- 어떤 경험을 저장해야 하는가?
- 언제 저장된 경험을 읽어야 하는가?
- 읽은 경험을 정책에 어떻게 반영해야 하는가?
- 기존에 학습한 행동 패턴을 새로운 경험으로 수정할 수 있는가?

셋째, 빠른 적응의 평가가 보다 세분화되었다.

단순한 누적 보상뿐 아니라 최초 발견률, 발견 시간, 성공 경험의 재사용률, 메모리 교체에 따른 행동 확률 변화 등을 평가하게 되었다.

넷째, 일반화 실패가 주요 연구 대상이 되었다.

초기에는 메모리 구조가 적응 능력을 얼마나 개선하는지를 조사했지만, 결과적으로 메모리 구조가 오히려 새로운 규칙의 탐색과 활용을 저해할 수 있다는 사실을 발견했다.

| 연구 차원 | 프로포절 | 현재 Memory-MARL |
|---|---|---|
| 핵심 대상 | 메타러닝 | 경험 기반 적응 메커니즘 |
| 환경 | 2인 반복 게임 | 단일 에이전트 콤보 |
| 주요 변수 | 학습 과제의 다양성 | 메모리 및 정책 아키텍처 |
| 학습 방법 | Recurrent PPO | Recurrent PPO 및 다양한 메모리 확장 |
| 일반화 대상 | 새로운 규칙과 상대 | 학습하지 않은 행동 조합 |
| 주요 질문 | 적응 능력을 학습할 수 있는가? | 학습된 에이전트는 왜 새로운 경험을 활용하지 못하는가? |

초기 목적을 유지하면서도 연구의 중심이 메타러닝의 효과에서 메타러닝을 가능하게 하는 내부 메커니즘으로 이동했다고 볼 수 있다.

[Memory-MARL 연구 보고서](https://github.com/kevinkai1220/memory-MARL/blob/main/docs/single-agent-combo-world.md) · [일반화 실패 진단](https://github.com/kevinkai1220/memory-MARL/blob/main/docs/unseen-diagnosis.md)

## 3. MultiAgent_MetaRL_Project의 연구 방향 변화

### 연구 과정

```mermaid
flowchart TD
    A["초기 프로포절: 다양한 게임과 상대에 대한 메타러닝이 빠른 적응을 개선하는지 검증"] --> B["다양성 및 전이 연구: 게임 규칙, 상대 정책, 행동 공간 및 학습 분포 변화에 대한 실험"]
    B --> C["Teacher–Student 연구: 메타러닝으로 학습한 탐색 전략이 이후 에이전트의 적응을 개선하는지 검증"]
    C --> D["초기 가설의 한계 발견: 평균과 중앙값의 괴리, UCB 대비 열세, 상대 유도 효과와 정보 획득의 혼재"]
    D --> E["실험 환경 재설계: Oracle을 통해 능동적 탐색의 필요성과 정보 가치를 사전에 검증"]
    E --> F["탐색의 성공 및 실패 조건 연구: 보조 예측, 상대 학습, 정보 신뢰도, 행동 대칭성, 다단계 탐색 분석"]
    F --> G["현재 연구 방향: 환경 구조와 학습 방법이 메타러닝의 탐색 및 적응 능력을 어떻게 결정하는지 연구"]
```

### 무엇이 달라졌는가?

첫째, 초기 연구 질문과 멀티에이전트 환경은 유지되었지만, 빠른 적응이라는 개념이 구체화되었다.

처음에는 새로운 환경에서 수익이 얼마나 빠르게 증가하는지를 주로 조사했다. 이후에는 다음과 같은 효과를 구분하게 되었다.

- 학습된 사전지식에 의한 Zero-shot 성능
- 상호작용을 통한 정보 획득
- 획득한 정보의 활용
- 상대의 행동이나 학습 상태를 변화시키는 전략적 효과

둘째, 환경의 다양성 자체보다 환경의 정보 구조가 중요해졌다.

다양한 게임에서 학습하더라도 대부분의 게임에서 보상 최대화 행동이 자연스럽게 충분한 정보를 제공한다면, 별도의 능동적인 탐색 전략을 학습할 유인이 부족하다는 것을 발견했다.

이에 따라 다양한 게임을 생성하고 평가하는 방식에서, 특정 탐색 능력을 요구하는 환경을 수학적으로 설계하고 검증하는 방식으로 연구 방법이 변화했다.

셋째, 학습 환경의 구성뿐만 아니라 학습 알고리즘과 표현 구조도 주요 연구 대상으로 편입되었다.

Recurrent PPO를 중심으로 시작했으나 이후 Teacher–Student, Bayesian Student, DRQN, Auxiliary Prediction, Equivariant DRQN 등을 조사했다.

넷째, 메타러닝의 보편적인 효과 검증에서 조건부 효과의 분석으로 이동했다.

능동적 탐색이 필요한 환경에서도 상대의 변화, 관측 신뢰도의 저하, 다단계 탐색의 복잡성 등에 따라 성능이 크게 달라졌다. 이에 따라 어떤 조건에서 메타러닝이 성공하거나 실패하는지가 주요 연구 대상이 되었다.

| 연구 차원 | 프로포절 | 현재 MultiAgent_MetaRL |
|---|---|---|
| 핵심 대상 | 빠른 적응을 위한 메타러닝 | 메타러닝의 탐색 및 적응 효과 |
| 환경 | 일반적인 2인 반복 게임 | 정보 구조를 통제한 반복 게임 및 다양한 전략적 환경 |
| 주요 변수 | 규칙 및 상대의 다양성 | 정보 가치, 신뢰도, 상대의 학습, 구조적 복잡성, 아키텍처 |
| 학습 방법 | Recurrent PPO | Teacher–Student, DRQN, 보조 학습, Equivariance |
| 일반화 대상 | 새로운 규칙과 상대 | 새로운 규칙, 상대, 행동 배열, 게임 계열, 동역학 |
| 주요 질문 | 다양한 환경에서 학습하면 적응이 빨라지는가? | 어떤 조건에서 메타러닝이 유효한 탐색 및 적응 전략을 학습하는가? |

초기 연구 질문은 비교적 잘 유지되었지만, 이를 검증하는 방법과 핵심 독립변수가 크게 변화했다.

[초기 연구 종합 분석](https://github.com/Kim-YoungIn/MultiAgent_MetaRL_Project/blob/master/docs/PRIOR_FINDINGS.md) · [현재 실험 설계](https://github.com/Kim-YoungIn/MultiAgent_MetaRL_Project/blob/master/docs/SPEC.md)

## 4. 초기 가설은 어떻게 되었는가?

### H1. Diversity in rules and opponent policies improves adaptation to held-out tasks.

규칙 및 상대 정책의 다양성이 새로운 과제에 대한 적응 능력을 향상시킨다는 가설이다.

| | Memory-MARL | MultiAgent_MetaRL |
|---|---|---|
| 직접적인 검증 여부 | 제한적 | 검증 수행 |
| 발견 | 특정 완료 행동에 편중된 학습 분포가 새로운 행동 조합의 활용을 방해 | 학습 과제의 수가 증가하더라도 적응 능력이 반드시 향상되지는 않음 |
| 주요 변수 | 학습된 행동 조합의 구성, 특정 관계에 대한 노출 | 과제 수, 계열 수, 학습 예산, 상대 분포 |
| 현재 상태 | 보다 다양한 조합을 학습시키는 후속 실험 진행 | 단순한 다양성 증가 가설은 지지되지 않으며 조건부 가설로 발전 |

사용자 측 연구에서는 고정 학습 예산에서 규칙 수를 8개에서 128개로 증가시켰을 때 오히려 메타 탐색의 상대적 성능이 하락했다.

동료 측 연구에서는 AB를 학습에서 제외하면 A 다음에 C를 선택하는 패턴에 고착되는 현상이 나타났다. 이는 단순히 과제가 몇 개인지보다 학습 과제들이 어떠한 관계를 포함하는지가 중요할 가능성을 보여준다.

다만 후자의 결과는 다양성의 효과에 대한 직접적인 통제 실험은 아니다.

### H2. Transfer depends on reusable interaction patterns, not merely on the number of training tasks.

전이 능력은 학습 과제의 수 자체보다 재사용 가능한 상호작용 패턴에 의존한다는 가설이다.

이 가설은 두 프로젝트에서 서로 다른 방식으로 발전했다.

| | Memory-MARL | MultiAgent_MetaRL |
|---|---|---|
| 재사용 대상 | 성공한 경험과 행동 조합 | 탐색 전략과 게임의 관계적 구조 |
| 발견된 문제 | 기억을 읽고도 기존 행동 패턴을 선택 | 학습한 전략이 새로운 상대 및 게임에서 부적합해짐 |
| 개선 방향 | Action-relative memory | Permutation-equivariant policy |
| 핵심 질문 | 새로운 경험을 기존 정책에 어떻게 적용하는가? | 학습된 전략을 새로운 게임 구조에 어떻게 전이하는가? |

H2는 초기 프로포절에서 두 연구의 현재 방향을 가장 잘 연결하는 가설이다. 다만 구조적 표현에 관한 후속 실험과 통제 실험이 진행 중이므로 완전히 입증되었다고 할 수는 없다.

## 5. 두 프로젝트는 얼마나 다른 방향으로 발전했는가?

```mermaid
flowchart TD
    A["Original Proposal: 다양한 과제를 학습하면 새로운 과제에 빠르게 적응할 수 있는가?"] --> B["Memory-MARL: 환경 단순화, 내부 메커니즘에 집중"]
    A --> C["MultiAgent Meta-RL: 환경 다양화 및 통제, 전략적 상호작용에 집중"]
    B --> D["메모리 아키텍처: 경험의 저장 및 활용"]
    C --> E["정보 구조 분석: 탐색의 필요성과 가치"]
    D --> F["정책의 경험 활용 실패: 학습된 행동에 대한 고착"]
    E --> G["탐색 및 적응의 실패: 학습된 전략의 일반화 한계"]
    F --> H["Generalizable Adaptation: 무엇을 학습해야 새로운 과제에 적응할 수 있는가?"]
    G --> H
```

두 연구의 방향 변화는 대칭적이다.

Memory-MARL은 환경의 복잡성을 줄이는 대신 에이전트 내부의 복잡성을 증가시켰다. MultiAgent_MetaRL은 환경의 전략적·정보적 구조를 세분화하면서 에이전트가 그러한 환경에 적응할 수 있는 조건을 분석했다.

| 비교 기준 | Memory-MARL | MultiAgent_MetaRL |
|---|---|---|
| 초기 연구 목적 유지 | 유지 | 유지 |
| 초기 연구 환경 유지 | 크게 변경 | 유지 및 확장 |
| 초기 학습 알고리즘 유지 | 대체로 유지 | 크게 확장 |
| 초기 독립변수 유지 | 크게 변경 | 부분적으로 유지 |
| 초기 H1과의 연관성 | 간접적 | 직접적 |
| 초기 H2와의 연관성 | 직접적인 후속 문제 | 직접적인 후속 문제 |
| 새롭게 형성된 연구 성격 | 기전적 분석 | 조건 및 구조 분석 |

## 6. 통합 연구에 대한 함의

프로포절과 비교했을 때 가장 중요한 공통 변화는 연구 질문이 다음과 같이 발전했다는 것이다.

| 단계 | 연구 질문 |
|---|---|
| 초기 | 여러 과제에서 학습하면 새로운 과제에 빠르게 적응할 수 있는가? |
| 중간 | 메타러닝은 구체적으로 어떠한 적응 능력을 향상시키는가? |
| 현재 | 학습된 적응 능력이 새로운 과제에서도 유효하려면 어떤 조건이 필요한가? |

초기에는 과제 분포의 다양성을 조절하여 메타러닝의 효과를 검증하려 했다. 하지만 두 프로젝트 모두 학습된 에이전트가 새로운 환경에서 기대한 방식으로 경험을 활용하지 않는 문제에 직면했다.

그 결과 동료는 경험을 활용하는 내부 메커니즘을, 사용자는 탐색과 적응이 이루어지는 환경적·전략적 조건을 연구하게 되었다.

따라서 통합 스토리는 처음부터 탐색과 메모리를 각각 연구할 계획이었다고 재구성하기보다, **초기 메타러닝 가설을 검증하는 과정에서 적응 실패라는 공통 문제를 발견했고, 이를 서로 다른 분석 수준에서 조사하게 되었다**고 설명하는 것이 실제 연구의 발전 과정에 더 충실하다.

이는 두 저장소에 기록된 연구 내용에 기반한 사후적 해석이며, 연구자들이 처음부터 이러한 역할 분담을 의도했는지까지 확인된 것은 아니다.

---

## 참조 자료

- 초기 프로포절: `RL_TeamProject_Proposal_metaRL_MA(1).docx`, 대화에 첨부된 문서.
- [과제 가이드라인](https://github.com/Kim-YoungIn/MultiAgent_MetaRL_Project/blob/master/docs/course/project_guideline.txt)
- [Memory-MARL: 전체 연구 보고서](https://github.com/kevinkai1220/memory-MARL/blob/main/docs/single-agent-combo-world.md)
- [Memory-MARL: Unseen 일반화 실패 진단](https://github.com/kevinkai1220/memory-MARL/blob/main/docs/unseen-diagnosis.md)
- [Memory-MARL: 즉시 보상 편향 진단](https://github.com/kevinkai1220/memory-MARL/blob/main/docs/immediate-reward-bias.md)
- [Memory-MARL: 후속 연구](https://github.com/kevinkai1220/memory-MARL/blob/main/docs/follow-ups.md)
- [MultiAgent_MetaRL: 초기 연구 종합](https://github.com/Kim-YoungIn/MultiAgent_MetaRL_Project/blob/master/docs/PRIOR_FINDINGS.md)
- [MultiAgent_MetaRL: 실험 설계 명세](https://github.com/Kim-YoungIn/MultiAgent_MetaRL_Project/blob/master/docs/SPEC.md)
- [MultiAgent_MetaRL: Exp 1–4 종합](https://github.com/Kim-YoungIn/MultiAgent_MetaRL_Project/blob/master/handoff/reports/INTERIM_SYNTHESIS_EXP1_TO_4.md)
- [MultiAgent_MetaRL: 2026-11-28 후속 진단](https://github.com/Kim-YoungIn/MultiAgent_MetaRL_Project/blob/master/handoff/reports/20261128_THREE_AGENT_ROUNDTABLE.md)
- [MultiAgent_MetaRL: Core 실험 원자료](https://github.com/Kim-YoungIn/MultiAgent_MetaRL_Project/blob/master/results/core_v3_sealed/tables/methods.csv)
