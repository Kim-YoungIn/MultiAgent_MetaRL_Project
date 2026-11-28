# 팀 통합 연구 브리핑 독립 검토 및 GitHub 재검증

- 작성일: 2026-11-29
- 검토 대상: `JOINT_TEAM_RESEARCH_BRIEFING.md` (첨부본, 90줄), 초기 `RL_TeamProject_Proposal_metaRL_MA(1).docx`, 기존 `MetaRL_Integrated_Research_Analysis.md`, 두 GitHub 저장소의 최신 접근 가능 기본 브랜치
- 목적: 두 프로젝트의 독자적인 연구 성과를 보존하면서 공통 연구 스토리, 실증적 연결, 초기 가설과의 연속성, 보고서 구성 및 남은 검증 사항을 평가한다.
- 범위: 직전 브리핑 전체 리뷰의 논점과 수치, 도식의 의미를 유지하고 GitHub 재검토 결과 및 필요한 정정을 추가했다. 기존 통합 분석 원문이나 브리핑 원문은 수정하지 않았다.

## 0. 검증 범위와 결과의 상태

### 0.1. GitHub 재확인

| 저장소 | 기본 브랜치 | 확인된 최신 커밋 | 커밋 시각(KST) | 상태 |
|---|---|---|---|---|
| [memory-MARL](https://github.com/kevinkai1220/memory-MARL) | main | [`5988067`](https://github.com/kevinkai1220/memory-MARL/commit/5988067bfb4c48e29a1908747aa8deaff9f5c356) | 11-28 20:24 | 직전 확인과 동일. Relative 후속 연구는 중간 결과 |
| [MultiAgent_MetaRL_Project](https://github.com/Kim-YoungIn/MultiAgent_MetaRL_Project) | master | [`89cf9c3`](https://github.com/Kim-YoungIn/MultiAgent_MetaRL_Project/commit/89cf9c37e9c2fa1e5cbdd621f35f2f8862996c9a) | 11-29 00:08 | 직전 확인과 동일. 16개 봉인 연구 및 108/108 테스트 통과 기록 |

사용자 측 저장소의 직전 주요 갱신 내역:

| 커밋 | 내용 |
|---|---|
| [`adc5d42`](https://github.com/Kim-YoungIn/MultiAgent_MetaRL_Project/commit/adc5d422e0810d06a64083566a12b93dec6145c5) | Exp 5A, Exp 4B, target fix 및 3-agent synthesis |
| [`eb2d741`](https://github.com/Kim-YoungIn/MultiAgent_MetaRL_Project/commit/eb2d741359397e5993efeb115985914d0f872a38) | Exp 5A-v2, Exp 3B 통제, 오류 수정 Exp 4B, Ordinal Games 및 U1/U2 |
| [`8266bae`](https://github.com/Kim-YoungIn/MultiAgent_MetaRL_Project/commit/8266baeff92baf8b4b37f0339bdff7d9c341e4e3) | P3/U4/R3 N=10, U2 matched/SARSA, Exp 3B N=10 및 D-031 |
| [`402d2eb`](https://github.com/Kim-YoungIn/MultiAgent_MetaRL_Project/commit/402d2eba499d83960e81cdef710d9664d10c06f8) | U3-A higher-order bilevel auxiliary discovery |
| [`89cf9c3`](https://github.com/Kim-YoungIn/MultiAgent_MetaRL_Project/commit/89cf9c37e9c2fa1e5cbdd621f35f2f8862996c9a) | Forensic Audit, U3-B second-order MAML, 통합 분석 문서 |

### 0.2. 브리핑과 저장소의 차이

브리핑은 17개 봉인 연구와 116/116 테스트 통과를 보고하고 `results/forced_bridge/`의 신규 결과를 제시한다. 그러나 재확인한 master 커밋의 전체 파일 트리(재귀 조회, 잘림 없음)에는 `forced_bridge`, `similarity_lambda` 및 `JOINT_TEAM_RESEARCH_BRIEFING.md`가 없다. 따라서 새 연구가 로컬에 존재하거나 아직 push되지 않았을 가능성은 있지만, 이번에 접근 가능한 GitHub 상태에서는 확인할 수 없다. 누락 자체가 결과가 틀렸다는 증거는 아니다.

| 증거 상태 | 의미 | 해당 항목 |
|---|---|---|
| 저장소 확인 | 해당 커밋의 원자료/연구 문서에서 확인한 보고 수치 | Forensic Audit A/B/C, R3 N=10, D-031, Exp 4B-P2, U3-B, Memory-MARL의 LOOR 및 memory swap |
| 저장소 중간 결과 | 기록은 존재하나 최종 평가가 완료되지 않은 연구 | Action-Relative 6,400-trial fast, W4 후속 검증, reward trap Relative 일부 시드 |
| 브리핑 보고값 | 첨부 문서에만 제시되었고 신규 코드 및 CSV를 이번 GitHub 조회에서 확인하지 못함 | Forced Oracle Probe, Forced HighEq, 독립 라벨, λ sweep, 17개 연구/116개 테스트 |
| 해석/가설 | 관측 결과를 설명하거나 향후 검증할 명제 | 학습 가능한 게이팅의 필요성, 특정 내부 표현의 인과 역할, 일반적인 구조적 귀납 편향의 최적성 |

여기서 저장소 확인은 실험 보고서와 결과 CSV 대조를 뜻한다. 모든 학습을 다시 수행하거나 테스트를 재실행한 것이 아니다. 특히 브리핑의 새 실험은 수치가 저장소에 공개되면 커밋을 고정하고 원자료 및 평가 코드와 대조해야 한다. 이후 본문에서도 이러한 구분을 유지한다.

### 0.3. 초기 프로포절의 실제 범위

초기 프로포절의 연구 질문은 다양한 멀티에이전트 게임에서의 메타 학습이 보지 못한 규칙과 상대에 대한 빠른 적응을 가능하게 하는지였다. 후보 환경은 A/B/C의 2인 반복 게임이며, 직전 양측 행동과 자신의 보상을 관측하지만 규칙과 상대 정책의 정체는 알 수 없도록 했다. RL²/Recurrent PPO를 초기 방법으로 제안했고, 과제 내 기억 유지와 과제 간 초기화, feedforward 및 memory-reset recurrent 대조를 계획했다.

- H1: Diversity in rules and opponent policies improves adaptation to held-out tasks.
- H2: Transfer depends on reusable interaction patterns, not merely on the number of training tasks.

두 가설 모두 실증 결과에 따라 수정할 수 있는 working hypotheses였다. 후보 환경이 이력에 의존하는 전략을 실제로 요구하는지 파일럿으로 검증하고, 그렇지 않다면 환경을 수정하겠다고 명시했다. 규칙 다양성과 상대 다양성을 분리하고 matched budget, held-out task, 여러 seed, ablation, early AUC, initial/late return, sample efficiency 및 가능한 경우 task-aware best-response regret를 사용하기로 했다.

따라서 연구 방향의 변화 자체는 프로포절 위반이 아니다. 다만 최초 질문과 현재 질문이 같다고 재구성하거나, 후속 발견을 사전에 설정한 가설로 표현해서는 안 된다.

---

## 1. 기존 통합안 대비 발전

기존 통합 분석보다 두 프로젝트 사이의 실험적 연결이 강화되었다. 특히 동료 측의 강제 발견(Forced Discovery) 방법론을 멀티에이전트 환경에 적용한 것은, 브리핑 보고가 원자료로 확인될 경우, 실질적인 연구 통합에 해당한다. 이전에는 유사한 결과들을 사후적으로 연결했다면 이번에는 한쪽에서 개발한 분석 방법을 다른 쪽에 적용했기 때문이다.

그러나 연구 결과를 연결하는 것과 양측 연구를 대등하게 해석하는 것은 별개의 문제다. 실험 결과로부터 결론을 도출하는 엄밀성에도 여전히 개선할 점이 있다.

| 연구 연결 | 이전 통합안 | 최신 브리핑 |
|---|---|---|
| 적응 실패 | 유사한 실패 현상의 비교 | 동일 체크포인트 개입 결과 비교 |
| 정보 획득과 활용 | 개념적 분리 | 양측 환경에서 강제 정보 획득 실험 |
| 관계적 표현 | 유망한 개선 방향 | 일반화 효과와 전략적 한계 분석 |
| 환경의 다양성 | 학습량과 환경 정합성 | 연속적인 게임 구조 변화에 따른 전이 분석 |
| 메타러닝 방법 | 순환 메모리 중심 | 명시적 메모리, 순환 메모리, 가중치 갱신 비교 |
| 프로젝트 관계 | 상호보완적인 독립 연구 | 방법론을 교차 적용한 공동 연구 |

가장 중요한 변화는 Forced Discovery와 Forced Oracle Probe의 연결이다. 이 실험은 기존 통합 분석에서 제안했던 방법론적 교류를 구현한 사례다. 단, 신규 실험의 원자료가 현재 저장소에 없다는 제약을 전제로 한다.

---

## 2. 새롭게 추가된 교차 실험의 의미

### 2.1. Forced Discovery와 Forced Oracle Probe

| 지표 | Memory-MARL — G Hypernetwork | MultiAgent_MetaRL — Recurrent PPO |
|---|---|---|
| 개입 | 10턴에 실제 성공 전이 강제 | 첫 4턴 Bayes-optimal 탐색 궤적 강제 |
| 정보 제공 성공 | 정확한 성공 기록 조회 100% | 탐색 이력의 외부 규칙 식별률 100% |
| 이후 행동 | 정답 완료 행동 확률 0.35% | 정답 공략률 0.0%, S 반복 100% |
| 근거 | 저장소 확인: 6 LOOR × 3 seed | 브리핑 보고값: 10 seed |

두 연구의 공통점은 환경에 대한 불확실성을 해소할 수 있는 경험을 제공했음에도 에이전트가 적절한 행동을 수행하지 않았다는 것이다. 다만 실패 원인까지 동일하다고 볼 수는 없다.

#### Memory-MARL: 정보의 저장과 조회 이후에 발생한 병목

16,000-trial G Hypernetwork의 여섯 leave-one-rule-out fold 및 공통 학습 시드 11·23·37에 대한 강제 발견에서, 1,152개 episode 모두 10턴에 실제 성공하고 11턴부터 60턴까지 그 기록을 선택했다. 기억에는 정답 starter와 completion의 one-hot 및 실제 보상이 있다.

| 10턴 성공 직후 G Hypernetwork | Seen | Unseen |
|---|---:|---:|
| 올바른 경험 선택·조회 | 100% | 100% |
| 11턴 정답 starter 확률 | 99.5% | 75.8% |
| 12턴 완료 상태에서 정답 completion 확률 | 99.8% | 4.41% |
| 발견 후 전체 완료 상태에서 정답 completion 확률 | 98.9% | 0.35% |
| 같은 starter의 대체 completion 확률 | 1.11% | 99.49% |
| 60턴까지 한 번이라도 재성공한 episode | 100% | 4.86% |

0.35%와 99.49%는 AB holdout만의 수치가 아니라 여섯 holdout과 세 시드의 집계값이다. AB를 제외한 모델이 A 다음에 C를 선택하는 것은 그 현상의 예시다. 이 점은 브리핑 L1의 표기에서 정정해야 한다. 또 이 수치는 완료 상태를 조건으로 한 정책 확률이지 모든 턴의 행동 빈도가 아니다.

이미 대체 completion을 시도해 일반 보상 0.1을 받은 뒤 같은 starter로 다시 시작한 20,245개 완료 기회에서도 대체 행동에 평균 99.85% 확률을 주었다. 다만 이 전이 수는 독립 학습 반복 수가 아니다.

고정 관측 query에서 기억의 reward 및 validity를 유지한 채 completion token만 교체한 추가 진단이 중요하다.

| 조건 | 원래 기억 속 completion 확률 | 교체 대상 확률 변화 | 정책 TV | 생성 head 벡터 L2 변화 |
|---|---:|---:|---:|---:|
| 모든 규칙 학습 | 63.8% | +27.9%p | 0.299 | 3.19 |
| 동일 holdout 모델의 두 완료 행동을 학습한 starter | 62.2% | +24.9%p | 0.252 | 3.31 |
| 동일 holdout 모델의 제외된 completion 기억 | 2.55% | −0.14%p | 0.018 | 2.26 |

마지막 조건에서는 18/18 seed×fold의 최고 확률 행동이 해당 starter의 유일한 학습 completion이었고 평균 확률은 96.8%였다. 기억을 바꾸어 head 파라미터가 변화했는데도 학습 completion과 제외 completion의 logit 격차는 유지되었다.

따라서 단순히 경험이 부족하거나, 저장하지 못하거나, 잘못된 기억을 조회했다고 설명하기 어렵다. 같은 모델 안에서 특정 starter에 대해서는 메모리 경로가 작동하므로 모델 전체의 메모리 경로가 무용하다는 설명도 맞지 않는다. starter–completion shortcut이라는 해석이 결과와 가장 잘 부합하지만, 정확히 어느 학습 단계에서 어느 모듈이 이를 형성했는지는 확인되지 않았다.

#### MultiAgent_MetaRL: 강제 탐색 이후에도 실패하는 정책

브리핑 §3에 따르면 R3의 `forced_oracle_probe_k4`는 규칙을 완벽하게 식별할 수 있는 4턴 이력을 주입했다.

- `rl2_ppo_691k`: 10개 시드에서 이후 5–24턴 정답 공략률 0.0%, 안전 행동 S 반복 100%, `post_k4_return` 변화 0.000.
- `drqn_vanilla`: 규칙 식별률 87.5% → 100.0%, 후반 공략률 75.0% → 77.0%, `post_k4_return` −0.08.
- `aux_yr`: 후반 공략률 97.5%라고 보고됨.

위 수치는 첨부 브리핑에서만 확인했다. 해석에서는 외부 분석자가 관측 이력으로 규칙을 식별할 수 있다는 사실과, 에이전트의 내부 상태가 실제 규칙을 표현한다는 사실을 구분해야 한다. PPO가 평소 방문하지 않았던 강제 탐색 이력은 분포 외 입력일 수도 있다.

```mermaid
flowchart TD
  A[정보가 포함된 경험 제공] --> B[정보의 내부 표현 및 기억]
  B --> C[표현에 기반한 정책 결정]
  C --> D[적절한 행동 수행]
  E[R3 강제 탐색] -. 외부 정보의 충분성 .-> A
  F[Memory-MARL 조회 진단] -. 저장 및 조회 확인 .-> B
  G[고정 query 기억 교체] -. 정책의 기억 의존성 .-> C
```

R3 결과는 정보 제공부터 적절한 행동까지의 전체 경로 어딘가에 실패가 남음을 보여주는 진단이다. Memory-MARL은 저장과 조회의 성공을 검증하고 기억을 교체함으로써 그 경로의 병목을 더 구체적으로 좁혔다. 보조 학습이 내부 표현을 개선했을 가능성은 있으나, 강제 probe 후 return 차이만으로 그 인과 경로를 확정할 수는 없다.

정확한 공통 및 개별 결론은 다음과 같다.

- 공통: 충분한 정보가 포함된 경험의 제공만으로 적응이 보장되지 않는다.
- Memory-MARL: 올바르게 조회된 기억도 학습된 행동 패턴을 수정하지 못할 수 있다.
- MultiAgent_MetaRL: 탐색 실패를 제거하는 개입만으로는 학습된 정책의 활용 능력을 회복할 수 없다(신규 원자료 검증 전 잠정).

이 구분은 동료 측 연구가 갖는 독자적인 기전 분석의 가치를 보존하는 데 중요하다.

### 2.2. Memory OFF와 Early-Mask

| Memory-MARL: 발견 전 read 개입 | ON | OFF |
|---|---:|---:|
| 첫 12턴 발견 전 정책 entropy (nat) | 0.488 | 0.786 |
| 완료 상태 정답 completion 확률 | 0.93% | 7.22% |
| 대체 completion 확률 | 96.62% | 82.96% |
| F12 | 2.69% | 18.84% |
| F60 | 11.46% | 58.68% |
| 정답 starter 확률 | 42.92% | 34.31% |

같은 unseen G 가중치 및 평가 난수에서 최초 성공을 관측하기 전 memory read만 바꾼 대조다. writer는 성공 이전에도 최고 raw reward의 경험을 보관한다. read OFF는 zero context를 제공하는 평가 개입이지 재학습한 정책이 아니다. 탐색 개선은 starter를 더 잘 고른 결과가 아니라 completion 고착의 완화와 일치한다. 실제 방문 상태 분포 차이도 행동 확률 비교에 포함된다.

| MultiAgent_MetaRL: 동일 체크포인트 개입 | 수익 변화 (개입−Full) | seed 일관성 | paired t-CI |
|---|---:|---|---|
| F1 Fixed, aux_yr, 초기 8턴 mask | −17.39 | 5/5 감소 | [−22.86, −11.92] |
| F1 Unseen SARSA, aux_yr, 초기 8턴 mask | −2.36 | 5/5 감소 | [−2.93, −1.78] |
| F3 Unseen SARSA, vanilla, 초기 8턴 mask | +13.64 | 5/5 증가 | [+6.84, +20.45] |
| F3 Unseen SARSA, vanilla, memory reset | −28.56 | 5/5 감소 | [−32.93, −24.20] |

F3 SARSA에서 vanilla 수익은 41.46 → 55.10으로 개선되었다. 그러나 메모리를 초기화하면 성능이 하락한다. F1에서는 초기 피드백이 유용하다는 반대 결과가 나타난다. F3의 aux_yr에서는 초기 mask의 평균 효과가 +6.28이지만 시드 t-CI는 0을 포함한다. 따라서 vanilla의 명확한 결과를 모든 모델에 확대하면 안 된다. 브리핑에 제시된 aux_yr 중앙값 개선은 평균 효과와 구분해야 한다.

두 프로젝트에서 가장 설득력 있게 연결되는 결과 중 하나다. 동일 모델의 기억 또는 피드백 접근을 제한하여 성능이 개선되므로 단순한 아키텍처 차이나 학습 예산 차이로 설명할 수 없는 효과다.

| 개입 | 차단 대상 | 확인된 결과 |
|---|---|---|
| Memory OFF | 이미 저장된 경험에 대한 접근 | 새로운 콤보 발견률 증가 |
| Early-Mask | 초기 상호작용에서 새롭게 발생한 피드백 | 특정 전략 환경에서 return 증가, 다른 환경에서는 감소 |

이를 모두 사전지식 억제라고 표현하는 것은 부정확하다. 사전 학습으로 형성된 가중치는 두 개입에서 그대로 유지된다. 정확한 공통 해석은 학습된 경험 처리 방식이 특정 환경에서 오히려 적응을 저해할 수 있다는 것이다.

또한 두 실험은 동일 체크포인트에서 개입의 효과를 보여주지만, 개입 이후 행동과 관측 이력이 달라지는 전체 효과를 측정한다. 특정 hidden representation 또는 단일 인과 경로를 직접 분리한 것과는 다르다. 학습 가능한 게이팅이 실제로 해결책이 된다는 결론은 추가 검증이 필요하다.

### 2.3. 강제 대칭 깨기와 독립 라벨 교차대전

멀티에이전트 연구 자체의 관점에서 가장 흥미로운 신규 결과다. 기본 자기대전은 저장소 CSV에서 재확인했으며, 독립 라벨과 강제 HighEq는 브리핑 보고값이다.

| Dual Equilibrium Battle | Welfare 평균 | 근거 상태 |
|---|---:|---|
| Equivariant × Equivariant, 기본 self_xseed | 14.42 | 저장소 확인 |
| One-Hot × One-Hot, state-matched + augmented | 25.87 | 저장소 확인 |
| UCB × UCB | 22.66 | 저장소 확인 |
| Equivariant × UCB | 30.95 | 저장소 확인 |
| One-Hot × UCB, state-matched + augmented | 19.90 | 저장소 확인 |
| Equivariant × Equivariant, 독립 라벨 | 22.55 | 브리핑 보고값 |
| One-Hot × One-Hot, 독립 라벨 | 6.93 | 브리핑 보고값 |
| Equivariant × Equivariant, 첫 턴 강제 협응 | 48.64 | 브리핑 보고값 |
| 이론 상한 | 52.80 | 브리핑 보고값, 정의 확인 필요 |

| 기본 자기대전 행동 지표 | Equivariant | One-Hot |
|---|---:|---:|
| 1턴 동일 role 비율 | 25.5% | 40.0% |
| 초기 miscoordination | 73.1% | 24.4% |
| 후기 miscoordination | 31.5% | 7.8% |
| 첫 상호 균형 도달 시간 | 9.00턴 | 3.32턴 |
| 균형 미도달 episode | 13.1% | 36.3% |

1턴 동일 role 비율이 Equivariant에서 더 낮다는 사실 자체는 높은 조정 실패를 직접 입증하는 지표가 아니다. 도달 시간도 미도달 episode 처리 방식에 의존한다. 그럼에도 전체 행동 양상은 Equivariant 모델이 균형에 도달할 가능성 자체는 높지만 안정적인 조정에 어려움을 겪는다는 설명과 부합한다.

신규 개입의 보고값:

- 강제 HighEq: 14.42 → 48.64, +34.23, 10/10 seed, t-CI [+27.72, +40.74], 중앙값 52.80, 후기 high_eq 90.5%.
- 독립 라벨: One-Hot 25.87 → 6.93, −18.94, 10/10 감소; Equivariant 14.42 → 22.55, +8.13, 9/10 증가, 도달 시간 9.00 → 3.84턴.
- 독립 라벨에서 Equivariant−One-Hot = +15.62, 10/10 seed, t-CI [+11.67, +19.57].
- `relabeled_partner_asymmetric_obs` 조건에서 기준선과 0.000 차이라고 보고됨.

이는 실패가 전략을 전혀 이해하지 못해서 발생한 것이 아니라 상호 조정을 시작하는 과정에서 발생했을 가능성을 강하게 지지한다. 다만 첫 턴 HighEq 강제는 정보를 제공하는 것뿐 아니라 두 에이전트의 행동과 게임 이력을 동시에 변경하는 개입이다. 전체 welfare에는 강제로 얻은 첫 턴 보상도 포함될 수 있으므로 자유 행동 구간만의 return도 병기하는 것이 좋다.

| 구분 | 의미 |
|---|---|
| Grounded Coordination | 행동 결과 및 상대의 반응을 이용하는 조정 |
| Convention-based Coordination | 공유 행동 번호나 학습된 관습을 이용하는 조정 |

One-Hot 모델은 공유된 행동 번호에 기반한 관습을 이용할 수 있다. 이런 관습은 실제 환경에서 유지된다면 유용한 사전지식이다. 그러나 라벨이 서로 다르면 부적합해질 수 있다. Equivariant 모델은 이러한 임의적 관습에 덜 의존하지만 조정의 시작점이 부족할 수 있다.

따라서 One-Hot 성능을 단순한 암기나 잘못된 학습으로 분류할 필요는 없다. 특정 환경에서 효율적으로 작동하는 관습이 다른 환경에서는 부적합해지는 문제다. 독립 라벨이 Equivariant 성능도 향상시켰다는 보고는 독립 좌표계에서의 상호작용 자체가 대칭을 깨는 단서를 제공했을 가능성을 제기한다. 그러나 독립 라벨 및 관측 변환의 정확한 정의와 난수 결합 방식, 평가 코드가 확인되기 전에는 이를 확정할 수 없다.

특히 같은 라벨로 공유하는 대칭, 개별 에이전트의 action permutation equivariance, 두 정책의 교차대전에서의 coordination은 서로 다른 성질이다. 일관 변환에서 return 차이가 0이었다는 결과는 해당 테스트에서의 일치성을 지지하지만 그 자체만으로 모든 입력에서의 수학적 equivariance를 증명하지 않는다.

---
## 3. 5층위 프레임워크에 대한 비판

브리핑 §2는 두 프로젝트가 정확히 같은 5개 학습 층위를 대칭적으로 연구했다고 주장한다. 그러나 L1–L5는 동일한 분류 기준을 적용한 층위가 아니다.

| 브리핑의 층위 | 실제 성격 | 검토 |
|---|---|---|
| L1. 과제별 정답·습관 암기 | 학습된 정책의 성질 | 사전지식의 한 형태이며 환경에 따라 유효할 수 있음 |
| L2. 경험 선별·채널 보정 | 정보 처리 기능 | 저장·조회·신뢰도 판단 등 기능적 분류 |
| L3. 능동 탐색·사전지식 억제 | 행동 및 정보 획득 전략 | 탐색과 입력 차단은 서로 다른 조작 |
| L4. 관계적 불변 구조 | 표현의 구조적 성질 | 불변성·등변성·관계 표현은 구별 필요 |
| L5. 2차 메타 그래디언트·가소성 | 학습 및 최적화 방법 | 앞선 기능 및 표현과 함께 적용 가능한 방법론 |

하나의 에이전트는 관계적 표현(L4)을 사용하여 경험을 선별(L2)하고 이를 통해 탐색(L3)을 수행하면서, 전체 과정을 2차 메타 그래디언트(L5)로 학습할 수 있다. 다섯 항목은 서로 배타적이지 않으며 동일한 추상화 수준에도 있지 않다. 특히 L5는 앞선 항목들과 달리 무엇을 학습하는가보다 어떻게 학습하는가에 가깝다.

### 3.1. 대안: 기능, 표현, 학습의 세 분석 차원

```mermaid
flowchart TD
  subgraph A[Dimension A — Functional: 무엇을 수행하는가?]
    A1[경험 획득] --> A2[경험 해석 및 선별] --> A3[행동 수정]
  end
  subgraph B[Dimension B — Representational: 무엇을 표현하는가?]
    B1[과제별 행동 패턴 및 관습]
    B2[재사용 가능한 관계 및 구조]
  end
  subgraph C[Dimension C — Computational: 어떻게 적응하는가?]
    C1[순환 상태]
    C2[명시적 메모리 및 조건화]
    C3[가중치 갱신]
  end
  A --> D[환경 조건에 따른 적응 성능]
  B --> D
  C --> D
  E[정보 가치·과제 다양성·신뢰도·상대 정책·전략적 구조] --> D
```

| 차원 | Memory-MARL | MultiAgent_MetaRL |
|---|---|---|
| 기능 | 최초 발견, 성공 기억 저장/조회, 재사용, 경험 우선순위 | 능동 probe, 피드백 해석, 전략 갱신, 조정 |
| 표현 | Starter–completion shortcut, Action-Relative scoring | One-Hot 관습, Equivariant policy, 보조 예측 표현 |
| 계산 방식 | GRU, explicit slot, hypernetwork, reward writer/gate | GRU/DRQN, 구조 모델, MAML, 보조 목표의 bilevel 최적화 |
| 환경 조건 | 콤보 holdout, 보상 함정, 보상 지연/전환 | 정보 가치, 오염률, 학습 상대, 게임 계열, 균형 구조 |

이렇게 구성하면 Memory-MARL의 메모리 아키텍처 연구와 MultiAgent_MetaRL의 MAML 연구를 동일한 분석 차원에서 비교할 수 있다. 환경과 에이전트의 구조를 무리하게 하나의 층위로 통합할 필요도 없다.

기존 5개 항목의 내용을 제거할 필요는 없다. 다만 이를 다섯 가지 공통 연구 주제 또는 분석 축으로 부르는 편이 적절하며, 모든 축에서 양측이 같은 깊이의 실증 결과를 확보했다고 주장해서는 안 된다.

### 3.2. 통합 프레임워크의 핵심과 기존 5단계 causal funnel의 관계

정보의 가용성(availability), 획득(acquisition), 표현(representation), 활용(utilization), 일반화(generalization)를 나누는 사용자 측 분석 체계도 유용하다. 다만 이것은 관측 및 정책 처리의 기능적 진단 순서에 가깝고, 브리핑의 L1–L5와 동일한 분류는 아니다. 일반화는 전체 처리 과정의 결과로도 나타나며, 표현과 활용은 학습 중 상호작용한다. 따라서 이를 모든 적응 실패의 보편적 인과 계층으로 규정할 필요는 없다.

---

## 4. 양측 연구의 해석 균형

### 4.1. 여전히 사용자 측 연구에 편향되어 있는가?

그렇다. 이전 문서보다 편향이 완화되었으나 여전히 존재한다. 특히 후반부로 갈수록 동료 측의 연구가 사용자 측 연구 성과를 설명하기 위한 선행 사례처럼 배치된다.

Memory-MARL에는 다음과 같은 독자적인 성과가 있다.

- Recurrent PPO의 학습 예산과 최적화 조건에 대한 재검토
- 메모리 저장, 조회, 행동 출력 구조에 대한 비교
- 성공 경험 저장과 실제 정책 활용 사이의 괴리
- TD 기반 경험 선택과 Contrastive Learning의 한계
- 높은 즉시 보상과 반복 가능한 보상의 구분
- 관계적 기억 활용의 가능성과 시작 행동 선택의 병목

현재 브리핑은 일반화 실패, Memory OFF, Relative Memory 중심으로 이를 사용한다. 반면 사용자 측의 Bilevel Learning, MAML, Nash equilibrium, 다양성 및 상대 비정상성은 별도 연구 축으로 확장했다. 특히 L5를 추가하면서 동료 측을 미탐구 축으로 표시했다.

연구의 범위와 양이 다르다는 사실을 반영하는 것은 정당하다. 그러나 공통 프레임워크가 한쪽 프로젝트의 모든 연구를 포함하도록 확장되면 다른 쪽은 자연스럽게 불완전한 연구처럼 보인다. 연구 분량의 기계적인 균등화가 아니라, 어떤 주장에 어느 연구의 증거가 기여하는지에 따라 각 독립 성과를 평가해야 한다.

### 4.2. 동료 측의 긍정적 성과와 독립적 분석을 다시 포함해야 한다

Memory-MARL의 핵심 질문은 단순히 새로운 규칙에 실패하는지 여부가 아니라, 에이전트가 어떤 경험을 기억하고 어떻게 활용하는가다.

#### 학습 예산과 메모리 구조

동일한 1,000-trial batch-1 비교에서 원래 GRU(B0)는 후반 6.65회, 최초 성공 슬롯 concat(P)은 6.87회, P Hypernetwork는 16.19회 성공했다. P Hypernetwork의 최초 12턴 발견률은 71.6%로 B0의 73.6%보다 높지 않지만, 성공 이후 reuse는 85.9%로 B0의 27.4%보다 높았다. 이 결과는 제한된 학습 예산에서 경험 활용 능력을 개선할 수 있다는 증거다. 후반 성공 횟수는 25–60턴의 성공 수로 최대 18회이며 return 자체와 혼동하면 안 된다.

장기 학습에서는 원래 GRU도 16,000 trials에서 후반 성공이 17회 후반까지 높아진다. batch 1과 batch 16은 같은 trial 수에서 optimizer step이 다르므로 경험량과 업데이트 수를 분리해야 한다. 초기 Hypernetwork 이점을 보편적인 최종 성능 우위로 표현하면 안 된다.

#### 경험 저장과 실제 행동 의존성

`docs/evidence-notes.md`에서 보고한 동일 batch-16·1,000-trial 비교:

| 비교 | 후반 성공 변화 |
|---|---:|
| Positive-TD buffer vs E0 | +0.094 |
| Positive-TD buffer vs parameter-matched history-only | −0.053 |
| 기존 TD 모델 context 제거 | −0.011 |
| 동일 writer에 contrastive loss 추가 | +0.005 |

공통 5시드 독립 평가에서 Memory PPO는 10.12회, advantage 보조학습은 10.34회, 실행 행동의 Monte Carlo return을 예측하는 Q 보조학습은 6.02회였다. 이는 기억이 표현에 정보를 담는 정도와 실제 행동의 기억 의존성이 서로 다른 지표라는 중요한 독립 결과다. 사용자 측의 Auxiliary Prediction이나 Bilevel Auxiliary Learning과 연결할 때, 모든 보조 목표가 동일한 역할을 한다고 전제해서는 안 된다.

#### 즉시 보상 함정: 경험을 선택하는 기준의 한계

동일 frozen checkpoint에서 8턴에 일회성 +5, 10턴에 반복 가능한 콤보 +2.5를 실제로 경험시키고 11–60턴을 자유롭게 실행했다. 성공 기억을 직접 제공하는 개입을 통해 writer의 영향과 정책 실행 능력을 분리했다.

| 8,000-trial fast | seed | 정상 read | 성공 기억 제공 | paired 95% CI (차이) |
|---|---:|---:|---:|---|
| B0 GRU | 3 | 33.68 | — | — |
| G Hypernetwork | 3 | 9.63 | 52.34 | [36.59, 48.82] |
| W4 | 3 | 8.15 | 55.97 | [45.87, 49.78] |
| G3 Relative | 2 | 7.57 | 29.48 | [−7.68, 51.50] |
| Uniform random | — | 11.78 | — | — |
| Discover-and-repeat | — | 60.00 | — | — |

같은 +2.5를 주는 대조에서도 유인 보상을 먼저 관측하면 G·W4·Relative 모두 유인 기록을 100% 읽고, 성공을 먼저 관측하면 유인 기록을 0% 읽었다. 이는 최고 보상 writer의 동률 처리(최초 기록 유지)에서 비롯된 구조적 효과다. 따라서 +5 함정에서의 실패를 순수하게 학습된 사전지식이나 정책의 보상 편향으로만 설명하는 것은 부정확하다. +5가 학습 보상 범위 밖이라는 점도 명시해야 한다.

8,000-trial full 평가에서도 G는 9.40 → 52.29로 회복되었다. W4는 완료된 2시드에서 8.10 → 55.70, Relative는 2시드에서 7.56 → 29.13으로 나타났다. Fast와 full은 일부 평가 시행을 공유하므로 독립적인 반복 실험으로 합산하면 안 된다.

이 결과는 사용자 측의 노이즈 및 채널 차단 연구와 연결되지만, 고정된 기록 선택 규칙의 실패와 학습된 정보 처리의 실패를 구별해야 한다. 메모리 writer 설계가 동료 연구의 독자적 핵심으로 남아야 한다.

### 4.3. 공통 결론의 근거 수준이 비대칭적이다

| 주장 | Memory-MARL | MultiAgent_MetaRL |
|---|---|---|
| 새로운 경험을 활용하지 못할 수 있다 | 직접적인 기억 조회 및 교체 근거 | 직접·간접 근거, 신규 강제 probe는 미검증 |
| 경험 접근 차단이 성능을 개선할 수 있다 | 직접 근거 | 직접 근거 |
| 관계적 표현이 일반화를 개선한다 | 6,400-trial 중간 결과 | 통제 실험 및 10시드 결과 |
| 2차 메타 그래디언트 효과 | 직접 연구하지 않음 | 제한된 실험 결과 |
| 전략적 대칭 깨기의 필요성 | 해당 없음 | 행동 진단 및 신규 개입 보고 |

동료 측의 Action-Relative는 기존 콤보 계열의 holdout에서 중간 결과가 존재하지만, 최종 16,000-trial의 독립 평가나 permutation-augmented 대조군은 현재 접근한 자료에서 확인되지 않았다. `docs/follow-ups.md`는 6,400-trial 결과를 명시적으로 중간 결과라고 부른다. 이를 새로운 게임 계열에 대한 일반화와 동일시해서는 안 된다.

공동 결론은 양측에서 확보한 증거의 공통 범위에 기초해야 한다. 한쪽에서만 확인한 결과는 그 연구의 독자적인 성과로 남겨도 된다. 모든 성과를 일대일로 맞출 필요는 없다.

---

## 5. 과도한 주장과 수정 방향

| 현재 브리핑의 주장 | 문제 | 권장 수정 |
|---|---|---|
| 메타러닝의 보편적 우위 기각 | 평가한 환경 및 구현을 넘어 일반화 | 실험 환경에서 일관된 우위가 관찰되지 않음 |
| 정확히 같은 5개 학습 층위 | 분류 기준의 차이, L5는 한쪽만 연구 | 상호보완적 분석 차원 |
| 사전지식을 보류하는 게이팅을 학습해야 한다 | 평가 개입과 학습된 게이팅의 성공을 혼동 | 선택적 경험 활용을 연구할 필요성을 시사 |
| 실패 모드를 겪어야 학습된다 | 필요조건을 검증하지 않음 | 실패 모드를 포함한 학습이 개선에 기여할 수 있음 |
| 완벽히 대칭되는 실패 사례 | 내부 표현 및 개입 방식이 다름 | 충분한 경험을 제공한 뒤에도 실패하는 유사 현상 |
| AB에서 0.35% 및 99.49% | 여섯 LOOR×3시드 집계값을 단일 holdout에 귀속 | 집계값으로 제시하고 AB는 예시로 사용 |
| 능동 탐색 가치가 있어야 탐색 학습 | 정보 가치가 양수라고 학습 성공이 보장되지 않음 | 정보 가치는 능동 탐색의 규범적 필요성을 정의 |
| 관계적 불변 구조가 가장 강력한 일반화 축 | 서로 다른 실험 간 순위를 확정할 공통 기준 없음 | 평가한 환경에서 효과적인 일반화 방식의 하나 |
| Exact S4 equivariance의 수학적 불변성 실증 | action-wise equivariance와 return invariance는 구분 | 설계상 등변성 및 평가에서의 좌표 변환 일치성 |
| 완벽 활용 | 평균과 중앙값, 강제 구간과 자유 구간 혼동 | 강제 협응 이후 높은 성능 달성 |
| 10/10 완승 | 시드별 평균 차이의 부호이지 모든 에피소드 승리 아님 | 10개 학습 시드에서 평균 차이가 일관되게 양수 |
| 내쉬 상전이로 일반화 경계를 확정 | 이론적 균형 변화점과 정책 성능 변화점의 대응 미확정 | 균형 구조 변화에 따른 성능 순위 역전 관찰 |
| MAML은 구조적 편향을 대체할 수 없다 | 제한된 구현·학습 예산의 결과를 일반화 | 평가한 MAML은 Equivariant 모델의 성능에 도달하지 못함 |
| 학습된 사전지식이 새로운 경험을 능동적으로 억누른다는 동일한 인과 메커니즘 | 메모리 접근, 새 입력, 관측 이력의 개입이 다름 | 학습된 경험 처리 방식이 조건부로 적응을 저해함 |
| 17개 연구 및 116/116 테스트 전부 검증 | GitHub 현행 커밋에서는 16개, 108/108만 기록 | 브리핑 보고값으로 구분하고 최신 커밋 및 검증 로그 확보 |

예를 들어 강제 HighEq 실험의 평균 Welfare 48.64는 문서가 제시한 상한 52.80의 약 92.1%다. 중앙값이 상한에 도달했다는 것은 인상적인 결과이나 모든 에피소드에서 완벽하게 활용했다는 의미는 아니다. 그 상한의 정의 및 비교 구간도 원자료 검증 대상이다.

또한 Action-Relative의 0.39 → 5.66은 강제 발견 이후 후반 성공 횟수의 변화다. 성공률이나 탐색률이 아니며, 시작 행동 선택이 여전히 병목일 수 있다. Equivariant의 +5.27은 새로운 게임 계열에서 UCB 상대 시 state-matched + augmented One-Hot과의 focal return 차이다. 양측 welfare 차이 +11.04와 혼용하면 안 된다.

5개 시드가 모두 같은 방향을 보였다고 해서 항상 95% 신뢰구간이 0을 제외하는 것도 아니다. 이 점은 U3-B와 D-031에서 실제로 발생한다. 관측 방향, 효과크기, 신뢰구간, 평가 episode 승률을 분리하여 보고하는 것이 좋다.

연구 성과를 약하게 표현할 필요는 없다. 관측 사실, 가능한 메커니즘, 일반화된 가설을 서로 구분하면 된다.

---

## 6. 초기 프로포절과의 연결

### 6.1. 두 연구의 변화

| 구분 | 프로포절 | Memory-MARL | MultiAgent_MetaRL |
|---|---|---|---|
| 목적 | 다양한 게임/상대에서의 빠른 적응 | 경험 저장·조회·행동 반영의 메커니즘 | 능동 탐색과 전략적 적응의 성공 조건 |
| 환경 | 3-action 2인 반복 게임 | 3-action 단일 에이전트 콤보, 60턴 | 2인 반복 게임, 정보 구조 통제, 여러 전략적 계열 |
| 독립변수 | 규칙 및 상대 다양성 | 기억 아키텍처, 학습 예산, 보상 및 holdout | 정보 가치, 상대 동역학, 다양성, 채널 신뢰도, 아키텍처 |
| 초기 방법 | RL²/Recurrent PPO | PPO 유지 및 memory 확장 | PPO, DRQN, auxiliary, 구조 모델, MAML 등 |
| 평가 | 적응 곡선, early AUC, 수익, regret | 최초 발견, reuse, 후반 성공, 기억 교체 반응 | return, Oracle gap, 피드백 의존성, welfare 및 조정 |
| H1 | 직접 가설 | 분포 구성의 영향에 대한 간접 증거 | 다양성/노출량/정합성 실험 |
| H2 | 직접 가설 | starter–completion shortcut 및 상대적 표현 | 관계적 표현 및 전이, 전략적 한계 |

Memory-MARL은 전략적 상대를 제거하고 경험 기반 적응 자체를 깊게 분석했다. 사용자 측은 멀티에이전트 환경을 유지하면서 능동 탐색이 필요한 환경과 아닌 환경을 구분하고, 정보 구조 및 전략적 조건의 영향을 분석했다.

초기 프로포절이 허용한 파일럿과 후속 연구의 범위 안에서 발전한 것으로 설명할 수 있지만, 동료 측의 단일 에이전트 실험을 멀티에이전트 H1의 직접 검증으로 취급해서는 안 된다.

### 6.2. H1: 다양성은 빠른 적응을 개선하는가?

브리핑은 H2를 풍부하게 발전시켰으나 H1은 상대적으로 주변화했다. 현재 저장소의 D-031 factorial 연구는 이를 복구할 직접적인 증거다.

초기 연구에서는 고정 학습 예산에서 과제 수 증가가 탐색의 상대적 이점을 감소시키는 결과가 관찰되었다. 이는 다양성 자체가 해롭다는 뜻이 아니라, 고정 총량에서 과제별 경험이 줄어드는 효과와 과제 구성의 영향이 섞여 있을 수 있다는 뜻이다.

D-031의 네 계열 `n4_b2`와 두 계열 pair 평균 `avg_pairs_b1` 간 비교는 계열당 노출량을 맞춘 다양성 비교로 보고되며, 총 학습량은 다르다. 따라서 고정 총예산 비교와 별도로 해석한다.

| 평가 suite | vs UCB Welfare 차이 | 95% t-CI | vs self_xseed Welfare 차이 | 95% t-CI |
|---|---:|---|---:|---|
| in_dist | +4.50 | [2.16, 6.85] | +10.42 | [6.86, 13.98] |
| unseen_perm | +4.38 | [2.14, 6.63] | +10.47 | [7.01, 13.92] |
| unseen_params | +4.44 | [3.12, 5.76] | +7.61 | [4.84, 10.38] |
| unseen_family | +6.10 | [−0.25, 12.45] | +8.03 | [3.99, 12.07] |

모든 평균 차이는 양수지만 unseen_family vs UCB의 시드 t-CI는 0을 포함한다. 저장소는 해당 비교의 bootstrap 기반 verdict를 `SUPPORTED_POS`로 표시했으므로 어느 검정 기준을 적용했는지 분리해서 명시해야 한다.

동일 두 계열 학습량의 pair A와 pair B는 unseen_family vs UCB에서 Welfare +18.12(t-CI [11.12,25.12])의 차이를 보였다. 동일 계열 수에서 학습 분포의 구성과 정합성이 중요하다는 근거다. 다만 +18.12가 +6.10보다 크다는 비교만으로 일반적으로 정합성이 다양성보다 더 중요하다는 효과크기 순위를 확정할 수는 없다. 비교의 정의가 다르기 때문이다.

H1의 적절한 현재 판단은 조건부 지지다. 다양성의 효과는 학습량과 과제 구성, 평가 환경, 상대 및 표현 구조에 의존한다. 상대 정책 다양성에 대해서도 별도의 통제 범위를 명시해야 한다.

### 6.3. H2: 재사용 가능한 상호작용 패턴이 중요한가?

동료 측의 고정 query memory swap은 특정 starter에서 학습된 완료 행동이 새 기억보다 우선된다는 것을 보여준다. Action-Relative는 절대 행동 ID 대신 history·memory·candidate 사이의 행동 일치 관계를 shared scoring에 제공한다.

사용자 측 Equivariant DRQN은 action label permutation에 대해 정책 출력이 일관되게 변화하도록 구조적 제약을 부여한다. 새 게임 계열을 UCB 상대로 평가한 10시드 비교는 다음과 같다.

| 비교 대상 | Equivariant의 focal return 차이 |
|---|---:|
| State-matched + permutation-augmented One-Hot | +5.27 |
| Equivariant Masked | +9.09 |
| Equivariant Prior-only | +21.23 |

첫 비교의 paired t-CI는 [4.52, 6.02], 두 번째 [7.96, 10.22], 세 번째 [19.78, 22.68]이다. 각 차이는 10개 시드에서 모두 양수였다. 첫 비교는 recurrent state 용량 및 증강을 통제한 구조적 이점에 대한 근거이며, 이후 비교는 피드백 의존성을 뒷받침한다. 각 아키텍처의 파라미터 수·최적화 조건·연산량을 완전히 통제한 실험과는 구분해야 한다.

H2는 상당히 유망하게 지지되지만, Action-Relative의 최종 검증 및 전략적 일반화의 한계를 포함하여 제시해야 한다. Relative는 3-action 콤보라는 동일 순열 궤도 안의 holdout이고, 새로운 semantic family는 게임의 전략적 의미가 변하는 다른 일반화 문제다. 관계적 표현이라는 공통 설계 방향은 유지하되 두 성과를 같은 종류의 OOD 극복으로 간주하지 않는다.

### 6.4. 연속적인 게임 보수 변화와 H1/H2 연결

브리핑에서 보고한 λ 실험은 두 초기 가설을 함께 분석할 수 있는 결과다. 다만 신규 CSV 및 보수 행렬 구현은 현재 GitHub에 없다.

`stag_hunt (λ=0) → chicken_anticoord (λ=1)` 경로를 따라 보수를 보간했으며, 문서는 λ=12/43≈0.279에서 대칭 협응 소멸, λ=8/17≈0.471에서 반협응 균형 출현을 보고한다.

| 구간 | 보고된 관측 | 해석 |
|---|---|---|
| λ=0.0, 0.25 | 좁은 협응 특화 `equiv_n2_pairA`가 4계열 `equiv_n4`보다 우세(51.52 vs 46.87, 20.14 vs 12.12) | 전략적 구조가 유지되면 특화 학습이 유리할 수 있음 |
| λ=0.75, 1.0 | pairA 4.96/6.88, n4 23.26(vs UCB)/33.38(self_xseed) | 전략적 구조 변화 이후 다양성의 이점 가능성 |
| 상전이 이후 차이 | pairA 대비 +18.31/+26.50, One-Hot 대비 +11.24/+20.77, 모두 5/5로 보고 | 평가 조건별 비교 및 신뢰구간 확인 필요 |

```
Stag Hunt                                                Chicken
λ=0              12/43≈0.279    8/17≈0.471                  λ=1
|--------------------|-------------|---------------------------|
특화 학습 우세 관측                                  다계열 학습 우세 관측
(0, 0.25)                                            (0.75, 1.0)
```

이 도식은 브리핑에 제시된 이론적 균형 변화점과 성능 우세 구간을 표시한다. 정확한 성능 교차점이 측정되었다는 의미가 아니다. λ는 보수 행렬의 보간 계수이지 일반적인 과제 유사도 척도가 아니다. 보간 과정의 보수 규모, 정보 가치 및 최적 정책 가치 변화도 성능에 영향을 줄 수 있다. 정적 stage-game Nash equilibrium의 변화가 반복 게임에서 학습된 정책의 균형 전이와 일치하는지 역시 별도 검증이 필요하다.

단일 에이전트의 Unseen Combo는 학습 데이터에 특정 starter–completion 연결만 존재할 때 일반적인 콤보 발견 방법보다 특정 행동 패턴이 학습될 수 있다는 유사 문제를 다른 수준에서 분석한다. 두 결과는 학습 과제의 구성과 평가 과제의 구조적 관계가 중요하다는 공통 가설을 뒷받침한다.

---

## 7. 최신 저장소의 주요 추가 결과: 기존 통합 분석 갱신

### 7.1. R3 학습 예산 및 시드 통제

초기 Exp 1에서 RL²/PPO와 DRQN의 offline transition 수가 달랐다. P3는 691,200 transitions로 예산을 맞추고 R3을 10개 시드까지 확장했다.

| 모델 | 초기 5시드 평균 | 최신 10시드 평균 | 비고 |
|---|---:|---:|---|
| Bayes-optimal | 17.575 | 17.575 | privileged 진단 기준 |
| DRQN aux_yr | 17.52 | 17.16 | opponent action 및 reward prediction |
| DRQN vanilla | 12.93 | 14.20 | 보조 목표 없음 |
| DRQN aux_yr masked | 15.175 | 14.8675 | 초기 피드백 제한 |
| RL²/PPO 691k | 4.80 | 4.80 | 안전 행동 고착 |
| Prior-only | 4.80 | 4.80 | 피드백 없는 대조 |
| Arm-UCB | −7.30 | −7.30 | 비메타 비교군 |

최신 aux_yr−vanilla는 +2.96, paired t-CI [+0.42,+5.50]이다. PPO는 동일 transition 수에서도 all-S에 고착되었다. 예산 차이만으로 성능 차이를 설명하기 어려워졌으나 업데이트 수, 재사용량, 하이퍼파라미터 및 연산량은 동일하지 않을 수 있다.

기존 통합 분석에서 정정한 초기 R3 PPO와 masked 수치는 원자료에서 다시 확인된다. +2.345는 aux_yr−masked 차이이지 masked 모델의 절대 return이 아니다. PPO의 절대 return은 4.80이다. 최신 10시드 수치와 초기 5시드 수치를 같은 표에서 비교할 때 표본을 명시해야 한다.

### 7.2. 정보 신뢰도와 오류 회복

R3의 held-out 오염률 d=0.6에서 clean-trained aux_yr는 −15.46, noise-trained aux_yr는 +5.07을 기록했다. 개선량은 +20.53이다. 잘못된 공략 이후 행동 전환율은 7.6%→33.7%(+26.0%p, 5/5)이며, 보상 관측을 제거하면 3.0%로 하락한다. Disjoint GRU linear probe는 t=16에서 54.8%→74.3%라고 PROGRESS에 보고되었다.

| d=0.6 조건 | return |
|---|---:|
| Clean-trained aux_yr | −15.46 |
| Noise-trained vanilla | 4.13 |
| Noise-trained aux_yr masked | 3.91 |
| Noise-trained aux_yr | 5.07 |
| Prior-only | 4.80 |

이 결과는 기존 예측이 실패하는 상황을 학습한 모델의 오류 회복 능력이 개선될 수 있음을 보여준다. 그러나 noise-trained aux_yr의 절대 return은 Prior-only보다 0.27 높을 뿐이다. 따라서 기존 정책 대비 회복과 안전 정책 대비 우월성을 구분해야 한다. PBVI가 제시한 achievable lower bound 12 및 VoI≥7.2도 이 환경에 활용할 수 있는 정보가 존재함을 보여주지만 정확한 최적값은 아니다.

보상 채널을 차단했을 때 전환율이 하락하는 것은 보상 관측에 대한 행동 의존성을 지지한다. 반드시 보상을 활용하여 내부 가설을 명시적으로 교차 검증한다고 단정할 필요는 없다. U2의 matched learner가 unseen SARSA로 전이한 결과도 학습 상대의 동역학을 포함하는 훈련이 유용할 수 있다는 별도 증거로 배치한다.

### 7.3. 수정된 Stage-Lock 및 다단계 탐색

초기 Exp 4B는 target 오류 수정 후 다시 실행되었다. 최신 Stage-Lock 결과를 기존 수치 대신 사용해야 한다.

| 모델 | 오류 수정 전 평균(기존 자료) | 최신 평균 | 최신 중앙값 |
|---|---:|---:|---:|
| Vanilla DRQN | 67.27 | 79.13 | 81.50 |
| Auxiliary y | — | 79.76 | 83.00 |
| Auxiliary r | — | 78.20 | 79.80 |
| Auxiliary y,r | — | 78.52 | 85.90 |
| Uniform Auxiliary | — | 81.88 | 84.50 |
| Auxiliary Discovery | — | 59.51 | 73.05 |
| Masked Auxiliary y,r | — | 63.49 | 68.20 |
| Prior-only | — | 9.60 | 9.60 |
| Structural Model | — | 90.10 | 90.10 |
| Bayes-optimal | 90.10 | 90.10 | 90.10 |

Auxiliary y,r는 masked 대비 +15.03이지만 vanilla에 대한 평균 우위가 없다. 기존 Auxiliary Discovery 역시 uniform보다 평균이 낮다. 초기의 보조 목표 선택이 성공적이었다는 설명은 오류 수정 후의 결과를 반영해 변경해야 한다.

22-action 다단계 환경의 실패와 6-action Stage-Lock의 성공은 탐색 난이도 및 문제 표현의 중요성을 보여주지만, 환경을 단순화하면서 여러 조건이 동시에 바뀌었다. 하나의 변수의 인과 효과로 해석하면 안 된다. 동일 warmup 자료에서 구조 모델이 고단계 탐색을 해냈다는 Exp 5A 진단은 단순히 긍정적 학습 자료가 전혀 없어서 실패했다는 해석을 약화한다. 구조 모델이 알고 있는 모델 계열의 정보 역시 비교에서 명시해야 한다.

### 7.4. 고차 미분 기반 Bilevel Auxiliary Learning

PROGRESS가 보고한 U3-A는 auxiliary objective의 선택을 외부 return/validation 목적과 연결하려는 시도다.

- R3에서 M=1은 first-order cosine 방식보다 +3.14, t-CI [+0.26,+6.01], `w_y=94.8%`, noise weight 2.55%.
- 6B에서 noise 23.7%→12.7%, family gate JS 0.0035→0.0469(약 13배).
- F1에서 first-order dynamic gate 대비 +7.59/+9.43.
- M=2 HVP는 outer gradient SNR을 감소시키고 noise를 더 반영하며 validation TD와 return의 관련성을 보고(`r=+0.71~+0.86`).

이는 보조 목표의 선택이 모든 환경에서 성공하지 않으며, 최적화 목적의 정렬과 gradient 품질을 고려해야 한다는 결과로 보는 것이 적절하다. 이동 target TD mismatch가 모든 성능 차이의 확정적 원인이라는 해석은 해당 원인에 대한 별도 개입의 범위에 따라 제한되어야 한다. finite difference 검사는 구현한 gradient의 국소적인 수치적 정확도를 점검하는 것이며 연구 가설 자체를 입증하는 것은 아니다.

Memory-MARL의 contrastive loss와 value auxiliary 비교는 표현 학습 목표가 실제 행동 개선으로 연결되지 않을 수 있음을 독립적으로 보여준다. 이를 U3-A와 대등하게 연결할 수 있다. 단, 각 손실의 목적 및 학습 방식을 명확히 구별한다.

### 7.5. Second-order MAML과 In-Context Adaptation

U3-B는 순환 상태를 통해 적응하는 방식과 실제 가중치를 갱신하는 방식의 비교를 추가했다.

| K | Second-order MAML | First-order MAML | Online Fine-tuning | Frozen In-context |
|---:|---:|---:|---:|---:|
| 0 | 3.495 | 3.744 | 3.885 | 3.885 |
| 1 | 3.888 | 3.869 | 4.026 | 3.885 |
| 2 | 4.102 | 3.928 | 3.988 | 3.885 |
| 4 | 4.349 | 3.983 | 3.987 | 3.885 |
| 8 | 4.407 | 3.976 | 4.056 | 3.885 |

지표는 `semantic_fewshot` unseen_family의 query mean return이다. K=8에서 2차 MAML과 FOMAML의 차이는 +0.4304, t-CI [−0.2292,1.0900], 5/5 양수이지만 `INCONCLUSIVE`이다. Online FT 대비 +0.3505, t-CI [−0.5932,1.2943], 4/5; frozen 대비 +0.5223, t-CI [−0.2403,1.2850], 5/5로 역시 확정되지 않았다.

2차 MAML은 자체 K=0 대비 +0.91 개선하지만 초기 성능이 낮았다는 점을 고려해야 한다. 기울기나 적응 증가량만으로 전체 적응 효율의 우월성을 주장할 수 없다. 지원 경험을 얻는 비용까지 포함한 지표도 중요하다. R3에서는 평가된 모든 신경망 방식이 안전 행동의 +4.80에 고착되었다.

저장소는 Equivariant 약 15.19 및 UCB 약 17.21과의 성능 격차를 언급한다. 이들 수치가 동일 query protocol, 지원 비용, 상대 및 평가 seed에 기반하는지 확인한 후 직접 비교해야 한다. 큰 절대 성능 격차는 구조적 표현의 중요성을 조사할 이유가 되지만, MAML 일반이 구조적 표현을 대체할 수 없다는 이론적 결론은 아니다.

Memory-MARL의 Hypernetwork도 기억에 따라 행동 head의 가중치와 bias를 생성한다는 점에서 넓은 의미의 parameter conditioning이다. 하지만 Hypernetwork는 입력에 의해 가중치를 생성하는 방식이고, MAML은 support 경험에 대한 gradient update로 가중치를 수정한다. 동료 측이 적응 구조를 연구하지 않았다는 인상을 주지 않되, 두 방식을 동일한 메커니즘이라고 부르지 않는다.

---
## 8. 통합 연구 스토리의 재구성

현재 결과를 종합하면 다음 네 단계로 구성하는 것이 자연스럽다. 연구의 발견 순서를 기준으로 연결하되 모든 단계가 양측의 실제 시간적 연구 순서와 완전히 일치한다고 주장하지 않는다.

### Part I. Learning to Adapt

메타러닝으로 새로운 과제에 빠르게 적응하는 능력을 학습하고자 했다. 초기 프로포절에서 다양성과 재사용 가능한 패턴을 가설로 설정했다.

단일 에이전트에서는 명시적 성공 기억과 Hypernetwork가 제한된 학습 예산에서 경험 재사용을 개선했다. 멀티에이전트에서는 정보 가치가 존재하는 환경에서 DRQN이 능동적인 탐색과 활용 전략을 학습할 수 있음을 확인했다.

최신 브리핑은 실패 분석에 집중하느라 이러한 긍정적 결과를 상대적으로 약하게 다룬다. 성공 사례를 먼저 제시해야 이후에 왜 그 성공이 새로운 과제에서 재현되지 않는가라는 질문이 의미를 갖는다.

### Part II. Learning to Fail

새로운 과제에서는 학습된 행동과 경험 처리 방식이 적응을 방해할 수 있었다.

- 성공 경험을 제공했음에도 적절한 행동을 수행하지 않았다.
- 경험이나 피드백을 차단했을 때 오히려 성능이 개선됐다.
- 즉시 보상, 관측 신뢰도, 상대 변화에 대한 부적절한 반응이 발생했다.

직접적인 개입 실험을 가장 강하게 연결할 수 있는 부분이다. 다만 공통 결과의 존재와 두 실패의 내부 원인이 동일하다는 주장은 구별한다. 특히 Memory-MARL의 기억 교체 결과를 단순히 Forced Oracle Probe의 사례와 등치시키지 않는다.

### Part III. Learning Transferable Structure

실패를 줄이기 위해 과제별 행동 패턴 대신 여러 환경에서 재사용 가능한 관계적 표현을 조사했다.

Memory-MARL의 Action-Relative Memory와 MultiAgent_MetaRL의 Equivariant DRQN을 연결한다. 표현의 구조뿐 아니라 학습 과제의 구성 및 평가 분포와의 정합성을 조사한다. H1과 H2를 함께 다룰 수 있는 부분이다.

Action-Relative 결과는 중간 단계의 증거라는 점을 명시한다. Equivariant 결과의 강한 근거를 이용하여 동료 측의 아직 완료되지 않은 검증까지 확정된 것처럼 표현해서는 안 된다.

### Part IV. Boundaries of Adaptation

관계적 표현과 정교한 최적화 방식도 모든 문제를 해결하지는 못했다.

단일 에이전트에서는 경험의 적절한 선택, 반복 가능성, 시작 행동의 선택이 남았다. 멀티에이전트에서는 전략적 대칭 및 조정 실패, 상대의 동역학과 관측 신뢰도, 게임 구조 변화가 나타났다.

MAML과 Bilevel Learning은 적응 방식과 최적화의 가능성 및 한계를 보여주는 보조 연구로 배치한다. 단일 에이전트의 TD/CL/value auxiliary 결과도 이와 관련된 독립 성과로 취급한다.

```mermaid
flowchart TD
  I[Part I. Learning to Adapt<br/>어떤 적응 능력이 실제로 학습되는가?] --> II[Part II. Learning to Fail<br/>왜 새로운 과제에서 학습된 능력이 실패하는가?]
  II --> III[Part III. Learning Transferable Structure<br/>어떤 표현과 경험이 전이되는가?]
  III --> IV[Part IV. Boundaries of Adaptation<br/>적응 능력의 작동 범위는 어디까지인가?]
```

이 구성은 어느 한쪽의 실험을 중심으로 나머지를 편입하는 대신, 두 연구가 공유하는 발견의 논리적 순서를 사용한다. 서로 독립적으로 출발했다는 연구의 역사와 실제로 교차 적용한 방법론도 함께 보존한다.

### 8.1. 연구의 공통 질문과 개별 기여

공통 질문: 메타러닝을 통해 학습한 지식과 경험 처리 방식은 언제 새로운 과제에서 적응을 가속하며, 언제 방해하는가? 어떤 설계가 경험 기반 적응과 구조적 일반화를 개선할 수 있는가?

| 구분 | 독자적 기여 | 공동 연구에서의 역할 |
|---|---|---|
| Memory-MARL | 메모리 설계 및 학습 효율, 저장·조회·활용의 분리, shortcut 진단, writer 함정, Relative 표현 | 단일 에이전트에서 경험 처리 메커니즘을 세밀하게 검증 |
| MultiAgent_MetaRL | 정보 가치 기반 실험, 상대 동역학, diversity/alignment, equivariance, 전략적 조정, 고차 메타 최적화 | 멀티에이전트 환경에서 적응의 규범적 기준 및 전략적 경계 검증 |
| 공동 방법론 | 동일 체크포인트 입력 개입, 강제 발견/탐색(후자는 원자료 확인 필요), 관계적 표현의 비교 | 정보를 제공하는 것과 활용하는 것이 다르다는 실증적 연결 |

동료가 만든 방법론을 사용자 측에 적용했다는 사실 자체가 공동 연구의 독창적인 연결이다. 새 실험이 확인되면 그 분석 방법의 출처를 명시하는 편이 양측의 기여를 설명하기에도 좋다.

### 8.2. 연구 결론의 범위

이 연구에서 적응을 가속한다는 표현은 구체적인 평가량과 비교군을 필요로 한다. 새로운 과제에서 높은 return을 얻는 것만으로 메타러닝에 의한 빠른 적응이라고 결론짓기 어렵다. 사전 학습의 zero-shot 이점, 피드백을 통해 실시간으로 행동을 수정하는 효과, 명시적 weight update를 분리해야 한다.

두 프로젝트는 다양한 feedback mask, memory reset, prior-only, 일반화 대조군을 갖추고 있어 이 문제를 부분적으로 분석할 수 있다. 다만 모든 실험이 메타 학습과 비메타 RL을 학습 예산까지 맞추어 직접 비교한 것은 아니다. 최종 제목 및 결론에서는 실험한 Meta-RL 정책과 적응 메커니즘에 관한 경험적 연구임을 명시해야 한다.

---

## 9. 추가 실험에 대한 판단

브리핑은 Equivariant + Second-order MAML 결합 실험을 선택지로 제시한다. 현재 공동 연구의 완성도를 높이는 관점에서는 우선순위가 낮다.

등변 구조에 MAML을 결합한다고 자동으로 대칭이 깨지지는 않는다. 대칭적인 초기 파라미터, 대칭적인 경험 및 동일한 갱신 규칙을 사용한다면 gradient update 후에도 대칭성이 유지될 수 있다. 개별 에이전트의 비대칭적인 support data, private signal, 독립 난수, 역할 정보 등의 조건이 필요할 수 있다. 정확한 등변성을 보존하도록 제약된 파라미터 공간의 업데이트라면 표현 자체의 등변성은 유지될 수 있으며, 이는 두 에이전트의 행동 대칭이 깨지는 것과도 별개의 문제다.

| 추가 작업 | 통합 연구 기여도 | 구체적인 이유 |
|---|---|---|
| 신규 forced_bridge 코드·CSV·manifest 공개 및 검증 | 매우 높음 | 통합의 가장 중요한 실험적 연결을 확인 가능하게 만듦 |
| Memory-MARL 최종 Relative 결과 검증 | 매우 높음 | 공통 구조적 일반화 주장의 근거 수준을 높임 |
| Relative vs Permutation Augmentation 통제 | 높음 | 관계적 아키텍처 자체의 기여와 데이터 다양성 효과 분리 |
| 강제 발견 이후 내부 규칙 표현과 행동 활용 구분 | 높음 | 외부 식별 가능성과 정책 표현의 차이 진단 |
| 양측 학습 예산 및 적응 지표 정리 | 높음 | 전체 return과 적응의 혼동, 시드/episode 독립성 문제 방지 |
| 메모리 writer의 반복 가능성 평가 | 높음 | 단일 에이전트의 독자적 연구를 더 완결하고 채널 선택과 연결 |
| Equivariant + MAML | 제한적 | 독립적인 새 연구로 가치가 있으나 공통 주장의 핵심 증거를 직접 보강하지 않음 |
| 신규 환경 및 알고리즘의 광범위한 추가 | 낮음 | 5페이지와 5분의 분량 제약을 악화시킬 수 있음 |

원자료 검증 이후에도 필요한 추가 작업이 있다면 실험 범위를 다음과 같이 제한하는 것이 적절하다.

1. Forced Oracle Probe에서 외부 rule ID와 GRU hidden state의 rule decoding을 구분하고, 가능하면 동일 checkpoint의 자연/강제 prefix에서 동일한 평가 query를 사용한다. Decoding 가능성이 곧 정책의 이용을 의미하지 않는다는 한계를 남긴다.
2. Forced HighEq의 첫 턴 강제 보상을 제외한 자유 구간 성능을 확인하고, high equilibrium과 low equilibrium을 각각 시작점으로 제공하는 대조를 고려한다. 정보 제공만으로 가능한 개선인지, 공동 행동의 초기 조건이 직접 원인인지 구분한다.
3. Action-Relative는 6 LOOR×3시드의 최종 체크포인트와 중간 성능을 분리하고, Concat 및 가능하면 순열 증강 대조군과 예산을 통제한다. holdout 데이터로 최종 체크포인트를 고른 뒤 동일 평가를 최종 일반화 결과로 보고하면 선택 편향이 발생하므로 별도 validation holdout을 사용한다.
4. 즉시 보상 편향은 동률 처리, 보상 크기, 반복 가능성의 효과를 분리한다. writer 변경은 동일 reader/정책/학습량 아래 비교한다.

현재는 새로운 알고리즘을 더 추가하기보다 양측의 핵심 주장과 원자료를 확정하고 상충하는 결과를 해석하는 편이 가치가 크다.

---

## 10. 수정된 보고서 및 발표 구성

### 10.1. 5페이지 보고서

브리핑은 다섯 층위를 설명하기 위해 거의 모든 신규 연구를 본문에 포함한다. 5페이지와 5분의 제약을 고려하면 실험 결과의 과밀화가 우려된다.

| Section | 분량 | 중심 내용 |
|---|---:|---|
| Introduction | 0.5p | 초기 가설 및 연구 질문의 발전 |
| Experimental Settings | 0.7p | 두 프로젝트의 독립적인 환경, 방법론, 비교군 |
| Benefits of Meta-Learning | 0.7p | 경험 활용 및 능동 탐색의 성공 사례 |
| Diagnosing Adaptation Failures | 1.2p | 강제 발견, 기억 교체, 피드백 차단, 검증된 경우 강제 probe |
| Transferable Structure and Its Limits | 1.2p | Relative, Equivariance, 다양성, 전략적 한계 |
| Discussion and Conclusion | 0.7p | 통합 결론, 한계 및 메타러닝 방식의 차이 |
| 합계 | 5.0p | 참고문헌 포함 여부에 따라 재조정 |

Bilevel과 MAML의 세부 구현 및 고차 미분 분석은 독립적으로 가치 있는 결과이지만 공동 연구의 핵심 서사에 모두 포함할 필요는 없다. 단일 에이전트의 메모리 아키텍처 비교 역시 핵심 대조군 위주로 본문에 넣고 상세 실험은 코드 저장소에 연결한다. 참고문헌과 appendix가 허용되는 범위는 최종 과제 지침에서 확인한다.

### 10.2. 5분 발표 구성 제안

| 시간 | 주요 내용 |
|---|---|
| 0:00–0:35 | 연구 동기, 초기 가설, 연구 질문의 발전 |
| 0:35–1:15 | 두 실험 환경과 성공 사례 |
| 1:15–2:35 | 공통 적응 실패 및 개입 연구 (Memory OFF, Early-Mask, Forced Discovery/Probe) |
| 2:35–3:45 | 관계적 표현과 다양성, 구조 일반화 |
| 3:45–4:30 | 즉시 보상 함정, 조정 실패 등 작동 경계 |
| 4:30–5:00 | 결론 및 한계 |

발표의 시간과 보고서의 분량을 두 연구의 실험 개수 비율대로 배분하지 않는다. 동일한 주장에 대한 대등한 증거가 존재하면 같은 그림에서 비교하고, 어느 한쪽에 특유한 발견이면 독립적인 결과로 제시한다.

### 10.3. 그림 선택

- Figure 1: 두 환경의 관측/행동/보상 및 적응 경로. 단일 에이전트와 멀티에이전트를 나란히 제시.
- Figure 2: 성공 사례와 적응 실패. B0/Hypernetwork의 후반 성공, R3의 Oracle/aux/vanilla/mask/prior를 별도 패널로 제시.
- Figure 3: 동일 checkpoint 개입과 강제 경험의 효과. 서로 다른 단위(발견률, 완료 확률, return)를 독립 축에 표기.
- Figure 4: 구조적 일반화와 경계. Action-Relative의 중간 결과 및 Equivariance의 상대별 성능, D-031 또는 검증된 λ sweep 중 핵심 하나를 선택.

그림 수가 제한되면 Figure 1과 Figure 2를 통합할 수 있다. 신규 forced_bridge가 검증되지 않는 경우 Figure 3은 기존의 저장소 확인 결과만으로 완결하도록 한다.

---

## 11. 최종 평가

| 평가 항목 | 판단 |
|---|---|
| 통합 연구 질문 | 적절함 |
| 두 프로젝트의 실험적 연결 | 크게 개선됨. 신규 bridge 원자료는 추가 확인 필요 |
| 초기 프로포절과의 연속성 | 유지되나 H1 강조 필요 |
| 5층위 프레임워크 | 개념적 재구성 필요 |
| 양측 연구의 대등한 해석 | 추가 조정 필요 |
| 인과 해석의 엄밀성 | 일부 과도한 주장 존재 |
| 관계적 일반화 결론 | 유망하나 동료 측의 최종 확인 필요 |
| 추가 알고리즘/환경의 필요성 | 낮음 |
| 최종 보고서 작성 준비 | 충분한 연구 결과 확보. 원자료 동결 및 핵심 주장 정리 필요 |

최종적으로 통합 연구의 중심 명제를 다음과 같이 정리하는 것이 적절하다.

> Meta-RL can accelerate adaptation, but learning from previous tasks does not necessarily produce a policy that responds effectively to new experience. Our experiments show that experience acquisition, experience utilization, and structural generalization are distinct challenges, whose importance depends on both the learned agent and the environment.

메타 강화학습은 빠른 적응을 가능하게 하지만, 과거 과제에서의 학습이 새로운 경험에 효과적으로 대응하는 정책의 형성을 보장하지는 않는다. 경험의 획득, 활용 및 구조적 일반화는 서로 구분되는 문제이며, 각각의 중요성은 에이전트의 학습 방식과 환경의 구조에 의존한다.

브리핑의 제목인 *What Must Meta-RL Learn to Adapt?*은 유지할 만하다. 다만 무엇을 반드시 학습해야 하는지를 이미 확정했다는 식으로 결론을 내리기보다는, 여러 독립적인 실험을 통해 유효한 적응 능력의 구성 요소와 한계를 밝힌 연구로 제시하는 것이 증거에 충실하다.

특히 공통 연구에서 주장할 수 있는 것과 한쪽 연구만의 개별 결과를 명확히 분리해야 한다. 단일 에이전트의 기억과 writer에 대한 깊은 분석, 멀티에이전트의 규범적 탐색 기준과 전략적 경계에 대한 분석은 그 자체로 각 연구의 가치다. 두 프로젝트를 하나로 연결하기 위해 어느 한쪽의 연구 범위나 성과를 다른 쪽에 억지로 맞출 필요는 없다.

---

## 12. 근거 파일 및 재현성 확인 목록

아래 GitHub 링크는 이번에 확인한 커밋에 고정했다. 저장소의 이후 갱신을 이번 리뷰의 검증과 혼동하지 않도록 한다.

### 12.1. Memory-MARL

기준 커밋: [`5988067bfb4c48e29a1908747aa8deaff9f5c356`](https://github.com/kevinkai1220/memory-MARL/commit/5988067bfb4c48e29a1908747aa8deaff9f5c356)

- [README.md](https://github.com/kevinkai1220/memory-MARL/blob/5988067bfb4c48e29a1908747aa8deaff9f5c356/README.md)
- [single-agent-combo-world.md](https://github.com/kevinkai1220/memory-MARL/blob/5988067bfb4c48e29a1908747aa8deaff9f5c356/docs/single-agent-combo-world.md) — 주 연구 결과와 환경 및 방법
- [unseen-diagnosis.md](https://github.com/kevinkai1220/memory-MARL/blob/5988067bfb4c48e29a1908747aa8deaff9f5c356/docs/unseen-diagnosis.md) — LOOR 강제 발견, 기억 교체, Memory OFF의 직접 근거
- [evidence-notes.md](https://github.com/kevinkai1220/memory-MARL/blob/5988067bfb4c48e29a1908747aa8deaff9f5c356/docs/evidence-notes.md) — 학습 예산, writer, CL, auxiliary 비교 조건
- [immediate-reward-bias.md](https://github.com/kevinkai1220/memory-MARL/blob/5988067bfb4c48e29a1908747aa8deaff9f5c356/docs/immediate-reward-bias.md) — 보상 함정, full/fast 비교, 보상 동률 처리 및 변형 실험
- [follow-ups.md](https://github.com/kevinkai1220/memory-MARL/blob/5988067bfb4c48e29a1908747aa8deaff9f5c356/docs/follow-ups.md) — W4, Relative 등의 미완료 범위
- [generalization-checkpoints.csv](https://github.com/kevinkai1220/memory-MARL/blob/5988067bfb4c48e29a1908747aa8deaff9f5c356/results/generalization-checkpoints.csv)
- [unseen-forced-by-rule-seed.csv](https://github.com/kevinkai1220/memory-MARL/blob/5988067bfb4c48e29a1908747aa8deaff9f5c356/results/unseen-forced-by-rule-seed.csv)
- [unseen-swap-by-rule-seed.csv](https://github.com/kevinkai1220/memory-MARL/blob/5988067bfb4c48e29a1908747aa8deaff9f5c356/results/unseen-swap-by-rule-seed.csv)
- [unseen-exploration-by-rule-seed.csv](https://github.com/kevinkai1220/memory-MARL/blob/5988067bfb4c48e29a1908747aa8deaff9f5c356/results/unseen-exploration-by-rule-seed.csv)
- [reward-bias-checkpoints.csv](https://github.com/kevinkai1220/memory-MARL/blob/5988067bfb4c48e29a1908747aa8deaff9f5c356/results/reward-bias-checkpoints.csv)

### 12.2. MultiAgent_MetaRL_Project

기준 커밋: [`89cf9c37e9c2fa1e5cbdd621f35f2f8862996c9a`](https://github.com/Kim-YoungIn/MultiAgent_MetaRL_Project/commit/89cf9c37e9c2fa1e5cbdd621f35f2f8862996c9a)

- [PROGRESS.md](https://github.com/Kim-YoungIn/MultiAgent_MetaRL_Project/blob/89cf9c37e9c2fa1e5cbdd621f35f2f8862996c9a/PROGRESS.md)
- [PRIOR_FINDINGS.md](https://github.com/Kim-YoungIn/MultiAgent_MetaRL_Project/blob/89cf9c37e9c2fa1e5cbdd621f35f2f8862996c9a/docs/PRIOR_FINDINGS.md)
- [SPEC.md](https://github.com/Kim-YoungIn/MultiAgent_MetaRL_Project/blob/89cf9c37e9c2fa1e5cbdd621f35f2f8862996c9a/docs/SPEC.md)
- [project_guideline.txt](https://github.com/Kim-YoungIn/MultiAgent_MetaRL_Project/blob/89cf9c37e9c2fa1e5cbdd621f35f2f8862996c9a/docs/course/project_guideline.txt)
- [R3 matched budget/N10 methods](https://github.com/Kim-YoungIn/MultiAgent_MetaRL_Project/blob/89cf9c37e9c2fa1e5cbdd621f35f2f8862996c9a/results/p3_u4_r3/tables/p3_r3_n5_n10_methods.csv)
- [U4 noise matched methods](https://github.com/Kim-YoungIn/MultiAgent_MetaRL_Project/blob/89cf9c37e9c2fa1e5cbdd621f35f2f8862996c9a/results/p3_u4_r3/tables/u4_noise_matched_methods.csv)
- [Forensic Audit B — same-checkpoint mask contrasts](https://github.com/Kim-YoungIn/MultiAgent_MetaRL_Project/blob/89cf9c37e9c2fa1e5cbdd621f35f2f8862996c9a/results/forensic_audit/tables/exp6_same_ckpt_mask_contrasts.csv)
- [Forensic Audit A — dual_eq forensics](https://github.com/Kim-YoungIn/MultiAgent_MetaRL_Project/blob/89cf9c37e9c2fa1e5cbdd621f35f2f8862996c9a/results/forensic_audit/tables/exp3b_dual_eq_forensics.csv)
- [Forensic Audit A — dual_eq contrasts](https://github.com/Kim-YoungIn/MultiAgent_MetaRL_Project/blob/89cf9c37e9c2fa1e5cbdd621f35f2f8862996c9a/results/forensic_audit/tables/exp3b_dual_eq_contrasts.csv)
- [Forensic Audit C — recovery contrasts](https://github.com/Kim-YoungIn/MultiAgent_MetaRL_Project/blob/89cf9c37e9c2fa1e5cbdd621f35f2f8862996c9a/results/forensic_audit/tables/u4_recovery_contrasts.csv)
- [Exp 3B controls](https://github.com/Kim-YoungIn/MultiAgent_MetaRL_Project/tree/89cf9c37e9c2fa1e5cbdd621f35f2f8862996c9a/results/exp3b_controls)
- [D-031 factorial contrasts](https://github.com/Kim-YoungIn/MultiAgent_MetaRL_Project/blob/89cf9c37e9c2fa1e5cbdd621f35f2f8862996c9a/results/exp3b_d031_n10/tables/d031_factorial_contrasts.csv)
- [N10 headline contrasts](https://github.com/Kim-YoungIn/MultiAgent_MetaRL_Project/blob/89cf9c37e9c2fa1e5cbdd621f35f2f8862996c9a/results/exp3b_d031_n10/tables/n10_headline_contrasts.csv)
- [TASK-018 implementation report](https://github.com/Kim-YoungIn/MultiAgent_MetaRL_Project/blob/89cf9c37e9c2fa1e5cbdd621f35f2f8862996c9a/handoff/reports/TASK-018_exp3b_d031_n10_impl.md) — cyclic self_xseed의 시드 의존성 및 통제 설계
- [Stage-Lock methods, 오류 수정 후](https://github.com/Kim-YoungIn/MultiAgent_MetaRL_Project/blob/89cf9c37e9c2fa1e5cbdd621f35f2f8862996c9a/results/exp4b_compact_multibarrier/tables/stage_lock_methods.csv)
- [U3-A Bilevel auxiliary](https://github.com/Kim-YoungIn/MultiAgent_MetaRL_Project/tree/89cf9c37e9c2fa1e5cbdd621f35f2f8862996c9a/results/u3_bilevel_aux)
- [U3-B semantic MAML methods](https://github.com/Kim-YoungIn/MultiAgent_MetaRL_Project/blob/89cf9c37e9c2fa1e5cbdd621f35f2f8862996c9a/results/u3b_maml_vs_incontext/tables/semantic_maml_methods.csv)
- [U3-B semantic MAML contrasts](https://github.com/Kim-YoungIn/MultiAgent_MetaRL_Project/blob/89cf9c37e9c2fa1e5cbdd621f35f2f8862996c9a/results/u3b_maml_vs_incontext/tables/semantic_maml_contrasts.csv)
- [기존 통합 분석](https://github.com/Kim-YoungIn/MultiAgent_MetaRL_Project/blob/89cf9c37e9c2fa1e5cbdd621f35f2f8862996c9a/handoff/reviews/MetaRL_Integrated_Research_Analysis.md)

### 12.3. 아직 확인해야 하는 신규 근거

- [ ] `forced_bridge` 결과를 포함한 커밋 SHA 및 manifest 확보
- [ ] `r3_forced_probe_*.csv`: 강제 prefix, 외부 식별률, 내부 상태 및 자유 구간 return 정의
- [ ] `exp3b_forced_symmetry_*.csv`: 강제 행동, 비교 구간, 라벨 및 관측 변환, 상한의 정의
- [ ] `similarity_lambda_*.csv`: 보수 행렬, 균형 변화점 유도, 평가 조건 및 paired contrasts
- [ ] 17개 연구/116개 테스트 기록의 해당 커밋과 테스트 로그
- [ ] 동료 측 Relative 최종 결과 및 seed/fold별 근거
- [ ] 보고서 분량 제한에서 참고문헌과 부록의 포함 여부

본 리뷰는 첨부 브리핑 및 프로포절과 GitHub의 확인 가능한 결과에 대한 문서 검토다. 직접적인 학습 재실행, 신규 `forced_bridge` 코드의 검증, 116개 유닛 테스트의 재현은 수행하지 못했다. 신규 연구가 push되면 이 문서의 브리핑 보고값을 원자료와 다시 대조해야 한다. 기존 연구 파일 및 GitHub는 변경하지 않았다.
