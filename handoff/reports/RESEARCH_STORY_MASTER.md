# 전체 연구 스토리 마스터 — 초기 프로포절에서 21개 봉인 연구까지

> **통합 핵심 질문 (Joint Team Theme):** *메타 강화학습(Meta-RL)은 무엇을 배워야 새로운 과제와 상대에 적응할 수 있는가? 그리고 학습된 사전지식과 경험 처리 방식은 언제 적응을 가속하고, 언제 오히려 방해하는가?*
>
> **작성 기준:** 초기 팀 프로포절([RL_TeamProject_Proposal_metaRL_MA.docx](file:///home/archant/projects/MultiAgent_MetaRL_Project/docs/course/RL_TeamProject_Proposal_metaRL_MA.docx)) · 레거시 15개 연구(`archive/v0.9-legacy-studies`, [PRIOR_FINDINGS.md](file:///home/archant/projects/MultiAgent_MetaRL_Project/docs/PRIOR_FINDINGS.md)) · 현 저장소 21개 봉인 연구(`results/`) · 검증 참고문헌 48편([REFERENCES.md](file:///home/archant/projects/MultiAgent_MetaRL_Project/docs/REFERENCES.md)) · 동료 `memory-MARL` 접점([JOINT_TEAM_RESEARCH_BRIEFING.md](file:///home/archant/projects/MultiAgent_MetaRL_Project/handoff/reports/JOINT_TEAM_RESEARCH_BRIEFING.md)).

---

## 0. 한눈에 보는 연구 지도 (3층위 구분 + 5-키워드 여정)

본 프로젝트는 **선행 연구의 결과를 과장해 반복하지 않고**, 모든 실험을 세 층위로 투명하게 구분하여 서사를 구성한다.

| 층위 | 역할 | 본 프로젝트에서의 해당 내용 |
|---|---|---|
| **① 메타러닝의 이해 (선행 기법 재현·확인)** | 기존 문헌의 대표 메커니즘을 직접 구현·검증해 작동 조건을 몸으로 이해 | `RL²` vs `DRQN`, `Aux(y,r)` 보조 예측, `D-031` 다양성·노출량 트레이드오프, `Equivariance` 유도 편향, `U3-A/B` 2차 메타 경사·`MAML` |
| **② 프로포절 기반 독자 탐구·기전 진단 (중심축)** | 초기 프로포절의 H1·H2를 엄격히 시험하다 부딪힌 실패·역설의 원인을 직접 절개 | 레거시 **5대 평가 함정**, **Gate 0** 정밀 분리, **Layer 2** 활용 비중(`~87%`), `Exp 4` **동일 SHA 버퍼** 감사, `F3` **Early-Mask 역설**, 연속 **$\lambda$-Sweep**, `2×2` 절개 및 **사설 라벨 반전** |
| **③ 진단 기반 직접 처방과 경계 검증 (마무리)** | 진단에서 바로 도출된 환경 무관·추가 파라미터 0 처방을 설계하고 작동 경계까지 반증 | **Stage 1** `Equiv-Untie MAML2` (외곽 $S_4$ 공유 + 내적 슬롯 untying) · **Stage 2** `CCS-DiffTD/MI` (활용 손실 반증 경계 + `F1` 숨은 중앙값·상대보상 이동) |

```mermaid
flowchart TD
    P["0. 초기 프로포절: H1 다양성 · H2 재사용 구조 · 반복 게임 RL2"] --> A1["1막. 정직한 평가와 능동 탐색 (레거시 15개 -> 5대 함정 -> Gate 0 R0/R1/R3)"]
    A1 --> A2["2막. 경험의 획득 vs 활용 (PPO 붕괴 vs DRQN+Aux -> Layer2 87% · Exp4 동일버퍼 · F3 역설)"]
    A2 --> A3["3막. 다양성과 재사용 구조 (H1 D-031 · lambda-Sweep / H2 2x2 절개)"]
    A3 --> A4["4막. 관습 vs 근거 & 대칭 깨기 (사설 라벨 대역전 -> Equiv-MAML2 잠김 -> Stage 1 Equiv-Untie)"]
    A4 --> A5["5막. 작동 경계와 반증 (U4 채널 보정 · U2 SARSA · VoI eta 지도 -> Stage 2 CCS 반증)"]
    A5 --> E["결론: 메타러닝이 배워야 할 5가지 + 팀 통합(memory-MARL) 3차원 경계"]
```

---

## 프롤로그 — 출발점: 초기 프로포절의 질문과 가설

우리 팀(김영인·이시우·이제익)의 출발점은 단순하고 분명했다([RL_TeamProject_Proposal_metaRL_MA.docx](file:///home/archant/projects/MultiAgent_MetaRL_Project/docs/course/RL_TeamProject_Proposal_metaRL_MA.docx)).

- **초기 질문:** *"기존 강화학습은 낯선 게임 규칙이나 새로운 상대를 만나면 많은 상호작용을 필요로 한다. 다양한 멀티에이전트 게임을 메타러닝으로 학습하면, 처음 보는 과제에도 빠르게 적응하는 정책을 얻을 수 있는가?"*
- **초기 가설:**
  - **H1 (다양성):** 게임 규칙과 상대 정책의 다양성이 높을수록 미학습 과제 적응이 빨라진다.
  - **H2 (재사용 구조):** 전이는 단순 과제 개수가 아니라 *재사용 가능한 상호작용 패턴*에 달려 있다.
- **초기 계획의 핵심 약속:** *"파일럿에서 후보 과제가 실제로 상호작용 이력을 요구하는지 먼저 점검하고, 그렇지 않으면 과제를 수정하며, 성공뿐 아니라 실패한 전이도 다음 실험의 근거로 삼는다."*

이 마지막 문장이 프로젝트 전체의 방향을 결정했다. **단순히 메타러닝이 이기는 예쁜 그래프를 찾지 않고, 실패가 나올 때마다 "왜 실패했는가?"를 끝까지 파고든 결과** 아래의 5막 이야기가 만들어졌다.

---

## 1막. 정직한 평가와 능동 탐색의 조건 (`Honest Evaluation & Active Probing`)

### ① 기존 기대 (메타러닝의 이해)
`RL²`(Duan et al., 2016)류 순환 메타 강화학습을 다양한 반복 게임에 노출하면, 에피소드 초반에 상대와 규칙을 탐색해 빠르게 최적 전략으로 전환할 것이라 기대했다. 이를 확인하기 위해 레거시 v0.1–v0.9에서 4세대에 걸쳐 **15개 연구**(메모리-1 게임, `D-031` 375-fit 다양성 실험, 교차 문맥 `adapt_v1`, 96턴 `fast_exploration` 및 동역학 전이)를 수행했다.

### ② 예상 밖 실패와 5대 함정 진단 (프로포절 기반 독자 발견)
15개 레거시 연구를 사후 통합 감사한 결과([PRIOR_FINDINGS.md](file:///home/archant/projects/MultiAgent_MetaRL_Project/docs/PRIOR_FINDINGS.md)), 메타 탐색기는 보편적 빠른 적응을 보여 주지 못했고 **겉보기 성과 뒤에 5가지 구조적 함정**이 숨어 있었다.

1. **평균 vs 중앙값의 착시:** 96턴 패널(4,608 / 2,304 게임)에서 메타 탐색기는 Student 대비 **평균 `+0.446 / +0.428`**로 이기는 듯 보였지만, **중앙값은 `-0.144 / -0.142`**, 승률은 **`40.1% / 40.6%`**로 과반 이상에서 패배했다. 한 계열(`reciprocity`)의 극단적 우측 꼬리가 평균을 끌어올린 착시였다.
2. **단순 기준선(UCB)에 패배:** 96턴에서 `UCB` 대비 **`-0.176 / -0.094`**로 졌고, 피드백을 가린 `Masked Teacher`와의 차이도 `+0.00097` AUC로 미미했다.
3. **수동 정보 ≠ 능동 탐색 필요:** 정확한 2턴 오라클 감사 결과(`results/legacy_summary/oracle.csv`), 96쌍 중 62쌍은 첫 보상을 보면 이득이 있었지만 **탐색을 위해 첫 행동을 바꿔야 하는 과제는 단 6/96쌍(`6.3%`)**뿐이었다. 탐욕 행동만 해도 규칙이 저절로 드러나는 환경에서는 메타 탐색이 UCB를 이길 여지 자체가 거의 없다.
4. **탐색과 상대 형성(Opponent Shaping)의 혼동:** 메타 탐색기가 올린 장기 이득은 학생에게 더 좋은 정보를 줘서가 아니라 **상대방 보상까지 `+0.365 / +0.371` 함께 끌어올리며** 협력 궤적으로 유도한 효과였다(전이 신뢰도를 $d=0.6$으로 낮추자 장기 이득 `-0.399`가 증발).
5. **다양성과 노출량 희석의 혼동:** 고정 예산 `D-031`에서 훈련 규칙을 8→128개로 늘리자 오히려 성능이 `-0.01017` 하락했다. 규칙당 학습 노출이 줄어든 탓이었다.

### ③ 가설 수정과 재설계 (`Gate 0` 원칙 확립)
레거시의 실패를 버리지 않고 **연구 방법론의 전환점**으로 삼았다([SPEC.md](file:///home/archant/projects/MultiAgent_MetaRL_Project/docs/SPEC.md)):
- **Gate 0 (사전 오라클 검증):** 훈련 전에 정확한 유리수 동적계획법(`exact_dp.py`)으로 정보 가치($\text{VoI} > 0$)와 첫 행동 변경 필요성을 증명한 뒤 실험한다.
- **대조군 매칭 (`R0 / R1 / R3`):** 보상 구조는 똑같고 정보 구조만 다른 세 환경 — `R0`(안전 행동 `S`가 규칙을 수동 노출), `R1`(1회 유료 탐색 `P` 필요), `R3`(피드백에 따라 분기하는 2단계 적응 탐색 필수) — 를 설계하고, 모든 보고에 **평균·중앙값·승률·상대 보상**을 의무화했다.

> **1막에서 얻은 답:** *메타러닝이 탐색을 배웠다고 주장하려면, 먼저 "탐욕 행동이 이미 답을 알려주지 않는 환경(Gate 0)"과 "평균 착시·상대 형성을 분리하는 평가"가 전제되어야 한다.*

---

## 2막. 경험의 획득 vs 활용 (`Acquisition vs. Utilization`)

### ① 기존 기법 확인 (`R0/R1/R3` 핵심 실험)
Gate 0이 검증된 `R0/R1/R3`에서 프로포절의 출발 모델인 온폴리시 `RL²-PPO`와 오프폴리시 `DRQN`, 그리고 자기지도 보조 예측(`Aux(y)`, `Aux(r)`, `Aux(y,r)`)을 비교했다([methods.csv](file:///home/archant/projects/MultiAgent_MetaRL_Project/results/core_v3_sealed/tables/methods.csv), `p3_u4_r3`).
- **온폴리시 `RL²-PPO`의 완전 붕괴:** `R0/R1/R3` 모두에서(심지어 `691.2k` 전이로 예산을 맞춘 `R3`에서도) 안전 행동 `S`만 반복하며 **`4.80`**($\text{VoI 실현률 }\eta = 0.0\%$)에 고착되었다.
- **오프폴리시 `DRQN + Aux(y,r)`의 능동 탐색 달성:** `R3` (`N=10`, 동일 `691.2k`)에서 **`17.16`**(Bayes 최적 `17.575`, **$\eta = 96.8\%$**)을 달성하며 `DRQN vanilla (14.20)`·`UCB (-7.30)`·`RL²-PPO (4.80)`를 크게 앞섰다.
- 다단계 전환 환경인 6-행동 `Stage-Lock`에서도 순환 Bellman 타깃 버그를 수정한 뒤 `DRQN Uniform/Vanilla`가 **`81.88 / 79.13`**(오라클 `90.10`의 `90.9% / 87.8%`, 최종 잠금 해제 `98.8%`)까지 도달했다([stage_lock_methods.csv](file:///home/archant/projects/MultiAgent_MetaRL_Project/results/exp4b_compact_multibarrier/tables/stage_lock_methods.csv)).

### ② 예상 밖 역설: "정보를 떠먹여 줘도 쓰지 못한다" (독자 기전 진단)
여기서 진짜 흥미로운 질문이 떠올랐다. **`Aux(y,r)`가 잘하고 `PPO`나 `Exp 4`가 실패한 이유는 '정보를 못 모아서(획득)'인가, 아니면 '모은 정보를 못 써서(활용)'인가?** 세 가지 정밀 개입 실험이 예상 밖의 답을 주었다.

1. **Layer 2 `R3` 5×5 교차 활용 행렬 (`N=10`, `review_reinforcements`):**
   - `oracle_dp`가 규칙을 `100%` 식별하는 4턴 단서를 직접 수집해 넘겨줘도, **`rl2_ppo_691k`는 정답 공략률 `0.0%`**, 안전 행동 `S` `100%`(오라클 대비 갭 `14.52`, `10/10` 시드)에 머물렀다 *(단, 강제 궤적이 온폴리시 PPO에는 분포 외 입력일 수 있음을 유보)*.
   - 더 결정적으로, 수집기를 `oracle_dp`로 고정했을 때 **`aux_yr (18.16)`와 `vanilla (15.00)`의 차이가 `+3.16` (`t-CI [+0.15, +6.17]`)**인 반면, 수집기 교체 차이는 `+0.47`에 불과했다. 즉 **`Aux(y,r)` 이득의 약 `87%`는 더 나은 탐색이 아니라 수집된 경험을 내부에서 활용하는 표현력 이득**이었다.
2. **`Exp 4` 다중 장벽 동일 SHA-256 오프라인 버퍼 감사 (`215,040` 전이, 5/5 시드):**
   - 22-행동 3중 장벽(`Exp 4`)에서 모든 신경망 DRQN이 `12.80`($\eta = 0\%$)에 갇혔을 때, 과연 버퍼에 답이 없어서인지 검증했다. 5개 시드 버퍼 모두에 8개 Tier-3 해답이 `410–454`회씩 들어 있었고, **정확히 같은 바이트(동일 SHA-256)의 버퍼**를 받은 비특권 `StructuralPlanner`는 **`114.42`**(중앙값 `120.55`, `T3 = 95%`)를 뽑아낸 반면 오프라인 `DRQN vanilla/aux_yr`는 **`12.80` (`0%`)**에 고착되었다.
3. **동일 체크포인트 `Early-Mask` 역설 (`Exp 6A/6C`, `forensic_audit` & `review_reinforcements`):**
   - 전용 탐색 버튼이 없는 서수 게임 `F3 (stag_escalation)` × SARSA에서, 학습된 동일 체크포인트 `drqn_vanilla`의 **초반 8턴 피드백을 일부러 가려 버리자 보상이 `41.46 → 55.10` (`+13.64`, 5/5 시드, `t-CI [+6.84, +20.45]`)으로 오히려 급등**했다(`F1`에서는 `-17.39` 하락). `Exp 6A F3` Layer 2 4×4 행렬에서도 초반을 가린 차분한 8턴 궤적을 `aux_yr`에 넘겼을 때 **`20.69 → 27.88 / 27.94`**로 행렬 전체 최고점이 나왔다.

### ③ 팀원(`memory-MARL`)과의 강한 수렴
이 진단은 단일 에이전트 콤보 과제를 독립 연구한 동료 `memory-MARL`의 핵심 발견과 정확히 맞물린다:
- `Forced Discovery`: 강제로 성공 경험을 준 뒤 올바른 기억을 `100%` 조회하면서도 정답 완료 행동 확률이 **`0.35%`**에 그치는 **starter–completion shortcut** ↔ 우리의 `R3` Layer 2(`~87%` 활용 병목) · `Exp 4` 동일 버퍼(`114.4 vs 12.8`).
- `Memory OFF`: 최초 성공 전 메모리 조회만 끄자 미학습 콤보 발견률이 **`11.46% → 58.68%`**로 급등 ↔ 우리의 `F3` 동일 체크포인트 Early-Mask(`+13.64`).

> **2막에서 얻은 답:** *경험의 획득과 활용은 독립적인 병목이다. 메타러닝이 초반 탐색에 성공해도(또는 외부에서 완벽한 경험을 공급받아도), 내부 표현·신용 할당이 경험을 제대로 쓰지 못하면 적응은 실패하며, 때로는 섣부른 경험 반응이 오히려 적응을 망친다.*

---

## 3막. 다양성과 재사용 구조 (`Diversity & Factored Structure` — 프로포절 H1·H2 귀환)

2막에서 "경험을 활용하는 표현"의 중요성이 드러나자, 연구는 자연스럽게 초기 프로포절의 두 핵심 가설 **H1(다양성)**과 **H2(재사용 가능한 상호작용 구조)**를 가장 공정한 통제 아래 다시 시험하는 단계로 넘어갔다.

### ① H1 재검증: 다양성 vs 노출량 분리 (`D-031`)와 연속 구조 전이 ($\lambda$-Sweep)
- **레거시 혼동 해소 (`exp3b_d031_n10`, [d031_factorial_contrasts.csv](file:///home/archant/projects/MultiAgent_MetaRL_Project/results/exp3b_d031_n10/tables/d031_factorial_contrasts.csv)):** 4계열 × 2배 예산(`n4_b2`)을 2계열 × 1배 예산(`avg_pairs_b1`)과 비교해 **계열당 노출량을 일치**시키자, 4개 스위트 모두에서 양의 다양성 이득이 확인되었다(`in_dist/unseen_perm/unseen_params` `vs UCB +2.73~+2.81` 및 `self_xseed +3.47~+5.07`, 모두 `5/5` `SUPPORTED_POS`; `unseen_family`도 `vs UCB +3.27` `4/5` `SUPPORTED_POS`, 다만 welfare `t-CI [-0.25, +12.45]`는 0 포함). 동시에 같은 2계열 예산 안에서 `pairA − pairB`가 `unseen_family`에서 **`+9.56` (`vs UCB`) / `+13.59` (`self_xseed`, `5/5`)**까지 벌어져, **단순 개수보다 과제 분포의 구조적 정합성이 더 큰 효과**를 냈다.
- **연속 보수 보간 $\lambda$-Sweep (`forced_bridge`, [similarity_lambda_sweep.csv](file:///home/archant/projects/MultiAgent_MetaRL_Project/results/forced_bridge/tables/similarity_lambda_sweep.csv)):** `stag_hunt (λ=0)`에서 `chicken_anticoord (λ=1)`로 보수를 연속 이동시키며 정적 내쉬 균형 전이점을 통과시켜 보니, 전이 전(`λ=0, 0.25`)에는 협응 특화 `equiv_n2_pairA`가 앞섰으나(`self_xseed` welfare `51.52/20.14 vs 46.87/12.12`), **전이 후(`λ=0.75, 1.0`) `pairA`가 `6.25/6.88`로 붕괴할 때 4계열 `equiv_n4`는 `17.30/33.38`로 완전히 역전**했다(`vs UCB`도 `λ=1.0`에서 `23.26 vs 4.96`).

### ② H2 재검증: `EquivariantDRQN`과 2×2 기전 절개 (`exp3b`, `equiv_maml_ablation`)
- **기존 유도 편향 확인 (`N=10`):** 행동 라벨 순열에 등변($S_4$-equivariant)인 `EquivariantDRQN`은 상태 크기와 순열 증강을 맞춘 `OneHot-s128-aug` 대비 미학습 게임 계열에서 **`+5.27`** (`t-CI [4.52, 6.02]`, `10/10` 시드; welfare `+11.04`) 앞섰다.
- **2×2 기전 절개 (독자 진단, `equiv_maml_ablation`, `N=5`):** "도대체 `Equivariant`의 *무엇*이 일반화를 만드는가?"를 분해하기 위해 *(A) 행동별 분리 슬롯 메모리* vs *(B) 엄격한 $S_4$ 가중치 공유* vs *(C) 슬롯 간 풀링*을 2×2로 잘라 비교했다:
  - **행동별 분리 슬롯 + 관계 풀링(`slot_unshared_pool_aug − onehot_s128_aug`)**이 4개 스위트 모두 `5/5` `SUPPORTED_POS` (`in_dist +1.50`, `unseen_perm +1.71`, `unseen_params +2.53`, **`unseen_family +5.90` → `15.28` vs `equiv 15.07`**)로 **미학습 게임 일반화의 주력 엔진**이었다.
  - **엄격한 가중치 공유(`equiv_shared_pool − slot_unshared_pool_aug`)**는 `in_dist/unseen_perm`에 `+1.19/+1.15`와 `4×` 파라미터 효율(`14.3k vs 57.2k`)을 주었지만, 놀랍게도 `dual_eq_battle` 자기대전에서는 **`-10.07` (`19.39 vs 29.46`, `5/5` 하락)**을 유발했다!
- **팀원(`memory-MARL`) 접점:** 동료가 절대 행동 ID shortcut을 깨기 위해 도입한 **`Action-Relative`** 관계 점수화(강제 발견 후 후반 성공 `0.39 → 5.66`)가 바로 멀티에이전트의 **행동별 분리 관계 표상**과 같은 원리로 수렴한다.

> **3막에서 얻은 답:** *H1(다양성)은 노출량 희석을 통제하고 균형 구조가 바뀌는 영역에서 조건부로 성립하며, H2(재사용 구조)의 핵심 엔진은 행동 ID를 통째로 외우지 않고 행동별 슬롯 관계로 분해하는 표상이다. 그런데 바로 이 지점에서 4막의 새로운 수수께끼가 열렸다.*

---

## 4막. 관습 vs 근거, 그리고 대칭 깨기 (`Convention vs. Grounding & Symmetry Breaking`)

### ① 예상 밖 수수께끼: "왜 덜 대칭적인 모델이 자기대전 1위일까?"
3막의 2×2 절개에서 `slot_unshared_pool_aug`가 `dual_eq_battle` 자기대전 1위(`29.46`)였고, 앞선 `forced_bridge`에서도 공유 라벨 자기대전에서는 `OneHot (25.87)`이 `Equiv (14.42)`을 이겼다. 동시에 2차 메타 최적화(`equiv_maml_ablation` 후보 2, float64 FD `3.60e-10`)를 적용해 보니 **엄격한 $S_4$ 공유 모델 `Equiv-MAML2`는 `K=0..8` 샷을 주어도 자기대전에서 `12.88 → 12.85`로 전혀 대칭을 깨지 못했고**, 비공유 `OneHot-MAML2`만 단 `K=1` 에피소드 만에 `9.19 → 25.99 → 26.58`로 급등했다.

### ② 관습 vs 근거의 결정적 반전 (독자 진단 — `forced_bridge` + Stage 1 Part A)
이 승리가 **진짜 근거 기반 조정(grounded coordination)**인지, 아니면 두 에이전트가 우연히 공유한 **행동 번호 관습(index convention)** 덕분인지 가리기 위해, 두 플레이어가 서로 독립적인 사설 행동 번호를 보게 하는 **`independent_partner_labels`** 감사와 **단 1턴 강제 협응 큐(`forced_turn1_high_eq_cue`)**를 투입했다.

- **`OneHot`의 붕괴와 `Equiv`의 재역전 (`forced_bridge`, `N=10`):** 사설 라벨에서 `OneHot`은 **`25.87 → 6.93` (`-18.94`, `10/10`)**으로 무너졌고, `Equiv`는 **`14.42 → 22.55` (`+8.13`, `9/10`)**로 역전했다(`+15.62`, `10/10`). 1턴 협응 큐만 주면 `Equiv×Equiv`는 **`48.64 / 52.80`**(중앙값 `100%`)까지 즉시 회복했다.
- **Stage 1 Part A — `slot_unshared_pool_aug`의 가면 벗기기 (`equiv_untie_maml`, `N=5`):**
  공유 라벨 1위였던 `slot_unshared_pool_aug (29.46)`를 사설 라벨에 넣자 **`16.67` (`-12.79` 급락, `equiv_shared_pool 22.41`에 `0/5` 전패)**로 반전되었다! 순열 증강을 해도 비공유 슬롯 가중치에 **잔여 인덱스 관습 의존**이 남아 있었던 것이다. 반면 가장 작은 엄격 공유 모델 **`equiv_shared_nopool` (`7.1k` params)**이 사설 라벨 **`26.46`**(중앙값 `30.80`) 1위와 1턴 큐 **`52.80/52.80` (`100%`, `5/5`)**을 달성했다(`onehot_s128_aug`는 `6.31` 붕괴).

### ③ Stage 1 직접 처방: `Equiv-Untie MAML2` (선행 연구에 없는 구조적 해법 & 한계 검증)
진단은 명확했다. **메타 초기화(외곽)에서는 엄격한 $S_4$ 등변성이 사설 라벨 일반화를 지켜주지만, 테스트 시점 적응(내적)에서는 같은 등변 제약이 대칭 깨기를 가로막는다.**
그래서 **추가 외곽 파라미터 `0`개**로, 외곽 메타 초기화는 엄격한 $S_4$ 공유를 유지하되 내적 2차 MAML 경사 하강에서만 슬롯별(또는 헤드만) 가중치 묶음을 푸는 **`Equiv-Untie MAML2` / `Equiv-Untie-Head MAML2`**를 구현·검증했다([TASK-026](file:///home/archant/projects/MultiAgent_MetaRL_Project/handoff/reviews/TASK-026_equiv_untie_audit.md), [TASK-027](file:///home/archant/projects/MultiAgent_MetaRL_Project/handoff/reports/TASK-027_equiv_untie_analysis.md), float64 FD `< 1e-7`, Opponent-Restored CRN, `N=5`):

- **성공 (`vs UCB` & 공유 라벨 대칭 깨기):**
  - `vs UCB`에서 `equiv_maml2`의 정체(`unseen_params 3.43 → 2.66`)를 돌파: `equiv_untie_maml2`가 `unseen_params` **`K=1 (+1.74)` · `K=4 (+2.74)`**, `equiv_untie_head_maml2`가 `unseen_family` **`K=8 (+2.00)`** (`모두 5/5 SUPPORTED_POS`), `K=0`에서는 3개 스위트 모두 `onehot` 대비 `+2.86..+3.30` 우위.
  - 공유 라벨 `dual_eq_battle`에서 `equiv_maml2`가 `13.32 → 13.25`(`div=0`)로 묶여 있을 때, **헤드만 푼 `equiv_untie_head_maml2` (`gru_div=0, head_div=0.044`)가 `11.60 → 18.41 → 20.08 → 18.98` (`+5.73` vs `equiv` at `K=8`, `5/5`)**로 올라 4배 큰 `slot_unshared_maml2 (19.06/18.91/17.10)`와 대등한 대칭 깨기를 달성했다.
- **정직한 경계 (실패 조건):**
  - `vs UCB` 12개 셀 모두에서 모든 MAML 변형은 여전히 `ucb_vs_ucb` 미만이다.
  - **독립 사설 라벨 자기대전**에서 `onehot_maml2`는 `-17.04 → -14.71`로 완전 붕괴했고, `equiv_untie/head`는 `K=1`에 `+5.53/+6.15` (`9.17/10.06`) 반등했지만 **`K=4, 8`에서는 비정상 자기대전 지원 궤적에 과적응해 `1.20/1.43`, `7.85/4.84`로 하락**했다(`slot_unshared_maml2`가 `11.85/10.63`으로 상대 우위).

> **4막에서 얻은 답:** *등변성은 사설 라벨 일반화를 지키지만 동시에 대칭 깨기 자유도를 닫는다. 외곽 등변 초기화 + 내적 선택적 대칭 깨기(`Equiv-Untie`, 특히 헤드 untying)는 파라미터 증가 없이 이 긴장을 완화하지만, 비정상 자기대전 다회 업데이트(`K=4,8`)에서는 새로운 불안정 경계를 만난다.*

---

## 5막. 작동 경계와 반증 (`Calibration, Non-Stationarity & Falsification Boundaries`)

마지막 막은 **"그래서 메타러닝은 어디까지 작동하고, 어디서 멈추는가?"**를 네 축의 경계 실험과 Stage 2 반증 검증으로 못 박는다.

### ① 채널 신뢰도·비정상 상대·2차 Bilevel의 작동 경계
1. **관측 오염과 채널 보정 (`U4`, `p3_u4_r3`):** `R3` 관측 잡음 $d=0.6$에서 무잡음 훈련 `aux_yr`는 **`-15.46`**으로 붕괴(오공략 후 전환 `7.6%`)하지만, 잡음 매칭 `U4`는 **`+5.07` (`+20.53` 회복**, 전환 `33.7%`)을 달성했다. 보상 채널을 차단하면 전환율이 `3.0%` (`-30.7%p`)로 떨어져 보상 피드백 기반 교정임을 인과 확인했다 *(단, 안전 기준선 `4.80` 대비 우위는 `INCONCLUSIVE`, $\eta = 0.037$)*.
2. **학습 상대(SARSA)에서의 사전지식 vs 에피소드 내 적응 (`U2`, `exp6c_matched`):** `F1×SARSA`는 `prior_share = 94.0%` (`memory_lift = +43.50`)로 사전 정책만으로 대부분 달성되지만, **`F3×SARSA`에서는 진짜 에피소드 내 적응(`adapt_lift = +9.67 / +20.30`)**이 발생한다.
3. **고차 Bilevel 보조 목표 탐색 (`U3-A`, `u3_bilevel_aux`, FD `≤ 4.41e-6`):** 1-step Bilevel(`M=1`)은 `R3`에서 1차 코사인 대비 `+3.14`, `6B` 패밀리 게이트 분리를 `13×` 개선했으나, 2-step HVP(`M=2`)는 이동 타깃 TD 잡음 탓에 외곽 기울기 SNR이 반감되었다.
4. **10개 벤치마크 통합 VoI 실현률 $\eta$ 지도 ([unified_voi_eta_table.csv](file:///home/archant/projects/MultiAgent_MetaRL_Project/results/review_reinforcements/tables/unified_voi_eta_table.csv)):**
   `R0/R1 (1.000)` → `R3 N=10 (0.968)` → `Stage-Lock P2 (safe proxy 0.898)` → `U4 d=0.3 (0.799)` → `Exp 6A F1 (0.633)` → `Exp 6A F3 (0.204)` → `U4 d=0.6 (0.037)` → `Exp 4 Multi-Barrier (0.000)`.

### ② Stage 2 반증 실험: 환경 무관 활용 손실 `CCS`의 정직한 경계 (`study_ccs_utilization`)
2막의 활용 병목(`~87%`)을 환경 특화 보조 헤드(`Aux(y,r)`)나 추가 파라미터 **0개**로 풀 수 있는지 시험하기 위해, 배치 내 문맥 차분 TD(`CCS-DiffTD`)와 문맥-행동 상호정보량(`CCS-MI`)을 3개 트랙에서 검증하고 Codex 독립 분석([TASK-028](file:///home/archant/projects/MultiAgent_MetaRL_Project/handoff/reviews/TASK-028_ccs_audit.md), [TASK-029](file:///home/archant/projects/MultiAgent_MetaRL_Project/handoff/reports/TASK-029_ccs_analysis.md))으로 교차 확인했다:

- **Track 1 (`R3` DRQN & PPO):** `DRQN`에서 `CCS-Both`가 오라클 단서 후 갭을 `5.78 → 2.57`, 정답 공략률을 `61.5% → 81.5%`로 끌어올리는 **방향성은 보였으나 `N=5` 분산으로 6개 `vs vanilla` 대조 모두 `INCONCLUSIVE`**이며, `aux_yr (18.44)`에는 **`-2.53` (`0/5`, `SUPPORTED_NEG`)**로 밀렸다. **`PPO`는 `4.80/4.00` (`0%` 공략)으로 정확 `RESOLVED_NULL`**이었다.
- **Track 2 (`Exp 4` 동일 SHA-256 오프라인 버퍼):** 4개 오프라인 1-step DRQN 전부 **`12.80` (`T3=0%`, `RESOLVED_NULL`)** vs `StructuralPlanner 114.42` (`T3=95%`). 다중 장벽 실패가 단순 문맥 민감도 부족이 아님을 반증으로 확정했다.
- **Track 3 (`Exp 6A` 양면 안전 대조):** `F3` 붕괴는 없었으나(`29.18–29.94`, 중앙값 `34.80`), **`F1`에서 평균은 평탄(`26.05/25.62 vs 26.12`)하면서도 `CCS-DiffTD`·`aux_yr`만 중앙값(`17.15→6.30`, `-10.85`)과 상대 보상(`57.71→38.42/39.35`, `-19.29`)이 급락**하는 분포 이동을 잡아냈다(`CCS-MI`는 `16.70/56.10` 유지). **1막에서 레거시가 경고한 "평균만 보지 마라"는 교훈으로 스토리가 다시 닫힌다.**

> **5막에서 얻은 답:** *메타러닝의 적응 능력은 연속적인 VoI $\eta$ 스펙트럼 위에서 채널 잡음·장기 신용 할당·온폴리시 붕괴·평균-중앙값 왜곡이라는 분명한 경계를 가진다. 단순 문맥-민감 손실만으로는 환경 예측(`Aux(y,r)`)이나 구조적 계획기(`StructuralPlanner`)를 대체할 수 없다.*

---

## 에필로그 — 최종 결론 & 스토리 빈 구멍(Gap) 점검

### 「메타러닝은 무엇을 배워야 적응할 수 있는가?」에 대한 우리의 5가지 답
1. **정보 가치에 맞는 탐색 (Active Probing):** 수동 정보나 상대 형성이 아닌, Gate 0에서 검증된 능동 정보 획득.
2. **수집된 경험의 실제 활용 (Experience Utilization):** 오프폴리시 학습과 표현 구조(`Aux(y,r)` 이득의 `~87%`)가 뒷받침되지 않으면 정보를 받아도 쓰지 못한다.
3. **행동 ID를 넘어선 분리 관계 구조 (Factored Relational Structure) + 정합적 다양성 (H1·H2):** 노출량 희석을 피한 다양성과 슬롯별 관계 표상이 미학습 일반화의 주력이다.
4. **초기화의 대칭성과 적응 시점의 대칭 깨기 (Symmetry vs. Symmetry Breaking):** 사설 라벨 일반화에는 엄격한 등변성이 필요하지만, 조정·적응에는 내적 대칭 깨기(`Equiv-Untie`)가 필요하다.
5. **보정과 정직한 다중 지표 평가 (Calibration & Multi-Metric Honesty):** 잡음 채널 보정(`U4`), 비정상 상대 구분(`U2`), 그리고 평균 뒤에 숨은 중앙값·상대보상 왜곡 감시(레거시 · `Exp 6A F1`).

### 스토리 빈 구멍(Gap) 점검 — 추가 실험이 실제로 필요한가?
전체 5막을 놓고 볼 때 **핵심 서사는 이미 모든 막이 봉인된 증거와 Codex 교차 감사로 닫혀 있다.** 다만 Stage 2에서 Codex `TASK-029`가 짚은 3가지 미결 사항을 냉정하게 평가하면 다음과 같다:

| 후보 보강 실험 | 해결하는 질문 | 스토리 기여도 | 권장 판단 |
|---|---|---|---|
| **A. `R3` CCS `N=5 → N=10` 확장** | `CCS-Both`의 방향성 개선(`+3.21`)이 `N=10`에서 `SUPPORTED_POS`가 되는지, `INCONCLUSIVE`로 남는지 확정 | **중간** (Stage 2가 "완전 반증"이냐 "약한 보조 신호"냐를 더 깔끔히 확정; 단, `aux_yr`를 이기지는 못함) | 시간 여유가 있고 Stage 2 결론을 확실히 닫고 싶을 때 선택 |
| **B. `Exp 6A F1` 궤적·Restored 상대 감사** *(재훈련 0, 저장된 체크포인트 평가)* | `CCS-DiffTD`/`aux_yr`에서 중앙값(`6.30`)·상대보상(`38.4`)이 왜 떨어졌는지(상대 형성 vs 고위험 편중) 1분 내 인과 확인 | **높음 (가성비 최상)** — 1막의 "평균 vs 중앙값 · 상대 형성" 테마와 5막을 완벽히 수미상관으로 연결 | **가장 추천 (비용 최소, 스토리 완성도 상승)** |
| **C. `Exp 4` 오프라인 다단계(n-step/MC) 타깃 대조** | `Exp 4` 오프라인 `12.80` 붕괴가 정말 "1-step 백업" 때문인지 직접 테스트 | **낮음–중간** (5쪽 보고서 지면에서는 이미 `StructuralPlanner 114.4 vs DRQN 12.8`로 충분) | 선택 사항 (보고서 지면 초과 주의) |

### 5쪽 NeurIPS 보고서 · 5분 발표 매핑 (마감: 12/17 영상·퀴즈, 12/20 보고서·코드·슬라이드)
- **5분 발표 (5막 × 50초 + 도입/결론 50초):** 1막(레거시 착시·Gate 0) → 2막(획득 vs 활용 + `memory-MARL` 접점) → 3막(H1·H2 + 2×2 절개) → 4막(사설 라벨 반전 + `Equiv-Untie MAML2`) → 5막(VoI $\eta$ 지도 + `CCS` 반증 경계).
- **5쪽 보고서 (`Evaluation_Plan.pdf` 규정: 본문+그림+부록 ≤ 5쪽, 참고문헌 별도 페이지 허용):** 본 마스터 문서의 5막 구조를 그대로 압축하고, 팀원 `memory-MARL` 결과를 2막(활용/Memory OFF)·3막(`Action-Relative`)·5막(함정/경계)에 대등하게 병치한다.
