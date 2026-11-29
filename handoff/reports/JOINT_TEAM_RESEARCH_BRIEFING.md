# 팀 통합 연구 브리핑 — 메타 강화학습은 무엇을 학습해야 새로운 과제에 적응할 수 있는가?

- **작성일:** 2026-11-29 (독립 검토 `JOINT_TEAM_RESEARCH_REVIEW_2026-11-29.md` + Stage 1 `equiv_untie_maml` + Stage 2 `ccs_utilization` 반영 · `MultiAgent_MetaRL` 21개 봉인 연구 기준)
- **통합 대상:** `memory-MARL` (`5988067`, 단일 에이전트 콤보·메모리) × `MultiAgent_MetaRL` (21개 봉인 연구, `docs/REFERENCES.md` 48편)
- **목적:** 초기 프로포절(H1 다양성, H2 재사용 구조)에서 발전한 두 프로젝트 성과를 대등한 틀로 통합하고 5쪽 보고서·5분 발표 구성을 확정.

---

## 1. 통합 연구 질문 및 핵심 명제 (Thesis)

> **제목(안):** *What Must Meta-RL Learn to Adapt? Experience Utilization, Factored Relational Structure, and Adaptation Boundaries in Single- and Multi-Agent Repeated Tasks*
>
> **질문:** *"메타러닝의 사전지식과 경험 처리 방식은 언제 새로운 과제 적응을 가속하고 언제 방해하는가? 유효한 경험 활용과 구조적 일반화의 조건·경계는 무엇인가?"*

### 핵심 결론 (3문장)
1. **조건부 가속과 공통 실패 역설:** 두 연구 모두 메타러닝의 보편적 우위가 없음을 보였으며, 제한 예산 재사용(`memory-MARL`)·능동 탐색(`MultiAgent_MetaRL`)에서 성공하면서도 **충분한 정보가 주어지거나 메모리/피드백이 열렸을 때 오히려 학습된 처리 방식이 적응을 저해하는 역설**을 동일 체크포인트 개입으로 진단했다.
2. **행동별 분리 관계 표상과 대칭 깨기 자유도:** 두 연구는 절대 행동 ID 의존을 낮추는 관계적 표현(`Action-Relative` / `Equivariant`)으로 수렴했다. 2×2 절개(`equiv_maml_ablation`)와 사설 라벨 감사(`equiv_untie_maml`)는 일반화 주력이 **슬롯 분리+풀링**이나 공유 라벨 1위(`slot_unshared_pool_aug`)도 사설 라벨에서 관습 붕괴(`-12.79`)를 겪고, 외곽 $S_4$ 공유 + 내적 슬롯 untying(`Equiv-Untie MAML2`)이 `equiv_maml2` 정체를 돌파함을 보였다.
3. **공통 범위와 독자 기여 분리:** 경험의 획득·저장·표현·활용·상호 조정은 독립적 병목이며, 단일 에이전트 내부 기전(메모리 writer·조회·shortcut)과 멀티에이전트 규범 기준(Oracle VoI $\eta$, 다양성, 비정상 상대, 2차 메타 최적화)이 상호보완적으로 작동 경계를 규정한다.

---

## 2. 대등한 3차원 통합 분석 틀 (Functional · Representational · Computational)

*독립 검토(`JOINT_TEAM_RESEARCH_REVIEW_2026-11-29.md` §3)를 수용하여, 추상화 수준이 섞였던 기존 5층위 대신 두 프로젝트를 대등하게 비교하는 **3개 분석 차원 + 환경 조건**을 채택한다.*

| 분석 차원 | 핵심 질문 | `memory-MARL` (단일 에이전트 · 내부 기전) | `MultiAgent_MetaRL` (멀티에이전트 · 환경/전략/최적화) |
|---|---|---|---|
| **A. 기능적 차원 (Functional)** | 무엇을 수행하는가? (획득·선별·활용) | 최초 발견, 성공 기억 저장/조회, 콤보 재사용, 경험 우선순위(writer), 발견 전 read 차단 | 능동 probe(Gate 0), 피드백 해석·채널 보정(U4), Layer 2 수집–활용 분리, 상호 조정 |
| **B. 표현적 차원 (Representational)** | 무엇을 표현하는가? | Starter–completion shortcut, **Action-Relative** 관계 점수화 | One-Hot 관습(convention), **행동별 분리 슬롯 + 풀링**, 엄격한 $S_4$ 등변성, 보조 예측 표현 |
| **C. 계산적 차원 (Computational)** | 어떻게 적응하는가? | Recurrent PPO(GRU), Explicit Memory Slot, **Hypernetwork 조건화**, Positive-TD/CL/Q-aux | DRQN(GRU), 구조 모델 계획기, **Bilevel 보조 목표(U3-A)**, **2차 MAML 가중치 갱신(U3-B/후보 2)** |
| **D. 환경 조건 (Environment)** | 언제 작동/실패하는가? | LOOR 콤보 holdout, 일회성 `+5` 보상 함정 및 동률 규칙, 학습 예산·업데이트 수 | VoI 구조(R0–R3, Stage-Lock, Exp 4/6), 관측 오염($d$), 학습 상대(SARSA), 과제 다양성(D-031, $\lambda$) |

---

## 3. 4부 통합 연구 서사 및 검증된 근거

### Part I. Learning to Adapt — 메타러닝이 실제로 개선하는 적응 능력
- **`memory-MARL` (제한 예산 경험 재사용 가속):** 동일 Batch-1 · 1,000-trial 조건에서 `P Hypernetwork`는 25–60턴 후반 성공 **`16.19회`**(최대 18회)로 `B0 GRU (6.65)`·`P Concat (6.87)`을 크게 상회. 12턴 이내 최초 발견률(`71.6% vs 73.6%`)이 아니라 **성공 후 재사용률(`85.9% vs 27.4%`)** 개선이 핵심이며, 16,000-trial 장기 학습에서는 `B0 GRU`도 17회 후반까지 수렴해 이점이 예산 조건부임을 확인.
- **`MultiAgent_MetaRL` (능동 탐색 및 다단계 전환):** 정확 Gate 0으로 능동 탐색 가치가 입증된 `R3`(`N=10`, 동일 691k 예산)에서 `DRQN Aux(y,r)`는 **`17.16`**(Bayes 최적 `17.575`, VoI 실현률 **$\eta = 96.8\%$**) 달성 (`Vanilla 14.20`, `RL²-PPO 4.80`, `UCB -7.30`). TD 타깃 수정 후 `Stage-Lock`에서 `Uniform 81.88` / `Vanilla 79.13` (`90.9% / 87.8%` of Oracle `90.10`, 최종 잠금 해제 `98.8%`). 전용 탐색 버튼이 없는 `Exp 6A F1`에서도 `Aux(y,r) 23.95` (`\eta = 60.1\%`, `adapt_lift = +13.86`, `memory_lift = +15.29`).

### Part II. Learning to Fail — 사전지식·경험 처리 방식이 적응을 저해하는 지점
1. **정보 제공 후에도 활용 실패 (`Forced Discovery` ↔ `R3` Layer 2 5×5 & `Exp 4` 동일 버퍼):**
   - **`memory-MARL` (6 LOOR × 3 seed 집계, 예: `AB` 제외):** 10턴 강제 성공 후 올바른 기억 조회 **`100%`**에도 완료 상태 정답 completion 확률 **`0.35%`**, 학습된 대체 completion **`99.49%`**. 고정 query 기억 교체 진단에서 모든 규칙 학습 모델(`63.8%`, 교체 반응 `+27.9%p`)·두 완료 행동 학습 starter(`62.2%`, `+24.9%p`)와 달리 제외된 completion 기억에서는 **`2.55%` (`-0.14%p`)**에 머물러 **starter–completion shortcut**을 내부 기전으로 직접 특정.
   - **`MultiAgent_MetaRL` (`R3` Layer 2 5×5 교차 활용, `N=10`):** `oracle_dp`가 `k4_rule_id = 100%` 4턴 궤적을 수집해 넘겨줘도 `rl2_ppo_691k`는 후반 공략률 **`0.0%`**, 안전 행동 `S` **`100%`** (`oracle_continuation_gap = 14.52`, 10/10 시드 — *단, 강제 궤적은 PPO에 분포 외 입력 가능성 유보*). 또한 `oracle_dp` 수집 고정 시 `aux_yr (18.16, gap 0.36)` vs `vanilla (15.00, gap 3.52)` 차이는 **`+3.16` (`t-CI [+0.15, +6.17]`)**인 반면 수집기 차이는 `+0.47`에 불과해, **`Aux(y,r)` 우위의 약 87%가 탐색이 아닌 내부 활용/표현 이득**임을 분리 입증.
   - **`Exp 4` 동일 SHA-256 Replay 감사 (`215,040` 전이, 5/5 시드):** 모든 시드 버퍼에 8개 Tier-3 해답이 전부 포함(`410–454`회)되어 있으며, 정확히 같은 바이트의 버퍼로 비특권 `StructuralPlanner`는 **`114.42`**(3/5 정확 `120.625`)를 추출한 반면 오프라인 `drqn_vanilla/aux_yr`는 5/5 시드 **`12.80` (`\eta = 0.000`)**에 고착.
   - **Stage 2 CCS 활용 손실 (`ccs_utilization`, `N=5`, Codex `TASK-028`/`029`):** 추가 파라미터·환경 레이블 없는 `CCS-DiffTD`/`CCS-MI` 검증 결과: (a) `R3` DRQN은 방향성 개선(`oracle_post_k 12.70→15.47/15.40/15.91`, gap `5.78→2.57`, match `61.5%→81.5%`, safe `34.6%→12.7%`)이나 `N=5` `INCONCLUSIVE`, `aux_yr(18.44)` 대비 `-2.53` (`0/5` `SUPPORTED_NEG`); (b) `R3` PPO(`4.80/4.00`, `0%`) 및 동일 SHA `Exp 4` 오프라인 DRQN(`12.80`, `T3=0%`)은 정확 `RESOLVED_NULL`; (c) `Exp 6A` `F3` 붕괴 없음(`29.18–29.94`, med `34.80`), 단 `F1`에서 `ccs_difftd`/`aux_yr`만 평탄 평균(`26.05/25.62`) 속 중앙값(`17.15→6.30`)·상대보상(`57.71→38.42/39.35`) 급락(`ccs_mi`는 `16.70/56.10` 유지).
2. **동일 체크포인트 개입 역설 (`Memory OFF` ↔ `Early-Mask` & `Layer 2 F3`):**
   - **`memory-MARL`:** 동일 가중치 `G Hypernetwork`에서 최초 성공 전 memory read만 끄자(`Memory OFF`) 미학습 콤보 발견률이 **`11.46% → 58.68%`**로 급등(정책 엔트로피 `0.488→0.786`).
   - **`MultiAgent_MetaRL`:** `F3×SARSA` 동일 체크포인트 `drqn_vanilla`에서 초기 8턴 피드백만 가리면 **`41.46 → 55.10` (`+13.64`, 5/5 시드, `t-CI [+6.84, +20.45]`)** 상승(`aux_yr`는 평균 `+6.28`이나 `t-CI` 0 포함, 중앙값 개선은 별도 구분; 반면 `F1`에서는 `-17.39`, 5/5 하락). `Exp 6A F3` Layer 2 4×4 행렬에서도 `masked/prior_only`의 차분한 8턴 prefix를 `aux_yr`에 넘기면 **`20.69 → 27.88 / 27.94`**로 행렬 전체 최고점 도달. *(두 개입 모두 가중치는 유지한 평가 개입이며, 학습 가능한 게이팅의 성공 자체를 검증한 것은 아님을 명시.)*
3. **경험 선택·채널 신뢰도·보조 손실의 한계:**
   - **`memory-MARL`:** 일회성 `+5` 함정(학습 보상 범위 밖)에서 최고 보상 writer의 동률 규칙(최초 기록 유지)과 결합해 `G (9.63)`·`W4 (8.15)`가 실패하나 성공 기억을 직접 제공하면 **`52.34 / 55.97`**로 회복. 또한 Positive-TD buffer(`+0.094`), Contrastive(`+0.005`), Q-aux(`6.02 vs 10.12`)는 표현 정보량과 정책 활용의 괴리를 독립 입증.
   - **`MultiAgent_MetaRL`:** `R3 d=0.6`에서 무잡음 `aux_yr`가 **`-15.46`** 붕괴(오공략 후 전환 `7.6%`), 잡음 매칭 `U4`는 **`+5.07` (`+20.53` 회복**, 전환 `33.7%`, 보상 채널 차단 시 `3.0%`로 `-30.7%p` 하락; 단 안전 정책 `4.80` 대비 우위는 미결정, `\eta = 0.037`). `U2` 온라인 매칭은 `F1×SARSA`에서 `prior_share = 94.0%` (`60.16/63.99`, `memory_lift = +43.50`)인 반면 `F3×SARSA`에서는 진짜 에피소드 내 적응(`adapt_lift = +9.67 / +20.30`)을 달성.

### Part III. Learning Transferable Structure — H1(다양성)과 H2(재사용 구조)의 정밀 검증
1. **H1 조건부 지지 (`D-031` 노출량 분리 & 연속 보수 보간 $\lambda$-Sweep):**
   - `D-031` (`n4_b2` vs `avg_pairs_b1`, 계열당 노출량 일치): 4개 스위트 모두 양의 평균 차이(`vs UCB +4.38~+6.10`, `self_xseed +7.61~+10.47`; 단 `unseen_family vs UCB` 시드 `t-CI [-0.25, 12.45]`는 0 포함). 동일 2계열 예산에서 `pairA − pairB = +18.12` (`vs UCB`)로 분포 정합성도 핵심.
   - `stag_hunt (λ=0) → chicken_anticoord (λ=1)` 연속 보간(정적 내쉬 균형 변화점 $\lambda = 12/43 \approx 0.28$, $8/17 \approx 0.47$): 전이 전(`λ=0, 0.25`) 협응 특화 `equiv_n2_pairA` 우세(`20.14 vs 12.12`) → 전이 후(`λ=0.75, 1.0`) `pairA` 붕괴(`4.96/6.88`), 4계열 `equiv_n4` **`23.26` (vs UCB) / `33.38` (`self_xseed`)**로 `+18.31 / +26.50` (5/5 시드) 역전.
2. **H2 유망 지지 & 2×2 기전 절개 (`Action-Relative` ↔ `EquivariantDRQN` Mechanism Dissection):**
   - **`memory-MARL` (중간 결과):** `Action-Relative`가 강제 발견 후 후반 성공 횟수를 **`0.39 → 5.66`**으로 개선(6,400-trial fast 중간 점검; 최종 16k·순열 증강 대조군 검증 대기).
   - **`MultiAgent_MetaRL` (`Exp 3B` `N=10` + 최신 2×2 기전 절개 `equiv_maml_ablation`, `460.8k` 전이, `N=5`):**
     - `N=10` 기준 `Equivariant`는 `state-matched + augmented One-Hot` 대비 미학습 계열에서 focal return **`+5.27`** (`t-CI [4.52, 6.02]`, 10/10 시드; welfare `+11.04`).
     - **최신 2×2 기전 절개 (리뷰 §6.2 직접 해명):** 글로벌 `onehot_s128_aug (55.3k)` vs 비공유 슬롯+풀링+증강 `slot_unshared_pool_aug (57.2k)` vs 공유 무풀링 `equiv_shared_nopool (7.1k)` vs 완전 등변 `equiv_shared_pool (14.3k)`:
       - **행동별 분리 슬롯 메모리 (`slot_unshared_pool_aug − onehot_s128_aug`)**가 4개 스위트 모두 `5/5` `SUPPORTED_POS` (`in_dist +1.50`, `unseen_perm +1.71`, `unseen_params +2.53`, **`unseen_family +5.90` → `15.28` vs `equiv 15.07`**)로 미학습 일반화의 주력 엔진!
       - **엄격한 가중치 공유 (`equiv_shared_pool − slot_unshared_pool_aug`)**는 `in_dist/unseen_perm`에 **`+1.19/+1.15` (`5/5`, `4×` 적은 파라미터)**를 추가하지만, `dual_eq_battle` 자기대전에서는 오히려 **`-10.07` (`19.39 vs 29.46`, `5/5` 시드 감소)**을 초래! **`slot_unshared_pool_aug`가 `dual_eq_battle` 자기대전 `29.46` (`90.2%` 상호 균형, `58.8%` 고보상 균형)으로 전체 아키텍처 1위** 달성!

### Part IV. Boundaries of Adaptation — 전략적 조정·2차 메타 최적화·VoI $\eta$ 경계
1. **근거 기반 조정(Grounded) vs 관습 기반 조정(Convention-based) (`forced_bridge`):**
   - 공유 라벨 `dual_eq_battle` 자기대전에서 `OneHot (25.87)`이 공유 인덱스 관습으로 `Equiv (14.42)`을 앞섰으나, **독립 사설 라벨**(`independent_partner_labels`)을 부여하면 `OneHot`은 **`6.93` (`-18.94`, 10/10 감소)**로 붕괴하고 `Equiv`는 **`22.55` (`+8.13`, 9/10 증가)**로 상승해 **`+15.62` (10/10 시드, `t-CI [+11.67, +19.57]`)** 완전 재역전.
   - 단 1턴 `HighEq` 강제 협응(`forced_turn1_high_eq_cue`) 시 `Equiv×Equiv`는 **`14.42 → 48.64`**(이론 상한 `52.80`의 `92.1%` 평균 / `100%` 중앙값, 10/10 시드, `high_eq_late = 90.5%`, 강제 1턴 포함 전체 구간 기준)으로 회복해 실패 원인이 전략 이해 부족이 아닌 초기 대칭 조정임을 입증.
2. **2차 메타 최적화의 가능성과 구조적 상호작용 (`U3-A`, `U3-B`, 후보 2 `equiv_maml_ablation`):**
   - **`U3-A` Bilevel 보조 목표:** `M=1`은 `R3`에서 1차 코사인 대비 `+3.14`, `6B` 패밀리 게이트 JS `13×` 개선; `M=2` HVP는 이동 타깃 TD 환경에서 외곽 기울기 SNR 반감(`val_td_return_corr = +0.71~+0.86`).
   - **후보 2 (`Equiv-MAML2` vs `OneHot-MAML2`, float64 FD `3.60e-10`):** 리뷰 §9의 수학적 예측을 실증 확인 — $S_4$ 가중치 공유 공간 내부의 2차 MAML 경사 하강은 `dual_eq_battle` 자기대전 대칭을 전혀 깨지 못함(`equiv_maml2`: `K=0 12.88 → K=8 12.85`, `-0.03`), 반면 **비공유 가중치의 `OneHot-MAML2`는 `K=1` 단 1에피소드 만에 대칭을 깨고 `9.19 → 25.99 → 26.58` (`+17.39`, `0/5` `SUPPORTED_NEG` for `equiv − onehot`)으로 급등**! (단, 184k 예산 MAML들은 vs UCB에서 460k 혼합상대 훈련 `Equiv 15.07` / `UCB 21.02`에 미달.)
   - **Stage 1 `Equiv-Untie MAML2` & 사설 라벨 감사 (`equiv_untie_maml`, FD `<1e-7`, Opponent-Restored CRN, `N=5`, Codex `TASK-026`/`027`):**
     - **Part A (사설 라벨 반전):** 공유 라벨 1위 `slot_unshared_pool_aug (29.46)`가 사설 라벨에서 **`16.67` (`-12.79`, `equiv_pool 22.41`에 `0/5`)**로 하락해 슬롯 관습 의존을 입증; **`equiv_shared_nopool (7.1k)`**이 사설 라벨 **`26.46`**(med `30.80`) 1위·1턴 큐 **`52.80` (`100%`, `5/5`)** 달성 (`onehot_s128_aug 6.31`).
     - **Part B (`Equiv-Untie MAML2`, 추가 파라미터 0):** `vs UCB`에서 `equiv_maml2` 정체(`unseen_params 3.43→2.66`)를 돌파(`unseen_params K=1 +1.74`·`K=4 +2.74`, `unseen_family K=8` `head +2.00`, 모두 `5/5` `SUPPORTED_POS`; `K=0` vs `onehot` `+2.86..+3.30`; 단 12셀 모두 `ucb_vs_ucb` 미만). `dual_eq_battle` 공유 라벨에서 `equiv_untie_head_maml2`(`gru_div=0, head_div=0.044`)가 `11.60→20.08→18.98`(`+5.73` vs `equiv`, `5/5`)로 4× `slot_unshared`와 대등(`onehot 24.93` 미만); 사설 라벨은 `onehot` 붕괴(`-17.04→-14.71`), `equiv_untie/head`는 `K=1` 반등(`9.17/10.06`) 후 `K=4,8` 비정상 오적응(`1.20/1.43`, `7.85/4.84`).
3. **10개 벤치마크 통합 VoI 실현률 $\eta$ 지도 (`unified_voi_eta_table.csv`):**
   - `R0/R1 (1.000)` → `R3 N=10 (0.968)` → `Stage-Lock P2 (safe proxy 0.898)` → `U4 d=0.3 (0.799)` → `Exp 6A F1 (0.633)` → `Exp 6A F3 (0.204)` → `U4 d=0.6 (0.037)` → `Exp 4 Multi-Barrier (0.000)`.

---

## 4. 동료(`memory-MARL`) 확인 체크리스트 및 5쪽 보고서·5분 발표 구성

### 동료 미팅 확인 항목
1. `Action-Relative` 16,000-trial 최종 체크포인트(별도 validation/test 분리) 및 `Permutation Augmentation` 대조군 여부.
2. 즉시 보상 함정에서 writer 개선(동률 규칙·반복 가능성 필터) 추가 결과 유무.
3. 보고서 5쪽 제한에 참고문헌/부록 포함 여부 확인 (`docs/course/Evaluation_Plan.pdf` 기준 재확인).

### 5페이지 NeurIPS 보고서 배분 (리뷰 §10 반영, 과밀화 방지)
- **§1 Introduction (0.5p):** 초기 프로포절(H1·H2)에서 출발한 연구 질문의 발전 및 3차원 통합 프레임.
- **§2 Experimental Settings (0.7p):** 두 독립 환경(`memory-MARL` 콤보 vs `MultiAgent_MetaRL` 반복 게임) 및 대조군·평가 지표.
- **§3 Benefits of Meta-Learning (0.7p):** 제한 예산 Hypernetwork 재사용(`16.19 vs 6.65`), `R3` 능동 탐색(`17.16`, `\eta=96.8%`), `Stage-Lock (81.88)`, `F1 (23.95)`.
- **§4 Diagnosing Adaptation Failures (1.2p):** Forced Discovery(`0.35%`)·기억 교체(`2.55%`)·Memory OFF(`11.5→58.7%`) ↔ Layer 2 `R3` (`PPO 0%`, `Aux 87%` 활용)·`F3` Early-Mask(`+13.64`)/Layer 2(`27.88`)·`Exp 4` 동일 버퍼(`114.4 vs 12.8`).
- **§5 Transferable Structure and Boundaries (1.2p):** `Action-Relative` ↔ `2×2 기전 절개(slot_unshared_pool_aug +5.90 & 자기대전 29.46 1위)`, `D-031`/`λ-Sweep`, 독립 라벨 재역전(`+15.62`) 및 1턴 협응(`48.64`), 즉시 보상 함정·`U4` 잡음 경계. *(U3-A/B·Equiv-MAML2는 핵심 1문단 + 부록/코드 저장소 연계로 압축.)*
- **§6 Discussion & Conclusion (0.7p):** 통합 VoI $\eta$ 지도, 공통 결론과 독자 기여 분리, 한계 및 향후 방향.

---

## 5. 본 저장소 봉인 근거 파일 (총 21개 연구)
- Stage 2 제로-추가파라미터 CCS 활용 검증: `results/ccs_utilization/tables/` (`ccs_r3_*`, `ccs_exp4_*`, `ccs_exp6_*`), Codex 감사 `handoff/reviews/TASK-028_ccs_audit.md` & `handoff/reports/TASK-029_ccs_analysis.md`
- Stage 1 신규 알고리즘 & 사설 라벨 감사: `results/equiv_untie_maml/tables/` (`ablation_private_label_*`, `untie_maml_vs_ucb_*`, `untie_maml_selfplay_*`), Codex 감사 `handoff/reviews/TASK-026_equiv_untie_audit.md` & `handoff/reports/TASK-027_equiv_untie_analysis.md`, 참고문헌 `docs/REFERENCES.md` (48편)
- 후보 2 & 2×2 기전 절개: `results/equiv_maml_ablation/tables/` (`equiv_maml_*`, `equiv_mechanism_ablation_*`)
- 외부 리뷰 잔여 보강 4종: `results/review_reinforcements/tables/` (`layer2_r3_*`, `layer2_exp6_*`, `exp6_prior_vs_adapt_summary.csv`, `unified_voi_eta_table.csv`, `exp4_same_replay_audit.csv`)
- 교차 브리지: `results/forced_bridge/tables/` (`exp3b_forced_symmetry_*`, `r3_forced_probe_*`, `similarity_lambda_*`)
- 인과 감사 & 2차 메타 최적화: `results/forensic_audit/tables/`, `results/u3_bilevel_aux/tables/`, `results/u3b_maml_vs_incontext/tables/`
- 10시드·통제·온라인 전이: `results/p3_u4_r3/tables/`, `results/exp3b_d031_n10/tables/`, `results/exp6c_matched/tables/`
- 외부 리뷰 원문: `handoff/reviews/JOINT_TEAM_RESEARCH_REVIEW_2026-11-29.md`, `handoff/reviews/MetaRL_Integrated_Research_Analysis.md`, `handoff/reviews/external_MAMRL_2026-11-28_8266bae.md`
