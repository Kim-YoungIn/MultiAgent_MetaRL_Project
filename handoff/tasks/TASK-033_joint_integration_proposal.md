# TASK-033 — Joint 5-Page Report & 5-Min Presentation Integration Proposal (For Teammate Discussion)

- **Task ID:** `TASK-033`
- **Assigned Role:** `research_critic`
- **Status:** `READY`

## Allowed Write Paths
- `handoff/reports/TASK-033_joint_integration_proposal.md`

## Objective
Now that BOTH independent sections are complete — the teammate's single-agent section (`handoff/peer_concurrent/section.tex`, `handoff/peer_concurrent/reference_map.md`) and our multi-agent section (`handoff/marl_section/section.tex`, `handoff/marl_section/references_ma.bib`, `handoff/marl_section/reference_map_ma.md`) — write a **concise, non-binding integration proposal** (`<= 100` lines, in Korean with English draft titles/headings where useful) strictly for the two teammates to discuss and decide together.

## Inputs to Inspect (Read-Only)
- `handoff/peer_concurrent/section.tex` and `handoff/peer_concurrent/reference_map.md`
- `handoff/marl_section/section.tex`, `handoff/marl_section/references_ma.bib`, and `handoff/marl_section/reference_map_ma.md`
- `docs/course/Evaluation_Plan.pdf` constraints (5 pages max including figures/appendices; additional pages containing only references allowed; Contribution section required; 5-min presentation video + 3 quiz questions due Dec 17; report + <=5 MB code zip + slides due Dec 20).

## Required Sections (Keep strictly <= 100 lines, calm & practical, NO internal codes or AI hype)
1. **제안서 성격 명시:** 양쪽 독립 섹션(`single-agent` / `multi-agent`)을 건드리지 않고, 동료 협의용 참고 초안(제안)으로만 정리함을 한 문장으로 명시.
2. **5쪽 NeurIPS 보고서 통합 배치안:**
   - 페이지 예산 배분 (`Abstract + Intro ~0.45p` / `Single-Agent 2.0p` / `Multi-Agent ~2.05p` / `Discussion, Limitations & Contributions ~0.5p`, References 별도 페이지).
   - 두 파트를 잇는 **공통 논지(초안 3문장)** — (a) 탐색(정보 획득)과 경험 활용의 분리, (b) 관계적 등변 표상의 이점과 경계(단일 에이전트 구조 변화 `ABA` vs 멀티에이전트 사설 라벨·대칭 깨기), (c) 두 환경이 함께 보여주는 메타 강화학습 적응 조건.
   - **제목 후보 2~3개** (건조한 학회 논문 스타일, 영문).
3. **기술적 병합 체크리스트 (동료와 확인할 실무 항목):**
   - **중복 인용 키 정리:** 양쪽에 겹치는 3편(`duan2016`, `liu2021`, `kirsch2022`)을 공유 키로 합칠지 `sa_`/`ma_` 그대로 둘지(주의: 같은 논문이 참고문헌에 두 번 찍히지 않으려면 병합 시 키 통일 필수!).
   - **누락 파일 수령:** `architecture_new_new.png`와 단일 에이전트 `.bib` 파일 수령, `\includegraphics` 상대 경로 통일, `R10` URL 확인.
   - **5 MB 코드 zip 구성:** `single_agent/` (~0.25 MB) + `MultiAgent_MetaRL_Project` (~1.85 MB) 합본 `~2.1 MB` (< 5 MB) 확인.
4. **5분 발표 & 퀴즈 3문항 배분 제안:** 12/17 마감 기준 5분 시간 배분안(도입 30초 / 단일 에이전트 2분 / 멀티에이전트 2분 / 통합 결론 30초)과 동료와 상의할 퀴즈 소재 3개 방향.
5. **동료 미팅 결정 안건 4가지:** 최종 제목·섹션 순서·공통 서론/결론 담당·코드 zip 합본 방식.
