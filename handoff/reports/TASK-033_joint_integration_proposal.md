# 보고서·발표 통합 제안

이 문서는 양쪽의 독립 섹션을 수정하지 않은 상태에서 두 동료가 협의할 수 있도록 정리한 참고 초안이다.

## 5쪽 NeurIPS 보고서 배치안

| 구성 | 제안 분량 |
|---|---:|
| Abstract + Introduction | 약 0.45쪽 |
| Single-Agent | 2.0쪽 |
| Multi-Agent | 약 2.05쪽 |
| Discussion, Limitations & Contributions | 약 0.5쪽 |
| References | 별도 페이지 |

그림과 부록을 포함한 본문을 5쪽 이내로 편집하고, 참고문헌만 담은 추가 페이지를 사용한다. Contributions를 명시적으로 포함한다.

### 공통 논지 초안

1. 빠른 적응을 이해하려면 유용한 정보를 획득하는 탐색과 획득한 경험을 활용하는 능력을 구분해 평가해야 한다.
2. 관계적 등변 표상은 행동 라벨이 바뀌는 상황에서 전이를 돕지만, 단일 에이전트의 새로운 ABA 구조와 멀티에이전트의 사설 라벨 및 대칭 깨기에서는 서로 다른 한계가 나타난다.
3. 두 환경의 결과는 메타 강화학습의 적응이 정보의 가용성뿐 아니라 학습된 활용 방식과 평가 환경의 구조에 조건부임을 보여준다.

단일 에이전트의 ABA 실험은 길이와 반복 구조가 함께 바뀌었고 일부 분석은 한 시드에 한정된다. 멀티에이전트의 사설 라벨 결과도 설정별로 다르므로, 공통 결론을 보편적 성공이나 실패로 확대하지 않는다.

### 영문 제목 후보

- **Exploration and Experience Use in Single- and Multi-Agent Meta-Reinforcement Learning**
- **Conditions for Adaptation in Single- and Multi-Agent Meta-Reinforcement Learning**
- **Information Acquisition and Relational Representations in Meta-Reinforcement Learning**

## 기술적 병합 체크리스트

- **인용 키:** 중복되는 `duan2016`, `liu2021`, `kirsch2022` 세 편을 공유 키로 통일할지 `sa_`/`ma_` 키를 유지할지 협의한다. 동일 논문이 참고문헌에 두 번 출력되지 않도록 통합 시 인용 키와 BibTeX 항목을 함께 정리한다.
- **누락 파일:** 단일 에이전트의 `architecture_new_new.png`와 `.bib` 파일을 수령하고, 양쪽 `\includegraphics` 상대 경로를 통합 원고 기준으로 맞춘다.
- **R10:** 두 reference map의 URL이 다르다. 멀티에이전트 map은 기존 카탈로그 URL이 깨졌다고 기록하므로, 최종 참고문헌에서 [NeurIPS 원문 레코드](https://proceedings.neurips.cc/paper_files/paper/2019/hash/10ff0b5e85e5b85cc3095d431d8c08b4-Abstract.html)를 확인한다.
- **코드 zip:** `single_agent/` 약 0.25 MB와 `MultiAgent_MetaRL_Project` 약 1.85 MB의 합본 약 2.1 MB를 목표로 하되, 실제 제출 파일을 만든 뒤 5 MB 이하인지 측정한다.

## 5분 발표와 퀴즈 제안

**12월 17일 제출:** 도입 30초 → 단일 에이전트 2분 → 멀티에이전트 2분 → 통합 결론 30초.

퀴즈 소재는 다음 세 방향을 제안한다.

1. 정보 획득과 성공 경험 활용을 각각 어떤 평가로 구분하는가?
2. 행동 라벨에 대한 등변성이 도움이 되는 상황과 새로운 ABA 구조에서의 한계는 무엇인가?
3. 학습하는 상대의 영향을 받는 환경에서 정보 활용과 상대 변화의 효과를 어떻게 구분할 수 있는가?

## 동료 미팅 결정 안건

1. 최종 제목과 연구 질문의 표현
2. 두 실험 섹션의 순서와 각 섹션에서 남길 핵심 결과
3. 공통 서론과 결론의 작성 담당
4. 코드 zip의 합본 구조와 최종 크기 확인 담당

제출 일정은 발표 영상·퀴즈가 **12월 17일**, 보고서·코드 zip·슬라이드가 **12월 20일**이다. 이 초안의 분량·제출 조건은 과제 브리프에 제공된 내용을 따랐으며, PDF 원문은 현재 환경에서 텍스트 추출 도구가 없어 직접 확인하지 못했다.