# V7 계획: 통계·그림·기존 원고 추가 분석 (turn 134)

- 작성: 2026-11-29 (일), 작업 세션 turn 134. 브랜치 `revision-phonetics`, 기준 커밋 31ef606.
- 이 턴에서는 계획만 세웠다. 새 분석은 돌리지 않았고, 기존 파일을 읽고 크기·키를 확인하기만 했다.
- 근거로 읽은 것: `PURPOSE.md` §5, `REVISION_ORDER.md` 6장(3.2~3.6 포함), `20_감독/PLAYBOOK_V2.md` §1·§2 V7, `tools/verify/check_v2.py` `common()`·`V7()`, `reports/phase4.md` §14, `reports/phase3.md` §12, `prereg/v2_phase2_test.md`, `ref/viz_ref_20261127/index.html`·`03_확장실험/D_프롬프트검증/checklist.md`, 옛 결과 `results/*.json`·`results/runs/*.jsonl`·`stt/*/*/hyp.jsonl`·`scripts/e2/stt_config.json`.
- 산출 위치(제안): 통계 JSON `results/v2/stats/`, 그림 `figures/v2/`, 스크립트 `scripts/v2/v7_*.py`, 보고 `reports/phase5.md`.

---

## 0. 이 계획을 고정하는 방법

- **다음 턴 첫 일로 이 파일을 커밋하고**, 해시와 날짜를 `reports/prereg_v2_hashes.md` 끝에 «V7 사후 분석 계획» 한 줄로 적는다. 그다음에 아래 (a)~(l) 을 계산한다.
- 이 커밋은 사전등록이 **아니다**. 옛 test 결과는 2026-10-26 에 이미 다 봤다(`prereg/v2_phase2_test.md` 부록 A, T2). 이 커밋이 보증하는 것은 «정의를 먼저 적고 값을 나중에 냈다»는 것뿐이다. 원고에도 그렇게만 쓴다.
- 정의는 이 문서에 적힌 대로다. 계산 중 정의를 바꿔야 하면 바꾼 이유와 바꾸기 전 값을 `reports/decisions.md` 에 «D-V7-n» 으로 함께 적는다.

## 1. 분석 지위 표시 규칙 (걱정 1 에 대한 제안)

V7 통계 JSON 은 모두 최상위에 `analysis_status` 키를 둔다. 값은 아래 네 가지 중 하나다. V8 은 `claims_v2.csv` 의 `source`·`key` 로 이 값을 찾아 문장의 증거 수준을 정한다.

| analysis_status | 뜻 | 해당 | 원고에서 쓰는 법 |
|---|---|---|---|
| `confirmatory` | test 를 보기 전에 커밋한 계획의 확증 검정 | V2 test Q4(`prereg/v2_phase2_test.md`, f358ebc) · RQ3 H3c(`v2_phase3`) · RQ4 6대비(`v2_phase4`·amend) · v1 T1~T3(옛 PREREG) | 판정어(«기준 충족» 등)를 쓴다. p·CI 함께 |
| `prespecified_secondary` | test 전에 정의했지만 확증군 밖 | v1 A7(Zeroth 10군집 `zeroth10`, 280군집 `cluster280`, 가드 없음 `guard.noguard`, Jev 대 logprob `jev_vs_logprob`) · AM-1(a) C0′ · RQ3 자유 디코딩(§5 2차) · RQ4 2차 | CI·p 를 쓰되 판정어 없이 기술 |
| `post_hoc` | 옛 test 결과를 본 뒤 정의한 분석 | (a) 비용 맞춘 무작위 · (c) 싼 교정기 logprob 대 Jev CER · (d) 공백 민감도 확장(AM-10 은 이미 exploratory) · (e) 꼬리 환각 몫·가드 기제 · (g) 디코딩 기준선 · (i) 오류 분류 비교 | 점추정과 95% CI 만. p 와 «유의» 를 쓰지 않는다. 문장 끝이 아니라 **표 각주 한 곳**과 방법 절 한 문단에 «after the test results were known» 을 모아 적는다(브리프 4.3) |
| `reexpression` | 이미 낸 숫자를 다시 묶거나 그림으로 옮긴 것(새 추정 없음) | (b) Jev 비용 분리 · (f) Holm CI 설명 · (h) 파레토 · (j) condition G 기준값 · (k) 버전·날짜 | 출처 JSON 키를 그대로 인용. 새 주장 없음 |

추가 규칙.
- `post_hoc` 결과는 확증 결론을 바꾸거나 «강화»하는 문장에 쓰지 않는다. 확증 결론과 방향이 다르면 그 사실만 적는다.
- 각 `post_hoc` JSON 에 `defined_after_test_seen: true` 와 `plan_commit`(0절 커밋 해시)을 둔다.
- 판정기는 이 키를 보지 않는다. V9 맥락 없는 검토에서 «post_hoc 값에 판정어가 붙었나»를 점검 항목으로 넣는다.

## 2. 기존 원고 추가 분석 (브리프 6.1·6.2)

공통: 옛 test = 층 4개(wl3·wl3t × clean·noisy) × 839발화(Zeroth 457 + FLEURS 382) = 3,356항목. 옛 계약 단위는 A2(727단위, `results/stats_primary.json` T1 `n_units`). 군집 판은 280군집(Zeroth 화자 10 ∪ FLEURS 문장 270, 옛 D-34·D-51). dev = 층당 426발화. LLM 은 g38f(gemini-3.8-flash)·g35fl(gemini-3.5-flash-lite) 두 개. CER 은 `src/textnorm.py normalize()`(M3) 그대로.

| # | 항목 | 이미 있는 데이터로 계산 가능? | 쓰는 파일·열 | 분할·n | 예상 시간 | heavy | 지위 |
|---|---|---|---|---|---|---|---|
| a | 비용 맞춘 무작위 비교 | **가능**(새 추론 없음, C2 출력 재사용 합성) | `results/runs/C2_llm_all__*__{g38f,g35fl}.jsonl`(`out`·`cost_usd`) · `C0_raw__*.jsonl` · `results/cost_total.json` rows(`gemini_usd`·`jev_usd`) · 기존 합성 방법 `results/stats_synth.json`(`curves`·`validation`) | test 3,356 | CPU 10 분 | 아니오 | post_hoc |
| b | Jev 판정 비용 분리 | **있음**(정리만) | `results/cost_total.json` rows `jev_usd`·`gemini_usd`·`latency_*` · `results/stats_a7.json` `cost` · `results/costs.jsonl`(`provider`=openrouter, 15,959줄) | test 839 × 4 | CPU 5 분 | 아니오 | reexpression |
| c | 싼 교정기에서 logprob 라우터 대 Jev 라우터 | **가능** | `results/runs/C4_route_logprob__*__g35fl.jsonl` · `C5_route_jev__*__g35fl` · `C6_route_ling_jev__*__g35fl` · `results/cost_total.json` · 기존 AUROC `results/stats_primary.json` `jev_vs_logprob`(M5) | test 3,356 | CPU 10 분 | 아니오 | post_hoc(CER·비용) / prespecified_secondary(AUROC) |
| d | 공백 처리 민감도 | **대부분 있음** | `results/exploratory/e8b_am10.json` `T3_normalization`(NFC 만 +0.774 pp, 앞뒤 공백 정리 +0.093 pp) · `leading_space_rows_raw_outputs`(C0 3,349 / C2 6 / C6 1,427 / 3,356) · runs `out` 원문 | test 3,356 | CPU 10 분(T1·T2 와 층별로 확장) | 아니오 | post_hoc(AM-10 연장) |
| e | 끝부분 무음 환각의 몫과 30% 가드 역효과 | **가능** | `stt/*/*/hyp.jsonl` `segments`(seek·no_speech_prob, AM-1 규칙) · runs `guard_rejected`·`change_rate`·`out` · `results/llm_logs/correct_*.jsonl`(가드가 막은 원 출력) · `results/stats_sens.json` `AM1a` · `results/stats_a7.json` `guard`(거부율·가드 없음 판) · `results/exploratory/e9_c0prime_g35fl.json` | test 3,356 · dev 1,704(가드 거부 대조용) | CPU 20 분 | 아니오 | post_hoc(몫) / prespecified_secondary(C0′·가드 없음) |
| f | Zeroth 화자 군집(10) 부트스트랩, g38f Holm CI = 보정 전 CI 인 이유 | **있음**(재계산 확인만) | `results/stats_a7.json` `zeroth10`·`cluster280` · `results/stats_primary.json` T1~T3 `ci95`·`ci_holm`·`m_k`·`p` | test | CPU 5 분 | 아니오 | prespecified_secondary / reexpression |
| g | 디코딩 설정 기준선(VAD·temperature fallback·no-speech, MLX 로컬) | **새 추론 필요** | 오디오 `data/` manifest · `scripts/e2/stt_config.json`(A_default 정의 있음, 20발화 파일럿만 실행) · `scripts/e2/e2_transcribe.py` · webrtcvad(.venv 에 있음) | dev 426 × 4층, test 839 × 4층 | MLX: 설정 1개당 dev ≈ 0.5 h, test ≈ 1 h(B_t0 실측 4층 1,265발화 wall 1.44 h 기준, fallback 이 있으면 1.2~2배) | **예** | post_hoc(설정은 dev 에서만 정함) |
| h | 비용–CER 파레토(기존 조건 전부) | **가능** | `results/metrics.json`(216행, `cond`·`engine`·`noise`·`llm`·`dataset`·`split`·`cer`·`cer_ci95`·`cost_usd`) · `results/cost_total.json` | test | CPU 5 분 | 아니오 | reexpression |
| i | 오류 유형 분류(Kiwi 규칙 대 자모·표면 발음) | **가능** | Kiwi 판 `results/stats_a7.json` `errtype`(`contrib_T1`·`fix_worse`) 과 그 분류 코드 · 자모·표면 판 `results/v2/phase1/confusions.csv`·`summary.json`·`scripts/v2/phase1_run.py`(정렬 E, 07f143f) · runs C0·C2·C6 | dev(정의 점검) → test | CPU 20 분 | 아니오 | post_hoc |
| j | condition G 기준값(6.1 첫 항목) | **있음** | `results/stats_primary.json` T3 `G`(threshold 0.00982, B̄ 0.575, Δ(C0−C2) 0.01664 [0.01516, 0.01821], interpretable true) · `PREREG.md` 해당 절 | test | 2 분 | 아니오 | reexpression |
| k | Jev·Gemini 버전 문자열과 사용 날짜(6.2) | **있음** | `results/costs.jsonl` `model`·`ts` · `results/config_used.json` | — | 2 분 | 아니오 | reexpression |
| l | FLEURS 오염 가능성 진단(6.2) | **있음** | `results/stats_a7.json` `contam` | test | 2 분 | 아니오 | prespecified_secondary |

### 2.1 항목별 정의

**(a) 비용 맞춘 무작위.**
- 예산 = 층마다 C6(규칙+Jev 라우터)의 총비용(Gemini + Jev).
- 비용을 맞춘 호출률 B_cm = 예산 ÷ (그 층 C2 의 Gemini 비용). 1 을 넘으면 1 로 둔다.
- 이미 보이는 사실: wl3 clean 에서 g38f 는 C6 0.726 + Jev 0.091 = $0.817 대 C2 $1.032 → B_cm ≈ 0.79. 이는 C6 의 호출률 0.60(503/839) 보다 높다. g35fl 은 C6 0.074 + 0.091 = $0.165 가 C2 $0.119 보다 크다. 즉 **싼 교정기에서는 같은 돈으로 전체 교정을 할 수 있다**(B_cm = 1).
- 추정: 무작위 E[CER] 을 C2 출력 재사용 합성으로 낸다(옛 `stats_synth` 방법, 무작위 시드 200개 평균, 추출 CI). C6 − 무작위(B_cm) 의 280군집 부트스트랩 CI(B = 10,000, np pcg64 seed 0).
- 호출률 맞춤 비교(옛 EC3, `same_output_C6_vs_EC3`)와 나란히 낸다.

**(b) Jev 비용.** 조건×층×LLM 표에 Gemini $·Jev $·Jev 비중·1,000발화당 $·지연 p50/p95 를 낸다. 같은 Jev 비용이 두 LLM 행에 똑같이 적힌다는 정의(`cost_total._def`)를 각주로 옮긴다.

**(c) 싼 교정기.** g35fl 에서 C4(logprob) 대 C5·C6 의 CER 차이(280군집 CI)와 총비용 차이. 같은 표에 g38f 를 대조로 둔다. 옛 M5 AUROC 차이(wl3 clean 0.819 대 0.782 등)는 `prespecified_secondary` 로 따로 인용한다.

**(d) 공백.**
- 평가 정규화는 앞뒤 공백을 지운다(`src/textnorm.py` 4단계). 이 사실을 방법 절에 적는다.
- NFC 만 / NFC+앞뒤 공백 / NFC+문장부호·소문자 / M3 네 판으로 T1·T2·T3 를 층별로 낸다.
- 원인 표시: Whisper 원문의 앞 공백 행 수(C0 3,349/3,356)와, 비호출 행에 그 공백이 남는 C6(1,427)이 NFC 만 판의 역전을 만든다.

**(e) 꼬리 환각.**
- 대상 발화: AM-1 규칙을 따른다. 첫 창이 아닌 segment(`seek` ≠ 최솟값) 가운데 `no_speech_prob > 0.6` 인 것을 가진 발화다. test 대상 발화는 wl3 clean 129 · wl3 noisy 4 · wl3t clean 0 · wl3t noisy 0 이다(`e9_c0prime_g35fl.json` `n_affected`).
- 몫: C0 → C2 이득(편집 수 감소)과 C0 → C6 이득 가운데 대상 발화에서 나온 비율. 층·LLM 별로 낸다. 부분 합이 전체 합과 같은지 assert 한다.
- 가드 기제: 30% 가드(`change_rate > 0.3` 이면 원문 유지)가 거부한 행 중 대상 발화의 비율, 거부된 원 출력이 꼬리를 지웠는지(로그 원문), 가드 없음 판 CER(옛 `guard.noguard`) 과 가드 판 CER 의 차이를 test·dev 로 나란히 낸다. dev 는 wl3 clean 다중 창 발화가 41개이고 그중 35개의 둘째 창이 «감사합니다.»다(PREREG AM-1). 규칙을 적용한 dev 대상 수는 V7 에서 센다.
- 브리프가 말한 «test 에서 역효과»는 이 세 수치로 확인한다. 확인되지 않으면 그대로 적는다.

**(f) Holm CI.**
- g38f T3 의 `m_k` = 1 이다. Holm 단계 하강에서 T3 는 p 가 가장 큰 가설(0.0002 대 T1·T2 0.0001)이라 마지막 단계에서 α/1 로 검정된다. 그래서 Holm CI 가 보정 전 95% CI 와 같다: T3 `ci95` [0.000270, 0.001600] = `ci_holm` [0.00028, 0.0016](반올림 차이). T1(m_k = 3)은 [−0.00675, −0.00510] → [−0.00693, −0.00491] 로 넓어진다.
- V7 스크립트가 이 대응을 다시 계산해 assert 한다.
- 화자 군집: Zeroth 만 10군집 판(`zeroth10`: T3 Δ CI [−0.00029, 0.00208], 마진 0.00417 안)과 280군집 판을 함께 표로 낸다. 10군집 백분위 부트스트랩은 구간이 좁게 나올 수 있다는 점을 각주로 단다. RQ4 는 이 문제 때문에 부호 뒤집기 정확 검정을 썼다(`v2_phase4` §6.2).

**(g) 디코딩 기준선.** 3.2 절에 따로 적는다.

**(h) 파레토.** 4층 × 조건 C0~C7 × LLM 2개 test 점(CER, 1,000발화당 총비용). 비지배 전선을 표시한다. 옛 `figures/F6_cost_cer.pdf` 는 옛 기록으로 두고 새로 그린다.

**(i) 오류 분류.**
- 같은 test 편집을 두 분류기로 나눈다. Kiwi 6범주(a_nonword·b_realword·c_particle·d_spacing·e_num_prop·f_insdel)와 V1 자모·표면 범주(계열 혼동·종성·모음·기타 대치·삽입/삭제)다. 교차표, 범주별 C2·C6 고침률·악화율을 낸다.
- 사람 판정은 없다(브리프 2장 1항). «Kiwi 가 표본 30개 중 4~5개를 잘못 나눴다»는 옛 기록을 다시 판정하지 않는다. 원고의 오류 유형 표는 자모·표면 판으로 바꾸고, Kiwi 판은 부록 교차표로만 둔다.

**(j)(k)(l)** 값을 옮기고 출처 키를 단다.

## 3. 새 RQ 쪽 통계와 남은 실행

### 3.1 검정군과 재표본 단위

V7 에서는 **새 Holm 군을 만들지 않는다.** Holm·그래프 절차는 사전 지정 군에만 건다. 사후 분석에 p 판정을 붙이지 않으려는 것이다.

| 대상 | 검정·CI | 재표본 단위 | 다중성 | 상태 |
|---|---|---|---|---|
| v1 T1~T3(텍스트 교정, RQ2) | 기존 값 인용 | A2 727(주) · 280군집 · Zeroth 10 | 기존 Holm 3 | 완료(재계산 assert 만) |
| RQ1 혼동 비중·기회당 오류율 | 층별 95% CI 추가 | 군집 부트스트랩 B = 10,000: Zeroth 화자, FLEURS 문장 묶음(`sent_group`) | 없음(기술) | V7 에서 계산 |
| RQ2 혼동 고침/새로 만듦 | 건수 + CI | 같은 군집 | 없음 | V7 |
| V2 test Q4 | 층 안 순열 10,000, 단측 | 층 안 라벨 | 없음(확증 1개, 사전 규정) | **V7 첫 실행** |
| V2 test Q5·Q6a·재현·일치 | 사전 규정대로 기술 | — | 없음 | V7 |
| RQ3 H3c(3모델) | 기존 값(`cue_weights.json`) 인용 | 항목 군집 B = 2,000 | Holm 3(기존) | 완료 |
| RQ3 자유 디코딩(2차) | 강제 디코딩 P(격음) 대 자유 디코딩 범주 일치율, 경계 위치 비교 | 항목 군집 | 없음 | **V7 heavy** |
| RQ4 6대비 | 기존 값(`rq4_confirm.json`) 인용 | Zeroth 화자 10 · FLEURS 발화 382, 부호 뒤집기 | 그래프 절차(기존) | 완료 |
| RQ4 시드 산포·크기별 곡선 | 기술 | 시드 3 | 없음 | 그림용 정리 |
| (a)(c)(d)(e)(g)(i) | 점추정 + 95% CI 만 | 280군집(주) · Zeroth 10(참고) | 없음 | post_hoc |

### 3.2 디코딩 기준선 (g): 옛 test 에 «dev 에서 고르고 test 는 한 번»을 적용하는 법 (걱정 2)

- **주 결과는 바꾸지 않는다.** 원고의 기준선은 B_t0(온도 0, 폴백·무음 건너뛰기·이전 문맥 없음)로 남는다. 새 설정은 C0 의 견고성만 보인다.
- **설정 목록을 실행 전에 고정한다**(0절 커밋에 포함).
  - D1 = `A_default`: mlx-whisper 0.4.3 기본값. 온도 폴백 0~1.0, compression ratio 2.4, logprob −1.0, no_speech 0.6, 이전 문맥 조건화 있음. `stt_config.json` 에 이미 정의돼 있다.
  - D2 = B_t0 + webrtcvad 로 앞뒤 무음 자르기(30 ms 프레임, 첫 말소리 프레임 앞·마지막 말소리 프레임 뒤를 여백만 남기고 자름, 가운데는 건드리지 않음, 말소리 프레임이 없으면 자르지 않음). 매개변수는 **dev 에서만** 정한다.
    - 후보 격자(실행 전 고정, 4개): 공격성 {1, 3} × 여백 {150, 400} ms.
    - 선택 규칙(D-V7-3): **dev 4층 합산 C0 CER(M3, 글자 수 가중) 최소.** 1위와의 차가 0.05 pp 미만인 후보가 여럿이면 그중 꼬리 환각 대상 발화 수(AM-1 규칙, 4층 합)가 가장 적은 것. 그래도 같으면 공격성이 낮은 것, 그다음 여백이 큰 것.
    - 이유: 꼬리 발화 수를 먼저 보면 말소리까지 자르는 공격적 설정이 뽑힐 수 있다. CER 은 잘린 말소리를 삭제 오류로 잡는다.
- **dev 에서 하는 일**: D1·D2 를 dev 426 × 4층에 돌려 파이프라인 정상 여부, 실행 시간, D2 매개변수를 정한다. 고른 값과 근거를 커밋한다.
- **test 에서 하는 일**: D1·D2 를 test 839 × 4층에 **설정마다 정확히 한 번** 돌린다. 정상 종료한 첫 실행이 결과다. 재실행은 비정상 종료일 때만 한다(`v2_phase2_test.md` §3 과 같은 규칙).
- 두 설정 모두 보고한다. 둘 중 좋은 쪽을 고르지 않는다.
- 보고: 층별 C0 CER(B_t0 대비 280군집 CI), 꼬리 환각 대상 발화 수, 빈 출력 수, RTF.
- **LLM 재교정(D-V7-2)**: g35fl C2(전체 교정)만, D1·D2 각각의 test 4층 출력에 **한 번씩** 돌린다(8셀 × 839발화). 프롬프트·파싱·30% 가드·정규화는 옛 C2 와 같다. 정답은 프롬프트에 넣지 않는다. 호출은 `results/v2/costs.jsonl`·`results/llm_logs/` 에 남긴다. 견적은 약 $1(옛 g35fl C2 셀당 $0.119 × 8). g38f 와 라우터 조건(C3~C7)은 돌리지 않는다.
  - 물음: «꼬리 무음 환각이 교정 이득을 부풀렸나». 보고: 설정별·층별 C0 → C2 이득(CER 차, 280군집 CI)과 B_t0 의 같은 이득. 지위 post_hoc.
  - dev 에서는 LLM 을 돌리지 않는다(설정 선택에 LLM 결과를 쓰지 않는다).
- 정직성 각주: 옛 B_t0 test 전사는 2026-10-26 에 이미 봤다. 새 설정 출력은 처음 보는 것이지만, 설정 목록은 옛 test 의 꼬리 환각을 안 뒤에 정했다. 그래서 지위는 `post_hoc` 이다.

### 3.3 언제 돌리나

| 실행 | 명령(예정) | 시간 | 잠금 | 선행 조건 |
|---|---|---|---|---|
| V2 test 확증 측정 | `relay_lock.py heavy -- .venv/bin/python scripts/v2/phase2_measure.py --ext --test --align` 뒤 `… --ext --test --workers 8`, 이어 `scripts/v2/phase2_test_analyze.py` | MFA ≈ 1 분(dev+train 1,162발화 62 s 실측), 측정 ≈ 5 분(1,162발화 753 s 실측 → 457발화 비례), 분석 < 1 분 | 정렬만 heavy | 없음(사전등록 f358ebc 완료). **측정은 한 번** |
| (g) dev | `relay_lock.py heavy -- .venv/bin/python scripts/v2/v7_decode_baseline.py --split dev --profile {D1, D2 후보 4개}` (새 스크립트, 실행 전 커밋) | D1 ≈ 0.5~1 h + D2 후보 4 × ≈ 0.5 h ≈ 2.5~3 h | heavy(MLX) | 스크립트·격자 커밋 |
| (g) test | 같은 스크립트 `--split test --profile {D1, D2 선택값}` | ≈ 2 h | heavy(MLX) | dev 선택 커밋 |
| (g) LLM 재교정 | g35fl C2, D1·D2 test 8셀(옛 교정 코드 재사용, 새 진입 스크립트는 실행 전 커밋) | ≈ 30 분(옛 C2 지연 p50 0.85 s × 6,712호출, 병렬 상한은 옛 설정) | 아니오(API) | (g) test 완료 |
| RQ3 자유 디코딩 | `relay_lock.py heavy -- .venv/bin/python scripts/v2/phase3_free_decode.py --split confirm --model <3개> --backend cpu` (작성 예정, 실행 전 커밋) | 5~8 h(강제 디코딩 실측 0.38·2.08·1.65 s/자극 × 4,573 × 1~1.5) | heavy(CPU) | 스크립트 커밋 |

## 4. 그림 계획 (≥ 6, 벡터 PDF, 색맹 친화)

공통 규칙.
- matplotlib 만 쓴다. `pdf.fonttype = 42`, `rasterized` 금지. 저장 뒤 `/Subtype /Image` 가 없는지 스크립트가 assert 한다(check_v2 V7 과 같은 검사).
- 팔레트는 Okabe–Ito 8색이다. 순서형은 viridis/cividis 를 쓴다. 색만으로 구분하지 않고 마커 모양을 같이 쓴다.
- 폭은 ACL 단단 3.15 in 또는 양단 6.5 in 이다. 글자는 7 pt 이상이다. 그림 안 글자는 영어다.
- 한 스타일 모듈 `scripts/v2/v7_figstyle.py` 를 둔다.
- checklist.md 적용:
  - 그리기 전에 그룹별 n·최솟값·중앙값·최댓값을 출력한다.
  - 부분 합 = 전체 합을 assert 한다(e 몫, 비용 분해).
  - 분포 그림은 n < 30 이면 점+상자로 그리고, KDE 는 데이터 범위에서 자른다(`cut=0`, plotly 의 spanmode=hard 에 해당).
  - 격자 그림은 칸 크기를 2~3개 비교한다(조작 격자처럼 칸이 고정이면 해당 없음).
  - 쌓기 차트는 쓰지 않는다.
  - 제목이나 캡션에 결론 한 줄을 쓰고, 그 숫자가 JSON 값과 같은지 대조한다.
- 기준(걱정 3): **그림 하나를 보고 결론 한 문장을 바로 읽을 수 있는가.** 이색 형태는 그 기준을 표준형보다 잘 채울 때만 쓴다. 아래 표의 «왜»가 그 판단이다.
- 기존 `figures/v2/` PDF 5개(phase2 2·phase3 3, 래스터 0개 확인)는 V2·V4 단계 기록으로 그대로 둔다. 원고용은 공통 스타일로 새로 그린다. 이유: 미세조정 모델·test 값을 더해야 하고 스타일을 맞춰야 한다. 옛 v1 `figures/F*.pdf` 도 그대로 둔다.

| # | 그림 | 데이터 | 형태 | 레퍼런스 / 왜 그 형태 | 원고 위치 |
|---|---|---|---|---|---|
| F1 | 계열 혼동 비중(층별) | `results/v2/phase1/summary.json`·`confusions.csv` + V7 군집 CI | 점+CI. 층(엔진×소음)별로 clean–noisy 쌍을 선으로 잇는다. 두 판: 문자 오류 중 비중 / 기회당 오류율. 2% 기준선 | `02_재현/05_dumbbell` — 값이 0.1~1% 로 작아 막대는 공간을 낭비한다. 덤벨은 소음 효과(clean→noisy)를 길이 하나로 보여 준다 | 본문 RQ1 |
| F2 | 단서 비중 비교 | `results/v2/phase3/cue_weights.json` · `results/v2/finetune/stats/` w_F0 · 이상적 관찰자 0.862 | 점+CI 숲 그림. 사전학습 3 + 미세조정(조건×크기, 시드 점과 평균). 0.5 선과 0.862 선 | 레퍼런스 안 씀. 숲 그림이 계수 비교의 관례이고 CI 가 바로 읽힌다. phase4 §14 후보 4 를 흡수 | 본문 RQ3 |
| F3 | 범주 경계 | RQ3 confirm 채점 CSV(`scores_*.csv`) · 회귀 적합 | VOT 단계 × F0 단계 격자의 P(격음) 히트맵. 가장자리에 단서별 경계 곡선. 모델별 작은 그림 3개 | `02_재현/08_heatmap_marginals` — 두 단서를 함께 조작했으므로 평면이 자연스럽다. 가장자리 곡선이 «어느 단서가 경계를 더 옮기나»를 보여 준다. 칸은 조작 격자 그대로(임의 구간화 없음) | 본문 RQ3 |
| F4 | 데이터 크기별 개선폭 대 비용 | `rq4_confirm.json` `descriptive_rates`·시드별 값 · `cost_table.csv` | 왼쪽: 1h→10h 표적 오류율 기울기(조건별 선, 시드 점). 오른쪽: x = 학습 MPS h, y = std 대비 상대 변화 | `A_기사밖차트/04_slope` — 크기가 두 수준뿐이라 기울기 그림이 «데이터를 늘렸을 때 조건 차가 줄었나/늘었나»를 바로 보여 준다. phase4 후보 1·5 를 흡수 | 본문 RQ4 |
| F5 | 비용–CER 파레토 | (h) | x = 1,000발화당 총비용(로그), y = CER. 층별 작은 그림 4개, LLM 은 마커, 조건은 색. Jev 가 붙는 조건은 Gemini 만의 비용 → 총비용을 가로 선분으로 잇는다. 비지배 전선 | `02_재현/05_dumbbell`(가로 선분 부분) — Jev 비용이 점을 얼마나 오른쪽으로 미는지가 이 그림의 요점((a)(b)(c))이다 | 본문 RQ2 |
| F6 | 측정 타당성 | `results/v2/phase2/agreement.json` · `synthetic_check.json` · `replication.json` · V2 test 기술 반복 | (A) AutoVOT 대 랜드마크 Bland–Altman. (B) 범주별 VOT·F0 onset 분포. 위치(어두/어중)를 반쪽 바이올린 좌우로, 상자와 점을 겹친다 | `02_재현/10_split_violin`·`02_raincloud` — 문헌 재현(어두 평·격 VOT 겹침, F0 로 갈림)은 두 위치의 분포 모양 비교라 split violin 이 맞다. 일치도는 산점보다 Bland–Altman 이 치우침을 직접 보여 준다 | 본문 또는 부록 |
| F7 | RQ4 확증 6대비 | `rq4_confirm.json` | 상대 감소 점 + 판정 CI, SESOI 20% 선. K3 «검정 안 함» 표시 | 숲 그림 관례(레퍼런스 안 씀). phase4 후보 2 | 본문 RQ4 |
| F8 | 꼬리 환각 몫·가드 | (e) | C0→C2 이득을 대상 발화 / 나머지 / 가드가 막은 몫으로 나눈 폭포 그림. 층별 | `A_기사밖차트/07_waterfall` — «이득 중 얼마가 꼬리 삭제였나»는 분해 질문이다. 부분 합 assert | 부록(본문 RQ2 한 문장) |
| F9 | 기제 곡선 | `results/v2/finetune/runs/*/curve.json` `evals[].aux_eval` · `explore_oldlr` | 스텝 0~250 의 보조 CE·범주별 재현율, 사전분포선, 확증 체크포인트(100) 세로선 | 표준 선 그림. phase4 후보 3 | 부록 |
| F10 | 디코딩 설정 견고성 | (g) | 층별 B_t0·D1·D2 CER 점+CI, 꼬리 환각 발화 수 주석 | `02_재현/05_dumbbell` | 부록 |
| F11 | 오류 분류 교차표 | (i) | Kiwi 6 × 자모·표면 5 히트맵(칸 수 + 행 비율) | `02_재현/08_heatmap_marginals`(가장자리 막대 = 범주별 합) | 부록 |
| F12 | 자유 대 강제 디코딩 | RQ3 자유 디코딩 | 단계별 «자유 디코딩이 격음으로 쓴 비율» 대 «강제 디코딩 P(격음)» 산점, 모델별 | 표준 산점 | 부록(실행된 경우만) |

본문은 F1~F5·F7 6개(+ 공간이 되면 F6)다. 나머지는 부록이다. 판정기 기준 «figures/v2 PDF ≥ 6» 은 기존 5개만으로도 새 그림 1개면 채워지지만, 연구 기준은 위 F1~F6 이 모두 있는 것이다.

## 5. 완료 판정 표

### 5.1 판정기(check_v2 V7)가 보는 것

| 검사 | 지금 상태 | V7 끝에 필요한 것 |
|---|---|---|
| `common()`: 브랜치·main 대비 옛 결과 무변경·브리프 sha256·`reports/decisions.md` | 통과 상태(V6 PASS) | 옛 `results/`·`PREREG.md`·`research/` 는 읽기만 한다 |
| `results/v2/stats/*.json` ≥ 1, 각각 `command`·`git_commit` | 폴더 없음 | 아래 6절 JSON 전부. 공통 저장 함수로 두 키를 강제한다 |
| `figures/v2/*.pdf` ≥ 6, 래스터 없음 | 5개, 래스터 0 | F1~F7 이상 |
| `scripts/v2/*stat*.py` 존재 | 이미 있음(`phase3_stats.py`·`rq4_stats.py`) | `scripts/v2/v7_stats.py` 추가 |

### 5.2 판정기가 보지 않는 연구 기준

| 항목 | 산출 파일 | 끝났다는 증거 |
|---|---|---|
| a | `results/v2/stats/old_a_costmatched.json` | 4층 × 2 LLM 의 예산·B_cm·E[CER 무작위]·C6 − 무작위 CI. g35fl B_cm = 1 이면 그 사실 명시. 합성 검증 값(옛 `validation`) 인용 |
| b | `old_b_jev_cost.json` | 조건×층×LLM 행, Gemini$ + Jev$ = 총$ assert, Jev 비중 |
| c | `old_c_cheap_router.json` | g35fl C4 대 C5·C6 CER Δ CI + 총비용 Δ. g38f 대조 |
| d | `old_d_whitespace.json` | 4판 × T1~T3 × 층. AM-10 값 2e-4 안에서 재현 assert |
| e | `old_e_tail_guard.json` | 대상 발화 수(test 129 등 재현), 이득 몫(부분 합 assert), 가드 거부 중 대상 비율, 가드 유무 CER 차이(test·dev). 결론 문장 하나(확인/확인 안 됨) |
| f | `old_f_cluster_holm.json` | T1~T3 의 `m_k`·`ci95`·`ci_holm` 재계산 일치 assert, Zeroth 10·280 군집 표 |
| g | `results/v2/decode_baseline/{dev,test}/…` + `results/v2/stats/old_g_decoding.json` | dev 선택 커밋이 test 파일 mtime 보다 앞섬, test 설정마다 실행 1회 로그, 층별 CER·CI·꼬리 발화 수 |
| h | `old_h_pareto.json` + F5 | 모든 test 조건 점, 비지배 집합 목록 |
| i | `old_i_errtype.json` + F11 | 교차표 합 = 편집 총수 assert, 범주별 고침·악화율 |
| j·k·l | `old_jkl_reexpress.json` | 값 + 출처 키 |
| RQ1·RQ2 CI | `rq1_rq2_cluster_ci.json` | 층별 비중·기회당 오류율 CI, 고침/새로 만듦 |
| V2 test | `results/v2/phase2/test/analysis.json`(사전 규정 위치) + `results/v2/stats/v2_test_summary.json` | Q4 사건 수 ≥ 8 이면 p 와 판정어, 미달이면 «기술만». 화자 118 민감도, 재현 E1~E4 판정 |
| RQ3 자유 디코딩 | `results/v2/phase3/free_decode_<model>.csv` + `rq3_free_decode.json` | 3모델 4,573자극씩(또는 «하지 않음» 결정 기록) |
| 새 RQ 묶음 | `rq3_summary.json`·`rq4_summary.json` | 기존 값을 V8 이 쓸 키 이름으로 묶고 출처 경로·sha256 을 단다 |
| 그림 | `figures/v2/v7_F*.pdf` | 각 그림 스크립트가 n·범위를 출력하고 assert 통과, PNG 로 떠서 직접 확인(겹침·잘림 없음, 옛 원고의 «x축에서 잘린 CI» 재발 없음) |
| 보고 | `reports/phase5.md` | 2절 a~l 각 한 단락(n·분할·CI·재현 명령·analysis_status), V8 인계 목록 |
| 공통 턴 | `reports/phase5.md` 부록 | «대안 2개+기각» 1회, «일부러 깨뜨리기» 1회(예: (a)에 가짜 예산을 넣어 B_cm 계산이 맞게 움직이는지, (e)에 꼬리를 심은 합성 발화), «과장 점검» 1회 |

## 6. 순서와 배치

heavy 는 한 번에 하나다. Workflow 는 heavy 가 비어 있을 때만 띄우고, 띄운다면 그림 초안 병렬화 하나(에이전트 ≤ 6)로 한정한다. 기본안은 Workflow 를 쓰지 않는 것이다. CPU 분석은 작업량이 작아(항목당 ≤ 20 분) heavy 가 도는 동안 같은 세션에서 처리한다.

| 턴(예정) | heavy 슬롯 | 같은 시간 CPU 작업 | 커밋 지점 |
|---|---|---|---|
| 135 | V2 test 측정·분석(≈ 10 분) | 0절 커밋, `v7_stats.py` 공통부(저장 함수·280군집 부트스트랩·assert) | 계획 커밋 → test 측정 결과 |
| 136 | (g) dev D1 + D2 후보 4(≈ 2.5~3 h) | (b)(j)(k)(l) 재표현, (d) | `v7_decode_baseline.py`·격자 → dev 선택 |
| 137 | (g) test D1·D2(≈ 2 h) → g35fl C2 재교정(API, ≈ 30 분) | (a)(c)(e) | (g) test 결과 → 재교정 결과 |
| 138 | RQ3 자유 디코딩 시작(5~8 h, 밤 시간에 배치). 스크립트는 실행 전 커밋 | (h)(i), RQ1·RQ2 군집 CI, rq3/rq4 묶음 | `phase3_free_decode.py` |
| 139 | (자유 디코딩 계속) | 그림 스타일 모듈, F1~F7 | 그림 1차 |
| 140 | — | F8~F12, 대안·깨뜨리기 턴 | |
| 141 | — | 과장 점검, `reports/phase5.md`, `check_v2.py V7` | V7 마감 |

- 자유 디코딩이 CPU 를 다 쓰는 동안에는 CPU 분석의 부트스트랩 병렬 워커를 4 이하로 둔다.
- (g) test 가 실패해 다시 돌려야 하면 3.2 규칙을 따른다. 자유 디코딩이 늦어져도 F12 만 빠지고 나머지는 진행한다.

## 7. 대안과 기각 이유 (이 계획 자체)

| 대안 | 기각 이유 |
|---|---|
| 옛 test 사후 분석을 모두 dev 에서만 하고 test 값은 내지 않는다 | 브리프 6.1 은 원고 수치(test)에 대한 지적이라 dev 값으로는 답이 되지 않는다. 대신 지위 표시(1절)로 구분한다 |
| (g) 에서 D1·D2 중 dev 최저 하나만 test 에 돌린다 | 설정 둘 다 test 에 한 번씩 돌려도 비용은 MLX 1 h 더 드는 것뿐이다. 고르지 않으면 선택 편향 논쟁이 없어진다 |
| V7 에서 사후 분석용 Holm 군을 새로 만든다 | 사후 분석에 판정어가 붙을 길을 연다. CI 만 내는 것이 브리프 2장 4항(사전·사후 구분)에 더 맞다 |

## 부록 A. (g) 디코딩 기준선의 VAD 수단과 측정 정의 (turn 136, dev 실행 전 추가)

### A.1 VAD 수단: 대안과 기각 이유

| 수단 | 무엇 | 판단 |
|---|---|---|
| **webrtcvad (계획안, 채택)** | GMM 기반 프레임 판정(10/20/30 ms, 16 kHz int16). `.venv` 에 webrtcvad-wheels 2.0.14 가 있다 | 채택. 학습 데이터가 우리 코퍼스와 무관한 고정 규칙형이라 결과가 결정적이고, 매개변수가 공격성 하나·여백 하나로 작다. 격자 4점을 dev 에서 다 볼 수 있다 |
| (i) Silero VAD | 신경망 VAD(torch). torch hub 캐시 `~/.cache/torch/hub/snakers4_silero-vad_master` 가 있으나 git 이력이 없어 버전을 고정할 수 없다 | 기각. 판정 성능은 보통 더 좋다고 알려졌지만, 버전 고정이 안 되면 재현 정보(`command`·`git_commit`)로 결과를 다시 만들 수 없다. 또 신경망 하나를 기준선 앞에 더하면 «Whisper 설정의 견고성» 질문이 «다른 모델을 붙인 파이프라인» 질문으로 바뀐다 |
| (ii) 에너지 문턱 | RMS 가 문턱 아래인 앞뒤 구간을 자름 | 기각. noisy 층(babble 5 dB)은 끝 구간에도 다른 화자 소리가 차 있어 에너지가 낮아지지 않는다. 문턱을 층마다 따로 정하면 매개변수가 늘고 clean·noisy 비교가 같은 수단이 아니게 된다 |
| (iii) Whisper no_speech 로 segment 버리기 | 디코딩 뒤 `no_speech_prob > 0.6` segment 를 버림 | 기각(이미 있음). 이것은 옛 AM-1(a) C0′ 정의 그 자체다(`results/stats_sens.json` AM1a). D1 도 라이브러리 안에서 비슷한 규칙을 쓴다. 따로 세면 같은 것을 두 번 세는 셈이다. 다만 C0′ 값은 (e) 에서 비교 기준으로 함께 낸다 |

### A.2 D2 의 자르기 규칙 (확정)
- 30 ms 프레임(480 샘플, int16)으로 나누고, 끝의 모자란 프레임은 판정하지 않는다(남긴다).
- 첫 말소리 프레임 시작 − 여백 ~ 마지막 말소리 프레임 끝 + 여백 만 남긴다. 원래 범위를 넘지 않게 자른다. 가운데는 건드리지 않는다.
- **안전장치**: 말소리 프레임이 하나도 없거나, 자른 결과가 0.5 s 미만이면 자르지 않는다. 행에 `vad_trimmed=false` 와 사유를 남긴다. 빈 출력이 나와도 CER 에서 정답 글자가 전부 삭제로 잡히므로, 합산 CER 최소 규칙(D-V7-3)이 그 설정을 벌한다. 층별 빈 출력 수를 함께 보고한다.
- 디코딩 설정은 B_t0 그대로다(온도 0, 폴백·문턱 없음, 이전 문맥 없음, word_timestamps, 발화별 시드 `e2:<id>`).

### A.3 «이전 문맥 조건화»의 범위 (걱정 확인)
- mlx-whisper 0.4.3 `transcribe()` 에서 `all_tokens`·`prompt_reset_since` 는 함수 안 지역 변수다. 옛 워커와 새 스크립트는 발화마다 `transcribe()` 를 따로 부른다. 그러므로 D1 의 이전 문맥은 **한 발화 안의 30 s 창 사이에만** 작용하고 발화 사이로 새지 않는다.
- D1 의 no_speech 건너뛰기는 `no_speech_prob > 0.6` **이고** `avg_logprob < −1.0` 일 때만 작동한다(같은 파일 301~309행). 자신 있게 디코딩한 꼬리 환각은 버리지 않는다.

### A.4 설정과 무관한 꼬리 환각 측정 (dev 결과를 보기 전에 정함)
AM-1 규칙(첫 창이 아닌 segment·no_speech > 0.6)은 segment 정보에 기대므로 D1 처럼 segment 를 버리는 설정에서는 낮게 나온다. 그래서 hyp 텍스트와 정답만 쓰는 두 지표를 함께 낸다. 정규화는 `src/textnorm.py normalize()` 뒤 공백 제거다.
- **TH-tail(주)**: 꼬리 초과 길이 L. ed(h, r) 는 편집거리, d(i) = ed(h[:i], r) 이다. i* 는 d(i) + (|h| − i) = ed(h, r) 를 만족하는 가장 작은 i 이고, L = |h| − i* 다. 즉 최적 정렬 가운데 끝 삽입이 가장 긴 정렬에서의 끝 삽입 길이다. **L ≥ 4 글자**면 꼬리 환각 발화로 센다. 층별 발화 수와 L 합계를 낸다.
- **TH-phrase(보조)**: 공백을 지운 h 가 상투구 목록 {감사합니다, 시청해주셔서감사합니다, 구독과좋아요, 다음영상에서만나요} 가운데 하나로 끝나고, 공백을 지운 r 은 그 구로 끝나지 않는 발화 수.
- AM-1 수는 설정에 따라 달라지는 참고값으로만 낸다.
- D-V7-3 선택 규칙의 동률 깨기는 **TH-tail 발화 수(4층 합)**를 쓴다. AM-1 수는 쓰지 않는다. D1·D2 가 같은 잣대로 비교되게 하기 위해서다.

### A.5 dev 실행 계획
- 연기 시험: B_t0 를 새 스크립트로 dev 10발화(wl3 clean, manifest dev 순서 앞 10개)에 돌려 옛 `stt/wl3/clean/hyp.jsonl` 의 hyp 문자열과 일치율을 센다. 10/10 이 아니면 dev 본 실행 전에 원인을 찾는다.
- 본 실행: dev 426 × 4층 × {D1, D2 격자 4점} = 20셀. 한 `relay_lock.py heavy` 안에서 차례로 돈다.
- 선택: `scripts/v2/v7_decode_select.py` 가 D-V7-3 + A.4 규칙으로 기계적으로 고른다 → `results/v2/decode_baseline/dev/selection.json` 커밋. test 는 그 뒤 턴에서 돌린다.
- dev CI: 단위는 Zeroth 화자, FLEURS 문장 묶음(`sent_group`), 4층 동시 재표본이다. dev 에는 Zeroth 화자 수가 test 와 다르므로 군집 수를 함께 적는다.

## 부록 B. (e)·(g) 이득 분해 정의 (turn 137, 계산 전 고정)
- 편집 e 는 M3 정규화 문자열의 공백 포함 Levenshtein 이다(옛 계약과 같다). 이득 G = Σ_전체 (e_C0 − e_C2)(C6 도 같은 식)다.
- **AM-1 대상 판**: 대상 발화 T 는 C0 에 AM-1 segment 가 있는 발화다. C0′ 는 그 segment 를 뺀 C0 다.
  - u ∈ T 의 꼬리 몫은 tail_u = e_C0,u − e_C0′,u 다. 그 발화의 이득은 gain_u = e_C0,u − e_C2,u 다.
  - 교정 출력이 꼬리를 지웠는지는 k_u = [TH-tail L(C2_u) < 4] 로 본다.
  - 이득은 셋으로 나눈다:
    - **꼬리 삭제 몫** Σ_T k_u·tail_u
    - **대상 발화의 나머지**(본문 순효과, 음수면 본문을 망침) Σ_T (gain_u − k_u·tail_u)
    - **대상 밖** Σ_¬T gain_u
  - 세 항의 합이 G 와 같은지 assert 한다.
- **TH-tail 대상 판**(설정 독립): T′ 는 C0 의 L ≥ 4 인 발화다. C0″ 는 공백을 지운 정규화 C0 에서 끝 L 글자를 뺀 것이고, 편집은 공백 없는 문자열로 잰다. 나머지 정의는 위와 같다. 두 판의 차이를 함께 보고한다.
- **(g) 이득 비교**: 설정 s ∈ {B_t0, D1, D2} 마다 C0_s·C2_s CER 의 절대값과 이득 C0_s − C2_s 를 같은 표에 둔다. 설정 간 차이 (이득_s − 이득_B_t0) 는 280군집 CI 로만 낸다. C0 수준이 다르면 «이득이 크다»가 «입력이 더 나빴다»일 수 있다는 각주를 단다.
- **(a) 합성 가정 확인**: 무작위 합성은 «호출 안 한 발화 = C0, 호출한 발화 = C2 출력(가드·실패 반영된 runs out)»이다. C2 runs 의 `guard_rejected`·`status` 건수를 세어 out 이 C0 와 같은 행이 그 가정 안에 들어가는지 적는다.

## 부록 C. 일부러 깨뜨리기 (turn 137, `results/v2/stats/v7_breakit.json`, `v7_stats.py breakit`)
| 시험 | 넣은 것 | 기대 | 결과 |
|---|---|---|---|
| (a) 가짜 예산 | g38f 4층에 예산 0 · C2 비용의 절반 · C2 비용 · 2배 | B_cm 0 / 0.5 / 1 / 1, E[CER] = C0 CER / 두 값의 정확한 중간 / C2 CER / C2 CER | 4층 모두 일치(1e-12) |
| (e) 꼬리 심기 | g38f wl3t clean 에서 AM-1 대상이 아니고 C0 꼬리가 없던 발화 20개의 C0 끝에 «감사합니다»를 붙이고, C2 출력은 그대로 둠(=C2 가 지운 것처럼) | 대상 +20, 꼬리 삭제 발화 +20, 꼬리 삭제 몫 + Σ(심은 꼬리가 늘린 C0 편집) | 대상 +20, 삭제 +20, 몫 +120 편집 = 기대 120, G +120 |
| TH-tail 이 놓치는 유형(dev 4층 B_t0·D1) | TH-phrase 가 참이거나 AM-1 대상인데 L < 4 인 발화를 모두 셈 | — | ① 1글자 꼬리(AM-1 대상 5건, wl3 clean, 예 «…다다»): 문턱 4 아래라 안 센다. ② **본문을 대신하는 환각**(wl3 noisy 1건): 출력이 «다음영상에서만나요»로 끝나지만 길이가 정답의 0.32배라 끝 초과가 0 이다. 덧붙는 환각만 재는 지표의 한계로 원고에 적는다 |

## 부록 D. (i) 교차표 단위·RQ1·RQ2 군집 CI 정의 (turn 138, 계산 전 고정)
- **(i) 교차표 단위**: C0 에 대한 V1 정렬 E(`phase1_lib.align_lex`)의 연산 하나(`phase1_run.analyze_utt` 의 rows, 발화마다 합 = D1).
  - 자모·표면 5범주: 계열(series_onset·series_onset+coda·series_onset+vowel) · 종성(coda_diff·coda_neutral) · 모음(vowel) · 기타 대치(onset_other·multi·nonhangul) · 삽입·삭제·공백(insertion·deletion·space_*).
  - Kiwi 범주: 그 연산에 analyze_utt 가 붙인 `kiwi_type` 이다. 정답↔C0 어절 구역의 유형(`src/stats/errtype.py`)이고, 삽입은 앞 어절, 맨 앞이면 «lead» → f_insdel(옛 규칙과 같음), 구역 밖은 none.
  - 교차표 합 = Σ D1 assert.
  - Kiwi 쪽 편집 수(rapidfuzz editops 귀속, `stats_a7.errtype`)와 정렬이 달라 칸 값은 옛 Kiwi 표와 1:1 로 같지 않다. 행·열 합계만 옛 값과 대조한다.
- **(i) 고침·악화(C2·C6, g38f·g35fl, test)**: 정답 위치 i 마다 C0 의 연산 유형 a 와 출력의 유형 b(`phase1_run.states_E`)를 비교한다. 분류는 V1 RQ2 규칙(fixed·kept·changed_to_other_error·new·new_from_other_error)을 5범주로 넓혀 쓴다.
  - 고침률 = fixed / (fixed + kept + changed_to_other_error)
  - 악화 = new + new_from_other_error(건수)
  - 삽입은 위치가 없어 범주 «삽입·삭제·공백»에 C0 대비 출력의 삽입 연산 수 증감으로 따로 적는다.
- **RQ1·RQ2 군집 CI**: 단위는 Zeroth 화자, FLEURS sent_group(280군집 정의)이다. V1 은 FLEURS 를 발화 단위로 썼다. 층별 비율 Σnum/Σden 의 부트스트랩은 B = 10,000, PCG64(0), 데이터셋 층화 없이 단위 복원추출이다. 점추정이 V1 `summary.json` 의 num/den 과 같은지 assert 한다.
