# V9 사후 분석 계획 (turn 153, 계산 전에 커밋)

- 근거: 1라운드 검수 지적 T-10 · T-9/P-6/P-5 · T-11 · T-3(`reports/review_v2_resolution.md`), 감독 결정(turn 153 지시문 2항).
- 지위: 넷 다 **post_hoc** 다. test 결과를 본 뒤 정의했으므로 판정어(significant·shows·improves)를 쓰지 않는다. 점추정과 CI 만 보고하고, 확증 판정(RQ3 Holm 기각·RQ4 미기각)은 바꾸지 않는다.
- 자료: 기존 출력과 log-prob 만 쓴다. Whisper 재추론과 MPS 는 쓰지 않는다. CPU 만 쓴다.
- 출력: `results/v2/stats/v9_posthoc_rq3.json`(A1·A2), `v9_posthoc_rq2.json`(A3), `v9_posthoc_rq4.json`(A4). 모두 `command`·`git_commit`·`analysis_status: post_hoc`·`plan_commit` 키를 둔다.
- 원고: 부록 한 절(«Post hoc checks after review»)에 모으고, 본문에는 해당 자리에 한 문장씩만 넣는다. 수치는 매크로로만 쓴다.
- 해석 규칙(계산 전에 정함)
  - A1·A2 에서 어느 변형이든 w_F0 의 95% CI 하한이 0.5 이하로 내려가면: 원고 확증 문장 뒤에 «this weight depends on [변형]» 을 붙이고, 초록의 F0 > VOT 문장에 «in the main analysis» 를 덧붙인다.
  - 모든 변형에서 CI 하한이 0.5 를 넘으면: «견고하다»라고 쓰지 않는다. «In N post hoc variants (…), the interval stayed above 0.5» 로 쓴다.
  - 점추정이 0.5 아래로 가면 그대로 쓴다.

## A1. VOT 끝 단계 빼기 (T-10, 일부러 깨뜨리기 ①)
- 묻는 것: 확증 결론 w_F0 > 0.5 가 VOT 자르기·늘리기 조작의 끝 단계에서 나온 산물인가.
- 자료: `results/v2/phase3/scores_<model>.csv`(confirm, CPU), `stimuli_manifest.csv`. `phase3_analyze.load(model, "confirm")` 를 그대로 쓴다.
- 변형
  - A1a: 목표 VOT 25 ms(가장 짧은 단계, 줄임 이음매가 가장 큼) 자극을 뺀다.
  - A1b: 25 ms 와 100 ms(가장 긴 단계, 복사 늘림이 가장 많음)를 둘 다 뺀다.
- 모형: 확증 주 분석이 실제로 쓴 단계 `mixed_intercept`(rq3_summary.json `stage`)로 고정한다. 단계 내리기는 하지 않는다. 척도는 같다(VOT_n = 측정 VOT/22.8, F0_n = 측정 F0/1.846).
- 불확실성: 항목 부트스트랩 B = 2,000, 시드 20261126(확증과 같은 표본 색인), 95% 백분위 CI. 적합 실패는 빼고 센다.
- 보고: 모델마다 w_F0 점추정·CI·성공 수, 남은 자극 수. 기술값으로 (#{w* ≤ 0.5}+1)/(B_ok+1) 도 적되 Holm·판정은 하지 않는다.
- 점검: 같은 코드로 변형 없는 주 분석을 다시 돌려 rq3_summary.json 의 w_f0·w_f0_ci 와 같은지 assert 한다(같은 시드·B).

## A2. VOT 척도 SD 바꾸기 (T-9·P-6·P-5, 일부러 깨뜨리기 ②)
- 묻는 것: w_F0 가 VOT 척도(범주 안 합동 SD 22.8 ms) 선택이 만든 값인가.
- 원리: VOT_n = VOT_ms / SD 이므로, SD 를 SD′ 로 바꾸면 β_VOT′ = β_VOT × SD′/22.8 이고 β_F0 는 그대로다. 재적합하지 않고, A1 점검에서 다시 만든 주 분석 부트스트랩 β 쌍에 그대로 적용한다(변환이 정확하다).
- SD′ 변형: 척도와 같은 토큰 집합(`results/v2/phase2/cachefix_ext/tokens.csv`, dev+train, `initial_after_pause`, 제외 사유 없음, lenis·aspirated, landmark VOT·F0 있음, n = 868)에서 `natural_scale.py` 와 같은 공식(범주 안 합동 SD = √(((n₁−1)s₁² + (n₂−1)s₂²)/(n₁+n₂−2)))으로 낸다.
  - A2a: AutoVOT(`vot_autovot_ms`) 합동 SD, 같은 868 토큰.
  - A2b: 주 측정기(landmark), 파찰음(phone 이 `tɕ` 로 시작) 뺀 파열음만.
  - A2c: AutoVOT, 파열음만.
- 이상적 관찰자 비중(기술, A2 와 짝): 같은 SD′ 와 그 측정기의 중앙값 차로 d′_VOT′ = |median_asp − median_len| / SD′ 를 낸다. d′_F0 = 2.367 은 그대로 두고 w_ideal′ = d′_F0/(d′_F0 + d′_VOT′) 를 계산한다(prereg/v2_phase3.md 91행 공식).
- 보고: 변형마다 SD′, 모델마다 w_F0′ 점추정·CI, w_ideal′.

## A3. 교정기가 새로 만든 계열 혼동 (T-11)
- 묻는 것: full correction(강한 교정기)이 고친 81 외에, 맞던 초성을 같은 계열의 다른 초성으로 바꾼 것은 몇인가. 그리고 순변화는 얼마인가.
- 자료: `results/v2/stats/rq1_rq2_cluster_ci.json` `rq2_series["<층>|C2|g38f"]` 의 `series_C0`·`fixed`·`new`(4층), `net_new_minus_fixed_per_opp`(층별 CI). Kiwi 분류는 `results/v2/phase1/summary.json` `post_hoc_turn103.rq2_b_vs_a.n_by_kiwi`·`fixed_by_kiwi`.
- 계산: 4층 합 new, fixed, 순변화 = new − fixed. Kiwi 분류 4종의 개수와 고친 수. 층별 순변화 CI 는 JSON 값을 옮긴다. 새 추정은 없다(재표현).
- 같은 계산을 약한 교정기(g35fl)에도 낸다.

## A4. 두 팔의 test 출력이 다른 비율 (T-3)
- 묻는 것: 보조 헤드·F0 어댑터가 출력을 얼마나 바꿨나(결정 구간이 좁은 이유가 출력이 거의 같아서인지).
- 자료: `results/v2/finetune/test/hyp/<조건>__10h__s<시드>__<층>.jsonl`(std·aux·f0, 시드 0·1·2, clean·noisy).
- 계산: 같은 시드·같은 층·같은 발화의 두 전사를 원고 §3.3 정규화 함수로 정규화한 뒤 문자열이 다른 비율. 대비는 aux vs std, f0 vs std 다. 분모는 층마다 839 발화다. 시드별, 층별, 두 층 합산을 낸다.
- 기술값이라 CI 는 내지 않는다. 같은 조건의 시드끼리 다른 비율(std s0 vs s1 등)도 기준으로 같이 낸다. 학습 잡음만으로 생기는 차이와 견주기 위해서다.

## 하지 않는 것
- T-1 에 대한 시드 간 분산을 넣은 구간은 계산하지 않는다. 시드가 3개라 분산 추정이 불안정하다.
  - 대신 prereg/v2_phase4.md §6.3(96–98행) 그대로 쓴다: 시드를 고정된 학습 실행 집합으로 본다는 정의를 원고에 옮긴다. 시드별 상대 감소의 범위는 rq4_summary.json 의 기존 값을 쓴다.
  - 배제 주장은 «these three training runs per condition» 으로 좁힌다.
