# 사전등록 초안 v2_phase2_test: V2 음향 측정의 test 확증 (Q4·Q5·Q6a)

상태: **초안**(turn 110 작성, turn 111 맥락 없는 검토 반영). 확정본은 `prereg/v2_phase2_test.md` 이고, 세 파일을 한 커밋에 넣는다(D-V3-1). 판정기는 이 파일을 보지 않으므로 해시와 날짜를 `reports/prereg_v2_hashes.md` 에 손으로 같이 적는다. 이 문서에서 다른 파일의 절을 가리킬 때는 파일 이름을 붙인다(예: `phase2_plan.md` §10.4). 파일 이름이 없는 «§n» 은 이 문서의 절이다.

> **정본 원칙(D-V3-13)**: 이 문서가 분석의 **정의**다. 문서가 가리키는 커밋된 코드는 **기준 구현**이다. 둘이 다르다는 것을 test 를 보기 전에 알면 `prereg/v2_amend_<n>.md` 로 고친다. test 를 본 뒤에 알면 두 값을 모두 내고, 문서 정의로 계산한 값을 확증 결과로, 차이를 «사전등록과의 편차»로 적는다. «다르다»는 판단은 구체적인 입력 하나에서 코드 출력이 문서 문장과 다름을 예로 보이고 `reports/prereg_deviations.md` 에 적은 경우로만 성립한다(작업 세션이 적고 감독이 확인한다). 이 문서가 다른 문서의 절(예: `phase2_plan.md` §10.4)을 가리키는 곳은 그 절의 문장이 정의다.

## 1. 노출 선언
- 감사 문서 `reports/prereg_test_exposure.md` 의 2절 표(T1~T9)를 확정본 부록에 그대로 옮긴다.
- 이미 아는 것:
  - V1 이 텍스트로 센 test 계열 혼동은 wl3 clean 21건, wl3t clean 23건이다. 그 음절의 정답 범주·위치·표면 라벨(acoustic 19/21 등)도 안다.
  - 데이터셋별로는 wl3 clean 이 **Zeroth 16·FLEURS 5**, wl3t clean 이 Zeroth 16·FLEURS 7 이다. 이 분할은 작업 세션이 turn 111 에 처음 셌다(T9). FLEURS 를 빼기로 한 결정(D-V3-7a)은 화자 ID 가 없다는 이유로 그보다 먼저 내려졌다.
- 아직 아무도 계산하지 않은 것: test 오디오의 정렬·VOT·F0, 분류기 확신도, 층화 AUC, 복원율, Q6a 백분위.
- 개발값 세 개를 함께 적는다. 모두 dev+train 이고, test 판정은 **넓힌 판(캐시 수정 측정) 하나**로 한다.
  - 주 판(`phase2_plan.md` §10.1 정의): 층화 AUC 0.595, 층 안 순열 p = 0.049, 오류 25(`results/v2/phase2/robustness.json`). 캐시 수정 측정으로는 0.596, p = 0.049.
  - 넓힌 음소판, V2 커밋본: 0.579, p = 0.078, 오류 27(dev 3·train 24, `results/v2/prereg_power/power.json`).
  - 넓힌 음소판, 캐시 수정 측정: **0.586, p = 0.061**, 오류 27(`results/v2/phase2/cachefix_impact.json`).

## 2. 대상
- Zeroth test clean 457발화(화자 10).
- **FLEURS test 는 이 확증에서 재지 않는다.** 이유: Q4·Q5 의 분류기 입력 F0 z 는 «화자의 모든 발화 모음 중간 F0(유효값 30개 이상)의 평균·SD» 로 정규화한 값이다(`phase2_plan.md` §10.3). FLEURS 에는 화자 ID 가 없어 이 정규화를 할 수 없다. 이 결정은 `phase2_plan.md` §11-1 의 «FLEURS 는 VOT 단독 판» 을 test 를 보기 전에 바꾼 것이다(감독 결정 D-V3-7a, `phase2_plan.md` §11 개정 기록 2). RQ3 는 FLEURS dev 를 쓰지만, 화자 정규화가 필요 없는 반음 이동만 쓰므로 이 이유와 충돌하지 않는다(`v2_phase3` §2).
- 화자 118: Zeroth test 화자다. 이번 test 측정에서 처음 재는 화자 10명 가운데 하나다(V2 는 dev+train 만 쟀으므로 test 화자는 모두 처음이다). 따로 다루는 이유: V1 에서 이 화자(남, 90발화)의 계열 혼동 수가 네 층 모두 Zeroth test 화자 중 가장 많았다(wl3 clean Zeroth 16건 중 7건, `reports/phase1.md` 화자별 표). 한 화자가 Q4 사건의 상당 부분을 차지할 수 있다. 토큰 수·사용 수·오류 수를 따로 내고, 뺀 판을 민감도로 낸다.

## 3. 측정
- 명령:
  1. `/usr/bin/python3 ~/.claude/skills/relay/scripts/relay_lock.py heavy -- <ROOT>/.venv/bin/python <ROOT>/scripts/v2/phase2_measure.py --ext --test --align`
  2. `<ROOT>/.venv/bin/python <ROOT>/scripts/v2/phase2_measure.py --ext --test --workers 8`
- 코드: `scripts/v2/phase2_measure.py` 커밋 420d9f4(test 경로 afd7491, 캐시 충돌 수정 420d9f4).
  - `--test` 는 `prereg/v2_phase2_test.md` 가 git 에 없으면 멈춘다.
  - 측정 함수는 `scripts/v2/phase2_lib.py` sha256 cad3a61c9e8eec341a7c4cbb30a46d5bf82f59aa995fd34ec76c0075d205ae62(동결) 그대로다.
  - 같은 test 경로 코드를 dev 200발화에 돌려 점검했다(`--dry-dev`, §4).
- 규칙:
  - 넓힌 음소판(c·cʰ·c͈·ɟ·β·ɣ)을 쓴다. βʷ 는 `rounded_allophone` 사유로 뺀다.
  - 제외 사유와 그 순서는 `phase2_plan.md` §10.4 를 구현한 `phase2_measure.py` 그대로다.
  - AutoVOT(최소 VOT 길이 설정 15 ms)는 3회 실행 중앙값을 쓴다.
  - test 오디오를 보고 규칙·임계값을 바꾸지 않는다.
- 출력: `results/v2/phase2/test/`(tokens.csv·measure_meta.json·AutoVOT 로그). 캐시: `data/cache/v2_phase2_test/`.
- **측정은 한 번만 한다.** AutoVOT 는 같은 입력에서도 실행마다 일부 값이 달라진다(decisions V2-4). 그래서 test 측정을 다시 돌리면 다른 값을 고를 수 있다. 이를 막는 규칙은 다음과 같다.
  - 주 결과는 **처음으로 정상 종료한 실행**의 tokens.csv 다. 정상 종료 = 프로세스 종료 코드 0 이고 tokens.csv·measure_meta.json 이 모두 쓰인 경우다.
  - 다시 돌릴 수 있는 경우는 비정상 종료(종료 코드 ≠ 0, 예외, 출력 파일 누락)뿐이다. 그때도 앞선 실행의 출력을 모두 남긴다.
  - 정상 종료한 뒤에 코드가 문서 정의와 다르다는 것(정본 원칙의 «다르다»)을 찾으면, 정본 원칙에 따라 **문서 정의대로 고친 코드의 값이 확증 결과**이고 첫 실행 값은 «기준 구현 값»으로 병기한다. 이때 AutoVOT 값은 다시 뽑지 않고 첫 실행의 값을 그대로 쓴다(재실행으로 AutoVOT 값을 고르지 못하게). Q4·Q5·Q6a 는 AutoVOT 를 쓰지 않고 랜드마크 A VOT 와 F0 만 쓰며, 둘은 같은 입력에서 결정적이다.
- 정오: whisper_correct 는 v1 `stt/wl3/clean/hyp.jsonl`, whisper_correct_wl3t 는 `stt/wl3t/clean/hyp.jsonl` 에서 온다. V1 과 같은 C0 전사, 같은 상태 함수다.

## 4. 측정 캐시 수정과 분류기 계수
- 발견(turn 110, test 전): `phase2_measure.py` 의 voicing_track 캐시 키가 `id(snd)` 였다. 같은 화자의 다음 발화가 해제된 Sound 의 주소를 다시 받으면 앞 발화의 결과를 돌려줬다.
  - dev 연기 시험과 단독 재측정으로 확인했다. 원래 V2 값이 틀린 발화와 이번 실행이 틀린 발화가 서로 달라서, 실행마다 다른 발화가 오염된다.
  - 수정: 커밋 420d9f4. 캐시 값에 Sound 객체를 함께 붙잡아 두고, 꺼낼 때 같은 객체인지 확인한다. 측정 함수(phase2_lib.py)는 바꾸지 않았다.
- 영향: 수정 코드로 dev+train 을 다시 쟀다(`results/v2/phase2/cachefix_ext`·`cachefix_main`, 비교 `results/v2/phase2/cachefix_impact.json`). 측정 대상은 1,162발화이고, 그중 정렬에 실패한 13발화를 뺀 1,149발화에서 토큰이 나온다.
  - 넓힌 판: 1,149발화 중 3발화(3화자) 29토큰의 A VOT·F0 값이 달랐다. 제외 사유가 바뀐 것은 8토큰이고, 그 화자들의 F0 z 가 550토큰에서 조금 움직였다.
  - 문헌 재현 판정 E1~E4 는 그대로 «재현»이다.
  - Q4 개발값: 0.579(p 0.078) → 0.586(p 0.061), 오류 27 그대로.
  - 분류기 계수 최대 변화는 0.004 다. 학습 n 은 휴지 뒤 어두 919 → 920, 그 밖 13,046 → 13,050 이다.
  - 주 판: 4발화 45토큰이 바뀌었다. Q4 0.595 → 0.596. 판정은 같다.
- **test 에 적용할 계수**: 수정한 측정으로 다시 고정한 `results/v2/phase2/cachefix_ext/ceiling_model.json`, sha256 1158eb1a866c8a95e78776fe4d88f3b5d366b2af3a7513451b3893eb892a6f3b.
  - 감독 결정 D-V3-6 이다. test 를 고친 코드로 재므로 계수도 같은 코드에서 와야 한다. test 를 보기 전에 알려진 측정 오류를 고친 것이라 사전 결정이다.
  - `scripts/v2/phase2_test_analyze.py` 의 MODEL·MODEL_SHA 를 이 파일로 바꿨다(커밋 7cb0022). sha256 이 다르면 분석이 멈춘다.
  - V2 의 기존 계수(`results/v2/phase2/ext_phoneset/ceiling_model.json`, sha256 be66913de35323297b27aa7dffa4a16f8133442de78e01021fb1f9f3b062b4c6)는 V2 기록으로 남긴다.

## 5. 분석 코드
- `scripts/v2/phase2_test_analyze.py`(커밋 d71230b). 사전등록 파일이 커밋되지 않으면 멈춘다. 출력은 `results/v2/phase2/test/analysis.json` 이다.
- 연기 시험: 같은 코드를 dev 연기 시험 토큰(`--dry`)에 돌려 끝까지 실행됨을 확인했다. 계수 학습에 쓴 dev 토큰이라 값은 의미가 없다.
- 대상 토큰: exclude_reason 빈칸, category ∈ {lenis, aspirated, fortis}, f0_onset_st_z 있음, vot_landmark_ms 있음.
- 확신도: 고정 계수가 준 정답 범주의 사후확률(위치 그룹별)이다. 다시 학습하지 않는다.

## 6. Q4 주 검정 (확증 1개)
- wl3 clean. 오류 = whisper_correct 0, 정답 = 1.
- 통계량: (category, position) 층 안 AUC = P(정답 확신도 > 오류 확신도) + 0.5·P(같음). 이를 층의 오류 수로 가중 평균한다. 오류·정답이 둘 다 있는 층만 쓴다.
- 검정: 층 안 정오 라벨 순열 10,000회(numpy default_rng(20261126)), 단측, α = 0.05. p = (#{T* ≥ T} + 1)/10,001. V2 test 의 확증 검정은 이것 하나다(다중성 보정 없음).
- **사건 하한(D-V3-4)**: 오류·정답이 모두 있는 층들에 쓰인 오류 토큰의 **총합**이 8 미만이면 검정하지 않고 «기술만»으로 낸다(코드 `n_error_used < MIN_EVENTS`). 문장은 «사건이 사전 하한 8 보다 적어 확증 검정을 하지 않았다»이다.
- **사건 수 예상**:
  - dev·train 비율: Zeroth dev 200발화에서 쓰인 오류 3(발화당 0.015), train 표본 962발화에서 24(0.025). Zeroth test 457발화에 적용하면 약 7~11.
  - V1 의 Zeroth test 텍스트 혼동 16건에 dev 의 사용 비율(텍스트 혼동 5건 중 3건이 쓰임, 0.6)을 곱하면 약 10.
  - **하한 8 에 못 미칠 수 있다. 미달이면 기술만 한다.** 이 예상을 알고도 하한을 바꾸지 않는다(D-V3-8). 예상 사건 수를 보고 하한을 내리는 것 자체가 결과를 고르는 선택이기 때문이다.
- 검정력(dev+train 모의, `power.json`): 사건 8 에서 참 AUC 0.60 이면 0.23, 0.70 이면 0.66, 0.75 이면 0.87. 사건 10 에서 0.595 면 0.24(모의 격자의 가장 가까운 값인 주 판 개발값 0.595 기준; 넓힌 판 개발값 0.586 은 그보다 약간 작다). 개발값 수준의 효과는 이 검정으로 잡힐 확률이 1/4 안팎이다. **이 검정은 검정력이 낮은 확증 검정이다.** 원고에도 그렇게 쓴다.
- 판정어:
  - p < 0.05 → «사전 기준 충족(방향): 오류 토큰의 정답 범주 확신도가 같은 층 정답 토큰보다 낮다»
  - p ≥ 0.05 → «충족 안 됨». 이 경우 «음향적으로 애매하지 않다»고 쓰지 않는다. 검정력이 낮아 배제할 수 없다.
- 과장 금지: «Whisper 오류가 음향 애매성 때문»이라는 인과 표현을 쓰지 않는다. 측정값은 산출 음향의 두 단서뿐이다.

## 7. Q4 보조 (기술, 검정군 밖)
- wl3t clean 층에도 §6 과 같은 검정·하한을 적용해 기술로 낸다. 주 검정(wl3)이 하한 미달로 «기술만»이 되어도 wl3t 는 주 검정을 대신하지 않는다. wl3t 의 p 에는 판정어(«충족» 등)를 붙이지 않고 «확증 아님, 기술» 이라는 말과 p 값만 쓴다.
- wl3∪wl3t: 어느 하나라도 0 이면 오류, 둘 다 1 이면 정답, 한쪽이 비면 뺀다. 토큰 중복은 없다.
- 층화하지 않은 AUC, 화자 층화 순열(화자 안에서 라벨 섞기, 통계량은 같은 층화 AUC), 한 화자 빼기, 화자 118 뺀 판.
- **층을 합친 판(clean+noisy)은 하지 않는다.** noisy 오류는 측정한 clean 음향과 원인이 다를 수 있다.

## 8. Q5 두 단서 선형 분류기
- 보고: 위치 그룹별·전체의 정확도, 균형 정확도, 범주별 재현율. 오류 토큰(wl3·wl3t) 복원율과 기준선 두 개(학습 자료 다수 범주, 학습 사전확률 무작위)를 같이 낸다.
- 이름은 «두 단서 선형 분류기 값»이라 쓰고 «상한»이라 쓰지 않는다. 검정은 하지 않는다(기술).

## 9. Q6a (기술 판정)
- Q6a 는 확증 검정이 아니다. 사전에 정한 기준으로 «확인/확인 안 됨»을 내는 기술 판정이다.
- 대상: wl3 오류 중 v1_surface_class = acoustic 인 토큰.
- 토큰마다, 같은 (category, position) 층 test 정답 토큰 확신도 분포에서의 중앙 순위 백분위를 구한다: (#{정답 < x} + 0.5·#{정답 = x}) / #정답.
- 판정에서 세는 토큰 = 백분위가 실제로 계산된 토큰(§5 대상 조건을 통과하고 같은 층에 정답 토큰이 있는 것, 코드 `q6a()` 의 `len(pcts)`). 판정: 그 토큰이 5개 이상이고 백분위들의 중앙값이 0.25 이하면 «확인», 5개 이상이고 0.25 초과면 «확인 안 됨», 5개 미만이면 «기술만».
  - 0.25 는 «정답 토큰 분포의 아래 사분위» 라는 관례적 경계다. V2 계획(turn 106, `phase2_plan.md` §11-5)에서 test 를 보기 전에 정했다. 효과 크기 근거가 있는 값은 아니다.
- 기준 분포는 dev+train 이 아니라 **같은 test 의 정답 토큰**이다. dev+train 토큰은 계수 학습에 쓰여 확신도가 높게 나오므로 비교가 기운다. 이 정의는 `phase2_plan.md` §11-5 의 모호함(«dev+train 범주 분포»)을 test 전에 고친 것이다(감독 결정 D-V3-7b).

## 10. 기술 반복
- 문헌 재현(`phase2_analyze.replication`)과 두 측정기 일치(`phase2_analyze.agreement`)를 같은 함수로 test 에 돌려 기술로 낸다.
- 두 측정기 일치(agreement)는 기술만 하고 «재확인» 문장을 쓰지 않는다.
- «재확인» 기준(문헌 재현): test 의 E1~E4 판정 문자열이 dev+train(캐시 수정 측정)의 판정 문자열과 **모두 같으면** «재확인», 하나라도 다르면 «다름»과 그 항목을 쓴다(코드 `replication_same_verdict_as_devtrain`).

## 11. 수정 규칙
- 원 파일은 커밋 뒤 오탈자도 고치지 않는다. 수정은 `prereg/v2_amend_<n>.md` 로만 한다. 머리에는 날짜·이유·그때까지 본 test 산출물 목록(`results/v2/phase2/test/` 파일 이름)을 적는다.
- 측정 실행이 비정상 종료해 코드를 고쳐야 하면, 고친 코드와 그 이유를 amend 로 커밋한 뒤 다시 돌린다(§3). 측정값이나 분석 결과를 보고 규칙을 바꾸는 것은 허용하지 않는다. 그런 변경은 «사후»다.

## 원고용 영어 단락
> For the test-set replication of the acoustic analyses, the measurement code, exclusion rules, frozen classifier coefficients (sha256 in the registration), one confirmatory test (stratified AUC with within-stratum permutation, one-sided, α = 0.05, run only if at least eight error tokens remain in strata that contain both error and correct tokens) and the descriptive analyses were committed before any test audio was aligned or measured (commit and date in reports/prereg_v2_hashes.md). Before registration we had already counted the text-level series confusions on the test set (21 for large-v3 clean, 16 of them in Zeroth), and FLEURS was excluded because speaker-normalised F0 cannot be computed without speaker labels. Simulations on development data put the power of this test at about 0.24 for an effect of the size seen in development (AUC ≈ 0.59, ten events), so a non-significant result is uninformative.

## 부록 A. test 노출 감사 표 (T1~T9)
출처: `reports/prereg_test_exposure.md` 2절을 그대로 옮겼다(D-V3-17). 표 안의 «§11» 은 `phase2_plan.md` §11 이다.

| # | 무엇 | 언제·커밋 | 무엇을 봤나(값 수준) | V3 이후 확증 분석과 겹치나 |
|---|---|---|---|---|
| T1 | v1 원고 E2: whisper large-v3(wl3)·turbo(wl3t) test 전사(C0) 생성, test C0 첫 확인 | 2026-10-26 05:00, `4076491`(E2 turn 027) | test C0 전사 텍스트, 극단 건수(`60837cf`) | **간접**: V1·RQ4 의 wl3·wl3t 제로샷 test 전사가 이것이다. whisper-small 전사는 아니다 |
| T2 | v1 원고 E5: C2~C7 LLM 교정·라우팅 test 실행, CER·통계 | 2026-10-26 13:27~14:23, `c103f49`·`40146c2`·`64e0f99`·`b2a586f`, 이후 E6~E10 | 조건별 test CER·차이·CI 전부(원고 수치) | 없음(텍스트 교정 질문, RQ2). V2 확증 분석이 아니다 |
| T3 | V0 문장 겹침 대조 | 2026-11-26 15:50, `1c8e4f7`(결과 `git_commit` 054c552) | test **정답 텍스트**와 train 문장의 일치 여부(457 중 456 겹침), 화자 겹침 0 | 없음. 오디오·전사 오류는 안 봤다. 학습 풀(30.5h)을 정하는 데 썼다 |
| T4 | V1 test 계열 혼동 비중·기회당 오류율·천장 | 2026-11-26 16:49, `67328b5`(결과 `git_commit` 07f143f) | wl3 clean 비중 0.58% (21/3,596), 기회당 오류율(철자판) 0.114% (21/18,500), 표면판 0.096% (19/19,849), wl3t clean 23건, noisy 49·64건, 천장 0.043~0.132 pp | **겹친다**: RQ4 주 지표(계열 혼동 기회당 오류율)의 제로샷 wl3·wl3t test 값. Q4·Q5·Q6a 의 오류 토큰(어느 발화·어느 음절·범주·위치) 목록 |
| T5 | V1 사후 분석(종성 세 칸, RQ2 b vs a, 고립 혼동, 화자 하나 빼기) | 2026-11-26 16:56, `785db30` | coda_sub test 58·179·63·207건(1.61~3.26%), 화자 하나 빼기 CI 상한 1.31% | **겹친다**: RQ4 종성 교체율의 제로샷 wl3·wl3t test 값 |
| T6 | V2 turn 105 test 재집계 | 2026-11-26 17:37, `7c02c85`(phase2_plan §2.4) | wl3 clean 22건·wl3t clean 24건(V1 21·23 과 1건 차이 — series_onset+vowel 포함 여부, `phase2/summary.json` `v1_recount`) | 겹친다(T4 와 같은 건수). 새 정보는 정의 차이 1건뿐 |
| T7 | V2 turn 107 V1 표면 라벨 민감도 | 2026-11-26 19:11, `d0a56b7`(`phase2/v1_surface_sensitivity.json`) | test 표면 «경음·어두» 기회 802 중 경계 경음화 496(61.9%), test 혼동 157건 중 경계 경음화에 기대는 4건, 되돌려도 라벨 변화 0 | **겹친다**: RQ4 분모 선택(D-V2-10, 철자판 주). 3절 참고 |
| T8 | V2 test 명세(§11)에 쓴 test 수치 | `2388c8a`·`2b3c3d6` | T4·T7 의 건수를 옮겨 적음(새 계산 없음) | T4·T7 과 같음 |
| T9 | turn 111: V1 test 계열 혼동의 데이터셋별 건수 | 이 감사 갱신 커밋(turn 111) | `results/v2/phase1/confusions.csv` 에서 건수만 셈: wl3 clean Zeroth 16·FLEURS 5, wl3t clean Zeroth 16·FLEURS 7. 맥락 없는 검토자가 «Zeroth 몫은 이미 알 수 있는 값»이라 지적해 공개하려고 셌다 | Q4 사건 수 예상에 씀. FLEURS 제외(D-V3-7a)는 이 수를 세기 전에 화자 ID 이유로 정해졌다 |

아래 네 가지는 test 분할에 실행한 적이 없다(`reports/prereg_test_exposure.md` 4절 방법으로 확인).
- **음향 측정(VOT·F0)·MFA 정렬·AutoVOT·분류기 적용**: test 오디오에 한 번도 돌지 않았다. 근거는 `reports/prereg_test_exposure.md` 4절.
- **whisper-small**: test 에 돌린 적이 없다. 유일한 실행은 V0 MPS 연기 시험의 Zeroth dev 2발화다(`results/v2/phase0/mps_smoke.json` `utt_ids` 는 화자 111 의 발화 2개, 화자 111 은 dev).
- **미세조정 모델**: 아직 없다.
- **RQ3 자극**: 아직 만들지 않았다(V4).
