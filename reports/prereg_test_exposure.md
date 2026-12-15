# test 노출 감사 (V3 turn 109, 사전등록 전)

작성 2026-11-26, 브랜치 `revision-phonetics`, 감사 시점 HEAD `1704a1d`(바로 앞 `ea87a60` + 검정력 스크립트만 추가). turn 111 에 T9 를 더했다.
목적: V3 사전등록(`prereg/v2_phase3.md`·`v2_phase4.md`)을 커밋하기 전에, 지금까지 test 분할(Zeroth test 457발화·화자 10명, FLEURS test 382발화)에 닿은 계산을 모두 적는다. 사전등록에는 «이미 본 것»과 «아직 아무도 모르는 것»을 이 표에 맞춰 나눠 쓴다.

## 1. 어떻게 찾았나 (재현 명령, 모두 절대경로)

```
R=.
grep -ln "test" $R/scripts/v2/*.py                     # test 를 언급하는 v2 스크립트 9개 → 아래 2절에서 하나씩 확인
git -C $R log --all --name-only --format="@@%h" -- results/v2 | grep -i test     # 출력 없음: results/v2 아래 test 경로는 커밋된 적 없다
find $R/results/v2 -type d -name "test*"                # 출력 없음
git -C $R log --all --format="%h %ci %s" | grep -i test # v1(E1~E10)·V1·V2 커밋 목록
```
추가로 `results/v2/**`의 모든 .log·.json·.csv·.txt 에서 Zeroth test 화자 발화 ID(정규식 `zeroth_(104|105|112|118|121|126|132|137|147|149)_…`)와 FLEURS test ID 382개를 문자열로 찾았다(이번 턴 일회성 python, 출력은 건수만). 나온 파일은 세 개뿐이다: `overlap/nonoverlap_eval_ids.txt`(ID 목록), `overlap/canary_check.json`(카나리 2건), `phase1/confusions.csv`(V1 텍스트 혼동). `phase2/` 아래에는 한 건도 없다.

## 2. test 에 닿은 계산 목록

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

아래 네 가지는 test 분할에 실행한 적이 없다(4절 방법으로 확인).
- **음향 측정(VOT·F0)·MFA 정렬·AutoVOT·분류기 적용**: test 오디오에 한 번도 돌지 않았다. 근거는 4절.
- **whisper-small**: test 에 돌린 적이 없다. 유일한 실행은 V0 MPS 연기 시험의 Zeroth dev 2발화다(`results/v2/phase0/mps_smoke.json` `utt_ids` = zeroth_111_…, 화자 111 은 dev).
- **미세조정 모델**: 아직 없다.
- **RQ3 자극**: 아직 만들지 않았다(V4).

## 3. 이미 본 값이 확증 분석을 얼마나 약하게 만드나

### 3.1 RQ4 주 지표(계열 혼동 기회당 오류율)
- 이미 아는 것: **wl3·wl3t 제로샷**의 test 값(T4). 
- 아무도 모르는 것: (i) RQ4 주 모델 whisper-small 의 제로샷 test 값(whisper-small 은 test 에 안 돌았다), (ii) 모든 미세조정 조건의 test 값, (iii) 조건 사이 **차이**(표준 미세조정 대비 보조 헤드·F0 입력·라벨 섞은 대조군).
- 판단: RQ4 의 확증 추정량은 «조건 간 차이»다. 차이에 들어가는 두 값 가운데 어느 것도 test 에서 본 적이 없으므로 확증 자격은 남는다. 단 두 가지가 약해진다.
  1. 지표 선택: «계열 혼동 기회당 오류율 + 종성 교체율»을 주 지표로 고른 근거(D-V1, W1 판정)가 test 의 혼동 비중(T4)이다. 즉 **무엇을 잴지는 test 를 보고 정했다.** 효과의 방향·크기는 보지 않았지만, «혼동이 드물어 CER 이 둔감하다»는 test 값에 기댄 판단이다. dev 값도 같은 결론(dev 0.46~1.41%, 상한 1.95% 미만)이라 dev 만으로도 같은 선택이 나왔을 것이다.
  2. 기저율의 크기: wl3 clean 제로샷의 test 사건이 21건이라는 것을 안다. whisper-small 은 오류가 더 많을 가능성이 높지만, 사건 수가 적으면 차이를 못 잡는다는 것(검정력)을 test 값으로 미리 아는 셈이다. 이번 검정력 모의는 이 값을 쓰지 않고 dev 값만 썼다(`results/v2/prereg_power/power.json`).
- turbo + LoRA 를 RQ4 보조 모델로 쓰면, 그 제로샷 기준선은 V1 의 wl3t test 값과 같은 모델이다(디코딩 경로가 mlx 대 HF 로 다를 수 있다). 이 조건의 «제로샷 대비 개선»은 기준선 한쪽을 본 상태의 비교로 적는다.

사전등록·원고에 넣을 문장(제안):
> «RQ4 의 주 지표(계열 혼동 기회당 오류율, 종성 교체율)는 V1 진단에서 large-v3·large-v3-turbo 제로샷의 test 값을 본 뒤 골랐다(커밋 67328b5, 2026-11-26). whisper-small 의 test 값과 모든 미세조정 조건의 test 값, 조건 간 차이는 분석 계획을 커밋(해시 ____, 날짜 ____)하기 전에 계산하지 않았다. 따라서 조건 간 차이 검정은 확증 분석이고, 지표 선택은 test 를 본 뒤의 결정이다.»

### 3.2 RQ4 분모(D-V2-10, 철자판 주)
- 근거로 dev 59.0%(249/422)와 test 61.9%(496/802)를 함께 적었다. dev 값만으로도 같은 결정이 나온다(경계 경음화 토큰의 음향은 dev+train 측정값 VOT 33.1 ms·F0 z −0.35, n=283). test 값은 결정에 새 방향을 주지 않았다. 그래도 «test 값을 본 상태에서 정한 분모»라고 공개한다. 표면판은 보조로 같이 낸다.

### 3.3 Q4·Q5·Q6a(V2 test 확증)
- 이미 아는 것: test 오류 토큰이 **어느 음절**이고 그 정답 범주·위치·표면 라벨(acoustic 19/21 등)이 무엇인지(T4). 사건 수 21·23.
- 아무도 모르는 것: 그 토큰들과 test 정답 토큰의 **VOT·F0 값**, 분류기 확신도, 층화 AUC, 복원율.
- 판단: 결과 변수(확신도)는 test 에서 계산된 적이 없다. 층 구성(범주×위치)은 이미 알지만 층화는 dev+train 근거로 정했다(D-V2-9, turn 107 구성 효과). 사건 수를 알고 검정을 고르는 것은 forking path 가 될 수 있다 → 5절의 «층을 합치지 않는다» 결정을 사건 수와 무관하게 정한다.

### 3.4 v1 원고 결과(T1·T2)
- 텍스트 교정 결과(C2~C7)는 V3 확증 분석에 들어가지 않는다. RQ2 는 V1 에서 이미 test 를 보고 기술했다(«사후», decisions V1-P5).

## 4. 음향 측정이 test 오디오에 돌지 않았다는 근거

| 근거 | 확인 방법 | 결과 |
|---|---|---|
| 측정 대상 목록 | `phase2_measure.py` 91~93행: Zeroth `split == "dev"` 200발화 + `train_ref.jsonl`(train 풀 표본) 962발화 | 코드상 test 를 넣는 경로가 없다 |
| 측정 결과의 분할 | `results/v2/phase2/tokens.csv` split 열: train 16,341·dev 3,359 / `ext_phoneset/tokens.csv`: train 17,733·dev 3,653 | test 0 |
| 측정 결과의 화자 | 두 tokens.csv 화자 102명 ∩ Zeroth test 화자 10명 | 공집합 |
| 정렬 캐시 | `data/cache/v2_phase2/aligned/<화자>/` 폴더 이름 ∩ test 화자 번호 | 공집합 |
| v2 캐시 전체 | `data/cache/v2_*` 아래 파일·폴더 이름 ∩ test 발화 ID 839개 | 0건 |
| 연기 시험·합성 | `phase2_smoke.py`·`phase2_f0_compare.py`·`phase2_synthetic.py` Part 2·`autovot_smoke.py`·`mfa_smoke.py`: 모두 `data/audio/zeroth/dev` 또는 manifest `split == "dev"`. smoke 토큰 화자 20명 = dev 화자 20명 | test 0 |
| 결과 파일 속 ID | `results/v2/phase2/**` 의 log·json·csv·txt 에서 test 발화 ID 문자열 검색 | 0건 |
| git 기록 | `git log --all --name-only -- results/v2` 에 test 경로 | 없음 |
| `results/v2/*/test/` | `find … -type d -name "test*"` | 없음 |
| train STT | `results/v2/phase2/train_stt/run.json`: n_items 962(train 표본) | test 0 |

**mtime·atime 에 대해**: test wav 839개의 수정 시각은 모두 2026-10-26 02:03(E1 생성)이고 접근 시각(atime)도 2026-10-26 이다. 그러나 V2 에서 실제로 읽은 dev wav 426개의 atime 도 2026-10-26 으로 남아 있다. 이 볼륨은 읽기만으로 atime 을 갱신하지 않으므로 **atime 은 «안 읽었다»의 근거가 되지 못한다.** 위 표의 근거(코드 경로·산출물의 분할·화자·ID·캐시·git)만 근거로 쓴다. 파일 시각으로 보일 수 있는 것은 «test wav 가 E1 뒤로 바뀌지 않았다»(mtime)뿐이다.

## 5. 사전등록에 남길 것(이 감사에서 나온 요구)
1. 위 2절 표를 사전등록 부록으로 옮긴다(커밋 해시 포함).
2. RQ4: 3.1 의 문장. 조건 간 차이만 확증으로 부른다.
3. Q4: 사건 수(21·23)를 알고 있다는 사실과, 층을 합치지 않는다는 결정(검정력이 낮아도 주 검정은 wl3 clean 한 층)을 같이 적는다.
4. 화자 118(test 화자)은 V2 측정에 없다. test 측정 뒤에 처음 본다.
5. 확증 분석에 쓸 test 산출물은 모두 `results/v2/<단계>/test/` 에 두고, 사전등록 커밋 뒤에만 만든다(판정기 `test_after_prereg`).
