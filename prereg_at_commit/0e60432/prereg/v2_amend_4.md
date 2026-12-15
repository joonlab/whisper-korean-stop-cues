# 사전등록 수정 4: v2_phase4(RQ4)에 기제 점검 보고와 마지막 체크포인트 2차 기술 분석 추가 (확증 규칙 불변)

- 대상 문서: `prereg/v2_phase4.md`(동결 f358ebc). 원 파일은 고치지 않는다(§9). 번호는 v2 수정 문서의 일련번호를 잇는다(1~3 은 v2_phase3 대상).
- 시점: V5 dev 파일럿 뒤, **RQ4 test 산출물을 하나도 만들기 전**. 결정은 `reports/decisions.md` D-V5-16(감독, turn 123).

## 0. 그때까지 본 test 산출물 (§9 머리 규칙)

- **RQ4 test 산출물: 없음.** `results/v2/finetune/` 디렉터리가 없다. whisper-small 과 어떤 미세조정 모델의 test 전사·지표도 만들지 않았다. 커밋 메시지에 확인 명령과 결과를 적는다.
- 이미 본 test 값은 §1 노출 선언 그대로다: large-v3·large-v3-turbo 제로샷의 test 계열 혼동·종성 교체(V1), 경계 경음화 비율(V2), v1 원고의 test CER(E5).
- 이 수정의 근거로 본 것은 dev 와 학습 자료뿐이다. dev 426발화의 CER·손실 곡선, 학습 자료 안 고정 64발화의 보조 헤드 지표(`results/v2/phase5_pilot/lambda_search.json`·`lam*_curve.json`) 다.

## 1. 바꾸지 않는 것

- §4 조건·하이퍼파라미터 선택 규칙과 **조기 종료(dev 손실 최저 체크포인트)**. 확증 분석은 이 체크포인트로만 한다.
- §5 지표, §6 확증 대비 K1~K3·검정군·그래프 순차 기각·가중치·전이 행렬·부호 뒤집기·판정 CI·SESOI·판정 문장(§6.4·6.5)·CER 비열등(§6.6)·축소 분기(§6.7), §7 비용 회계, §8 RQ3 연결.

## 2. 더하는 것

### 2.1 기제 점검 보고 (필수, 기술)

aux·aux_shuf 의 모든 실행에서 다음을 보고한다. 구현은 `scripts/v2/rq4_train.py` `aux_eval` 이다(이 수정과 같은 커밋 또는 그 전에 커밋된 판).

- 대상 발화: 그 실행의 학습 부분집합에서 `random.Random("20261126:aux_eval")` 로 고른 고정 64발화다(학습 자료 안).
- 지표:
  - 보조 헤드 프레임 교차 엔트로피(학습 표적 기준. aux_shuf 는 섞은 표적과 참 라벨 둘 다)
  - 범주별 재현율(평·격·경·해당 없음), 정확도
  - 기준선: 표적 범주 비율의 엔트로피(«사전분포 CE»), 균등 CE ln 4, 다수 범주 정확도
- 시점: 학습 시작(스텝 0), **확증에 쓰는 체크포인트(§4 조기 종료로 고른 것)**, 마지막 체크포인트(스텝 250).
- 요약 수: 확증 크기의 aux 실행에 대해, 확증 체크포인트의 «보조 CE − 사전분포 CE»의 시드 평균과 시드별 값.
- **결과 문장 규칙**(`rq4_stats.py` 판정 문장 뒤에 붙인다)
  - K1s·K1c 중 기각되지 않은 것이 있고, 확증 크기 aux 실행의 확증 체크포인트 보조 CE 시드 평균이 사전분포 CE 보다 높으면 다음을 붙인다: «조기 종료 시점에 보조 헤드가 범주를 아직 배우지 않았다(보조 CE x.xx > 기준선 y.yy). 이 결과는 ‹지식 주입 효과 없음›이 아니라 ‹이 학습 일정에서 검출 안 됨›이다.»
  - K1 이 기각됐는데 위 조건(보조 CE > 기준선)이 참이면 다음을 붙인다: «보조 헤드는 조기 종료 시점에 범주를 아직 배우지 않았다. 이득을 ‹범주 학습›으로 설명할 근거는 없다.» K3 판정 문장(§6.5)과 함께 쓴다.
  - 위 문장은 판정(기각 여부)을 바꾸지 않는다.
  - **미리 밝힌다**: dev 파일럿(시드 0)에서 이 발동 조건은 세 λ 모두 이미 참이었다(§3). 그래서 V6 에서도 이 문장이 붙을 가능성이 높다. 이 문장은 «검출 안 됨»의 해석 범위를 좁히는 것이다. 효과가 있다는 주장의 근거로 쓰지 않는다.

### 2.2 마지막 체크포인트 2차 기술 분석 (검정군 밖, 판정어 없음)

- 학습은 모든 실행에서 최대 스텝(250)까지 계속한다(`rq4_train.py --run-to-max`).
  - 확증용 체크포인트는 §4 인내 규칙이 멈추는 시점까지의 dev 손실 최저로 그 순간 고정한다. 그 뒤로는 갱신하지 않는다.
  - 따라서 확증 체크포인트는 «인내에서 멈춘 실행»과 같다. 멈춘 뒤 이어진 학습은 확증 체크포인트에 영향을 주지 않는다.
- **확증 크기 실행**(§6.7 로 정한 확증 크기의 4 조건 × 시드)의 마지막 체크포인트(스텝 250)로도 test(clean·noisy)를 디코딩한다. 디코딩 설정은 §3 과 같다. 다른 크기는 2차 디코딩을 하지 않는다.
  - 전사는 `results/v2/finetune/test/hyp_last/<조건>__<크기>__s<시드>__<층>.jsonl` 에 둔다. 확증 전사(`hyp/`)와 섞지 않는다.
- 보고 범위를 고정한다: 확증 크기, 층 합산(§6.1), K1s·K1c·K2s·K2c·K3s·K3c 6개, 시드 평균. 층별·크기별·데이터셋별 2차 값은 내지 않는다.
  - K3 은 확증에서는 K1 이 기각될 때만 검정하지만, 2차에서는 6개를 모두 기술한다. 그래서 K3 2차 값은 «K1 과 무관하게 계산한 기술값»이라고 적는다.
- 계산은 `rq4_stats.py` 의 같은 함수로 한다. 값은 상대 감소 점추정과 **기술 CI**(§6.2 의 두 구간을 합친 넓은 쪽, 이름만 «판정 CI»가 아니라 «기술 CI»)다.
  - p 값·그래프 절차·Holm 은 계산하지 않거나 출력하지 않는다. `verdict_sentence`(판정 문장)는 2차 출력에서 부르지 않는다.
  - 판정어(«확증», «검출», «유의», «개선», «SESOI 이상», «비열등», «효과가 있다»)를 붙이지 않는다.
- 시드 실행 제외 규칙(§4)은 실행 단위로 그대로 적용한다. 확증에서 빠진 실행은 2차에서도 빠진다. 마지막 체크포인트에 대해 따로 제외 규칙을 만들지 않는다.
- **원고 문장 규칙**
  1. 결과 절에서 2차는 항상 확증 결과 **뒤에**, «사전 지정한 2차 기술 분석(마지막 체크포인트, 검정군 밖)»이라는 머리말로 쓴다.
  2. **초록·결론·제목에는 2차 수치를 쓰지 않는다.** 초록·결론의 RQ4 문장은 확증 판정 문장(§6.4·6.5)과 2.1 의 기제 점검 문장뿐이다.
  3. 고찰·한계 절에서 2차를 언급할 때도 판정어를 쓰지 않는다. 문장마다 «확증 결과는 …였다»를 먼저 쓰고 그 뒤에 2차 값을 적는다.
  4. 2차 값의 방향이 확증과 반대여도 확증 판정을 바꾸지 않는다. 두 값을 나란히 적는다.

### 2.3 §7 단가 문언과의 차이 (기록)

- §7 은 단가를 «Google Cloud A100 80GB 1장(a2-ultragpu-1g) 온디맨드, us-central1» 로 정하고, 페이지에서 값을 확인하지 못하면 환산 달러를 내지 않는다고 했다.
- 확인한 것: 공식 가격 페이지의 a2-ultragpu-1g 값 $5.06879789/h, 공식 문서의 «a2-ultragpu-1g = A100 80GB × 1»(`ref/pricing.md`).
- 확인하지 못한 것: 그 가격 표의 지역. 표에 지역 선택·표기가 없다.
- 그래서 환산 달러는 «지역 표기 없는 표 값»이라는 단서를 붙인 상한 참고값으로만 낸다(D-V5-9). §7 의 «us-central1» 문언과 다른 점을 여기 기록한다. 판정·확증과는 무관하다.

### 2.4 시간·순서

- 순서 확인(§4)에 더한다: `prereg/v2_amend_4.md` 의 첫 커밋 시각은 `results/v2/finetune/test/` 첫 파일의 커밋 시각보다 앞서야 한다.
- 2차 디코딩 시간(확증 크기 실행 × test 1,678발화)은 V5 견적 `pilot.json` `projection.scenarios.*.second_decode_h` 에 넣었다.
- test 디코딩(확증·2차 모두)은 모든 실행의 학습과 dev 점검(`dev_check.json`)이 끝난 뒤에만 한다.

## 3. 이유 (dev 파일럿 근거, 시드 0 하나)

- λ 탐색(aux 1h, 시드 0, lr 3e-6, 최대 250, 인내 2, 간격 50)에서 세 λ(0.1·0.3·1.0) 모두 조기 종료가 스텝 50 을 골랐다.
- 그 시점 보조 CE 는 1.077·0.806·0.633 으로, 사전분포 CE 0.492 보다 높다. 정확도 0.57·0.74·0.82 도 다수 범주 정확도 0.86 보다 낮다.
- 스텝 250 에서는 세 λ 모두 기준선 아래였다(0.284·0.169·0.110). 경음 재현율은 거의 0 이었다.
- 즉 §4 조기 종료로 고른 aux 모델은 «음향에서 범주를 배운 헤드»를 거치지 않을 수 있다. 그러면 K1·K3 의 «검출 안 됨»을 «지식 효과 없음»으로 잘못 읽을 위험이 있다. 이 해석 위험을 결과를 보기 전에 문장 규칙으로 막는다.
- 주 규칙을 바꾸지 않는 이유: 결과를 보기 전이라도 확증 규칙을 바꾸면, 원 규칙과 새 규칙 중 어느 쪽으로 계산했는지가 하나 더 생긴다(자유도 증가). 바꾼 규칙이 더 낫다는 근거(dev)도 시드 하나뿐이다.
- dev 값은 모두 dev 426발화·시드 0 하나·선택에 쓴 값이고, CI 는 기술용이다. 예: aux(λ 0.1, 스텝 50) − std(스텝 100) dev CER 은 +0.09 pp, 군집 부트스트랩 95% [−0.28, 0.45].

## 4. 원고용 영어 단락

> Before any RQ4 test output was produced, we added two pre-specified, non-confirmatory reports (prereg/v2_amend_4.md). First, for every auxiliary-head run we report the head's frame cross-entropy and per-category recall on 64 fixed training utterances at the confirmatory checkpoint, against the class-prior entropy; if the head had not reached that baseline when early stopping selected the checkpoint, null results are reported as "not detected under this training schedule" rather than "no effect of phonetic knowledge". Second, all runs were trained to the maximum of 250 steps, and the final checkpoints of the runs at the confirmatory data size were also decoded on the test sets; these results are descriptive only (relative reductions with descriptive intervals for the six pre-specified contrasts), carry no significance language, are reported after the confirmatory results, and do not appear in the abstract or conclusions. The confirmatory analysis (early stopping on dev loss, graph-based multiplicity control) was not changed.
