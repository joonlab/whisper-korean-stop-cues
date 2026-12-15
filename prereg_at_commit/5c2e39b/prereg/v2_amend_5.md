# 사전등록 수정 5: v2_phase4(RQ4) 새 모듈 학습률을 따로 고른다 — 보조 헤드·F0 어댑터 파라미터 묶음

> 확정본(turn 128). 초안 `reports/prereg_drafts/v2_amend_5_draft.md`(turn 127, 커밋 927777e)를 감독이 승인했고(D-V6-24), 기울기 자르기 한 곳을 고쳤다(D-V6-23, 1.1 절). 이 커밋 **뒤에** 파일럿을 띄운다. 결정 기록은 `reports/decisions.md` D-V6-17~26.

- 대상 문서: `prereg/v2_phase4.md`(동결 f358ebc), `prereg/v2_amend_4.md`. 원 파일은 고치지 않는다(§9).
- 시점: V6 학습 중(드라이버는 D-V6-17 로 멈춤), **RQ4 test 산출물을 하나도 만들기 전**.

## 0. 그때까지 본 test 산출물 (§9 머리 규칙)

- **RQ4 test 산출물: 없음.** 확인 명령과 결과(초안 2026-11-28 10:10 KST, 커밋 직전에 다시 돌린 결과는 커밋 메시지에):
  - `ls -d results/v2/finetune/test` → «No such file or directory»
  - `git log --all --oneline -- results/v2/finetune/test | wc -l` → 0
- 이미 본 test 값은 v2_phase4 §1 노출 선언 그대로다.
- 이 수정의 근거로 본 것은 dev 와 학습 자료뿐이다: V5 λ 탐색 곡선(`results/v2/phase5_pilot/lam0.1_curve.json`), V6 실행 std__1h__s0·aux__1h__s0(옛 설정)의 dev 곡선, F0 어댑터 깨뜨리기 시험(`results/v2/phase5_pilot/v6_post_test/breakit_f0.json`, dev 8발화).

## 1. 바꾸는 것

### 1.1 §4 «학습률 … 모든 조건에 공통» 의 뜻을 «백본 학습률»으로 좁힌다
- **백본**(사전학습 whisper-small 의 모든 파라미터) 학습률·최대 스텝·인내·워밍업·배치·자료 순서는 V5 에서 고른 공통 값 그대로다(lr 3e-6, 250, 인내 2, 워밍업 50, 유효 16, `pilot.json` plan). std 는 아무것도 바뀌지 않는다.
- **새 모듈**(aux·aux_shuf 의 `aux_head` = Linear(768, 4), f0 의 `f0_adapter` = Linear(2, 768))은 AdamW 의 두 번째 파라미터 묶음으로 두고 학습률 η_new 를 따로 쓴다. 워밍업 비율(스텝/50, 최대 1)과 그 뒤 상수 일정은 두 묶음이 같다. weight decay 0, betas·eps 는 그대로다.
- **기울기 노름 자르기는 묶음마다 따로 한다(D-V6-23).** 백본 묶음은 백본 파라미터 기울기만으로 노름 1.0 자르기(std 와 같은 규칙), 새 모듈 묶음은 그 묶음 기울기만으로 노름 1.0 자르기. 원 설계(전체 파라미터 하나로 1.0)를 그대로 두면 η_new 가 큰 새 모듈의 기울기가 전체 노름에 들어가 자르기 비율을 바꾸고, 같은 백본 기울기라도 std 와 다르게(덜) 움직일 수 있다. std 는 묶음이 하나라 동작이 그대로다. 실행마다 두 묶음의 자르기 전 노름(평가 구간 평균·최대)과 잘린 스텝 비율을 곡선에 남긴다.
  - 이 때문에 η_new = 백본 lr 인 aux·f0 실행도 원 설계와 비트 단위로 같지 않다(새 모듈 기울기가 백본 자르기 비율에 들어가지 않으므로). 원 설계로 돈 V5·V6 옛 aux 실행과의 차이는 이 규칙에서 온다.
- η_new 는 aux 와 f0 에 대해 **따로** 고른다. aux_shuf 는 aux 에서 고른 η_new 를 그대로 쓴다(K3 가 «같은 학습 일정에서 라벨 내용만 다른» 대조가 되게).
- λ(보조 손실 가중)는 0.1 그대로다(1.4).

### 1.2 η_new 선택 파일럿 (dev 와 학습 자료만)
- 격자: η_new ∈ {3e-5, 3e-4, 3e-3}(백본 lr 의 10·100·1,000 배). 세 값뿐이다. 넓히지 않는다.
- 실행: aux 와 f0 각각, 크기 1h·시드 0, 다른 설정은 V6 본 실행과 같다(`--patience 2 --run-to-max --eval-every 50`, 래퍼 시작 규칙·가드 그대로). 6 실행. 체크포인트는 best.pt 만 남긴다(`--save-ckpt best`, 파일럿에는 마지막 체크포인트 2차 분석이 없고 디스크를 아낀다 — 학습은 250 스텝까지 같다). 출력은 `results/v2/phase5_pilot/newlr/`(확증 실행 폴더 `results/v2/finetune/runs/` 와 섞지 않는다). 파일럿 실행은 확증 실행으로 다시 쓰지 않는다(확증 aux·f0 1h 시드 0 은 고른 η_new 로 새로 돈다).
- **기제 조건**(값마다, 그 실행의 확증 체크포인트 = §4 조기 종료로 고른 best.pt 에서):
  - aux: 학습 자료 고정 64발화(`rq4_train.py aux_eval`, `random.Random("20261126:aux_eval")`)의 보조 헤드 프레임 CE(학습 표적) **< 사전분포 CE**(그 64발화 표적 범주 비율의 엔트로피). amend_4 §2.1 의 발동 조건을 뒤집은 것이다.
  - f0: dev 426 에서 `random.Random("20261128:f0_mech")` 로 고른 고정 64발화를, 참 F0 와 «섞은 F0»(64발화를 ID 순으로 놓고 F0 열을 한 칸씩 밀어 넣음 = 고정 완전 순열)로 각각 탐욕 디코딩(§3 디코딩 설정, MPS, mps_run.sh 안, 학습과 겹치지 않음)한다. 탐욕 토큰 열이 달라진 발화 수가 **4 이상(64 중 6.25%)**이면 통과.
    - 문턱의 이유: 어댑터가 출력에 기여하지 않으면 두 디코딩은 같은 입력이라 토큰이 같다(V6 깨뜨리기: 0 초기화에서 로짓 차 0.0, V5 50 스텝 체크포인트에서 0/8). 그래서 0 보다 큰 값은 모두 어댑터 기여다. 4 는 «한두 발화의 우연한 동률 깨짐»을 넘는 최소 수로 정했다. 효과 크기 근거는 없고, 결과를 보기 전에 정한 관례 값이다.
    - 같은 64발화에서 «어댑터가 더하는 값의 평균 크기 ÷ 층 0 입력 은닉의 평균 크기»를 기술로 같이 낸다(판정에 쓰지 않음).
- **선택 순서**(조건마다):
  1. 기제 조건을 통과한 값만 남긴다.
  2. 그중 확증 체크포인트 dev CER(426, §4 정의)가 가장 낮은 값을 고른다. 0.05 pp 안 동점이면 작은 η_new.
  3. 통과한 값이 없으면 **가장 큰 값(3e-3)**을 쓰고 «기제 조건을 만족한 값이 격자에 없었다»를 결과와 원고에 적는다. 격자를 넓히지 않는다.
  4. 고른 값이 dev CER 제외 문턱(14.6337%)을 넘거나 학습이 발산하면, 그 값을 빼고 1~2 를 다시 한다(제외 규칙 §4 를 파일럿에도 적용).
- 고른 값·근거·곡선을 `results/v2/phase5_pilot/newlr_select.json` 과 `pilot.json` plan(`lr_new_aux`·`lr_new_f0`)에 적고, 확증 실행 전에 커밋한다.

### 1.3 확증 실행
- 확증 24 실행 = 4 조건 × 1h·10h × 시드 0·1·2(바뀌지 않음). aux·aux_shuf 는 η_new(aux), f0 는 η_new(f0).
- **std__1h__s0(이미 끝남, dev_check 커밋 80b2d6c)은 다시 돌리지 않는다.** std 는 새 모듈이 없어 이 수정으로 바뀌는 것이 없다(같은 인자·같은 코드 경로. 파라미터 묶음 코드는 새 모듈이 있을 때만 두 번째 묶음을 만든다). 다시 돌리면 같은 설정을 두 번 돌려 하나를 고르는 자유도가 생긴다.
- 옛 설정(η_new = 백본 lr)으로 돈 aux__1h__s0 는 확증에서 뺀다. `results/v2/finetune/explore_oldlr/` 로 옮겨(지우지 않음) 기술 근거(«공통 lr 에서 새 모듈이 배우지 않은 사례»)로만 쓴다.

### 1.4 λ 를 다시 고르지 않는 이유와 한계
- 이유: λ 를 η_new 와 함께 고르면 격자가 3 × 3 = 9 실행으로 늘고, §6.7 예산(72 h) 안에 들지 않는다(§10 예산). 또 λ 와 η_new 는 같은 방향(보조 헤드 쪽 기울기 크기)으로 작용한다. η_new 만으로 «헤드가 배우는가»를 고칠 수 있다.
- 한계: V5 의 λ = 0.1 은 헤드가 거의 배우지 않던 일정에서 dev CER 로 고른 값이다. 헤드가 배우는 일정에서는 다른 λ 가 더 나았을 수 있다. 원고 한계에 적는다.

## 2. 바꾸지 않는 것
- §4 조기 종료(dev 손실 최저 체크포인트), 제외 규칙, 순서 확인. §5 지표, §6 확증 대비·검정군·그래프 절차·판정 CI·SESOI·판정 문장, §6.7 축소 분기, §7 비용 회계, §8 RQ3 연결. amend_4 §2.1 기제 점검 보고·문장 규칙, §2.2 2차 기술 분석.
- f0 어댑터 0 초기화(§4 «학습 시작 시점 출력 = zeroshot»). 이 수정은 초기값이 아니라 학습률만 바꾼다.

## 3. 이유 (dev·학습 자료 근거)
- F0 어댑터: 공통 lr 3e-6 으로 50 스텝 학습한 체크포인트에서 |w| 최대 6.2e-5, 어댑터가 더하는 값 ÷ 층 0 입력 은닉 = 2.9e-5. dev 8발화에서 F0 를 다른 발화 것으로 섞어도 탐욕 토큰이 바뀐 발화 0/8, 손실 차 1.4e-5. Adam 한 스텝 변화가 대략 학습률 이하이므로 250 스텝 뒤에도 |w| ≲ 7.5e-4 다. 이 일정에서는 f0 조건이 출력상 std 와 거의 같다.
- 보조 헤드: V5 λ 0.1(aux 1h 시드 0)에서 보조 CE 가 스텝 50·100·150 에 1.077·0.579·0.441(사전분포 0.492)이었다. 헤드는 배우지만 조기 종료가 고르는 스텝 50~100 까지는 사전분포보다 높다. V6 aux__1h__s0(옛 설정) 스텝 50 도 1.077(dev 손실 0.43485 — V5 와 같은 값).
- 그래서 원 설계대로면 K1·K2·K3 은 «새 모듈이 사실상 초기값인 모델»끼리의 비교다. «검출 안 됨»이 «음성학 지식이 도움이 안 됨»이 아니라 «이 일정에서 지식이 들어가지 않음»을 뜻하게 된다. amend_4 의 문장 규칙은 이 해석 위험을 적을 뿐 고치지 않는다.
- 공통 lr 을 올리는 대안은 std 를 바꾼다. V5 lr 탐색(std 1h 시드 0, 최대 250·인내 2)에서 dev CER 이 1e-6 9.43%, 3e-6 9.27%, 1e-5 9.35%, 3e-5 10.43% 였다(`results/v2/phase5_pilot/lr_search.json`). 백본에는 3e-6 이 맞고, 새 모듈에만 큰 lr 이 필요하다.
- 선례(실재 확인, `ref/newmodule_lr_refs.md`): 층마다 다른 학습률로 미세조정하는 방법(Howard & Ruder, 2018, discriminative fine-tuning). 머리 층에 더 큰 학습률을 주는 변형이 선행 연구에 쓰였다는 기술(Kumar et al., 2022). «흔한 관행»이라는 일반화는 하지 않는다.

## 4. 공정성 (std 대 지식 조건)
- 지식 조건은 dev 로 고르는 초모수가 하나 더 생긴다(aux: λ 3 + η_new 3, f0: η_new 3). std 는 백본 lr 4 값·최대 스텝·인내를 dev 로 골랐고, 지식 조건은 그 값을 물려받았다.
- 비교 대상은 «지식을 넣을 수 있게 한, 사전 규칙으로 고른 설정» 대 «사전 규칙으로 고른 std» 다. std 에는 같은 의미의 초모수(새 모듈)가 없으므로, 튜닝 횟수를 맞추려고 std 에 무엇을 더 주면(예: 시드를 여러 번 돌려 가장 좋은 것) 오히려 std 쪽에 dev 선택 편향이 생긴다. 그래서 맞추지 않는다.
- 남는 비대칭: 지식 조건의 dev 값은 선택 편향으로 낙관 쪽이다. 확증은 test 이고 선택은 dev 만 쓰므로 test 대비에는 이 편향이 직접 들어가지 않는다. 다만 «지식 조건만 한 번 더 dev 로 맞췄다»는 사실과 조건별 dev 선택 횟수(std 4·aux 6·f0 3 실행)를 원고 방법 절에 표로 적는다.
- aux_shuf 는 η_new 를 따로 고르지 않는다. aux 의 값을 쓴다. 그래서 K3 는 «같은 일정, 라벨 내용만 다름» 대조다. aux_shuf 에 맞는 값이 따로 있었을 가능성은 K3 해석의 한계로 적는다.

## 5. 기준 구현
- `scripts/v2/rq4_train.py`: `--lr-new`(주지 않으면 `--lr`) — 새 모듈 파라미터를 두 번째 묶음으로 두고, 일정은 묶음마다 «기준 lr × min(1, 스텝/50)», 자르기는 묶음마다 노름 1.0(`clip_grad_norm_` 를 백본·새 모듈에 따로). 곡선 `intervals` 에 `clip_preclip_norm_mean`·`clip_preclip_norm_max`·`clip_clipped_share`(묶음별), 끝에 `final_param_sha256`. std 는 새 모듈이 없어 묶음이 하나다. 시험용 `--device cpu`·`--max-dev`·`--save-ckpt`.
- `scripts/v2/rq4_f0_mech.py`: 1.2 의 64발화·섞기·토큰 비교·비율 기술. `--zero-init` 위양성 시험.
- 두 코드는 이 수정과 같은 커밋에 넣고, 파일럿은 그 뒤에 돈다.

## 6. 원고용 영어 단락(초안)
> Before any RQ4 test output was produced, a diagnostic on development data showed that, with the common backbone learning rate (3 × 10⁻⁶) and 250 steps, the newly added modules barely moved from their initial values (the F0 adapter's contribution was ~3 × 10⁻⁵ of the encoder input scale; the auxiliary head's cross-entropy at the early-stopping checkpoint was above the class-prior baseline). We therefore amended the plan (prereg/v2_amend_5.md) to train the new modules as a separate parameter group with their own learning rate, selected from {3 × 10⁻⁵, 3 × 10⁻⁴, 3 × 10⁻³} on development data with seed 0 at 1 h: among values whose checkpoint met a pre-specified mechanism criterion (auxiliary cross-entropy below the class-prior entropy; F0 shuffling changing greedy outputs on at least 4 of 64 development utterances), we chose the lowest development CER. The backbone learning rate, steps, data and the standard fine-tuning condition were unchanged; gradient-norm clipping (threshold 1.0) was applied separately to the backbone and to the new-module parameter group, so that the backbone update rule is identical to that of the standard condition. The knowledge conditions therefore received one more development-set tuning step than the standard condition; we report the number of tuning runs per condition.
