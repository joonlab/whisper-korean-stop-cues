"""turn 157: 사전 지정 분석 전수 대조표 reports/v9_prereg_coverage.md 를 만든다.

입력: reports/v9_prereg_coverage_draft.json (Workflow 초안, 처리 전 원고 1e0e041 기준 판정)
덧씌움: 아래 FIX — 이번 턴에 원고에 넣은 것(after = reported / partial)과 판정을 고친 것.
원고 위치 열은 grep 으로 바로 찾을 수 있게 «절 + 원고 문구 앞 몇 단어»로 쓴다.
usage: /usr/bin/python3 scripts/v2/v9p_coverage_table.py
"""
import collections, json, re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
D = json.loads((ROOT / "reports/v9_prereg_coverage_draft.json").read_text(encoding="utf-8"))
H = "App. H (Other pre-specified analyses)"

# (문서 끝이름, 줄, 약속 요지 부분 문자열) → (처리 뒤 판정, 처리 뒤 원고 위치, 메모)
FIX = [
    ("v2_phase2_test", "13-16", "개발값", "n/a", "", "사전등록 문서 자체 안에 함께 적는다는 약속(원고 약속 아님). 원고용 영어 단락(107행)은 개발값을 쓰지 않는다"),
    ("v2_phase2_test", "20", "FLEURS test 제외", "reported", "§3.4 \"FLEURS test utterances were not measured because they have no speaker labels\"", "t157 추가"),
    ("v2_phase2_test", "21", "화자 118 의 토큰", "reported", f"{H} \"(\\PtSpkErr{{}} of them from one speaker)\"", "t157 추가(오류 수만; 토큰 수는 결론과 무관해 생략)"),
    ("v2_phase2_test", "21", "화자 118 뺀 판", "reported", f"{H} \"\\PtAucNoSpk{{}} without that speaker\"", "t157 추가"),
    ("v2_phase2_test", "53-56", "고정 계수", "partial", f"{H} \"frozen two-cue linear classifier (VOT and F0, coefficients fixed\"", "t157: 고정 분류기는 적음. sha256 은 레포 기록(재현 정보)"),
    ("v2_phase2_test", "61-62", "확신도 정의", "reported", f"{H} \"the statistic was the AUC of the classifier's confidence\"", "t157 추가"),
    ("v2_phase2_test", "65-67", "Q4 주 검정 정의", "reported", f"{H} \"one-sided within-stratum permutation test at level 0.05\"", "t157 추가"),
    ("v2_phase2_test", "68", "기술만»으로 낸다", "reported", f"{H} \"descriptively, the stratified AUC was \\PtAuc\"", "t157 추가"),
    ("v2_phase2_test", "73", "검정력이 낮은", "reported", f"{H} \"The plan called it a low-powered test\"", "t157 추가. 검정력 값은 power.json 격자(오류 8, AUC 0.595)의 0.23(문서의 ≈0.24 는 다른 오류 수 가정)"),
    ("v2_phase2_test", "80", "wl3t clean", "reported", f"{H} \"For large-v3-turbo there were \\PtWltErr{{}} usable\"", "t157 추가(하한 미달이라 p 없음)"),
    ("v2_phase2_test", "81", "합집합", "reported", f"{H} \"For the union of the two engines' error tokens\"", "t157 추가. 편차 4 문장이 가리킬 값이 생김"),
    ("v2_phase2_test", "82", "층화하지 않은 AUC", "reported", f"{H} \"(unstratified \\PtAucUnstrat)\"", "t157 추가"),
    ("v2_phase2_test", "82", "화자 층화 순열", "not-run", f"{H} \"so the test was not run\"", "하한 미달로 순열 없음. 점추정은 주 판과 같은 값(0.594)"),
    ("v2_phase2_test", "82", "leave-one-speaker-out", "reported", f"{H} \"when one of the three speakers with errors was left out\"", "t157 추가"),
    ("v2_phase2_test", "86", "Q5 위치 그룹별", "partial", f"{H} \"recovered the surface category of the test tokens with an accuracy\"", "t157: 전체 값만(위치 그룹별 값은 결과 파일)"),
    ("v2_phase2_test", "86", "복원율", "reported", f"{H} \"For the intended category of error tokens it scored\"", "t157 추가(사전확률 무작위 기준선은 결과 파일)"),
    ("v2_phase2_test", "90-93", "Q6a", "reported", f"{H} \"was not met: the median percentile\"", "t157 추가. 사전 기준으로 «확인 안 됨»"),
    ("v2_phase2_test", "94-95", "0.25 경계", "reported", f"{H} \"(median percentile $\\le 0.25$)\"", "t157 추가"),
    ("v2_phase2_test", "5", "편차»로 원고", "reported", "App. B \"is reported only as a description (\\cref{app:prereg})\"", "t157: 편차 4 의 값이 부록 H 에 생김"),
    ("v2_phase2_test", "107", "측정 코드·제외 규칙", "partial", f"{H} \"The planned confirmatory test asked whether\"", "t157: 검정 정의·하한 추가. 고정 계수 sha 는 없음"),
    ("v2_phase2_test", "107", "사전 노출", "partial", "§3.4 \"FLEURS test utterances were not measured\"", "FLEURS 제외 이유 t157 추가. 건수(21)는 RQ1 표로 대신"),
    ("v2_phase2_test", "107", "검정력 ≈0.24", "reported", f"{H} \"The plan called it a low-powered test\"", "t157 추가"),
    ("v2_phase4", "8-9", "노출 선언", "reported", "§3.5 \"the share of boundary tensification among surface-based fortis opportunities\"", "t157 추가"),
    ("v2_phase4", "10-11", "원고 문장을 그대로", "reported", "§7.1 \"We chose these metrics after seeing the zero-shot test error rates\"", "t157 추가(고정 문장의 영어 판)"),
    ("v2_phase4", "12", "분모(철자판 주)", "partial", "§3.5 \"(the development share alone leads to the same choice)\"", "t157: 사실은 공개, 59.0·61.9 수치는 원고에 없음(원천 JSON 키를 찾지 못함)"),
    ("v2_phase4", "38-43", "하이퍼파라미터", "partial", "App. H 표 tab:tuning \"Development tuning runs per RQ4 condition\"", "t157: 조건별 실행 수와 대상. lr 후보 값은 부록 E"),
    ("v2_phase4", "45", "시드 실행 제외 규칙", "reported", f"{H} \"No training run met the pre-specified exclusion rule\"", "t157 추가"),
    ("v2_phase4", "53", "표면판 계열 혼동률", "reported", f"{H} \"With the secondary, surface-based denominator\"", "t157 추가"),
    ("v2_phase4", "53", "종성 추가·탈락", "not-run", f"{H} \"counts of added and deleted codas\"", "t157: «Not run» 목록에 적음"),
    ("v2_phase4", "61", "clean만", "reported", "App. H 표 tab:rq4sens 행 \"Clean audio only\"", "t157 추가"),
    ("v2_phase4", "82", "군집 정의", "reported", "§7.1 \"Zeroth-Korean speakers and FLEURS utterances as clusters\"", "t157 추가"),
    ("v2_phase4", "83-86", "주 p 값", "reported", "App. H 표 tab:rq4sens 행 \"Cluster sign-flip $p$ (one-sided)\"", "t157 추가(p 값)"),
    ("v2_phase4", "87", "문장 묶음 군집", "reported", "App. H 표 tab:rq4sens 행 \"FLEURS sentence-group clusters\"", "t157 추가"),
    ("v2_phase4", "92", "보정 없는 95%", "reported", "§7.1 \"(95\\%, not adjusted for multiplicity;\"", "t157 추가"),
    ("v2_phase4", "93", "opp_share_zeroth", "reported", f"{H} \"Zeroth-Korean supplied \\PfOppZeroth\"", "t157 추가"),
    ("v2_phase4", "94", "데이터셋별", "reported", "App. H 표 tab:rq4sens 행 \"Zeroth-Korean only\"·\"FLEURS only\"", "t157 추가(p 는 결과 파일)"),
    ("v2_phase4", "94", "한 화자 빼기", "reported", "App. H 표 tab:rq4sens 행 \"One test speaker left out\"", "t157 추가(화자 118 은 그 범위 안)"),
    ("v2_phase4", "94", "events_share_noisy", "reported", f"{H} \"For each contrast about \\PfKOneSNoisy\"", "t157 추가(대비별 값 71.7~72.1% 를 «about» 하나로)"),
    ("v2_phase4", "108", "검정력", "reported", f"{H} \"The planned power calculation, read at\"", "t157 추가"),
    ("v2_phase4", "116", "F0 정보 귀속", "not-run", f"{H} \"the RQ4 F0-attribution check, which applied only\"", "t157: «Not run» 목록"),
    ("v2_phase4", "120", "0.10 pp", "reported", f"{H} \"descriptive margin of 0.10 percentage points either\"", "t157 추가"),
    ("v2_phase4", "123-125", "축소 분기", "reported", "§7.1 \"its pre-specified budget rule (72 hours of computation\"", "t157 추가 + 한계 절"),
    ("v2_phase4", "143", "원고용 영어 단락", "reported", "§7.1 \"We chose these metrics after seeing\"", "t157: 지표 선택 시점 문장 추가로 단락의 빠진 부분 채움"),
    ("v2_phase4", "46", "LoRA", "not-run", f"{H} \"low-rank adapters\"", "선택 항목, «Not run» 목록"),
    ("v2_amend_4", "19-23", "기제 점검을 보고", "reported", f"{H} \"At 1 hour the auxiliary head reached a cross-entropy\"", "t157 추가(1h·10h, aux·aux_shuf)"),
    ("v2_amend_4", "25", "참 라벨", "partial", f"{H} \"the cross-entropy of the shuffled-label head against the true labels\"", "참 라벨 CE 는 결과 JSON 에 없음 → «Not run» 목록"),
    ("v2_amend_4", "26", "범주별 재현율", "partial", f"{H} \"a frame accuracy of \\PmAuxOneAcc\"", "t157: 정확도 추가. 재현율은 그림 11b(aux 10h)"),
    ("v2_amend_4", "27", "기준선 3개", "partial", f"{H} \"against \\PmAuxOneMaj{{}} for the majority class\"", "t157: 다수 범주 추가. 균등 CE ln 4 는 정의 상수라 생략"),
    ("v2_amend_4", "41-46", "마지막 체크포인트", "reported", "App. H 표 tab:rq4sens 행 \"Last checkpoint\"", "t157 추가"),
    ("v2_amend_4", "44", "K1 과 무관", "reported", "App. H 표 tab:rq4sens 캡션 \"computed regardless of the auxiliary-head result\"", "t157 추가"),
    ("v2_amend_4", "46-47", "판정어 붙이지 않음", "reported", f"{H} \"carry no decisions\"", "t157: p·판정어 없음"),
    ("v2_amend_4", "48", "제외 규칙을 2차", "reported", f"{H} \"No training run met\"", "t157 추가"),
    ("v2_amend_4", "50", "원고 규칙 1", "partial", "§7.2 \"and the last-checkpoint description gave estimates\"", "결과 절에 한 문장, 값은 부록 표. 정해진 머리말 문구는 아님"),
    ("v2_amend_4", "53", "원고 규칙 4", "reported", "App. H 표 tab:rq4sens \"Last checkpoint & \\PlKOneS\"", "주 결과 표(그림 7)와 2차 값이 각각 있음. 방향은 같음"),
    ("v2_amend_4", "79", "원고용 영어 단락", "reported", "§7.2 \"and the last-checkpoint description gave estimates\"", "t157"),
    ("v2_amend_5", "21-22", "기울기 노름 자르기", "reported", "§7.1 \"Gradient-norm clipping was applied separately\"", "t157 추가"),
    ("v2_amend_5", "23", "η_new 는 aux·f0", "reported", "§7.1 \"the shuffled-label head used the auxiliary head's value\"", "t157 추가"),
    ("v2_amend_5", "27-28", "η_new 파일럿", "reported", "§7.1 \"with one seed at 1 hour\"", "t157 추가(격자 값은 부록 E)"),
    ("v2_amend_5", "29-30", "aux 기제 조건", "reported", "§7.1 \"auxiliary cross-entropy below the class-prior baseline\"", "t157 추가"),
    ("v2_amend_5", "31-32", "f0 기제 조건", "reported", f"§7.1 \"at least four of 64 development utterances\" · {H} \"\\PfFzChanged{{}} of 64\"", "t157 추가"),
    ("v2_amend_5", "33", "어댑터 기여", "reported", f"{H} \"the adapter's contribution was \\PfFzRatio\"", "t157 추가"),
    ("v2_amend_5", "34-36", "선택 순서", "reported", f"§7.1 \"the one with the lowest development CER was taken\" · {H} \"as the selection rule specifies\"", "t157 추가"),
    ("v2_amend_5", "48", "λ=0.1", "reported", "Limitations \"chosen under the earlier shared learning rate when the head hardly learned\"", "t157 추가"),
    ("v2_amend_5", "59", "선례 인용", "n/a", "", "근거 기록(원고 보고 약속 아님). 원고는 «흔한 관행» 일반화를 쓰지 않음"),
    ("v2_amend_5", "62-64", "한 번 더 맞췄다", "reported", "App. H 표 tab:tuning + §7.1 \"The knowledge conditions thus had more development tuning runs\"", "t157 추가(방법 절이 아니라 부록 표, 본문은 한 문장)"),
    ("v2_amend_5", "64", "낙관 쪽", "reported", f"{H} \"are optimistic because they were selected on the same data\"", "t157 추가"),
    ("v2_amend_5", "65", "aux_shuf 에 따로", "reported", "Limitations \"took the auxiliary head's learning rate rather than one tuned for it\"", "t157 추가"),
    ("v2_amend_5", "73", "원고용 영어 단락", "partial", "§7.1 \"Gradient-norm clipping was applied separately\"", "t157: 선택 규칙·파일럿·clipping·튜닝 횟수 추가. 진단 수치(~3e-5)는 없음"),
    ("prereg_deviations", "12", "사후 기술 1건", "reported", "§6.2 \"from the slopes at the mean confirmation stimulus\"", "t157: 사후로 표시해 원고에 넣음(W-9 문장 정정에 필요)"),
    ("prereg_deviations", "24-26", "편차 3", "reported", "§7.2 \"for the coda metric the seed-wise values changed sign\"", "t157: K3c 추가"),
    ("prereg_deviations", "29-32", "편차 4", "reported", f"{H} \"this is a description, not a test\"", "t157 추가"),
    ("v2_phase3", "15-22", "토큰 조건 1~7", "partial", "§6.1 \"stops and affricates after a pause (\\PqAffItems{}\"", "t157: «stops» 사실 오류(파찰음 53/141) 정정. 조건 5~7 은 여전히 없음"),
    ("v2_phase3", "25-27", "자극 품질 기준", "reported", f"{H} \"Items whose resynthesis failed the quality check were removed whole\"", "t157 추가"),
    ("v2_phase3", "41", "Zeroth·FLEURS 를 학습", "reported", "Limitations \"We do not know whether the pretrained models saw Zeroth-Korean or FLEURS audio\"", "t157 추가"),
    ("v2_phase3", "58", "자극별 제외", "reported", "App. H 표 tab:stimex \"VOT off target\"", "t157 추가(층별; 단계별은 −6.5 만 문장)"),
    ("v2_phase3", "59", "큰 이동 인공물", "reported", "App. H 표 tab:stimex \"Vowel lost voiced frames\"", "t157 추가"),
    ("v2_phase3", "60", "20 미만", "reported", "App. H 표 tab:stimex \"Item with fewer than 20 left\"", "t157 추가"),
    ("v2_phase3", "84", "주 모형", "reported", "§6.1 \"the planned model also had by-item slopes, but it did not converge\"", "t157 추가"),
    ("v2_phase3", "86", "포화 점검 두 판", "reported", f"{H} \"The plan required two saturation checks\"", "t157 추가"),
    ("v2_phase3", "86", "0.1 을 넘으면", "reported", f"{H} \"less than 0.1 above the main values, so the planned sentence\"", "t157: 조건 미발동을 적음"),
    ("v2_phase3", "87-89", "수렴 실패 대체 순서", "reported", "§6.1 \"following the fallback order fixed in the plan\"", "t157 추가"),
    ("v2_phase3", "93", "범주 경계 곡선", "reported", f"그림 3 + {H} \"The 50\\% crossing of the per-item category boundary was undefined\"", "t157: 미정의 수 추가"),
    ("v2_phase3", "98", "H3c 충족", "reported", "§6.1 \"the hypothesis also required a positive F0 coefficient\"", "t157 추가"),
    ("v2_phase3", "103", "모델 간 비교", "reported", f"{H} \"The differences in $w_{{\\mathrm{{F0}}}}$ between models were\"", "t157 추가. turbo−large-v3 구간은 0 을 넘음"),
    ("v2_phase3", "104", "미세조정 연결 가설", "reported", f"{H} \"had a one-sided bootstrap $p$ of \\PqFtLinkP\"", "t157 추가"),
    ("v2_phase3", "110", "babble", "not-run", f"{H} \"an F0 dependence of RQ3 in babble\"", "계획이 하지 않는다고 정함, «Not run» 목록"),
    ("v2_phase3", "111", "wav2vec2", "not-run", f"{H} \"a layer-wise probe of self-supervised models\"", "계획이 하지 않는다고 정함, «Not run» 목록"),
    ("v2_phase3", "114-115", "develop 결과를 보고", "reported", "§6.2 \"after the development items had been scored and before the confirmation items were scored\"", "t157 정정(«before scoring» 이 흐렸음)"),
    ("v2_phase3", "120", "원고용 영어 단락", "partial", "§6.1 \"following the fallback order fixed in the plan\"", "t157: 대체 순서·양의 F0 계수 추가. 20/80 분할·이동 규칙은 없음"),
    ("v2_amend_1", "24", "CPU·MPS", "reported", f"{H} \"the development stimuli were scored on CPU and on the Apple GPU backend\"", "t157 추가(최대값만; 분포는 결과 파일)"),
    ("v2_amend_1", "25", "confirm 은 CPU", "reported", f"{H} \"and the confirmation set was scored on CPU\"", "t157 추가"),
    ("v2_amend_2", "11-15", "넓힌 pitch 범위", "reported", f"{H} \"with the widened pitch range\"", "t157 추가"),
    ("v2_amend_2", "19", "다시 잰 값", "reported", f"{H} \"Re-measuring the \\PqRemN{{}} original tokens\"", "t157 추가"),
    ("v2_amend_2", "27", "겹치는 항목", "reported", f"{H} \"the inserted 20-ms stretches overlapped\"", "t157 추가"),
    ("v2_amend_3", "5", "develop 채점 뒤", "reported", "§6.2 \"after the development items had been scored\"", "t157 정정"),
    ("v2_amend_3", "10", "수렴 실패 시 대체", "reported", "§6.1 \"the planned model also had by-item slopes\"", "t157 추가"),
    ("v2_amend_3", "11", "포화 점검 두 판", "reported", f"{H} \"The plan required two saturation checks\"", "t157 추가"),
    ("v2_amend_3", "11", "모델 간 w_F0 차", "reported", f"{H} \"The differences in $w_{{\\mathrm{{F0}}}}$ between models\"", "t157 추가"),
    ("v2_amend_3", "18", "정의되지 않는", "reported", f"{H} \"was undefined for \\PqBndUndefSmall\"", "t157 추가"),
    ("v2_amend_3", "18", "σ 곡선·교차점", "omitted", "", "결과 파일에 있음(cue_weights.json boundary.minus_item_intercept). 원고는 경계를 보고하지 않는다고 적음. 결론 영향 없음 → 넣지 않음(감독 판단 요청)"),
    ("v2_amend_3", "22", "FLEURS 격음", "n/a", "", "원고가 층×범주 값을 내지 않으므로 «n 만 적는다» 규칙이 걸릴 곳이 없음"),
    ("v2_amend_1", "18", "L_noeot", "n/a", "", "결과 열로 남긴다는 약속(원고 약속 아님). 열은 scores csv 에 있음"),
    ("v2_phase3", "96", "H3a", "reported", "§6.2 \"in every model both cue coefficients were positive with intervals above zero\"", "t157 추가"),
    ("v2_phase3", "97", "H3b", "reported", "§6.2 \"in every model both cue coefficients were positive with intervals above zero\"", "t157 추가"),
    ("v2_phase4", "134", "현금 비용은 0", "reported", "§7.2 \"the laptop runs themselves cost no cloud fees\"", "t157 추가"),
    ("v2_amend_4", "57-60", "지역 표기 없는", "reported", "§7.2 \"the price table we used carries no region label\"", "t157 추가"),
    ("v2_amend_5", "44", "explore_oldlr", "reported", "App. E 그림 11 캡션 \"the dashed curve is a run with the earlier setting\"", "t157 추가"),
    ("v2_amend_3", "19", "항목 절편 분포", "reported", f"{H} \"The median item intercept was\"", "t157 추가(중앙값; 분위는 결과 파일)"),
    ("v2_amend_3", "19", "부호 뒤집힘", "reported", f"{H} \"$L$ changed sign for \\PqFlipLenSmall\"", "t157 추가"),
    ("v2_amend_3", "21", "스피어먼", "reported", f"{H} \"The Spearman correlation of item F0 slopes\" · §6.2 \"(Spearman $\\rho$\"", "t157 추가"),
    ("v2_amend_3", "21", "조건부 규칙", "reported", "§6.2 \"as the amendment specifies, this qualifies the interpretation\" · §8 \"Two pre-specified descriptive checks qualify the weights\"", "t157 추가. 발동 조건 참(large 두 모델 음의 상관)"),
]

rows = []
for g in D["groups"]:
    rows += g["rows"]
used = set()
for r in rows:
    r["after"], r["loc_after"], r["note_after"] = r["verdict"], r["paper_location"], ""
    doc = r["doc"].split("/")[-1].replace(".md", "")
    for i, (fd, fl, sub, va, loc, note) in enumerate(FIX):
        if fd == doc and fl == r["line"] and sub in r["promise"]:
            assert i not in used, (fd, fl, sub)
            used.add(i)
            r["after"], r["loc_after"], r["note_after"] = va, loc or r["paper_location"], note
# 이번 턴 원고 수정으로 문구가 바뀐 위치(초안의 인용 → 지금 원고 문구)
LOCFIX = {
    "Source items are word-initial lenis and aspirated stops after a pause": "Source items are word-initial lenis and aspirated stops and affricates after a pause",
    "Descriptive checks fixed in a plan amendment before scoring": "Descriptive checks fixed in a plan amendment after the development items had been scored",
}
for r in rows:
    for o, n in LOCFIX.items():
        r["loc_after"] = r["loc_after"].replace(o, n)
    # 초안이 «reported» 로 적었지만 원고 위치가 없는 행 = 조건이 발동하지 않았거나 원고 약속이 아닌 절차
    if r["after"] == "reported" and not r["loc_after"].strip():
        r["after"] = "n/a"
        r["note_after"] = (r["note_after"] + " " if r["note_after"] else "") + "t157 재분류: 원고 위치가 없는 reported → n/a(조건 미발동 또는 원고 약속 아님)"
missing = [FIX[i][:3] for i in range(len(FIX)) if i not in used]
assert not missing, missing

ORDER = ["v2_phase2_test", "v2_phase3", "v2_amend_1", "v2_amend_2", "v2_amend_3", "v2_phase4", "v2_amend_4", "v2_amend_5", "prereg_deviations"]
def key(r):
    doc = r["doc"].split("/")[-1].replace(".md", "")
    return (ORDER.index(doc), int(re.match(r"\d+", r["line"]).group()))
rows.sort(key=key)

def esc(x):
    return str(x).replace("|", "\\|").replace("\n", " ")

before = collections.Counter(r["verdict"] for r in rows)
after = collections.Counter(r["after"] for r in rows)
promise = [r for r in rows if r["status"] != "procedure"]
before_p = collections.Counter(r["verdict"] for r in promise)
after_p = collections.Counter(r["after"] for r in promise)
L = ["# V9 사전 지정 분석 전수 대조 (turn 157)", "",
     "- 질문: `prereg/` 8개 문서와 `reports/prereg_deviations.md` 가 «보고한다»고 정한 항목 가운데 원고(`paper/main.tex`·`paper/sec/*.tex`)에 없는 것이 있는가.",
     "- 방법: Workflow(wf_39ef53b4-5ef, 문서 묶음별 에이전트 5명, 읽기 전용)가 항목을 줄 번호와 함께 뽑아 처리 전 원고(1e0e041)와 대조했다. 초안 원본은 `reports/v9_prereg_coverage_draft.json`. 작업 세션이 omitted·partial 행과 결론에 걸리는 행을 원자료로 다시 확인하고, 원고에 넣은 뒤 «처리 뒤» 열을 채웠다(`scripts/v2/v9p_coverage_table.py`).",
     "- 판정은 원고 기준이다. 내부 보고서(`reports/phase*.md`)에만 있으면 omitted 다. 뒤 amend 가 취소한 것은 superseded. `n/a` 는 원고 보고 약속이 아닌 줄(사전등록 문서 자체 안의 기록·근거)이다.",
     "- 지위: confirmatory·secondary·desc 는 약속, procedure 는 절차 서술(원고에 서술되었는지만 봄).",
     "- 원고 위치는 grep 용이다: 절 + 원고 tex 문구 앞 몇 단어(따옴표 안은 tex 원문). «App. H» 는 이번 턴에 만든 부록 `\\section{Other pre-specified analyses}`(`\\label{app:prereg}`, A_appendix.tex).", "",
     "## 집계", "",
     f"- 행 {len(rows)}개(약속 {len(promise)} + 절차 {len(rows) - len(promise)}).", "",
     "| 판정 | 처리 전(전체) | 처리 뒤(전체) | 처리 전(약속만) | 처리 뒤(약속만) |", "|---|---|---|---|---|"]
for v in ["reported", "reported-elsewhere", "partial", "omitted", "not-run", "superseded", "n/a"]:
    L.append(f"| {v} | {before.get(v, 0)} | {after.get(v, 0)} | {before_p.get(v, 0)} | {after_p.get(v, 0)} |")
L += ["", "## 표", "", "| 문서:줄 | 약속(요지) | 지위 | 원고 위치(처리 뒤) | 결과 파일 | 처리 전 | 처리 뒤 | 메모·결론 영향 |", "|---|---|---|---|---|---|---|---|"]
for r in rows:
    doc = r["doc"].split("/")[-1]
    sup = f" (superseded by {r['superseded_by']})" if r["superseded_by"] else ""
    note = (r["note_after"] + " / " if r["note_after"] else "") + r["note"]
    L.append(f"| {doc}:{r['line']} | {esc(r['promise'])}{sup} | {r['status']} | {esc(r['loc_after'])} | {esc(r['result_file'])} | {r['verdict']} | **{r['after']}** | {esc(note)} |")
(ROOT / "reports/v9_prereg_coverage.md").write_text("\n".join(L) + "\n", encoding="utf-8")
print("rows", len(rows), "before", dict(before), "after", dict(after))
print("promise before", dict(before_p), "after", dict(after_p))
