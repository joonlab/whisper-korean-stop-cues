#!/usr/bin/env python3
"""V2 test 확증 분석 (prereg/v2_phase2_test.md 가 가리키는 코드, turn 110 에 사전등록 전 커밋).

입력  : <dir>/tokens.csv  (phase2_measure.py --ext --test 출력, 기본 results/v2/phase2/test/)
고정  : results/v2/phase2/cachefix_ext/ceiling_model.json (D-V3-6) (sha256 아래 상수와 다르면 멈춘다). 다시 학습하지 않는다.
출력  : <dir>/analysis.json  (원문 없음, 수치·건수만)

계산
  확신도 = 고정 계수 다항 로지스틱(위치 그룹별, 두 단서 VOT A v2·F0 W1 z)의 정답 범주(category) 사후확률.
  대상 토큰 = exclude_reason 빈칸 · category ∈ {lenis, aspirated, fortis} · f0_onset_st_z 있음 (계수 학습 때와 같은 선택).
  Q5 : 정확도·균형 정확도·범주별 재현율(위치 그룹별·전체), 오류 토큰 복원율 + 기준선 2개(학습 다수 범주, 학습 사전확률 무작위).
  Q4 주 검정 : wl3 clean 오류(whisper_correct=0) 대 정답(=1), (category, position) 층 안 AUC(P(정답 확신도 > 오류), 동점 0.5)를
               오류 수로 가중 평균. 층 안 정오 라벨 순열 10,000회, numpy default_rng(20261126), 단측 p=(#{T*≥T}+1)/(10,001).
               오류·정답이 둘 다 있는 층만. 쓰인 오류 수 < 8 이면 검정하지 않고 기술만(D-V3-4).
  Q4 보조 : wl3t 반복, wl3∪wl3t(어느 하나라도 0 → 0, 둘 다 1 → 1, 한쪽 비면 제외), 층화 안 한 AUC, 화자 층화 순열(화자 안 섞기),
            한 화자 빼기(층화 AUC), 화자 118 뺀 판.
  Q6a : wl3 오류 중 v1_surface_class = acoustic 토큰마다, 같은 층 test 정답 토큰 확신도 분포에서의 중앙 순위 백분위
        (#{정답 < x} + 0.5·#{정답 = x}) / #정답. 그 백분위들의 중앙값 ≤ 0.25 이면 «확인», 아니면 «확인 안 됨». 층에 정답이 없으면 그 토큰 제외.
  기술 : 문헌 재현(phase2_analyze.replication)·두 측정기 일치(phase2_analyze.agreement)를 같은 함수로 test 에 반복.
usage:
  <ROOT>/.venv/bin/python <ROOT>/scripts/v2/phase2_test_analyze.py                 # test (사전등록 커밋 뒤에만)
  <ROOT>/.venv/bin/python <ROOT>/scripts/v2/phase2_test_analyze.py --dry <dir>     # 연기 시험(dev 토큰, test 아님)
"""
import hashlib, json, os, subprocess, sys
from collections import Counter, defaultdict

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import phase2_analyze as A  # noqa: E402

ROOT = A.ROOT
CATS = A.CATS
MODEL = os.path.join(ROOT, "results", "v2", "phase2", "cachefix_ext", "ceiling_model.json")   # D-V3-6(turn 111): 캐시 수정 측정으로 고정한 계수
MODEL_SHA = "1158eb1a866c8a95e78776fe4d88f3b5d366b2af3a7513451b3893eb892a6f3b"
SEED, NPERM, MIN_EVENTS = 20261126, 10000, 8
SPK118 = "zeroth:118"


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def group_of(r):
    return "initial_after_pause" if r["position"] == "initial_after_pause" else "other"


def posteriors(rows, model):
    for r in rows:
        g = model["groups"][group_of(r)]
        x = (np.array([r["vot_landmark_ms"], r["f0_onset_st_z"]]) - np.array(g["scaler_mean"])) / np.array(g["scaler_scale"])
        z = np.array(g["coef"]) @ x + np.array(g["intercept"])
        p = np.exp(z - z.max()); p /= p.sum()
        post = {CATS[c]: float(p[k]) for k, c in enumerate(g["classes_index"])}
        r["_conf"] = post.get(r["category"], 0.0)
        r["_pred"] = max(post, key=post.get)


def strat(ev, key, rng, nperm=NPERM, perm_by="stratum"):
    """ev: 토큰 목록, key: 정오 열(값 0/1). 반환 dict."""
    st = defaultdict(lambda: ([], []))
    for r in ev:
        st[(r["category"], r["position"])][0 if r[key] == 0 else 1].append(r)
    keys = [k for k, (e, o) in st.items() if e and o]
    W = sum(len(st[k][0]) for k in keys)
    out = dict(n_error_total=sum(1 for r in ev if r[key] == 0), n_correct_total=sum(1 for r in ev if r[key] == 1), n_error_used=W,
               strata={f"{k[0]}|{k[1]}": dict(n_error=len(st[k][0]), n_correct=len(st[k][1])) for k in sorted(keys)})
    if W == 0:
        out.update(status="오류 토큰 없음")
        return out
    T = sum(A.auc([r["_conf"] for r in st[k][0]], [r["_conf"] for r in st[k][1]]) * len(st[k][0]) for k in keys) / W
    out["stratified_auc"] = round(T, 4)
    if W < MIN_EVENTS:
        out.update(status=f"기술만(쓰인 오류 {W} < {MIN_EVENTS}, D-V3-4)")
        return out
    cnt = 0
    if perm_by == "stratum":
        pools = [(np.array([r["_conf"] for r in st[k][0] + st[k][1]]), len(st[k][0])) for k in keys]
        for _ in range(nperm):
            s = 0.0
            for v, ne in pools:
                pv = rng.permutation(v)
                s += A.auc(pv[:ne], pv[ne:]) * ne
            cnt += s / W >= T - 1e-12
    else:  # 화자 안에서 정오 라벨 섞기, 통계량은 같은 층화 AUC
        used = [r for k in keys for r in st[k][0] + st[k][1]]
        lab = np.array([r[key] for r in used])
        spk = defaultdict(list)
        for i, r in enumerate(used):
            spk[r["speaker"]].append(i)
        conf = np.array([r["_conf"] for r in used])
        skey = [(r["category"], r["position"]) for r in used]
        midx = [np.array([i for i, kk in enumerate(skey) if kk == k]) for k in keys]
        sidx = [np.array(v) for v in spk.values()]
        for _ in range(nperm):
            l2 = lab.copy()
            for idx in sidx:
                l2[idx] = rng.permutation(lab[idx])
            s, w = 0.0, 0
            for m in midx:
                e = conf[m][l2[m] == 0]
                o = conf[m][l2[m] == 1]
                if len(e) and len(o):
                    s += A.auc(e, o) * len(e)
                    w += len(e)
            cnt += w and s / w >= T - 1e-12
    out.update(status="검정", perm_p_one_sided=round((cnt + 1) / (nperm + 1), 5), nperm=nperm, perm_by=perm_by)
    return out


def q5(data, model, errsets):
    res = {}
    for g in ("initial_after_pause", "other", "all"):
        dd = [r for r in data if g == "all" or group_of(r) == g]
        if not dd:
            continue
        rec = {c: (round(float(np.mean([r["_pred"] == c for r in dd if r["category"] == c])), 4) if any(r["category"] == c for r in dd) else None,
                   sum(1 for r in dd if r["category"] == c)) for c in CATS}
        vals = [v[0] for v in rec.values() if v[0] is not None]
        res[g] = dict(n=len(dd), accuracy=round(float(np.mean([r["_pred"] == r["category"] for r in dd])), 4),
                      balanced_accuracy=round(float(np.mean(vals)), 4), recall={c: dict(recall=v[0], n=v[1]) for c, v in rec.items()})
    prior = {g: {c: n / sum(model["groups"][g]["n_by_class"].values()) for c, n in model["groups"][g]["n_by_class"].items()}
             for g in model["groups"]}
    major = {g: max(prior[g], key=prior[g].get) for g in prior}
    res["recovery"] = {}
    for name, err in errsets.items():
        if not err:
            res["recovery"][name] = dict(n=0)
            continue
        res["recovery"][name] = dict(n=len(err), classifier=round(float(np.mean([r["_pred"] == r["category"] for r in err])), 4),
                                     baseline_majority=round(float(np.mean([r["category"] == major[group_of(r)] for r in err])), 4),
                                     baseline_prior_random=round(float(np.mean([prior[group_of(r)][r["category"]] for r in err])), 4))
    res["baseline_rule"] = "다수 범주 = 계수 학습 자료(n_by_class)의 위치 그룹별 최빈 범주, 사전확률 무작위 = 그 그룹의 학습 범주 비율로 무작위 예측했을 때 기대 적중률"
    return res


def q6a(data):
    ok = defaultdict(list)
    for r in data:
        if r["wc"] == 1:
            ok[(r["category"], r["position"])].append(r["_conf"])
    pcts, skipped = [], 0
    for r in data:
        if r["wc"] == 0 and r["v1_surface_class"] == "acoustic":
            o = np.array(ok.get((r["category"], r["position"]), []))
            if not len(o):
                skipped += 1
                continue
            pcts.append(float(((o < r["_conf"]).sum() + 0.5 * (o == r["_conf"]).sum()) / len(o)))
    if not pcts:
        return dict(n=0, skipped_no_correct_in_stratum=skipped, verdict="토큰 없음")
    med = float(np.median(pcts))
    if len(pcts) < 5:   # turn 111: 최소 토큰 5, 미만이면 판정 없이 기술
        return dict(n=len(pcts), skipped_no_correct_in_stratum=skipped, median_percentile=round(med, 4),
                    percentiles=[round(p, 4) for p in sorted(pcts)], verdict="기술만(토큰 < 5)", rule="토큰 ≥ 5 이고 중앙값 ≤ 0.25 → 확인")
    return dict(n=len(pcts), skipped_no_correct_in_stratum=skipped, median_percentile=round(med, 4),
                percentiles=[round(p, 4) for p in sorted(pcts)], verdict="확인" if med <= 0.25 else "확인 안 됨", rule="중앙값 ≤ 0.25 → 확인")


def main():
    dry = "--dry" in sys.argv
    d = sys.argv[sys.argv.index("--dry") + 1] if dry else os.path.join(ROOT, "results", "v2", "phase2", "test")
    if not dry:
        r_ = subprocess.run(["git", "-C", ROOT, "log", "--format=%H", "--", "prereg/v2_phase2_test.md"], capture_output=True, text=True)
        if not r_.stdout.strip():
            sys.exit("prereg/v2_phase2_test.md 미커밋 — test 분석 금지")
    if sha(MODEL) != MODEL_SHA:
        sys.exit("ceiling_model.json sha256 불일치 — 계수 파일이 바뀌었다")
    model = json.load(open(MODEL, encoding="utf-8"))
    A.OUT = d
    rows = A.load()
    splits = Counter(r["split"] for r in rows)
    if not dry and set(splits) != {"test"}:
        sys.exit(f"test 모드인데 split 이 {dict(splits)}")
    data = [r for r in rows if r["exclude_reason"] == "" and r["category"] in CATS and r["f0_onset_st_z"] is not None
            and r["vot_landmark_ms"] is not None]
    posteriors(data, model)
    for r in data:
        a = r["whisper_correct"]; b = r.get("whisper_correct_wl3t", "")
        r["wc"] = int(a) if a in ("0", "1") else None
        r["wc2"] = int(b) if b in ("0", "1") else None
        r["wcu"] = None if (r["wc"] is None or r["wc2"] is None) else (0 if 0 in (r["wc"], r["wc2"]) else 1)
    rng = np.random.default_rng(SEED)
    ev = [r for r in data if r["wc"] is not None]
    ev2 = [r for r in data if r["wc2"] is not None]
    evu = [r for r in data if r["wcu"] is not None]
    q4 = dict(primary_wl3=strat(ev, "wc", rng))
    q4["wl3t_repeat"] = strat(ev2, "wc2", rng)
    q4["union_wl3_wl3t"] = strat(evu, "wcu", rng)
    e_, o_ = [r["_conf"] for r in ev if r["wc"] == 0], [r["_conf"] for r in ev if r["wc"] == 1]
    q4["unstratified_auc_wl3"] = round(A.auc(e_, o_), 4) if e_ and o_ else None
    q4["speaker_stratified_perm_wl3"] = strat(ev, "wc", rng, nperm=NPERM, perm_by="speaker")
    loso = []
    for s in sorted({r["speaker"] for r in ev if r["wc"] == 0}):
        x = strat([r for r in ev if r["speaker"] != s], "wc", rng, nperm=0)
        loso.append(dict(speaker=s, stratified_auc=x.get("stratified_auc"), n_error_used=x["n_error_used"]))
    q4["leave_one_speaker_out_wl3"] = loso
    q4["without_speaker_118_wl3"] = strat([r for r in ev if r["speaker"] != SPK118], "wc", rng)
    res = dict(command=".venv/bin/python scripts/v2/phase2_test_analyze.py" + (f" --dry {os.path.relpath(d, ROOT)}" if dry else ""),
               git_commit=A.git_head(), mode="dry(dev, 연기 시험 — test 아님)" if dry else "test", splits=dict(splits),
               model_sha256=MODEL_SHA, n_tokens=len(rows), n_used=len(data),
               speaker_118=dict(n_tokens=sum(1 for r in rows if r["speaker"] == SPK118), n_used=sum(1 for r in data if r["speaker"] == SPK118),
                                n_error_wl3=sum(1 for r in ev if r["speaker"] == SPK118 and r["wc"] == 0)),
               q5=q5(data, model, {"wl3": [r for r in ev if r["wc"] == 0], "wl3t": [r for r in ev2 if r["wc2"] == 0]}),
               q4=q4, q6a=q6a(data))
    ag, _ = A.agreement(rows)
    res["descriptive_agreement"] = {k: ag[k] for k in ("n", "mae_ms", "pearson_r")}
    rep = A.replication(rows)
    res["descriptive_replication_final"] = rep.get("final")
    # «재확인» 판정(turn 111): dev+train(캐시 수정 재측정) 의 E1~E4 판정 문자열과 test 의 판정 문자열이 모두 같으면 «같은 판정»
    A.OUT = os.path.join(ROOT, "results", "v2", "phase2", "cachefix_ext")
    ref = A.replication(A.load()).get("final") or {}
    A.OUT = d
    keys_e = [k for k in ("E1", "E2", "E3", "E4") if k in ref]
    res["replication_same_verdict_as_devtrain"] = dict(devtrain=ref, same=all(ref.get(k) == (rep.get("final") or {}).get(k) for k in keys_e),
                                                       rule="E1~E4 판정 문자열이 모두 같으면 «재확인», 하나라도 다르면 «다름»과 그 항목을 쓴다")
    out = os.path.join(d, "analysis.json")
    json.dump(res, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=float)
    print(json.dumps(dict(q4=res["q4"]["primary_wl3"], q6a={k: res["q6a"].get(k) for k in ("n", "median_percentile", "verdict")},
                          rec=res["q5"]["recovery"]), ensure_ascii=False)[:1500])


if __name__ == "__main__":
    main()
