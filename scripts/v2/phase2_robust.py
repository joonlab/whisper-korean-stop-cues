#!/usr/bin/env python3
"""V2 결론 깨뜨려 보기 (turn 107 지시 1·2·3·5). 입력: results/v2/phase2/tokens.csv, synthetic_check.json, 캐시의 정답(어절 분해용).

1 map_fail 분해  → results/v2/phase2/map_fail_breakdown.json
2 측정 편향 시나리오 · 3 오류 토큰 애매성 재검토 → results/v2/phase2/robustness.json
5 지식 상한 분류기 계수 고정 → results/v2/phase2/ceiling_model.json
결과 파일에는 어절 원문을 쓰지 않는다(유형 이름·건수만).
usage: <ROOT>/.venv/bin/python <ROOT>/scripts/v2/phase2_robust.py
"""
import hashlib
import json
import os
import sys
from collections import Counter, defaultdict

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import phase1_lib as P1  # noqa: E402
import phase2_analyze as A  # noqa: E402

ROOT = A.ROOT
OUT = A.OUT
CATS = A.CATS
STOP_JAMO = set("ㄱㄲㅋㄷㄸㅌㅂㅃㅍㅈㅉㅊ")
STOP_CODA = set("ㄱㄲㅋㄳㄺㄷㅅㅆㅈㅊㅌㅎㅂㅍㅄㄼㄿ")
H_LIKE = set("ㅎㄶㅀ")


def refs():
    man = [json.loads(l) for l in open(os.path.join(ROOT, "data", "manifest.jsonl"), encoding="utf-8")]
    out = {d["id"]: d["ref"] for d in man if d["dataset"] == "zeroth" and d["split"] == "dev"}
    for l in open(os.path.join(ROOT, "data", "cache", "v2_phase2", "train_ref.jsonl"), encoding="utf-8"):
        d = json.loads(l)
        out[d["id"]] = d["ref"]
    return out


def a_exclusion(r):
    """제외 규칙 2~5 만(대응 단계 없이) — map_fail 토큰을 다시 살리는 판에서 씀."""
    if r["landmark_fail"]:
        return r["landmark_fail"]
    ja = json.loads(r["jit_a"]) if isinstance(r["jit_a"], str) else r["jit_a"]
    if any(v is None or abs(v - r["vot_landmark_ms"]) > 5 for v in ja):
        return "jitter_unstable"
    b, w0, w1 = A.f(r["burst_a"]), A.f(r["win0"]), A.f(r["win1"])
    if b is not None and (b - w0 < 0.003 or w1 - b < 0.003):
        return "burst_at_edge"
    if r["mfa_stop_ms"] < 20:
        return "short_stop"
    return ""


# ------------------------------------------------------------------ 1. map_fail
def map_fail(rows):
    R = refs()
    byw = defaultdict(list)
    for r in rows:
        if r["word_idx"] not in ("", "None"):
            byw[(r["utt_id"], int(r["word_idx"]))].append(r)
    wt = Counter()
    cause = Counter()
    direction = Counter()
    spell_fail, spell_ok = Counter(), Counter()
    cache_surf = {}
    for (u, wi), tl in byw.items():
        rn = P1.normalize(R[u])
        if u not in cache_surf:
            cache_surf[u] = P1.surface_map(rn)
        sm = cache_surf[u]
        words = rn.split(" ")
        if wi >= len(words):
            continue
        st = sum(len(w) + 1 for w in words[:wi])
        w = words[wi]
        failed = all(r["exclude_reason"] == "map_fail" for r in tl)
        spell = [P1.onset_cat(c) for c in w if P1.is_hangul(c)]
        sp = Counter(s[1] for s in spell if s)
        (spell_fail if failed else spell_ok).update(sp)
        wt["failed" if failed else "ok"] += 1
        if not failed:
            continue
        n_mfa = len(tl)
        surf_known = all(sm[st + q] is not None for q in range(len(w)) if P1.is_hangul(w[q]))
        nonhangul = any(not P1.is_hangul(c) for c in w)
        n_g2p = sum(1 for q in range(len(w)) if sm[st + q] is not None and P1.decompose(sm[st + q])[0] in STOP_JAMO)
        n_sp = sum(1 for c in w if P1.is_hangul(c) and P1.decompose(c)[0] in STOP_JAMO)
        dec = [P1.decompose(c) for c in w if P1.is_hangul(c)]
        has_h = any(d[0] == "ㅎ" or d[2] in H_LIKE for d in dec)
        liaison = any(dec[k][2] in STOP_CODA and dec[k + 1][0] == "ㅇ" for k in range(len(dec) - 1))
        coda_stop = any(d[2] in STOP_CODA for d in dec)
        if nonhangul:
            c = "비한글 포함(숫자·라틴)"
        elif not surf_known:
            c = "g2pk2 표면형 없음(어절 길이·모음 불일치)"
        elif has_h:
            c = "ㅎ 인접(격음화·ㅎ 탈락)"
        elif liaison:
            c = "파열 종성 + 모음 시작 음절(연음)"
        elif coda_stop:
            c = "파열 종성 있음(그 밖)"
        else:
            c = "그 밖"
        cause[c] += n_mfa
        if surf_known and not nonhangul:
            direction["MFA>g2pk2" if n_mfa > n_g2p else ("MFA<g2pk2" if n_mfa < n_g2p else "같음(?)")] += n_mfa
        direction["_spell_vs_mfa:" + ("MFA>철자" if n_mfa > n_sp else ("MFA<철자" if n_mfa < n_sp else "같음"))] += n_mfa
    mf = [r for r in rows if r["exclude_reason"] == "map_fail"]
    ok = [r for r in rows if r["category"] in CATS]
    # 어두 토큰: 첫 음절 철자 계열은 대응 없이도 안다
    R2 = R
    first = {}
    for r in rows:
        if r["position"].startswith("initial") and r["word_idx"] not in ("", "None"):
            w = P1.normalize(R2[r["utt_id"]]).split(" ")[int(r["word_idx"])]
            oc = P1.onset_cat(w[0]) if w and P1.is_hangul(w[0]) else None
            first[r["token_id"]] = oc[1] if oc else "other"
    ap = [r for r in rows if r["position"] == "initial_after_pause"]
    ap_rate = {}
    for c in CATS + ("other",):
        rr = [r for r in ap if first.get(r["token_id"]) == c]
        ap_rate[c] = dict(n=len(rr), n_map_fail=sum(r["exclude_reason"] == "map_fail" for r in rr),
                          share=round(sum(r["exclude_reason"] == "map_fail" for r in rr) / len(rr), 4) if rr else None)
    out = dict(
        n_map_fail_tokens=len(mf), share_of_tokens=round(len(mf) / len(rows), 4),
        words=dict(wt), cause_tokens=dict(cause.most_common()), direction_tokens=dict(direction),
        mfa_category_map_fail={c: sum(r["mfa_category"] == c for r in mf) for c in CATS},
        mfa_category_mapped={c: sum(r["mfa_category"] == c for r in ok) for c in CATS},
        spelling_onset_in_failed_words=dict(spell_fail), spelling_onset_in_ok_words=dict(spell_ok),
        position_map_fail={p: sum(r["position"] == p for r in mf) for p in A.POS},
        after_pause_map_fail_by_first_syllable_spelling=ap_rate,
        cause_rule="어절 단위로 첫 해당: 비한글 → g2pk2 표면형 없음 → ㅎ 인접 → 파열 종성+모음 시작 음절 → 파열 종성 → 그 밖. 건수는 그 어절의 MFA 토큰 수",
    )
    return out, first


# ------------------------------------------------------------------ 2. 측정 편향 시나리오
def e2(rr, vkey, ckey="category"):
    rr = [r for r in rr if r[ckey] in ("lenis", "aspirated") and r["f0_onset_st_z"] is not None and r[vkey] is not None]
    g = A.by_spk(rr)

    def av(ps):
        x = [r for p in ps for r in p]
        return A.auc([r[vkey] for r in x if r[ckey] == "lenis"], [r[vkey] for r in x if r[ckey] == "aspirated"])

    def af(ps):
        x = [r for p in ps for r in p]
        return A.auc([r["f0_onset_st_z"] for r in x if r[ckey] == "lenis"], [r["f0_onset_st_z"] for r in x if r[ckey] == "aspirated"])

    def d(ps):
        a, b = af(ps), av(ps)
        return None if a is None or b is None else a - b
    return dict(n=dict(lenis=sum(r[ckey] == "lenis" for r in rr), aspirated=sum(r[ckey] == "aspirated" for r in rr)),
                n_speakers=len(g), auc_vot=A.cluster_boot(g, av), auc_f0=A.cluster_boot(g, af), auc_f0_minus_vot=A.cluster_boot(g, d),
                median_vot=dict(lenis=float(np.median([r[vkey] for r in rr if r[ckey] == "lenis"])),
                                aspirated=float(np.median([r[vkey] for r in rr if r[ckey] == "aspirated"]))))


def robustness(rows, first):
    syn = json.load(open(os.path.join(OUT, "synthetic_check.json"), encoding="utf-8"))["part3_heldout"]["results"]
    bias_a = {int(k): v["bias_ms"] for k, v in syn["a"]["by_vot"].items()}
    ap = [r for r in rows if r["position"] == "initial_after_pause" and r["exclude_reason"] == "" and r["category"] in CATS]
    res = {}
    res["main_A"] = e2(ap, "vot_landmark_ms")
    sub = [r for r in ap if r["vot_autovot_ms"] is not None and abs(r["vot_autovot_ms"] - r["vot_landmark_ms"]) <= 10]
    res["a_agree_within_10ms"] = dict(e2(sub, "vot_landmark_ms"), share_kept=round(len(sub) / len(ap), 4))
    # 최악 시나리오: 격음만 늘린다(평음은 그대로) — 보정이 아니다
    neg = {k: -v for k, v in bias_a.items() if v < 0}
    max_under = max(neg.values())
    long_mean = -syn["a"]["by_range"]["long_85_115"]["bias_ms"]

    def scen(fn, name, note):
        rr = []
        for r in ap:
            r2 = dict(r)
            if r["category"] == "aspirated":
                r2["_v"] = fn(r["vot_landmark_ms"])
            else:
                r2["_v"] = r["vot_landmark_ms"]
            rr.append(r2)
        res[name] = dict(e2(rr, "_v"), note=note)
    # b1: 측정값을 봉인 격자 VOT 칸에 대응해, 그 칸의 음수 편향만큼 늘림(측정값 ≥ 70 ms 인 격음만)
    def b1(v):
        if v < 70:
            return v
        k = min(bias_a, key=lambda t: abs(t - v))
        return v + max(0.0, -bias_a[k])
    scen(b1, "worst_b1_bin_bias_ge70", "격음 A 값이 70 ms 이상이면 봉인 격자에서 가장 가까운 참값 칸의 음수 편향만큼 더함(평음 그대로)")
    scen(lambda v: v + long_mean if v >= 65 else v, "worst_b2_long_mean_ge65", f"격음 A 값 ≥ 65 ms 에 85–115 구간 평균 과소({long_mean} ms)를 더함")
    scen(lambda v: v + max_under if v >= 45 else v, "worst_b3_max_ge45", f"격음 A 값 ≥ 45 ms 에 봉인 격자 최대 과소({max_under} ms)를 더함 — 가장 센 상한 시나리오")
    # 철자 범주 판 (map_fail 토큰 포함, 어두 첫 음절 철자 계열)
    aps = []
    for r in rows:
        if r["position"] != "initial_after_pause" or r["exclude_reason"] in ("align_fail", "spn"):
            continue
        if r["vot_landmark_ms"] is None:
            continue
        if a_exclusion(r):
            continue
        r2 = dict(r)
        r2["_sp"] = first.get(r["token_id"], "other")
        aps.append(r2)
    res["spelling_category_incl_map_fail"] = dict(e2(aps, "vot_landmark_ms", "_sp"),
                                                  n_map_fail_included=sum(r["exclude_reason"] == "map_fail" for r in aps if r["_sp"] in ("lenis", "aspirated")))
    res["bias_table_used_A_heldout_by_vot"] = bias_a
    return res


# ------------------------------------------------------------------ 3. 오류 토큰
def cv_post(dd, feats):
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    X = np.array([[r[f] for f in feats] for r in dd])
    y = np.array([CATS.index(r["category"]) for r in dd])
    spk = sorted({r["speaker"] for r in dd})
    gid = np.array([spk.index(r["speaker"]) for r in dd])
    post = np.zeros((len(dd), 3))
    for tr, te in GroupKFold(n_splits=5).split(X, y, gid):
        m = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000))
        m.fit(X[tr], y[tr])
        p = np.zeros((len(te), 3))
        p[:, m.classes_] = m.predict_proba(X[te])
        post[te] = p
    return post


def err_tokens(rows):
    data = [r for r in rows if r["exclude_reason"] == "" and r["category"] in CATS and r["f0_onset_st_z"] is not None]
    groups = {"initial_after_pause": [r for r in data if r["position"] == "initial_after_pause"],
              "other": [r for r in data if r["position"] != "initial_after_pause"]}
    for name, feats in (("both", ["vot_landmark_ms", "f0_onset_st_z"]), ("vot", ["vot_landmark_ms"]), ("f0", ["f0_onset_st_z"])):
        for g, dd in groups.items():
            post = cv_post(dd, feats)
            for r, p in zip(dd, post):
                r["_amb_" + name] = float(p[CATS.index(r["category"])])
                r["_pred_" + name] = CATS[int(p.argmax())]
    ev = [r for r in data if r["whisper_correct"] in ("0", "1")]
    err = [r for r in ev if r["whisper_correct"] == "0"]
    ok = [r for r in ev if r["whisper_correct"] == "1"]
    res = dict(n_error=len(err), n_correct=len(ok), error_by_split=dict(Counter(r["split"] for r in err)),
               error_composition={f"{r_c}|{r_p}": n for (r_c, r_p), n in Counter((r["category"], r["position"]) for r in err).items()},
               correct_composition_share={f"{c}|{p}": round(sum(1 for r in ok if r["category"] == c and r["position"] == p) / len(ok), 4)
                                          for c in CATS for p in A.POS})
    for name in ("both", "vot", "f0"):
        k = "_amb_" + name
        res["auc_" + name] = round(A.auc([r[k] for r in err], [r[k] for r in ok]), 4)
    # 한 화자 빼기
    spk = sorted({r["speaker"] for r in err})
    lo = []
    for s in spk:
        e2_ = [r["_amb_both"] for r in err if r["speaker"] != s]
        o2_ = [r["_amb_both"] for r in ok if r["speaker"] != s]
        lo.append((s, round(A.auc(e2_, o2_), 4), len(e2_)))
    res["leave_one_speaker_out"] = dict(n_speakers=len(spk), min=min(x[1] for x in lo), max=max(x[1] for x in lo),
                                        detail=[dict(speaker=s, auc=a, n_error=n) for s, a, n in lo])
    # 위치·범주 짝짓기(층화 AUC) + 층 안 순열
    strata = defaultdict(lambda: ([], []))
    for r in ev:
        strata[(r["category"], r["position"])][0 if r["whisper_correct"] == "0" else 1].append(r["_amb_both"])
    ws, num = 0, 0.0
    st_tab = {}
    for k, (e_, o_) in strata.items():
        if e_ and o_:
            a_ = A.auc(e_, o_)
            num += a_ * len(e_)
            ws += len(e_)
            st_tab[f"{k[0]}|{k[1]}"] = dict(n_error=len(e_), n_correct=len(o_), auc=round(a_, 4))
    strat_auc = num / ws if ws else None
    rng = np.random.default_rng(0)
    cnt, nperm = 0, 10000
    keys = [k for k, (e_, o_) in strata.items() if e_ and o_]
    pools = {k: (np.array(strata[k][0] + strata[k][1]), len(strata[k][0])) for k in keys}
    for _ in range(nperm):
        num_p = 0.0
        for k in keys:
            v, ne = pools[k]
            pv = rng.permutation(v)
            num_p += A.auc(pv[:ne], pv[ne:]) * ne
        if num_p / ws >= strat_auc:
            cnt += 1
    res["matched_position_category"] = dict(stratified_auc=round(strat_auc, 4), perm_p_one_sided=round((cnt + 1) / (nperm + 1), 5),
                                            strata=st_tab, n_error_used=ws,
                                            note="층 = (표면 범주, 위치). 층 안 AUC 를 오류 수로 가중 평균. 순열은 층 안에서 정오 라벨을 섞음(화자는 섞지 않음)")
    # 복원율 기준선
    prior = {}
    for g, dd in groups.items():
        c = Counter(r["category"] for r in dd)
        prior[g] = {k: v / len(dd) for k, v in c.items()}
    gname = lambda r: "initial_after_pause" if r["position"] == "initial_after_pause" else "other"  # noqa: E731
    res["recovery"] = dict(
        classifier_both=round(float(np.mean([r["_pred_both"] == r["category"] for r in err])), 4),
        classifier_vot_only=round(float(np.mean([r["_pred_vot"] == r["category"] for r in err])), 4),
        classifier_f0_only=round(float(np.mean([r["_pred_f0"] == r["category"] for r in err])), 4),
        majority_lenis=round(float(np.mean([r["category"] == "lenis" for r in err])), 4),
        random_by_prior=round(float(np.mean([prior[gname(r)].get(r["category"], 0) for r in err])), 4),
        correct_tokens_accuracy=round(float(np.mean([r["_pred_both"] == r["category"] for r in ok])), 4))
    return res, data


# ------------------------------------------------------------------ 5. 계수 고정
def ceiling_model(rows):
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    data = [r for r in rows if r["exclude_reason"] == "" and r["category"] in CATS and r["f0_onset_st_z"] is not None]
    out = dict(features=["vot_landmark_ms", "f0_onset_st_z"], classes=list(CATS), model="LogisticRegression(C=1.0, max_iter=2000), 다항, sklearn 1.9.1",
               preprocessing="StandardScaler (아래 mean·scale)", groups={})
    for g, pred in (("initial_after_pause", lambda r: r["position"] == "initial_after_pause"), ("other", lambda r: r["position"] != "initial_after_pause")):
        dd = [r for r in data if pred(r)]
        X = np.array([[r["vot_landmark_ms"], r["f0_onset_st_z"]] for r in dd])
        y = np.array([CATS.index(r["category"]) for r in dd])
        sc = StandardScaler().fit(X)
        m = LogisticRegression(C=1.0, max_iter=2000).fit(sc.transform(X), y)
        ids = sorted(r["token_id"] for r in dd)
        out["groups"][g] = dict(n=len(dd), n_by_class={c: int((y == k).sum()) for k, c in enumerate(CATS)},
                                scaler_mean=sc.mean_.round(6).tolist(), scaler_scale=sc.scale_.round(6).tolist(),
                                classes_index=m.classes_.tolist(), coef=m.coef_.round(6).tolist(), intercept=m.intercept_.round(6).tolist(),
                                train_token_ids_sha256=hashlib.sha256("\n".join(ids).encode()).hexdigest(),
                                train_accuracy=round(float((m.predict(sc.transform(X)) == y).mean()), 4))
    out["selection"] = "tokens.csv 에서 exclude_reason 빈칸 · category ∈ {lenis, aspirated, fortis} · f0_onset_st_z 있음, 위치 그룹별"
    out["use"] = "V3 사전등록에 이 파일의 sha256 을 옮기고, test 토큰에 다시 학습하지 않고 그대로 적용한다(reports/phase2_plan.md §11)"
    return out


def main():
    if "--ceiling-only" in sys.argv:   # turn 108(D-V2-8): 넓힌 음소판 토큰으로 계수를 고정할 때
        d = sys.argv[sys.argv.index("--ceiling-only") + 1]
        A.OUT = d
        cm = ceiling_model(A.load())
        cm.update(command=".venv/bin/python scripts/v2/phase2_robust.py --ceiling-only " + os.path.relpath(d, ROOT), git_commit=A.git_head(),
                  tokens_file=os.path.relpath(os.path.join(d, "tokens.csv"), ROOT))
        json.dump(cm, open(os.path.join(d, "ceiling_model.json"), "w"), ensure_ascii=False, indent=1)
        print(json.dumps({g: (v["n"], v["n_by_class"], v["train_accuracy"]) for g, v in cm["groups"].items()}))
        return
    rows = A.load()
    mfb, first = map_fail(rows)
    mfb.update(command=".venv/bin/python scripts/v2/phase2_robust.py", git_commit=A.git_head())
    json.dump(mfb, open(os.path.join(OUT, "map_fail_breakdown.json"), "w"), ensure_ascii=False, indent=1)
    rob = dict(command=".venv/bin/python scripts/v2/phase2_robust.py", git_commit=A.git_head(),
               measurement_bias=robustness(rows, first))
    et, _ = err_tokens(rows)
    rob["error_tokens"] = et
    json.dump(rob, open(os.path.join(OUT, "robustness.json"), "w"), ensure_ascii=False, indent=1, default=float)
    cm = ceiling_model(rows)
    cm.update(command=".venv/bin/python scripts/v2/phase2_robust.py", git_commit=A.git_head())
    json.dump(cm, open(os.path.join(OUT, "ceiling_model.json"), "w"), ensure_ascii=False, indent=1)
    mb = rob["measurement_bias"]
    print(json.dumps({k: dict(auc_vot=v["auc_vot"]["est"], diff=v["auc_f0_minus_vot"]) for k, v in mb.items() if isinstance(v, dict) and "auc_vot" in v}, ensure_ascii=False))
    print(json.dumps({k: et[k] for k in ("n_error", "auc_both", "auc_vot", "auc_f0", "matched_position_category", "recovery")}, ensure_ascii=False)[:1500])
    print(json.dumps({k: mfb[k] for k in ("cause_tokens", "direction_tokens", "after_pause_map_fail_by_first_syllable_spelling", "mfa_category_map_fail", "mfa_category_mapped")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
