"""V1 사후 분석(turn 103, test 를 본 뒤 — phase1.md «사후 변경» 절) → summary.json 의 `post_hoc_turn103` 키.

1. D-V1-6 종성 세 칸: coda_diff = coda_sub(양쪽 종성 있고 대표음 다름) + coda_add(가설에만) + coda_drop(정답에만).
2. D-V1-7 RQ2 사전 지정 비교 하나: C2 g38f, test 4층 합친 C0 계열 혼동 인스턴스, 정답 어절 Kiwi 실단어(b) vs 비단어(a) 고침 비율 차이(b − a).
   군집(Zeroth 화자·FLEURS 발화) 부트스트랩 B=10,000. 같은 발화가 4층에 나오므로 군집이 층을 묶는다.
3. 화자 하나 빼기(LOSO): test 층마다 Zeroth 화자 1명씩 빼고 두 데이터셋 합친 비중·CI 와 Zeroth 만의 비중. W1(CI 상한 < 2%)이 바뀌나.
4. 분자 민감도: series_onset 만(종성까지 바뀐 series_onset+coda 제외).
입력: results/v2/phase1/confusions.csv(본 계산 출력), manifest, stt hyp, results/runs C2 g38f.
재현: .venv/bin/python -W ignore scripts/v2/phase1_posthoc.py
"""
import csv
import json
import os
import sys
from collections import Counter, defaultdict

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import phase1_lib as L  # noqa: E402
import phase1_run as RUN  # noqa: E402

ROOT = L.ROOT
OUT = RUN.OUT
SER = ("series_onset", "series_onset+coda")


def main():
    man, _sex = RUN.load_meta()
    per = defaultdict(Counter)  # (layer, split, uid) → Counter
    for r in csv.DictReader(open(os.path.join(OUT, "confusions.csv"), encoding="utf-8")):
        k = (r["layer"], r["split"], r["utt_id"])
        c = per[k]
        c["D1"] += 1
        ec = r["error_class"]
        if ec in SER:
            c["ser"] += 1
        if ec == "series_onset":
            c["ser_onset_only"] += 1
        if ec == "coda_diff":
            rc, hc = L.decompose(r["ref_syllable"])[2], L.decompose(r["hyp_syllable"])[2]
            c["coda_sub" if rc and hc else ("coda_add" if hc else "coda_drop")] += 1
            c["coda_diff"] += 1
    layers = [f"{e}|{n}" for e, n in RUN.LAYERS]
    ref_n = {u: L.normalize(d["ref"]) for u, d in man.items()}
    coda_opp = {u: sum(1 for ch in t if L.is_hangul(ch) and L.decompose(ch)[2]) for u, t in ref_n.items()}

    def recs(lay, split, drop=None, only=None):
        out = []
        for u, d in man.items():
            if d["split"] != split:
                continue
            if drop is not None and str(d["speaker"]) == drop:
                continue
            if only and d["dataset"] != only:
                continue
            c = Counter(per.get((lay, split, u), Counter()))
            c["N"] = len(ref_n[u])
            c["opp_coda"] = coda_opp[u]
            c["D1"] += 0
            out.append((RUN.cluster_of(d), d["dataset"], c))
        return out

    pairs = {"coda_sub_share": ("coda_sub", "D1"), "coda_add_share": ("coda_add", "D1"), "coda_drop_share": ("coda_drop", "D1"),
             "coda_sub_per_coda_opp": ("coda_sub", "opp_coda"), "series_onset_only_share": ("ser_onset_only", "D1"),
             "share_of_char_errors": ("ser", "D1")}
    res = {"coda_split": {}, "series_onset_only": {}, "loso_zeroth_speaker": {}, "rq2_b_vs_a": None}
    for split in ("dev", "test"):
        for lay in layers:
            b = RUN.boot(recs(lay, split), None, pairs)
            tot = Counter()
            for _c, _d, rc in recs(lay, split):
                tot.update(rc)
            assert tot["coda_sub"] + tot["coda_add"] + tot["coda_drop"] == tot["coda_diff"]
            res["coda_split"][f"{lay}|{split}"] = {"coda_diff": tot["coda_diff"], "coda_sub": tot["coda_sub"], "coda_add": tot["coda_add"],
                                                  "coda_drop": tot["coda_drop"],
                                                  **{k: b[k] for k in ("coda_sub_share", "coda_add_share", "coda_drop_share", "coda_sub_per_coda_opp")}}
            res["series_onset_only"][f"{lay}|{split}"] = {"series_onset_only": b["series_onset_only_share"],
                                                         "primary_check": b["share_of_char_errors"]}
    # LOSO (test)
    spk = sorted({str(d["speaker"]) for d in man.values() if d["dataset"] == "zeroth" and d["split"] == "test"})
    for lay in layers:
        rows = {}
        for s in [None] + spk:
            allr = RUN.boot(recs(lay, "test", drop=s), None, {"share": ("ser", "D1")})["share"]
            zr = RUN.boot(recs(lay, "test", drop=s, only="zeroth"), None, {"share": ("ser", "D1")})["share"]
            rows["none" if s is None else s] = {"combined": allr, "zeroth_only": zr, "W1_hi_below_2pct": allr["hi"] < 0.02}
        ests = [v["combined"]["est"] for k, v in rows.items() if k != "none"]
        zes = [v["zeroth_only"]["est"] for k, v in rows.items() if k != "none"]
        res["loso_zeroth_speaker"][lay] = {"rows": rows, "combined_range": [min(ests), max(ests)], "zeroth_only_range": [min(zes), max(zes)],
                                           "max_hi": max(v["combined"]["hi"] for v in rows.values()),
                                           "W1_changes": any(not v["W1_hi_below_2pct"] for v in rows.values())}
    # D-V1-7
    typer, mfa = RUN.Typer(), L.load_mfa_dict()
    inst = []
    for eng, noise in RUN.LAYERS:
        lay = f"{eng}|{noise}"
        hyp = {d["id"]: d["hyp"] for d in RUN.jl(os.path.join(ROOT, "stt", eng, noise, "hyp.jsonl"))}
        c2 = {d["id"]: d["out"] for d in RUN.jl(os.path.join(ROOT, "results", "runs", f"C2_llm_all__{eng}__{noise}__g38f.jsonl"))}
        uids = sorted({u for (l_, s_, u), c in per.items() if l_ == lay and s_ == "test" and c["ser"]})
        for u in uids:
            rn, hn = ref_n[u], L.normalize(hyp[u])
            _rec, _rows, series, _cls, _et = RUN.analyze_utt(rn, hn, RUN.load_conventions(), typer, mfa, want_rows=False)
            st, _mk = RUN.states_E(rn, L.normalize(c2[u]))
            for s in series:
                inst.append({"layer": lay, "cluster": RUN.cluster_of(man[u]), "dataset": man[u]["dataset"], "kiwi": s["kiwi"],
                             "fixed": st.get(s["i"]) is None})
    n_by = Counter(x["kiwi"] for x in inst)
    fx_by = Counter(x["kiwi"] for x in inst if x["fixed"])
    # 군집 부트스트랩: 군집별 (a 고침, a 수, b 고침, b 수)
    cl = defaultdict(lambda: np.zeros(4))
    for x in inst:
        v = cl[(x["dataset"], x["cluster"])]
        if x["kiwi"] == "a_nonword":
            v[0] += x["fixed"]
            v[1] += 1
        elif x["kiwi"] == "b_realword":
            v[2] += x["fixed"]
            v[3] += 1
    rng = np.random.default_rng(0)
    bs = np.zeros((RUN.B, 4))
    for ds in ("zeroth", "fleurs"):
        M = np.array([v for (d, _c), v in cl.items() if d == ds])
        if len(M):
            W = rng.multinomial(len(M), np.full(len(M), 1 / len(M)), size=RUN.B)
            bs += W @ M
    tot = sum(cl.values())
    with np.errstate(invalid="ignore", divide="ignore"):
        diff = bs[:, 2] / bs[:, 3] - bs[:, 0] / bs[:, 1]
    diff = diff[np.isfinite(diff)]
    res["rq2_b_vs_a"] = {
        "design": "사전 지정 비교 하나(D-V1-7, 사후 분석): C2 g38f · test 4층 합친 C0 계열 혼동 인스턴스 · 정답 어절 Kiwi b vs a 고침 비율",
        "n_instances": len(inst), "n_by_kiwi": dict(n_by), "fixed_by_kiwi": dict(fx_by),
        "rate_a": tot[0] / tot[1] if tot[1] else None, "rate_b": tot[2] / tot[3] if tot[3] else None,
        "diff_b_minus_a": (tot[2] / tot[3] - tot[0] / tot[1]) if tot[1] and tot[3] else None,
        "ci95": [float(np.percentile(diff, 2.5)), float(np.percentile(diff, 97.5))] if len(diff) else None,
        "n_clusters": len(cl), "n_boot_valid": int(len(diff)),
        "note": "같은 발화·혼동이 4층에 걸쳐 여러 번 나올 수 있어 군집이 층을 묶는다."}
    res["command"] = ("./.venv/bin/python -W ignore "
                      "scripts/v2/phase1_posthoc.py")
    res["git_commit"] = RUN.git_head()
    res["status"] = "사후 분석(test 를 본 뒤, turn 103). 주 판정(W1~W6)에는 쓰지 않는다."
    p = os.path.join(OUT, "summary.json")
    S = json.load(open(p, encoding="utf-8"))
    S["post_hoc_turn103"] = res
    json.dump(S, open(p, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(json.dumps({"rq2": {k: res["rq2_b_vs_a"][k] for k in ("n_by_kiwi", "fixed_by_kiwi", "rate_a", "rate_b", "diff_b_minus_a", "ci95")},
                      "loso": {k: (v["combined_range"], v["zeroth_only_range"], v["max_hi"], v["W1_changes"]) for k, v in res["loso_zeroth_speaker"].items()},
                      "coda": {k: (v["coda_diff"], v["coda_sub"], v["coda_add"], v["coda_drop"]) for k, v in res["coda_split"].items()}},
                     ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
