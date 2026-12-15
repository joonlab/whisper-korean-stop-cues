#!/usr/bin/env python3
"""v5_derived.py — 건휘 v5(12-09) 원고의 새 숫자 중 «여러 키의 합·평균·집계»인 값을 원자료에서 다시 계산해
results/v2/stats/v5_derived.json 에 쓴다. 원자료는 읽기만 한다. 새 추정은 없다.

usage: .venv/bin/python scripts/v2/v5_derived.py
근거: 60_건휘수정본/20261209/09Dec2026GH_20261130/CLAUDE_CODE_TASKS_v5.md §2.1

값                        출처
pool_sents·pool_readings  scripts/v2/sentence_overlap.py load_train()+summarize() 를 학습 풀 ID(train_pool_ids.txt)에 적용
rq1_*                     results/v2/phase1/summary.json by_layer.<층>|test.all.<키> 의 num·den 을 네 층 합
dir_*                     results/v2/phase1/confusions.csv 의 test 행, error_class ∈ {series_onset, series_onset+coda}
ft_std_cer_mean           results/v2/finetune/runs/std__10h__s{0,1,2}/metrics.json cer 평균
"""
import csv
import hashlib
import json
import os
import subprocess
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
OUT = os.path.join(ROOT, "results/v2/stats/v5_derived.json")
LAYERS = ["wl3|clean", "wl3|noisy", "wl3t|clean", "wl3t|noisy"]


def P(rel):
    return os.path.join(ROOT, rel)


def sha(rel):
    return hashlib.sha256(open(P(rel), "rb").read()).hexdigest()


def git(*a):
    return subprocess.run(["git", "-C", ROOT] + list(a), capture_output=True, text=True).stdout.strip()


def pool():
    sys.path.insert(0, P("scripts/v2"))
    import sentence_overlap as so  # noqa: E402
    ids = {l.strip() for l in open(P("results/v2/overlap/train_pool_ids.txt"), encoding="utf-8") if l.strip()}
    train = so.load_train()
    rows = [r for r in train if r["id"] in ids]
    sex, _ = so.speaker_sex()
    s = so.summarize(rows, sex)
    sub = json.load(open(P("results/v2/phase5_pilot/subsets.json"), encoding="utf-8"))
    ov = json.load(open(P("results/v2/overlap/sentence_overlap.json"), encoding="utf-8"))
    assert len(rows) == len(ids) == sub["n_pool_utts"] == ov["train_pool"]["n_utt"], (len(rows), len(ids))
    assert s["n_spk"] == sub["n_pool_speakers"], s["n_spk"]
    assert abs(s["hours"] - ov["train_pool"]["hours"]) < 1e-3, s["hours"]
    op = "sentence_overlap.summarize(load_train() rows whose id is in results/v2/overlap/train_pool_ids.txt)"
    return {
        "pool_sents": {"value": s["n_unique_sentences"], "op": op + " -> n_unique_sentences",
                       "orig_source": "data/raw/kresnik__zeroth_korean/data/train-*.parquet + results/v2/overlap/train_pool_ids.txt"},
        "pool_readings": {"value": len(rows) / s["n_unique_sentences"], "op": "n_utt / n_unique_sentences (summarize() rounds the same ratio to 2 decimals: "
                          + str(s["mean_readings_per_sentence"]) + ")", "orig_source": "same as pool_sents"},
    }


def rq1():
    src = "results/v2/phase1/summary.json"
    d = json.load(open(P(src), encoding="utf-8"))["by_layer"]

    def tot(k):
        return (sum(d[f"{l}|test"]["all"][k]["num"] for l in LAYERS), sum(d[f"{l}|test"]["all"][k]["den"] for l in LAYERS))

    out = {}
    for name, k in (("asp", "rate|spelling|aspirated|all"), ("len", "rate|spelling|lenis|all"),
                    ("for", "rate|spelling|fortis|all"), ("forsurf", "rate|surface|fortis|all")):
        n, m = tot(k)
        keys = [f"by_layer.{l}|test.all.{k}" for l in LAYERS]
        out[f"rq1_{name}_n"] = {"value": n, "op": "sum of num over 4 test layers", "orig_source": src, "orig_keys": keys}
        out[f"rq1_{name}_opp"] = {"value": m, "op": "sum of den over 4 test layers", "orig_source": src, "orig_keys": keys}
        out[f"rq1_{name}_rate"] = {"value": n / m, "op": "pooled num / pooled den", "orig_source": src, "orig_keys": keys}
    out["rq1_for_surf_ratio"] = {"value": out["rq1_forsurf_opp"]["value"] / out["rq1_for_opp"]["value"],
                                 "op": "surface fortis opportunities / spelled fortis opportunities (4 test layers pooled)", "orig_source": src}
    for pos in ("initial", "medial"):
        ks = [f"rate|spelling|{c}|{pos}" for c in ("lenis", "aspirated", "fortis")]
        n = sum(tot(k)[0] for k in ks)
        m = sum(tot(k)[1] for k in ks)
        out[f"rq1_{pos}_n"] = {"value": n, "op": f"sum over 3 categories x 4 test layers of rate|spelling|<cat>|{pos} num", "orig_source": src}
        out[f"rq1_{pos}_opp"] = {"value": m, "op": f"same, den", "orig_source": src}
        out[f"rq1_{pos}_rate"] = {"value": n / m, "op": "pooled num / pooled den", "orig_source": src}
    ri, rm = out["rq1_initial_rate"]["value"], out["rq1_medial_rate"]["value"]
    assert round(100 * ri, 2) == round(100 * rm, 2), (ri, rm)  # 원고 «0.21% each»
    out["rq1_pos_rate_each"] = {"value": ri, "op": "word-initial pooled rate; word-medial rate rounds to the same 2 decimals in % (asserted): "
                                f"{100 * ri:.4f}% vs {100 * rm:.4f}%", "orig_source": src}
    tot_n = sum(d[f"{l}|test"]["all"]["series_per_opp_spelling"]["num"] for l in LAYERS)
    assert tot_n == out["rq1_initial_n"]["value"] + out["rq1_medial_n"]["value"] == 157, tot_n
    # 층마다 격음 비율 > 평음 비율 (원고 «the aspirated rate was higher in every layer»)
    every = all(d[f"{l}|test"]["all"]["rate|spelling|aspirated|all"]["est"] > d[f"{l}|test"]["all"]["rate|spelling|lenis|all"]["est"] for l in LAYERS)
    out["rq1_asp_gt_len_every_layer"] = {"value": every, "op": "per test layer: aspirated spelling rate > lenis spelling rate", "orig_source": src}
    return out


def direction():
    src = "results/v2/phase1/confusions.csv"
    rows = [r for r in csv.DictReader(open(P(src), encoding="utf-8"))
            if r["split"] == "test" and r["error_class"] in ("series_onset", "series_onset+coda") and r["layer"] in LAYERS]
    assert len(rows) == 157, len(rows)
    lab = "test rows with error_class in {series_onset, series_onset+coda} (157)"
    return {
        "dir_total": {"value": len(rows), "op": "count of " + lab, "orig_source": src},
        "dir_to_lenis": {"value": sum(r["hyp_category"] == "lenis" for r in rows), "op": "hyp_category == lenis among " + lab, "orig_source": src},
        "dir_asp_to_lenis": {"value": sum(r["ref_category"] == "aspirated" and r["hyp_category"] == "lenis" for r in rows),
                             "op": "ref_category == aspirated and hyp_category == lenis among " + lab, "orig_source": src},
        "dir_for_to_lenis": {"value": sum(r["ref_category"] == "fortis" and r["hyp_category"] == "lenis" for r in rows),
                             "op": "ref_category == fortis and hyp_category == lenis among " + lab, "orig_source": src},
    }


def ft():
    fs = [f"results/v2/finetune/runs/std__10h__s{i}/metrics.json" for i in range(3)]
    v = [json.load(open(P(f), encoding="utf-8"))["cer"] for f in fs]
    return {"ft_std_cer_mean": {"value": sum(v) / len(v), "op": "mean of cer over 3 seeds", "orig_source": fs}}


def main():
    inputs = ["results/v2/phase1/summary.json", "results/v2/phase1/confusions.csv", "results/v2/overlap/train_pool_ids.txt",
              "results/v2/phase5_pilot/subsets.json", "results/v2/overlap/sentence_overlap.json"] + \
             [f"results/v2/finetune/runs/std__10h__s{i}/metrics.json" for i in range(3)]
    out = {
        "command": ".venv/bin/python scripts/v2/v5_derived.py",
        "git_commit": git("rev-parse", "HEAD"),
        "analysis_status": "reexpression",
        "created_by": "scripts/v2/v5_derived.py",
        "note": "건휘 v5 원고의 새 숫자 중 합·평균·집계인 값. 원자료 읽기만, 새 추정 없음. 방향 집계(dir_*)는 개정 중 사후 계산.",
        "inputs_sha256": {k: sha(k) for k in inputs},
    }
    out.update(pool())
    out.update(rq1())
    out.update(direction())
    out.update(ft())
    json.dump(out, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    for k, v in out.items():
        if isinstance(v, dict) and "value" in v:
            print(f"{k:28s} {v['value']}")


if __name__ == "__main__":
    main()
