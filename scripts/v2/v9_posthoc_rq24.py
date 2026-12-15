#!/usr/bin/env python3
"""V9 사후 분석 A3·A4 (reports/v9_posthoc_plan.md, 계획 커밋 caea4a2). 지위 post_hoc(A3 는 재표현).

A3 → results/v2/stats/v9_posthoc_rq2.json : full correction 이 새로 만든 계열 혼동·순변화(4층 합), Kiwi 분류 내역.
A4 → results/v2/stats/v9_posthoc_rq4.json : 10h 두 팔(aux·f0 vs std)의 test 전사가 다른 발화 비율(시드·층별),
      같은 조건 시드끼리의 기준 비율. 덧붙여 prereg/v2_phase4.md §6.3(96–98행) 이 정한 시드별 상대 감소(기존 seed_rates 재표현).
usage: <ROOT>/.venv/bin/python <ROOT>/scripts/v2/v9_posthoc_rq24.py
"""
import itertools
import json
import os
import subprocess
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))
from textnorm import normalize  # noqa: E402

PLAN_COMMIT = "caea4a2"
LAYERS = ("wl3|clean", "wl3|noisy", "wl3t|clean", "wl3t|noisy")
HYP = os.path.join(ROOT, "results/v2/finetune/test/hyp")


def git_head():
    return subprocess.run(["git", "-C", ROOT, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()


def a3():
    d = json.load(open(os.path.join(ROOT, "results/v2/stats/rq1_rq2_cluster_ci.json"), encoding="utf-8"))["rq2_series"]
    out = {}
    for llm in ("g38f", "g35fl"):
        rows = {ly: d[f"{ly}|C2|{llm}"] for ly in LAYERS}
        c0 = sum(r["series_C0"] for r in rows.values())
        fixed = sum(r["fixed"] for r in rows.values())
        new = sum(r["new"] for r in rows.values())
        out[llm] = dict(series_C0=c0, fixed=fixed, new=new, net_change=new - fixed,
                        by_layer={ly: dict(series_C0=r["series_C0"], fixed=r["fixed"], new=r["new"],
                                           net_new_minus_fixed_per_opp=r["net_new_minus_fixed_per_opp"]) for ly, r in rows.items()})
    s = json.load(open(os.path.join(ROOT, "results/v2/phase1/summary.json"), encoding="utf-8"))["post_hoc_turn103"]["rq2_b_vs_a"]
    assert sum(s["n_by_kiwi"].values()) == out["g38f"]["series_C0"]
    out["kiwi_g38f"] = dict(n_by_class=s["n_by_kiwi"], fixed_by_class=s["fixed_by_kiwi"],
                           unclassified_as_word_or_nonword=s["n_by_kiwi"]["e_num_prop"] + s["n_by_kiwi"]["c_particle"],
                           fixed_num_prop=s["fixed_by_kiwi"].get("e_num_prop", 0), fixed_particle=s["fixed_by_kiwi"].get("c_particle", 0))
    return out


def load(cond, seed, layer):
    p = os.path.join(HYP, f"{cond}__10h__s{seed}__{layer}.jsonl")
    rows = [json.loads(x) for x in open(p, encoding="utf-8")]
    assert len(rows) == 839 and all(r["status"] == "ok" for r in rows), p
    return {r["id"]: normalize(r["hyp"]) for r in rows}


def differ(a, b):
    assert a.keys() == b.keys()
    return sum(a[k] != b[k] for k in a), len(a)


def a4():
    h = {(c, s, ly): load(c, s, ly) for c in ("std", "aux", "f0") for s in (0, 1, 2) for ly in ("clean", "noisy")}
    out = {}
    for arm in ("aux", "f0"):
        per = {}
        for s in (0, 1, 2):
            per[f"s{s}"] = {}
            tot = [0, 0]
            for ly in ("clean", "noisy"):
                n, d = differ(h[(arm, s, ly)], h[("std", s, ly)])
                per[f"s{s}"][ly] = round(n / d, 4)
                tot[0] += n
                tot[1] += d
            per[f"s{s}"]["pooled"] = round(tot[0] / tot[1], 4)
        out[f"{arm}_vs_std"] = dict(by_seed=per, mean_pooled=round(sum(per[f"s{s}"]["pooled"] for s in (0, 1, 2)) / 3, 4))
    base = {}
    for c in ("std", "aux", "f0"):
        vals = []
        for s1, s2 in itertools.combinations((0, 1, 2), 2):
            n = d = 0
            for ly in ("clean", "noisy"):
                a, b = differ(h[(c, s1, ly)], h[(c, s2, ly)])
                n += a
                d += b
            vals.append(round(n / d, 4))
        base[c] = dict(pairs=vals, mean=round(sum(vals) / 3, 4))
    out["same_condition_seed_pairs"] = base
    return out


def seedwise():
    c = json.load(open(os.path.join(ROOT, "results/v2/stats/rq4_summary.json"), encoding="utf-8"))["confirmatory"]
    out = {}
    for k in ("K1s", "K1c", "K2s", "K2c", "K3s", "K3c"):
        A, Bv = c[k]["seed_rates_A"], c[k]["seed_rates_B"]
        rel = [(a - b) / a for a, b in zip(A, Bv, strict=True)]
        out[k] = dict(seed_rel_reduction=[round(x, 5) for x in rel], min=round(min(rel), 5), max=round(max(rel), 5),
                      crosses_zero=bool(min(rel) < 0 < max(rel)))
    return out


def design():
    """T-2(검수 지적): 10h 학습이 실제로 본 발화 수. 설정값·진행 기록의 재표현."""
    runs = os.path.join(ROOT, "results/v2/finetune/runs")
    cfgs = {}
    for c in ("std", "aux", "f0", "aux_shuf"):
        for s in (0, 1, 2):
            p = os.path.join(runs, f"{c}__10h__s{s}", "config_used.json")
            if os.path.isfile(p):
                cfgs[f"{c}__10h__s{s}"] = json.load(open(p, encoding="utf-8"))
    n = {v["n_train_utts"] for v in cfgs.values()}
    eb = {v["rq4_train_config"]["eff_batch"] for v in cfgs.values()}
    ms = {v["rq4_train_config"]["max_steps"] for v in cfgs.values()}
    assert len(n) == len(eb) == len(ms) == 1, (n, eb, ms)
    n, eb, ms = n.pop(), eb.pop(), ms.pop()
    prog = json.load(open(os.path.join(ROOT, "results/v2/finetune/progress_v2.json"), encoding="utf-8"))
    sel = sorted({prog["runs"][k]["selected_step"] for k in cfgs})  # 확증 10h 실행만(파일럿 제외)
    assert sel == [100], sel
    return dict(n_runs_checked=len(cfgs), n_train_utts_10h=n, eff_batch=eb, max_steps=ms, selected_step=sel[0],
                utts_seen_at_selected=eb * sel[0], share_seen_at_selected=round(eb * sel[0] / n, 4),
                utts_seen_at_max=eb * ms, share_seen_at_max=round(eb * ms / n, 4))


def main():
    meta = dict(git_commit=git_head(), analysis_status="post_hoc", plan="reports/v9_posthoc_plan.md", plan_commit=PLAN_COMMIT)
    r2 = dict(meta, command=".venv/bin/python scripts/v2/v9_posthoc_rq24.py", analysis="A3", note="재표현: 새 추정 없음", A3=a3())
    json.dump(r2, open(os.path.join(ROOT, "results/v2/stats/v9_posthoc_rq2.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    r4 = dict(meta, command=".venv/bin/python scripts/v2/v9_posthoc_rq24.py", analysis="A4", A4=a4(),
              training_exposure_desc=design(),
              seedwise_prereg_6_3=dict(status="desc (prereg/v2_phase4.md §6.3 reporting; re-expression of seed_rates_A/B)",
                                       contrasts=seedwise()))
    json.dump(r4, open(os.path.join(ROOT, "results/v2/stats/v9_posthoc_rq4.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(json.dumps(r2["A3"]["g38f"] | {"by_layer": "…"}, ensure_ascii=False))
    print(json.dumps(r2["A3"]["g35fl"] | {"by_layer": "…"}, ensure_ascii=False))
    print(json.dumps(r2["A3"]["kiwi_g38f"], ensure_ascii=False))
    print(json.dumps(r4["A4"], ensure_ascii=False))
    print(json.dumps(r4["seedwise_prereg_6_3"]["contrasts"], ensure_ascii=False))


if __name__ == "__main__":
    main()
