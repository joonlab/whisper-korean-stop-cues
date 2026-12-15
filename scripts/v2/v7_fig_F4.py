#!/usr/bin/env python3
"""F4 데이터 크기별 개선폭 대 비용(RQ4). 왼쪽: 1 h → 10 h 표적 오류율 M_s(계열 혼동 ÷ 철자판 기회, clean+noisy) 기울기,
시드 점 3개 + 시드 평균 선, zero-shot 수평선. 오른쪽: 학습 MPS 시간(실행당 평균) 대 같은 크기 표준 FT 대비 M_s 상대 감소.
출처: results/v2/finetune/runs/<cond>__<size>__s<k>/metrics.json(confusion_rate) · stats/rq4_confirm.json descriptive_rates
(시드 평균 대조 assert) · cost_table.csv(gpu_hours).
레퍼런스: ref/viz_ref_20261127/03_확장실험/A_기사밖차트/04_slope — 두 시점을 선으로 잇고 끝에 직접 라벨. 크기가 두 수준(1 h·10 h)
뿐이라 선은 «사이 값»이 아니라 두 점의 짝을 보이는 것이다(캡션에 적는다)."""
import csv, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import v7_figstyle as S
import matplotlib.pyplot as plt
import numpy as np

FT = os.path.join(S.ROOT, "results/v2/finetune")
rc = json.load(open(os.path.join(FT, "stats/rq4_confirm.json"), encoding="utf-8"))["descriptive_rates"]
ct = {(r["condition"], r["size"]): r for r in csv.DictReader(open(os.path.join(FT, "cost_table.csv"), encoding="utf-8"))}
CONDS = [("std", "standard FT", S.OI["blue"], "o"), ("aux", "+ category head", S.OI["orange"], "s"),
         ("f0", "+ F0 adapter", S.OI["vermillion"], "^"), ("aux_shuf", "+ shuffled head", S.OI["green"], "D")]
SIZES = ["1h", "10h"]
seed = {}
for c, *_ in CONDS:
    for z in SIZES:
        v = []
        for k in range(3):
            m = json.load(open(os.path.join(FT, "runs", f"{c}__{z}__s{k}", "metrics.json"), encoding="utf-8"))
            assert m["strata"] == "clean+noisy"
            v.append(100 * m["confusion_rate"])
        seed[(c, z)] = v
        ref = 100 * rc[f"{c}|{z}|clean+noisy|s"]["rate"]
        assert abs(np.mean(v) - ref) < 1e-9, (c, z, np.mean(v), ref)
zs = 100 * rc["zeroshot|0h|clean+noisy|s"]["rate"]
S.style()
fig, (a, b) = plt.subplots(1, 2, figsize=(S.DOUBLE, 2.4), layout="constrained")
xs = {"1h": 0, "10h": 1}
for i, (c, lab, col, mk) in enumerate(CONDS):
    off = (i - 1.5) * 0.04
    means = [np.mean(seed[(c, z)]) for z in SIZES]
    a.plot([xs[z] + off for z in SIZES], means, color=col, lw=1.3, marker=mk, ms=4.5, label=lab)
    for z in SIZES:
        a.scatter([xs[z] + off] * 3, seed[(c, z)], color=col, s=7, alpha=0.55, lw=0, marker=mk)
    S.describe(f"F4 {c} seeds 1h+10h (%)", seed[(c, "1h")] + seed[(c, "10h")])
a.axhline(zs, color="black", ls="--", lw=0.8)
a.text(1.12, zs + 0.004, f"zero-shot {zs:.3f}%", va="bottom", fontsize=7)
a.set_xticks([0, 1], ["1 h", "10 h"]); a.set_xlim(-0.25, 1.4)
a.set_ylabel("Series confusions per opportunity (%)")
a.set_title("(a) Two training sizes (1 h, 10 h only)", loc="left")
a.grid(axis="y", color="#eeeeee", lw=0.5); a.set_axisbelow(True)
pts = []
for c, lab, col, mk in CONDS:
    for z in SIZES:
        g = float(ct[(c, z)]["gpu_hours"])
        rel = 100 * (1 - np.mean(seed[(c, z)]) / np.mean(seed[("std", z)]))
        b.scatter(g, rel, color=col, marker=mk, s=26, facecolor=col if z == "10h" else "white", lw=1, zorder=3)
        pts.append((c, z, g, rel))
b.axhline(0, color="black", lw=0.6)
b.set_xlim(0, 1.0)
b.set_xlabel("Training time per run (MPS GPU hours)")
b.set_ylabel("Reduction vs standard FT (%)")
b.set_title("(b) Gain vs cost; hollow = 1 h, filled = 10 h", loc="left")
b.grid(color="#eeeeee", lw=0.5); b.set_axisbelow(True)
fig.legend(*a.get_legend_handles_labels(), loc="outside lower center", ncol=4, fontsize=7)
for p in pts:
    print("  ", p)
f10 = [p for p in pts if p[0] == "f0" and p[1] == "10h"][0]
assert all(np.mean(seed[(c, "10h")]) < np.mean(seed[(c, "1h")]) for c, *_ in CONDS)
assert all(p[3] <= 1e-12 for p in pts) and all(np.mean(v) > zs for v in seed.values())
gh = [p[2] for p in pts]
print(f"  학습 시간 범위 {min(gh):.2f}–{max(gh):.2f} MPS h")
print(f"캡션 후보: More data lowered series confusions from 1 h to 10 h in every condition (two sizes only; three seeds each), "
      f"but no knowledge condition fell below standard fine-tuning at either size, and all fine-tuned models stayed above the "
      f"zero-shot rate ({zs:.3f}%); the F0 adapter was {abs(f10[3]):.1f}% worse than standard FT at 10 h. Training time per run was similar across conditions "
      f"({min(gh):.2f}–{max(gh):.2f} MPS GPU hours).")
S.save(fig, "v7_F4_size_gain_cost")
