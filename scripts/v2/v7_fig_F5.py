#!/usr/bin/env python3
"""F5 비용–CER 파레토(옛 텍스트 교정 조건 전부, test). 출처 results/v2/stats/old_h_pareto.json(metrics↔cost_total 56/56 일치).
층 4개 × (왼쪽 «$0» 띠 + 오른쪽 로그 비용축). 비용 0 은 로그축에 찍을 수 없어 같은 y 를 쓰는 좁은 띠에 둔다:
끊은 축(로그축 안에 0 을 임의 위치로)은 0 과 최솟값 사이 거리를 실제처럼 읽게 해 오독이 더 크다고 판단했다.
C5·C6 은 Gemini 만 비용(빈 점) → 총비용(찬 점) 선분: Jev 판정 비용이 점을 얼마나 오른쪽으로 미는지가 요점((a)(b)(c)).
레퍼런스: ref/viz_ref_20261127/02_재현/05_dumbbell(가로 선분, 빈 점 = 앞 값·찬 점 = 뒤 값). 오라클 C7 은 회색 ×(배포 불가).
비지배 전선: old_h_pareto.json nondominated_deployable.total_usd_per_1000 의 0 보다 큰 비용 점을 계단선으로."""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import v7_figstyle as S
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

h = json.load(open(os.path.join(S.ROOT, "results/v2/stats/old_h_pareto.json"), encoding="utf-8"))
P = h["points"]
LAYERS = [("wl3_clean", "large-v3, clean"), ("wl3_noisy", "large-v3, babble"), ("wl3t_clean", "turbo, clean"), ("wl3t_noisy", "turbo, babble")]
CC = {"C2_llm_all": ("full correction", S.OI["blue"]), "C3_route_random": ("random routing", S.OI["skyblue"]),
      "C4_route_logprob": ("log-prob router", S.OI["green"]), "C5_route_jev": ("judge router", S.OI["orange"]),
      "C6_route_ling_jev": ("rules + judge router", S.OI["vermillion"]), "C7_route_oracle": ("oracle (not deployable)", S.GREY)}
MK = {"g38f": "o", "g35fl": "^"}
S.style()
fig = plt.figure(figsize=(S.DOUBLE, 4.3), layout="constrained")
gs = fig.add_gridspec(2, 5, width_ratios=[0.16, 1, 0.06, 0.16, 1])
for k, (L, title) in enumerate(LAYERS):
    r, c0 = divmod(k, 2)
    z = fig.add_subplot(gs[r, c0 * 3]); ax = fig.add_subplot(gs[r, c0 * 3 + 1], sharey=z)
    pts = [p for p in P if p["layer"] == L]
    assert len(pts) == 14
    S.describe(f"F5 {L} CER (%)", [100 * p["cer"] for p in pts])
    for p in pts:
        y = 100 * p["cer"]
        if p["total_usd_per_1000"] == 0:
            z.scatter(0, y, marker="s", color="black", s=16, zorder=3)
            continue
        lab, col = CC[p["cond"]]
        if p["cond"] == "C7_route_oracle":
            ax.scatter(p["total_usd_per_1000"], y, marker="x", color=col, s=18, lw=0.9, zorder=2)
            continue
        if p["jev_usd"] > 0:
            ax.plot([p["gemini_usd_per_1000"], p["total_usd_per_1000"]], [y, y], color=col, lw=1.6, alpha=0.5, zorder=1)
            ax.scatter(p["gemini_usd_per_1000"], y, marker=MK[p["llm"]], facecolor="white", edgecolor=col, s=18, lw=0.9, zorder=3)
        ax.scatter(p["total_usd_per_1000"], y, marker=MK[p["llm"]], color=col, s=20, zorder=3)
    nd = set(h["nondominated_deployable"][L]["total_usd_per_1000"])
    fr = sorted([p for p in pts if f"{p['cond']}|{p['llm']}" in nd and p["total_usd_per_1000"] > 0], key=lambda p: p["total_usd_per_1000"])
    ax.step([p["total_usd_per_1000"] for p in fr], [100 * p["cer"] for p in fr], where="post", color="black", lw=0.7, ls="--", zorder=0)
    ax.set_xscale("log"); ax.xaxis.set_major_formatter(__import__("matplotlib.ticker", fromlist=["FuncFormatter"]).FuncFormatter(lambda v, _: f"{v:g}"))
    ax.set_xlim(0.04, 3)
    z.set_xlim(-1, 1); z.set_xticks([0], ["$0"])
    z.set_ylabel("CER (%)")
    ax.tick_params(axis="y", which="both", labelleft=False, left=False)
    ax.set_title(title, loc="left")
    ax.set_xlabel("Cost per 1,000 utterances (USD, log)")
    for a in (z, ax):
        a.grid(axis="y", color="#eeeeee", lw=0.5); a.set_axisbelow(True)
    ax.spines["left"].set_visible(False)
    zz = [p for p in pts if p["total_usd_per_1000"] == 0]
    assert all(abs(p["cer"] - zz[0]["cer"]) < 1e-12 for p in zz)   # C1 ≡ C0 (E3)
hd = [Line2D([], [], color=CC[c][1], marker="o", ls="", label=CC[c][0]) for c in CC if c != "C7_route_oracle"]
hd += [Line2D([], [], color=S.GREY, marker="x", ls="", label=CC["C7_route_oracle"][0]),
       Line2D([], [], color="black", marker="s", ls="", label="no correction (= rule edits only)"),
       Line2D([], [], color="black", marker="o", ls="", label="gemini-3.8-flash"),
       Line2D([], [], color="black", marker="^", ls="", label="gemini-3.5-flash-lite"),
       Line2D([], [], color=S.GREY, marker="o", mfc="white", ls="-", alpha=0.6, label="Gemini cost only → with judge"),
       Line2D([], [], color="black", ls="--", lw=0.7, label="non-dominated (total cost)")]
fig.legend(handles=hd, loc="outside lower center", ncol=3, fontsize=7)
c6 = [p for p in P if p["cond"] in ("C5_route_jev", "C6_route_ling_jev") and p["llm"] == "g35fl"]
share = [p["jev_usd"] / p["total_usd"] for p in c6]
gap = max(abs(p["cer"] - [q for q in P if q["layer"] == p["layer"] and q["llm"] == "g35fl" and q["cond"] == "C2_llm_all"][0]["cer"]) * 100 for p in c6)
best = {}
for L, _ in LAYERS:
    dep = [p for p in P if p["layer"] == L and p["deployable"] and p["llm"] == "g38f"]
    b = min(dep, key=lambda p: p["cer"])
    c2 = [p for p in dep if p["cond"] == "C2_llm_all"][0]
    best[L] = (b["cond"], 100 * (c2["cer"] - b["cer"]), c2["total_usd_per_1000"], b["total_usd_per_1000"])
    print("  ", L, best[L])
n_c2 = sum(v[0] == "C2_llm_all" for v in best.values())
other = [(L, v) for L, v in best.items() if v[0] != "C2_llm_all"]
print(f"캡션 후보: Test CER against total cost per 1,000 utterances (n = 839 per layer). The rule-only condition (C1: Korean "
      f"numeral-and-unit rules, no model call) produced the same outputs as no correction (C0), so both sit at one point in the $0 strip. With the cheap corrector "
      f"(triangles) the judge's cost is {min(share)*100:.0f}–{max(share)*100:.0f}% of the routed conditions' total, which moves them to the right of "
      f"full correction; their CER was within {gap:.2f} pp of full correction in every layer. With gemini-3.8-flash, full correction had the lowest deployable CER in {n_c2} of 4 layers"
      + ("" if not other else " (" + "; ".join(f"{dict(LAYERS)[L]}: {CC[v[0]][0]} {v[1]:.2f} pp lower" for L, v in other) + ")") + ".")
S.save(fig, "v7_F5_cost_cer_pareto")
