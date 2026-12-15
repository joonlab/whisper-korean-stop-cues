#!/usr/bin/env python3
"""F1 계열 혼동 비중(층별 덤벨). 출처 results/v2/stats/rq1_rq2_cluster_ci.json (test, 280군집 CI).
레퍼런스: ref/viz_ref_20261127/02_재현/05_dumbbell — 두 시점을 빈 점(앞)·찬 점(뒤)으로 잇고 제목에 결론을 쓴 방식을
clean(빈 점) → noisy(찬 점)에 썼다. 값이 0.1~1% 로 작아 막대 대신 점+CI(위치 인코딩)."""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import v7_figstyle as S
import matplotlib.pyplot as plt

d = json.load(open(os.path.join(S.ROOT, "results/v2/stats/rq1_rq2_cluster_ci.json"), encoding="utf-8"))["rq1"]
ENG = [("wl3", "large-v3"), ("wl3t", "large-v3-turbo")]
PAN = [("share_of_char_errors", "Share of all character errors (%)"), ("per_opportunity_spelling", "Confusions per opportunity (%)")]
S.style()
fig, axes = plt.subplots(1, 2, figsize=(S.DOUBLE, 1.9), layout="constrained")
vals = []
for ax, (key, title) in zip(axes, PAN):
    for y, (e, name) in enumerate(ENG):
        pts = []
        for nz, mk, fc in (("clean", "o", "white"), ("noisy", "o", S.OI["blue"])):
            r = d[f"{e}|{nz}|test"][key]
            assert abs(r["delta"] - r["num"] / r["den"]) < 1e-12
            est, lo, hi = 100 * r["delta"], 100 * r["ci95"][0], 100 * r["ci95"][1]
            vals.append(est)
            yy = y + (0.12 if nz == "noisy" else -0.12)
            ax.errorbar(est, yy, xerr=[[est - lo], [hi - est]], fmt=mk, mfc=fc, mec=S.OI["blue"], ecolor=S.OI["blue"],
                        elinewidth=0.8, capsize=0, ms=5, zorder=3)
            ax.annotate(f"{r['num']}/{r['den']:,}", (hi, yy), xytext=(3, 0), textcoords="offset points", va="center", fontsize=7, color=S.GREY)
            pts.append((est, yy))
        ax.plot([pts[0][0], pts[1][0]], [pts[0][1], pts[1][1]], color=S.OI["blue"], lw=2.2, alpha=0.35, zorder=1)
    ax.set_yticks(range(len(ENG)), [n for _, n in ENG])
    ax.set_ylim(-0.6, len(ENG) - 0.4)
    ax.invert_yaxis()
    ax.set_xlabel(title)
    ax.grid(axis="x", color="#e6e6e6", lw=0.5)
    ax.set_axisbelow(True)
axes[0].axvline(2.0, color=S.OI["vermillion"], ls="--", lw=0.8)
axes[0].text(1.97, len(ENG) - 0.5, "2% reference level", color=S.OI["vermillion"], fontsize=7, ha="right", va="bottom")
axes[0].set_xlim(0, 2.3)
axes[1].set_xlim(0, 0.62)
from matplotlib.lines import Line2D
fig.legend(handles=[Line2D([], [], marker="o", ls="", mfc="white", mec=S.OI["blue"], label="clean"),
                    Line2D([], [], marker="o", ls="", mfc=S.OI["blue"], mec=S.OI["blue"], label="babble 5 dB")],
           loc="outside upper right", ncol=2)
S.describe("F1 points (%)", vals)
mx = max(100 * d[f"{e}|{n}|test"]["share_of_char_errors"]["ci95"][1] for e, _ in ENG for n in ("clean", "noisy"))
print("캡션 후보: Lenis–aspirated–fortis confusions were 0.58–1.01% of Whisper's character errors on the test set "
      f"(upper 95% limits ≤ {mx:.2f}%), below the 2% level the brief set for a CER-level payoff; cluster bootstrap over 280 clusters.")
assert mx < 2.0
S.save(fig, "v7_F1_confusion_share")
