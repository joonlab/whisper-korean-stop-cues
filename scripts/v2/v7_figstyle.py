"""V7 원고 그림 공통 스타일 (reports/phase5_plan.md §4).

- matplotlib 객체 API, layout="constrained"(scientific-visualization·matplotlib SKILL: 레이아웃 엔진 하나만).
- Okabe–Ito 8색(색맹 친화) + 마커 모양을 같이 쓴다(색만으로 구분하지 않는다).
- 글자 ≥ 7 pt, pdf.fonttype = 42(TrueType 내장), rasterized 금지.
- 폭: ACL 단단 3.15 in · 양단 6.5 in.
- save(): PDF 저장 뒤 '/Subtype /Image' 가 없는지 assert(check_v2 V7 과 같은 검사) → 미리보기 PNG 는 pdftoppm 으로 따로.
"""
import os
import subprocess

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
FIG = os.path.join(ROOT, "figures", "v2")
PREVIEW = os.path.join(FIG, "_preview")
SINGLE, DOUBLE = 3.03, 6.30  # ACL \columnwidth 219.1 pt, \textwidth 455.2 pt (turn 148: 인쇄 크기 = 그린 크기)
OI = {"black": "#000000", "orange": "#E69F00", "skyblue": "#56B4E9", "green": "#009E73",
      "yellow": "#F0E442", "blue": "#0072B2", "vermillion": "#D55E00", "purple": "#CC79A7"}
GREY = "#7F7F7F"

RC = {
    "font.family": "DejaVu Sans", "font.size": 7.5, "axes.titlesize": 8, "axes.labelsize": 7.5,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7, "legend.title_fontsize": 7,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6, "lines.linewidth": 1.0,
    "lines.markersize": 4, "axes.spines.top": False, "axes.spines.right": False,
    "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.dpi": 300, "figure.facecolor": "white",
    "axes.facecolor": "white", "legend.frameon": False,
}


def style():
    plt.rcParams.update(RC)


def save(fig, name):
    os.makedirs(FIG, exist_ok=True)
    os.makedirs(PREVIEW, exist_ok=True)
    pdf = os.path.join(FIG, name + ".pdf")
    fig.savefig(pdf, facecolor="white")
    plt.close(fig)
    b = open(pdf, "rb").read()
    assert b"/Subtype /Image" not in b and b"/Subtype/Image" not in b, f"래스터 포함: {pdf}"
    png = os.path.join(PREVIEW, name)
    subprocess.run(["pdftoppm", "-r", "150", "-png", "-singlefile", pdf, png], check=True)
    print("저장", os.path.relpath(pdf, ROOT), "· 미리보기", os.path.relpath(png + ".png", ROOT))
    return pdf


def describe(label, values):
    import numpy as np
    v = np.asarray([x for x in values if x is not None], float)
    print(f"  [{label}] n={len(v)} min={v.min():.4g} median={np.median(v):.4g} max={v.max():.4g}")
