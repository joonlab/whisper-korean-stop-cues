#!/usr/bin/env python3
"""F6 측정 타당성. (a) AutoVOT(15 ms, 3회 중앙값) 대 랜드마크 A VOT 의 Bland–Altman(dev+train·test 따로, 점 + 치우침·95% 일치 한계).
(b)(c) 범주별 VOT·F0 onset(z) 분포, 반쪽 = 위치(휴지 뒤 어두 대 어중), dev+train(캐시 수정 넓힌 음소판, 동결 측정).
출처: results/v2/phase2/cachefix_ext/tokens.csv · results/v2/phase2/test/tokens.csv. 포함 규칙 = phase2_analyze.agreement 와 같다
(exclude_reason 빈칸 + 두 VOT 값 있음). test 판의 n·MAE·r 를 results/v2/phase2/test/analysis.json descriptive_agreement 와 assert.
레퍼런스: ref/viz_ref_20261127/02_재현/10_split_violin(두 집단을 좌우 반쪽, 사분위선; 폭 = 밀도 × √n 은 n 이 5,334 인
어중 평음이 최대폭을 차지해 다른 반쪽이 선처럼 눌려(checklist §3 «다른 바이올린이 눌림») 반쪽마다 같은 최대폭으로 바꾸고 n 을 숫자로 적었다) ·
02_재현/02_raincloud(분포 + 상자). checklist §3: KDE 는 자료 범위에서 자른다(cut=0, plotly spanmode=hard 에 해당),
대역폭 고정(VOT 4 ms, F0 0.25 z), 그룹 n 을 그림에 쓰고 n < 30 이면 반쪽 바이올린 대신 점+상자."""
import csv, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import v7_figstyle as S
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import gaussian_kde

P2 = os.path.join(S.ROOT, "results/v2/phase2")


def load(p):
    rows = list(csv.DictReader(open(p, encoding="utf-8")))
    for r in rows:
        for k in ("vot_landmark_ms", "vot_autovot_ms", "f0_onset_st_z"):
            r[k] = float(r[k]) if r[k] not in ("", None) else None
    return rows


dt = load(os.path.join(P2, "cachefix_ext/tokens.csv"))
te = load(os.path.join(P2, "test/tokens.csv"))
CATS = ["lenis", "aspirated", "fortis"]


def kept(rows):
    return [r for r in rows if r["exclude_reason"] == "" and r["vot_autovot_ms"] is not None and r["vot_landmark_ms"] is not None]


ta = json.load(open(os.path.join(P2, "test/analysis.json"), encoding="utf-8"))["descriptive_agreement"]
S.style()
fig = plt.figure(figsize=(S.DOUBLE, 2.6), layout="constrained")
gs = fig.add_gridspec(1, 3, width_ratios=[1.05, 1, 1])
ax = fig.add_subplot(gs[0])
BA = {}
for name, rows, col, mk in (("dev+train", dt, S.OI["blue"], "o"), ("test", te, S.OI["vermillion"], "^")):
    k = kept(rows)
    a = np.array([r["vot_autovot_ms"] for r in k]); b = np.array([r["vot_landmark_ms"] for r in k])
    d, m = a - b, (a + b) / 2
    bias, sd = d.mean(), d.std(ddof=1)
    BA[name] = dict(n=len(k), bias=bias, lo=bias - 1.96 * sd, hi=bias + 1.96 * sd, mae=np.abs(d).mean(), r=np.corrcoef(a, b)[0, 1])
    if name == "test":
        assert len(k) == ta["n"] and round(BA[name]["mae"], 2) == ta["mae_ms"] and round(BA[name]["r"], 4) == ta["pearson_r"], (BA[name], ta)
    ax.scatter(m, d, s=1.5, alpha=0.10, color=col, marker=mk, lw=0, rasterized=False)
    for v, ls in ((bias, "-"), (BA[name]["lo"], "--"), (BA[name]["hi"], "--")):
        ax.axhline(v, color=col, lw=0.8, ls=ls)
    S.describe(f"F6 BA {name} diff (ms)", d)
ax.set_xlabel("Mean of the two VOT measures (ms)"); ax.set_ylabel("AutoVOT − landmark (ms)")
ax.set_ylim(-80, 80); ax.set_xlim(0, 160)
ax.set_title("(a) Two VOT measures", loc="left")
txt = "\n".join(f"{n}: n={v['n']:,}, bias {v['bias']:+.1f} ms,\n  MAE {v['mae']:.1f}, r {v['r']:.2f}" for n, v in BA.items())
# turn 148: 통계 상자는 그리지 않는다(dev+train 값의 JSON 원천이 없음, V7 인계 10). 수치는 원고 본문이 agreement.json 매크로로 쓴다.
_ = txt
POS = [("initial_after_pause", "post-pausal initial", -1, S.OI["orange"]), ("medial", "word-medial", 1, S.OI["skyblue"])]


def half(axh, data, xc, side, col, bw, n_min=30):
    data = np.asarray(data)
    if len(data) < n_min:
        axh.scatter(np.full(len(data), xc + side * 0.12), data, s=4, color=col, lw=0, zorder=3)
        q1, q2, q3 = np.percentile(data, [25, 50, 75])
        axh.add_patch(plt.Rectangle((xc + side * 0.04 - (0.06 if side < 0 else 0), q1), 0.06, q3 - q1, fill=False, ec="black", lw=0.6))
        axh.plot([xc + side * 0.04 - (0.06 if side < 0 else 0), xc + side * 0.04 + (0 if side < 0 else 0.06)], [q2, q2], color="black", lw=0.8)
        return
    g = np.linspace(data.min(), data.max(), 200)                 # cut=0: 자료 범위 밖으로 그리지 않음
    dens = gaussian_kde(data, bw_method=bw / data.std(ddof=1))(g)
    return g, dens


for j, (key, lab, bw, lim) in enumerate((("vot_landmark_ms", "VOT, landmark (ms)", 4.0, (0, 150)),
                                         ("f0_onset_st_z", "F0 onset (speaker z)", 0.25, (-3.5, 3.5)))):
    axv = fig.add_subplot(gs[j + 1])
    curves, mx = [], 0
    for i, c in enumerate(CATS):
        for pos, plab, side, col in POS:
            v = [r[key] for r in dt if r["exclude_reason"] == "" and r["category"] == c and r["position"] == pos and r[key] is not None]
            S.describe(f"F6 {key} {c} {pos}", v)
            out = half(axv, v, i, side, col, bw)
            if out:
                curves.append((i, side, col, out, v)); mx = max(mx, out[1].max())
            axv.text(i + side * 0.25, lim[1] * 0.97 if lim[0] >= 0 else lim[1] * 0.97, f"{len(v)}", ha="center", va="top", fontsize=7, color=col)
    for i, side, col, (g, dens), v in curves:
        w = dens / dens.max() * 0.42
        axv.fill_betweenx(g, i, i + side * w, color=col, alpha=0.75, lw=0)
        for q, ls in zip(np.percentile(v, [25, 50, 75]), (":", "-", ":")):
            axv.plot([i, i + side * np.interp(q, g, w)], [q, q], color="white" if ls == "-" else "black", lw=0.8, ls=ls)
    axv.axvline(-0.5, lw=0); axv.set_xticks(range(3), CATS); axv.set_ylim(*lim); axv.set_xlim(-0.6, 2.6)
    axv.set_ylabel(lab); axv.set_title(f"({'bc'[j]}) {['VOT', 'F0 onset'][j]}, dev+train", loc="left")
    axv.grid(axis="y", color="#eeeeee", lw=0.5); axv.set_axisbelow(True)
from matplotlib.patches import Patch
fig.legend(handles=[Patch(color=c, label=l) for _, l, _, c in POS], loc="outside lower right", ncol=2, fontsize=7)
print(f"캡션 후보: The two VOT measures agreed with a {BA['dev+train']['bias']:+.1f} ms bias (dev+train, n = {BA['dev+train']['n']:,}; "
      f"test {BA['test']['bias']:+.1f} ms, n = {BA['test']['n']:,}; MAE {BA['test']['mae']:.1f} ms, r = {BA['test']['r']:.2f}); "
      "post-pausal fortis stops had the shortest VOT, lenis and aspirated stops overlapped in VOT, and F0 onset separated them "
      "(numbers above each half are token counts; halves with fewer than 30 tokens would be drawn as points and a box; the diagonal edge in (a) is AutoVOT's 15 ms minimum).")
S.save(fig, "v7_F6_measurement_validity")
