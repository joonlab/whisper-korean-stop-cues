#!/usr/bin/env python3
"""v8_fig_fontsize.py — 원고에 들어간 그림마다 인쇄 크기에서의 최소 글자 크기를 잰다 → reports/v8_fig_fontsize.md

- 배율 = \\includegraphics 폭(\\textwidth 455.24 pt, \\columnwidth 219.08 pt; acl.sty) / 그림 PDF 폭(pdfinfo).
- 스크립트 하한 = min(rcParams 글자 크기, 스크립트 안 fontsize=…)  (v7_figstyle.RC + v7_fig_F*.py).
- 실측 = pdftotext -bbox 단어(영문자 2자 이상) 상자 높이의 최솟값 ÷ 1.17 (DejaVu Sans 의 상자 높이 ≈ 1.17 × 글자 크기)을 배율과 곱한 값. 근사다.
- 기준: 실효 크기 ≥ 7 pt (브리프 5장 «글자 크기가 읽을 만한지», turn 148 감독 기준).
usage: python3 scripts/v2/v8_fig_fontsize.py
"""
import glob, os, re, subprocess

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
WIDTH = {"\\textwidth": 455.24, "\\columnwidth": 219.08}


def includes():
    out = []
    for f in [os.path.join(ROOT, "paper/main.tex")] + sorted(glob.glob(os.path.join(ROOT, "paper/sec/*.tex"))):
        for m in re.finditer(r"\\includegraphics\[width=([^\]]+)\]\{([^}]+)\}", open(f, encoding="utf-8").read()):
            out.append((m.group(2), m.group(1)))
    return out


def rc_min():
    t = open(os.path.join(ROOT, "scripts/v2/v7_figstyle.py"), encoding="utf-8").read()
    return min(float(x) for x in re.findall(r'"(?:font\.size|axes\.titlesize|axes\.labelsize|xtick\.labelsize|ytick\.labelsize|legend\.fontsize|legend\.title_fontsize)":\s*([0-9.]+)', t))


def main():
    rcm = rc_min()
    rows, worst = [], 99
    for path, w in includes():
        pdf = os.path.normpath(os.path.join(ROOT, "paper", path))
        info = subprocess.run(["/opt/homebrew/bin/pdfinfo", pdf], capture_output=True, text=True).stdout
        pw = float(re.search(r"Page size:\s+([\d.]+)", info).group(1))
        scale = WIDTH[w.strip()] / pw
        tag = re.search(r"v7_(F\d+)_", pdf).group(1)
        script = os.path.join(ROOT, f"scripts/v2/v7_fig_{tag}.py")
        exp = [float(x) for x in re.findall(r"fontsize=([0-9.]+)", open(script, encoding="utf-8").read())]
        smin = min([rcm] + exp)
        bb = subprocess.run(["/opt/homebrew/bin/pdftotext", "-bbox", pdf, "-"], capture_output=True, text=True).stdout
        # 글자 단어만(영문자 2자 이상): 점·마이너스·첨자 숫자 같은 기호 상자는 글자 크기를 대표하지 않는다
        hs = [float(y1) - float(y0) for y0, y1, w in re.findall(r'yMin="([\d.]+)" xMax="[\d.]+" yMax="([\d.]+)">([^<]*)</word>', bb)
              if re.search(r"[A-Za-z]{2,}", w)]
        meas = min(hs) / 1.17 if hs else float("nan")
        eff = smin * scale
        worst = min(worst, eff, meas * scale)
        rows.append(f"| {tag} | {os.path.basename(pdf)} | {pw:.1f} | {w} | {scale:.3f} | {smin:.1f} | {eff:.2f} | {meas * scale:.2f} | {'통과' if min(eff, meas * scale) >= 6.95 else '미달'} |")
    out = ["# 그림 실효 글자 크기 (자동 생성: scripts/v2/v8_fig_fontsize.py)", "",
           "- 배율 = 원고에 넣은 폭 ÷ 그림 PDF 폭. 스크립트 하한 = rcParams·fontsize= 의 최솟값. 실측 = PDF 단어 상자 높이 최솟값 ÷ 1.17 × 배율(근사).",
           "- 기준 7 pt. 실측이 스크립트 하한보다 작게 나오는 것은 첨자·기호 단어 상자 때문일 수 있다.", "",
           "| 그림 | 파일 | PDF 폭(pt) | 넣은 폭 | 배율 | 스크립트 하한(pt) | 실효 하한(pt) | 실측 근사(pt) | 판정 |",
           "|---|---|---|---|---|---|---|---|---|"] + rows + ["", f"- 최소 실효 크기: {worst:.2f} pt"]
    open(os.path.join(ROOT, "reports/v8_fig_fontsize.md"), "w", encoding="utf-8").write("\n".join(out) + "\n")
    print("\n".join(rows)); print(f"min {worst:.2f}")


if __name__ == "__main__":
    main()
