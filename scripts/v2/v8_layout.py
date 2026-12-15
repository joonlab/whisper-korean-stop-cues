#!/usr/bin/env python3
"""v8_layout.py — 컴파일된 paper/main.pdf 에서 절별 분량(쪽)을 잰다.

방법: `pdftotext -bbox` 로 단어 좌표를 얻고, main.tex·sec/*.tex 의 \\section 제목(번호 + 첫 두 단어)을 찾아 위치를 정한다.
위치 = 쪽 번호 × 2 + 단(왼 0, 오른 1) + (y − 본문 위쪽) / 본문 높이. 2단 1쪽 = 단 2개이므로 분량(쪽) = 위치 차 / 2.
떠다니는 그림·표(figure*)는 실제로 놓인 자리에서 세므로, 절 밖으로 밀린 그림은 다음 절에 들어갈 수 있다(근사).
usage: python3 scripts/v2/v8_layout.py [--check-rq2]   (--check-rq2: RQ2 절이 0.9~1.6쪽이 아니면 종료 코드 1)
"""
import html, os, re, subprocess, sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
PDF = os.path.join(ROOT, "paper/main.pdf")


def section_titles():
    main = open(os.path.join(ROOT, "paper/main.tex"), encoding="utf-8").read()
    order = []
    def collect(txt):
        for m in re.finditer(r"\\section\*?\{([^}]*)\}|\\input\{([^}]*)\}", txt):
            if m.group(1):
                order.append(m.group(1))
            elif m.group(2).startswith("sec/"):
                collect(open(os.path.join(ROOT, "paper", m.group(2) + ".tex"), encoding="utf-8").read())
    collect(main)
    order.append("References")
    return order


def words():
    out = subprocess.run(["/opt/homebrew/bin/pdftotext", "-bbox", PDF, "-"], capture_output=True, text=True).stdout
    pages = re.split(r"<page ", out)[1:]
    W = []
    for pi, pg in enumerate(pages):
        w, h = (float(x) for x in re.search(r'width="([\d.]+)" height="([\d.]+)"', pg).groups())
        for m in re.finditer(r'<word xMin="([\d.]+)" yMin="([\d.]+)" xMax="([\d.]+)" yMax="([\d.]+)">([^<]*)</word>', pg):
            x0, y0, x1, y1 = map(float, m.groups()[:4])
            W.append((pi, x0, y0, html.unescape(m.group(5)), w, h))
    return W


def main():
    W = words()
    if not W:
        sys.exit("PDF 단어를 읽지 못함")
    top = min(y for _, _, y, _, _, _ in W)
    bot = max(y for _, _, y, _, _, _ in W)
    def pos(i):
        p, x, y, t, w, h = W[i]
        col = 0 if x < w / 2 else 1
        return p * 2 + col + (y - top) / (bot - top)
    toks = [t for _, _, _, t, _, _ in W]
    found = []
    for title in section_titles():
        key = re.sub(r"[{}\\$]", "", title).split()[:2]
        starred = title in ("References", "Acknowledgments", "Limitations", "Ethical considerations")
        hits = [i for i in range(1, len(toks) - 2) if toks[i:i + len(key)] == key and (starred or re.fullmatch(r"\d+", toks[i - 1]))]
        found.append((title, pos(hits[-1] if starred else hits[0]) if hits else None))
    print("| 절 | 시작 쪽 | 분량(쪽) |")
    print("|---|---|---|")
    res = {}
    for (t, a), (_, b) in zip(found, found[1:] + [("end", None)]):
        if a is None:
            print(f"| {t} | 못 찾음 | — |")
            continue
        start_page = int(a // 2) + 1
        length = (b - a) / 2 if b is not None else None
        res[t] = length
        print(f"| {t} | {start_page} | {length:.2f} |" if length is not None else f"| {t} | {start_page} | (끝) |")
    if "--check-rq2" in sys.argv:
        rq2 = next((v for k, v in res.items() if k.startswith("RQ2")), None)
        ok = rq2 is not None and 0.9 <= rq2 <= 1.6
        print(f"RQ2 분량 {rq2:.2f}쪽 → {'통과' if ok else '범위 밖(0.9~1.6)'}" if rq2 is not None else "RQ2 절 못 찾음")
        sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
