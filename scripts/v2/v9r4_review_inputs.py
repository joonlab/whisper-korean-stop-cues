"""V9 4라운드 입력 (turn 158): turn 157(1e0e041 → 784e424)과 turn 158 §8 수정으로 바뀐 곳만, 렌더 PDF 텍스트에서 뽑는다.

- 원고 텍스트: pdftotext(읽기 순서)를 쪽별로 받아 이어 붙인다(3라운드 v9r3_review_inputs.py 와 같은 방식).
- 초록 전문은 항상 넣는다.
- 본문 앵커: git diff 1e0e041 HEAD -- paper/sec 의 추가 문구와 turn 158 §8 문장을 렌더된 글자로 옮긴 것(ANCHORS). 앵커마다 정확히 한 번 나오는지 assert.
  각 앵커 앞뒤 약 CTX 자를 문장 경계에서 자르고 겹치는 창은 합친다.
- 부록 H «Other pre-specified analyses» 는 제목부터 다음 부록 제목까지 통째로 넣는다(그 쪽들에 놓인 다른 부록의 그림·표 캡션이 섞여 나올 수 있다).
- ② 판: ph=True 창(§3.4·§6·한계·부록 F 한 문장) + 부록 H 의 RQ3 두 단락(«RQ3 stimuli.» ~ «RQ4 sensitivity»).
- 표지어 grep(v9_review_inputs.LEAK_PAT)이 0 인지 assert.
실행: /usr/bin/python3 -I <루트>/scripts/v2/v9r4_review_inputs.py build
     /usr/bin/python3 -I <루트>/scripts/v2/v9r4_review_inputs.py materialize <역할> <dest>
"""
import importlib.util
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("v9r1", ROOT / "scripts/v2/v9_review_inputs.py")
r1 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(r1)
OUT = ROOT / "review/v2/phase9r4_inputs"
CTX = 1200
# (앵커, 원고 위치 표지, ② 포함 여부)
ANCHORS = [
    ("FLEURS test utterances were not measured because", "§3.4", True),
    ("the share of boundary tensification among", "§3.5", False),
    ("stops and affricates after a pause", "§6.1", True),
    ("but it did not converge for large", "§6.1", True),
    ("the hypothesis also required a positive F0", "§6.1", True),
    ("with intervals above zero, as the plan required", "§6.2", True),
    ("VOT was not centred", "§6.2", True),
    ("as the amendment specifies, this qualifies", "§6.2", True),
    ("budget rule (72 hours of computation", "§7.1", False),
    ("We chose these metrics after seeing", "§7.1", False),
    ("among grid values whose checkpoint met", "§7.1", False),
    ("not adjusted for multiplicity", "§7.1", False),
    ("the seed-wise values changed sign", "§7.2", False),
    ("Pre-specified sensitivity analyses (clean audio only", "§7.2", False),
    ("carries no region label", "§7.2", False),
    ("A pre-specified descriptive check qualifies the weights", "§8 Discussion", False),
    ("chosen under the earlier shared learning rate", "Limitations", True),
    ("The confirmatory size was reduced from the full", "Limitations", True),
    ("We do not know whether the pretrained models saw", "Limitations", True),
    ("is reported only as a description (Appendix H)", "Appendix B", False),
    ("the dashed curve is a run with the earlier setting", "Appendix E", False),
    ("to see how much the scale depends on affricates", "Appendix F", True),
]
H_START = "H Other pre-specified analyses"
H_END = "I Software, models, and prompts"


def norm_ws(s):
    return re.sub(r"\s+", " ", s)


def pdf_pages():
    n = int(re.search(r"Pages:\s+(\d+)", subprocess.run(["pdfinfo", str(r1.PDF)], capture_output=True, text=True).stdout).group(1))
    return [norm_ws(subprocess.run(["pdftotext", "-f", str(p), "-l", str(p), str(r1.PDF), "-"], capture_output=True, text=True).stdout)
            for p in range(1, n + 1)]


def tables_md():
    """부록 H 의 표 3개를 tex 원본에서 매크로 값을 넣어 Markdown 표로 만든다(렌더 값과 같은 문자열)."""
    defs = dict(re.findall(r"\\newcommand\{\\([A-Za-z]+)\}\{([^}]*)\}", (ROOT / "paper/numbers_v2.tex").read_text(encoding="utf-8")))
    tex = (ROOT / "paper/sec/A_appendix.tex").read_text(encoding="utf-8")
    num = {"tab:rq4sens": 9, "tab:stimex": 10, "tab:tuning": 11}
    out = {}
    for lab, n in num.items():
        j = tex.index("\\label{" + lab + "}")
        i = tex.rindex("\\begin{table", 0, j)
        body = tex[i:j]
        cap = re.search(r"\\caption\{(.*)\}\s*(%.*)?$", body, re.S | re.M).group(1)
        rows = re.findall(r"^(.*?)\\\\", body[body.index("\\toprule"):], re.M)
        def clean(x):
            x = x.replace("\\%", "PCTMARK")
            x = re.sub(r"%.*", "", x).replace("PCTMARK", "%")
            x = re.sub(r"\\([A-Za-z]+)\{\}", lambda m: defs.get(m.group(1), m.group(0)), x)
            x = re.sub(r"\\([A-Za-z]+)", lambda m: defs.get(m.group(1), m.group(0)), x)
            for a_, b_ in (("$-$", "−"), ("\\quad", ""), ("\\%", "%"), ("$p$", "p"), ("$\\times$", "×"), ("\\ ", " "),
                           ("\\multicolumn{2}{c}", ""), ("\\midrule", ""), ("\\toprule", ""), ("\\bottomrule", ""), ("\\cmidrule(lr)", ""),
                           ("\\setlength{\\tabcolsep}{4pt}", ""), ("\\cref{app:prereg}", "Appendix H"), ("vs.\\", "vs.")):
                x = x.replace(a_, b_)
            x = re.sub(r"\{\d-\d\}", "", x)
            return re.sub(r"[{}]", "", x).strip()
        md = []
        for r in rows:
            r = re.sub(r"\\multicolumn\{2\}\{c\}\{([^}]*)\}", r"\1 & \1", r)
            cells = [clean(c) for c in r.split("&")]
            md.append("| " + " | ".join(cells) + " |")
            if len(md) == 1:
                md.append("|" + "---|" * len(cells))
        txt = f"Table {n}: {clean(cap)}\n\n" + "\n".join(md) + "\n"
        assert "\\" not in txt, txt
        out[lab] = txt
    out["all"] = "\n".join(out[k] for k in num)
    return out


def build():
    if OUT.exists():
        raise SystemExit(f"{OUT} 가 이미 있다")
    pages = pdf_pages()
    full, starts = "", []
    for t in pages:
        starts.append(len(full))
        full += t + " "
    page_of = lambda i: max(k for k, s in enumerate(starts) if s <= i) + 1
    a0 = full.index("It is unclear whether explicit phonetic knowledge")
    a1 = full.index("cue weights.", a0) + len("cue weights.")
    abstract = full[a0:a1].strip()
    assert 1200 < len(abstract) < 2000, len(abstract)
    assert full.count(H_START) == 1 and full.count(H_END) == 1
    h0, h1 = full.index(H_START), full.index(H_END)
    wins = []
    for anc, loc, ph in ANCHORS:
        k = full.count(anc)
        assert k == 1, (anc, k)
        i = full.index(anc)
        assert not (h0 <= i < h1), anc
        lo = max(0, i - CTX)
        hi = min(len(full), i + len(anc) + CTX)
        m = re.search(r"[.;:]\s+(?=[A-Z(])", full[lo:i])
        lo = lo + m.end() if m else lo
        ms = list(re.finditer(r"\.\s+(?=[A-Z(])", full[i:hi]))
        hi = i + ms[-1].start() + 1 if ms else hi
        hi = min(hi, h0) if lo < h0 else hi
        wins.append([lo, hi, [loc], ph, [anc]])
    wins.sort()
    merged = []
    for w in wins:
        if merged and w[0] <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], w[1])
            merged[-1][2] += [x for x in w[2] if x not in merged[-1][2]]
            merged[-1][3] = merged[-1][3] or w[3]
            merged[-1][4] += w[4]
        else:
            merged.append(w)
    exc_all, exc_phon = [], []
    for j, (lo, hi, locs, ph, ancs) in enumerate(merged, 1):
        body = f"### E{j:02d} — {', '.join(locs)} (page {page_of(lo)})\n\n{full[lo:hi].strip()}\n"
        exc_all.append(body)
        if ph:
            exc_phon.append(body)
    # 부록 H: 기본 읽기 순서가 단을 섞는 쪽이 있어(22쪽), 쪽마다 왼쪽·오른쪽 단을 따로 잘라 이어 붙인다
    pw, ph_ = [float(x) for x in re.search(r"Page size:\s+([\d.]+) x ([\d.]+)", subprocess.run(["pdfinfo", str(r1.PDF)], capture_output=True, text=True).stdout).groups()]
    col = ""
    for pg in range(page_of(h0), page_of(h1) + 1):
        for x0 in (0, pw / 2):
            col += norm_ws(subprocess.run(["pdftotext", "-f", str(pg), "-l", str(pg), "-x", str(int(x0)), "-y", "0", "-W", str(int(pw / 2)),
                                           "-H", str(int(ph_)), str(r1.PDF), "-"], capture_output=True, text=True).stdout) + " "
    assert col.count(H_START) == 1 and col.count(H_END) == 1
    happ = col[col.index(H_START):col.index(H_END)].strip()
    assert happ.rstrip().endswith("which the RQ3 plan ruled out."), happ[-80:]
    jH = len(merged) + 1
    tabs = tables_md()
    exc_all.append(f"### E{jH:02d} — Appendix H, complete (pages {page_of(h0)}–{page_of(h1)}; new appendix)\n\n{happ}\n\n"
                   "Tables 9–11 of Appendix H (cells as printed):\n\n" + tabs["all"])
    r0, r1_ = happ.index("RQ3 stimuli."), happ.index("RQ4 sensitivity and last checkpoint.")
    exc_phon.append(f"### E{jH:02d} — Appendix H, the two RQ3 paragraphs (page {page_of(h0 + r0)}; new appendix)\n\n{happ[r0:r1_].strip()}\n\n"
                    "Table 10 of Appendix H (cells as printed):\n\n" + tabs["tab:stimex"])
    head = ("# Excerpts from a revised manuscript\n\nText extracted from the compiled PDF (reading order; figure and table captions "
            "and table cells may appear inside the text; line-end hyphens were removed by the extractor, so some compounds appear joined). "
            "The abstract is given in full; each excerpt is a revised passage with about one paragraph of surrounding text on each side. "
            "The last excerpt is a newly added appendix.\n\n## Abstract (full)\n\n" + abstract + "\n\n## Excerpts\n\n")
    man = {"pdf": "paper/main.pdf", "pdf_sha256": r1.sha256(r1.PDF), "diff": "1e0e041..HEAD -- paper/ + turn 158 §8",
           "anchors": len(ANCHORS), "excerpts_all": len(exc_all), "excerpts_phon": len(exc_phon), "ctx_chars": CTX,
           "generator": "scripts/v2/v9r4_review_inputs.py build"}
    for role, ex in (("tacl", exc_all), ("phon", exc_phon)):
        d = OUT / role
        d.mkdir(parents=True)
        (d / "excerpts.md").write_text(head + "\n".join(ex), encoding="utf-8")
    old = r1.OUT
    r1.OUT = OUT
    man["leak_scan"] = r1.leak_scan(OUT)
    r1.OUT = old
    assert not man["leak_scan"], man["leak_scan"]
    man["sha256"] = {str(f.relative_to(OUT)): r1.sha256(f) for f in sorted(OUT.rglob("*")) if f.is_file()}
    (OUT / "MANIFEST.json").write_text(json.dumps(man, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in man.items() if k != "sha256"}, ensure_ascii=False, indent=1))


def materialize(role, dest):
    src = OUT / role
    dest.mkdir(parents=True, exist_ok=False)
    for f in src.rglob("*"):
        if f.is_file():
            shutil.copy2(f, dest / f.relative_to(src))
    print(f"materialized {role} -> {dest}")


if __name__ == "__main__":
    if sys.argv[1:2] == ["build"]:
        build()
    elif sys.argv[1:2] == ["materialize"] and len(sys.argv) == 4:
        materialize(sys.argv[2], Path(sys.argv[3]))
    else:
        raise SystemExit(__doc__)
