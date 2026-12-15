"""V9 3라운드 입력 (turn 156): 2라운드 처리(a7197cc → b8cdb57)로 바뀐 곳만, 렌더 PDF 텍스트에서 앞뒤 맥락과 함께 뽑는다.

- 원고 텍스트: pdftotext(읽기 순서) 를 쪽별로 받아 이어 붙인다. 문단 표시가 없어서, 앵커 문장마다 앞뒤 약 CTX 자를
  문장 경계에서 자른 창을 쓰고, 겹치는 창은 합친다(앞뒤 한 문단 정도의 맥락).
- 초록 전문은 항상 넣는다(초록·본문 어긋남 점검).
- 앵커는 git diff a7197cc b8cdb57 -- paper/ 의 추가 문구를 렌더된 글자로 옮긴 것이다(ANCHORS). 각 앵커가 정확히 한 번 나오는지 assert.
- ② 판은 §3.4·§6·한계 창만(PHON_SECTIONS).
- 표지어 grep(결정 번호·경로·브리프·심은 결함 등, v9_review_inputs.LEAK_PAT)이 0 인지 assert.
실행: /usr/bin/python3 -I <루트>/scripts/v2/v9r3_review_inputs.py build
     /usr/bin/python3 -I <루트>/scripts/v2/v9r3_review_inputs.py materialize <역할> <dest>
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
OUT = ROOT / "review/v2/phase9r3_inputs"
CTX = 1200
# (앵커, 원고 위치 표지, ② 포함 여부)
ANCHORS = [
    ("and introduced 2.", "§1 Introduction", False),
    ("including voicing during closure, still separates", "§2.1", False),
    ("Silva (2006) found that the VOT difference", "§2.1", False),
    ("The representational spaces of self-supervised models", "§2.2", False),
    ("a span about three times the VOT scale", "§3.4", True),
    ("mostly word-medial lenis stops with voicing during closure", "§3.4", True),
    ("and the CERs of the earlier correction experiment", "§3.5", False),
    ("not stratified by corpus", "§3.5", False),
    ("(from unrounded CERs;", "§5", False),
    ("a difference of F0 level over the vowel", "§6.1", True),
    ("This scale was fixed in the analy", "§6.1", True),
    ("so it is a separability index of the productions", "§6.1", True),
    ("not identification weights in the sense of human perception studies", "§6.2", True),
    ("The intervals resample items and are conditional on the talkers", "§6.2", True),
    ("with the auxiliary head the estimate was", "§7.2", False),
    ("The F0 adapter changed the output more", "§7.2", False),
    ("the selected checkpoint (100 updates", "§8 Discussion", False),
    ("Standard fine-tuning itself left the series-confusion rate", "§8 Discussion", False),
    ("would rest on two degrees of freedom", "Limitations", True),
    ("which form ten large clusters among the 280", "Limitations", True),
    ("attached the sentence for a different outcome", "Appendix B", False),
    ("The auxiliary-loss weight was 0.1", "Appendix E", False),
]


def norm_ws(s):
    return re.sub(r"\s+", " ", s)


def pdf_pages():
    n = int(re.search(r"Pages:\s+(\d+)", subprocess.run(["pdfinfo", str(r1.PDF)], capture_output=True, text=True).stdout).group(1))
    pages = []
    for p in range(1, n + 1):
        t = subprocess.run(["pdftotext", "-f", str(p), "-l", str(p), str(r1.PDF), "-"], capture_output=True, text=True).stdout
        pages.append(norm_ws(t))
    return pages


def build():
    if OUT.exists():
        raise SystemExit(f"{OUT} 가 이미 있다")
    pages = pdf_pages()
    full, starts = "", []
    for t in pages:
        starts.append(len(full))
        full += t + " "
    page_of = lambda i: max(k for k, s in enumerate(starts) if s <= i) + 1
    # 초록
    a0 = full.index("It is unclear whether explicit phonetic knowledge")
    a1 = full.index("cue weights.", a0) + len("cue weights.")
    abstract = full[a0:a1].strip()
    assert 1200 < len(abstract) < 2000, len(abstract)
    # 창
    wins = []
    for anc, loc, ph in ANCHORS:
        k = full.count(anc)
        assert k == 1, (anc, k)
        i = full.index(anc)
        lo = max(0, i - CTX)
        hi = min(len(full), i + len(anc) + CTX)
        m = re.search(r"[.;:]\s+(?=[A-Z(])", full[lo:i])
        lo = lo + m.end() if m else lo
        ms = list(re.finditer(r"\.\s+(?=[A-Z(])", full[i:hi]))
        hi = i + ms[-1].start() + 1 if ms else hi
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
    head = ("# Excerpts from a revised manuscript\n\nText extracted from the compiled PDF (reading order; figure captions may appear inside the text; "
            "line-end hyphens were removed by the extractor, so some compounds appear joined). The abstract is given in full; "
            "each excerpt is a revised passage with about one paragraph of surrounding text on each side.\n\n## Abstract (full)\n\n" + abstract + "\n\n## Excerpts\n\n")
    man = {"pdf": "paper/main.pdf", "pdf_sha256": r1.sha256(r1.PDF), "diff": "a7197cc..b8cdb57 -- paper/",
           "anchors": len(ANCHORS), "excerpts_all": len(exc_all), "excerpts_phon": len(exc_phon), "ctx_chars": CTX,
           "generator": "scripts/v2/v9r3_review_inputs.py build"}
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
