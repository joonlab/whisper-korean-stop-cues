#!/usr/bin/env python3
"""v8_lint.py — 원고 검사기 (V8). 판정기(check_v2.py)가 보지 않는 것을 본다. 표준 라이브러리만.

usage: python3 scripts/v2/v8_lint.py [all|handnum|codenames|banned|qa|terms|abstract|verdict] [--files f1.tex ...]
대상(기본): paper/main.tex, paper/sec/*.tex, paper/tables_v2/*.tex  (numbers_v2.tex·revisions/·autogen/·.bak 제외)
종료 코드 0 = 걸림 0, 1 = 걸림 있음.

허용 표시: 줄 끝 주석 '% num-ok: 이유' (handnum), '% codemap-ok' (codenames, 부록 대응표만),
           '% term-ok: 이유' (terms).
"""
import csv, glob, os, re, sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))


def P(rel):
    return os.path.join(ROOT, rel)


def default_files():
    fs = [P("paper/main.tex")] + sorted(glob.glob(P("paper/sec/*.tex"))) + sorted(glob.glob(P("paper/tables_v2/*.tex")))
    return [f for f in fs if os.path.isfile(f)]


def lines_of(f):
    return open(f, encoding="utf-8", errors="replace").read().splitlines()


def strip_comment(line):
    return re.sub(r"(?<!\\)%.*", "", line)


def tail_comment(line):
    m = re.search(r"(?<!\\)%(.*)$", line)
    return m.group(1) if m else ""


HITS = []


def hit(kind, f, i, msg):
    HITS.append(f"[{kind}] {os.path.relpath(f, ROOT)}:{i}: {msg}")


# ---------------------------------------------------------------- handnum
ARG_CMDS = r"(?:ref|Cref|cref|autoref|label|eqref|cite[a-zA-Z]*|includegraphics|input|include|bibliography|bibliographystyle|usepackage|documentclass|setmainfont|newfontfamily|setlength|vspace|hspace|resizebox|begin|end|newcommand|renewcommand|definecolor|url|href|texttt|multicolumn|setlength|tabcolsep)"


def scrub(s):
    s = re.sub(r"\\cmidrule(\([^)]*\))?\{[^}]*\}", " ", s)
    s = re.sub(r"\\" + ARG_CMDS + r"\*?(\[[^\]]*\])*(\{[^{}]*\})*", " ", s)  # 인자 있는 명령 통째로
    s = re.sub(r"\\[A-Za-z]+\*?", " ", s)                                     # 나머지 명령(매크로 호출 포함)
    s = re.sub(r"\d*\.?\d+\s*(?:\\textwidth|\\columnwidth|\\linewidth|pt|em|ex|in|cm|mm)\b", " ", s)
    s = re.sub(r"\[[^\]]*\]", " ", s)                                          # 선택 인자
    return s


MODEL_RE = re.compile(r"wav2vec~?\s?2\.0|FLoRes-101|large-v3(?:-turbo)?|whisper-small|v3|K-ToBI|S3\.5|F0|RQ[1-4]|L[12]|ISO\s?\d+")


def c_handnum(files):
    for f in files:
        for i, line in enumerate(lines_of(f), 1):
            if "num-ok" in tail_comment(line) or re.match(r"\s*\\(?:re)?newcommand|\s*\\newfontfamily|\s*\\setmainfont", line):
                continue
            s = scrub(strip_comment(line))
            s = re.sub(r"^\s*\(\d\)|(?<=[;,.] )\(\d\)", " ", s)          # 목록 번호 (1)~(9)
            s = MODEL_RE.sub(" ", s)
            for m in re.finditer(r"(?<![A-Za-z0-9.])[+\-−]?\d[\d,]*(?:\.\d+)?\s*(?:\\?%|pp|ms|st|h\b|dB)?", s):
                tok = m.group(0).strip()
                if re.fullmatch(r"(19|20)\d\d[a-z]?", tok):       # 연도(인용 문맥)
                    continue
                hit("handnum", f, i, f"매크로 밖 숫자 '{tok}' — 결과 수치면 매크로로, 정의 상수면 '% num-ok: 이유'")


# ---------------------------------------------------------------- codenames
CODE_RE = re.compile(r"\bC[0-9]′?(?![A-Za-z0-9])|\bC[0-9]'|\bT[1-3]\b|F-H\d*|\bI-\d+|\bAM-\d+|g38f|g35fl|\bwl3t?\b|\bD-V\d|\bK[1-3][sc]?\b|\bH3[abc]\b|\bQ[4-6]a?\b|\bE[1-4]\b")


def c_codenames(files):
    for f in files:
        for i, line in enumerate(lines_of(f), 1):
            if "codemap-ok" in tail_comment(line):
                continue
            s = re.sub(r"\\[A-Za-z]+", " ", strip_comment(line))
            for m in CODE_RE.finditer(s):
                hit("codename", f, i, f"내부 코드명 '{m.group(0)}' — 서술 이름으로")


# ---------------------------------------------------------------- banned (판정기 BANNED 와 같음) + qa
BANNED = [
    (r"\\TODO|\bTODO\b|\bTBD\b|\bXXX\b", "자리표시자"),
    (r"(?i)draft\s*[—-]?\s*not for distribution|\\(?:usepackage|documentclass)\[[^\]]*draft", "초안 표기"),
    (r"(?i)fill (in|with) (the )?actual|placeholder", "자리표시자 문구"),
    (r"(?i)will (be )?review|has not (yet )?been reviewed|authors will", "미래형 검토 문구"),
    (r"research/e\d|\bsrc/|results/v2|tools/verify|_relay/", "내부 파일 경로"),
    (r"(?i)checks and review|reviewer session|cross-check tolerance", "내부 QA 서술"),
]
QA = [r"(?i)context-free|canary|script (inserted|filled|generated the numbers)|cross-?check|tolerance|verifier|automated (consistency|review)",
      r"(?i)pre-?regist", r"(?i)we (will|plan to)|future work|should be (done|examined)",
      r"(?i)abstract and introduction|omit(ted)? (the )?caveat"]


def c_banned(files):
    for f in files:
        for i, line in enumerate(lines_of(f), 1):
            s = strip_comment(line)
            for pat, why in BANNED:
                if re.search(pat, s):
                    hit("banned", f, i, why)


def c_qa(files):
    for f in files:
        for i, line in enumerate(lines_of(f), 1):
            s = strip_comment(line)
            for pat in QA:
                m = re.search(pat, s)
                if m:
                    hit("qa", f, i, f"'{m.group(0)}' — 내부 QA·사전등록 표현·할 일 문장·자기 언급 금지(브리프 5장, 2장 4항)")


# ---------------------------------------------------------------- terms
TERMS = [r"(?i)\b(tense|lax|plain|strong|weak)\s+(stop|consonant|onset)s?\b", r"(?i)\bvoiceless\b|\bvoiced\b|\bvoicing\b",
         r"(?i)\btonogenesis\b"]


def c_terms(files):
    for f in files:
        for i, line in enumerate(lines_of(f), 1):
            if "term-ok" in tail_comment(line):
                continue
            s = re.sub(r"(?i)onset of voicing|voicing onset|onset of (continuous )?(autocorrelation )?voicing|voicing detection|20~ms of continuous autocorrelation voicing", " ", strip_comment(line))
            for pat in TERMS:
                m = re.search(pat, s)
                if m:
                    hit("terms", f, i, f"'{m.group(0)}' — lenis/aspirated/fortis 로. 모음 사이 유성화 문장이면 '% term-ok: intervocalic'")


# ---------------------------------------------------------------- abstract
ACRONYMS = ["ASR", "CER", "VOT", "F0", "LLM", "IPA", "MFA", "LoRA", "RTF", "GPU", "SNR", "AUROC", "CI", "pp", "AP", "E2E", "SSL", "ANSI", "MPS"]


def plain(t):
    return re.sub(r"\\[a-zA-Z]+\*?(\{[^}]*\})?|[{}$]", " ", t)


def c_abstract(files):
    main = P("paper/main.tex")
    if not os.path.isfile(main):
        return
    t = "\n".join(strip_comment(l) for l in lines_of(main))
    ab = re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", t, re.S)
    if not ab:
        hit("abstract", main, 0, "abstract 없음")
        return
    a = ab.group(1)
    nw = len(plain(a).split())
    print(f"abstract words (판정기 방식) = {nw}")
    if not 180 <= nw <= 220:
        hit("abstract", main, 0, f"초록 {nw}단어 (목표 180~220)")
    for ac in ACRONYMS:
        m = re.search(r"(?<![A-Za-z])" + re.escape(ac) + r"(?![A-Za-z])", a)
        if m and not re.search(r"\(" + re.escape(ac) + r"[\),;]", a[: m.end() + 2]):
            hit("abstract", main, 0, f"초록 약어 '{ac}' 첫 등장에 괄호 정의 없음")


# ---------------------------------------------------------------- verdict (status 별 판정어)
VERDICT = re.compile(r"(?i)\b(shows?|showed|demonstrat\w*|improv\w*|significant\w*|outperform\w*|prov(e|es|ed)|confirm(s|ed)?)\b")


def c_verdict(files):
    claims = P("paper/claims_v2.csv")
    if not os.path.isfile(claims):
        return
    st = {r["macro"]: r.get("status", "") for r in csv.DictReader(open(claims, encoding="utf-8"))}
    for f in files:
        txt = "\n".join(strip_comment(l) for l in lines_of(f))
        for sent in re.split(r"(?<=[.!?])\s+", txt):
            ms = re.findall(r"\\([A-Za-z]+)", sent)
            stats = {st[m] for m in ms if m in st}
            v = VERDICT.search(sent)
            if v and stats & {"post_hoc", "reexpression", "desc"}:
                hit("verdict", f, 0, f"{sorted(stats)} 수치가 든 문장에 판정어 '{v.group(0)}': {sent[:90]!r}")
            elif v and "prespecified_secondary" in stats and re.match(r"(?i)significant", v.group(0)):
                hit("verdict", f, 0, f"사전 지정 2차 수치에 'significant': {sent[:90]!r}")



# ---------------------------------------------------------------- body acronyms (본문 첫 등장 정의)
BODY_ACR = ["ASR", "CER", "VOT", "F0", "LLM", "IPA", "MFA", "LoRA", "RTF", "GPU", "SNR", "AUROC", "CI", "CIs", "RQ", "RQs", "AP", "E2E", "SSL", "ANSI", "MPS", "pp"]
BODY_ACR.remove("RQ")  # «RQ1» 같은 번호는 «research questions (RQs)» 정의로 덮는다


def body_in_order():
    main = P("paper/main.tex")
    txt = "\n".join(strip_comment(l) for l in lines_of(main))
    txt = re.sub(r"\\begin\{abstract\}.*?\\end\{abstract\}", " ", txt, flags=re.S)
    def expand(m):
        f = P("paper/" + m.group(1) + ("" if m.group(1).endswith(".tex") else ".tex"))
        return "\n".join(strip_comment(l) for l in lines_of(f)) if os.path.isfile(f) else ""
    for _ in range(2):
        txt = re.sub(r"\\input\{([^}]*)\}", expand, txt)
    return txt


def c_bodyacr(files):
    txt = body_in_order()
    txt = re.sub(r"\\(label|ref|cref|Cref|cite[a-z]*|includegraphics|newcommand)\*?(\[[^\]]*\])*\{[^}]*\}", " ", txt)
    for ac in BODY_ACR:
        mm = re.search(r"(?<![A-Za-z\\])" + re.escape(ac) + r"(?![A-Za-z])", txt)
        if not mm:
            continue
        before = txt[max(0, mm.start() - 1):mm.start()]
        if before != "(":
            hit("bodyacr", P("paper/main.tex"), 0, f"본문 약어 '{ac}' 첫 등장({txt[max(0, mm.start()-50):mm.end()+10]!r})에 '(…)' 정의가 없음")


# ---------------------------------------------------------------- comments (D-V8-22)
CMT_QA = re.compile(r"(?i)\b(check(er)?|lint|build|review(er)?|verif\w*|QA|grep|scripts/|results/|reports/|판정|검사)\b")


def c_comments(files):
    for f in files:
        for i, line in enumerate(lines_of(f), 1):
            c = tail_comment(line)
            if not c:
                continue
            c2 = re.sub(r"(num-ok|term-ok|codemap-ok)\s*:?[^%]*", " ", c)
            m = CMT_QA.search(c2)
            if m:
                hit("comment", f, i, f"주석에 내부 QA·경로 언급 '{m.group(0)}' (D-V8-22): {c.strip()[:70]!r}")


CMDS = {"handnum": c_handnum, "codenames": c_codenames, "banned": c_banned, "qa": c_qa, "terms": c_terms, "abstract": c_abstract, "verdict": c_verdict, "bodyacr": c_bodyacr, "comments": c_comments}

if __name__ == "__main__":
    args = sys.argv[1:]
    cmd = args[0] if args and not args[0].startswith("--") else "all"
    files = default_files()
    if "--files" in args:
        files = [os.path.abspath(x) for x in args[args.index("--files") + 1:]]
    for name, fn in CMDS.items():
        if cmd in ("all", name):
            fn(files)
    for h in HITS:
        print(h)
    print(f"v8_lint {cmd}: 걸림 {len(HITS)}건 (파일 {len(files)}개)")
    sys.exit(1 if HITS else 0)
