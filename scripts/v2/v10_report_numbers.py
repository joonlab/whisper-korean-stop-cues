#!/usr/bin/env python3
"""v10_report_numbers.py — REPORT_KO_v2.md 의 숫자가 모두 출처와 맞는지 본다. 표준 라이브러리만.

usage: /usr/bin/python3 scripts/v2/v10_report_numbers.py [--md OUT.md] [REPORT]   (기본 REPORT = <ROOT>/REPORT_KO_v2.md)
종료 코드: «출처 없음» 0 이고 «불일치» 0 이면 0, 아니면 1.

■ 보고서 쓰는 법(태그)
  숫자 뒤에 〔출처1; 출처2; …〕 를 붙인다. 태그 하나는 «직전 태그(또는 줄 처음) 뒤로 이 태그 앞까지»의
  숫자 토큰 중 **마지막 k 개**를 출처 k 개에 차례로 맞춘다. 그 구간의 나머지 숫자 토큰은 «출처 없음».
  출처 종류:
    \\Macro                    paper/numbers_v2.tex 의 매크로 값
    json:<경로>:<점 키>[*100]   결과 JSON 의 값(필요하면 100 배)
    costs:<total|gemini|claude|v10>   results/v2/costs.jsonl 합(USD). v10 = turn 159 이후 줄(ts ≥ 2026-11-30T18:2x) 합
    cmd:<이름>                 이 스크립트가 그 자리에서 재는 값(아래 FACTS)
    doc:<경로>                 그 파일 본문에 같은 숫자 문자열이 있으면 일치(약한 확인 — 규칙 문서 인용용)

■ 일치 규칙(반올림)
  - \\Macro: 보고 숫자 문자열이 매크로 문자열과 **글자 그대로** 같아야 한다($-$ → −, 천 단위 쉼표 포함).
    보고에서 다시 반올림하지 않는다. 다른 자릿수가 필요하면 json: 으로 원천을 직접 대야 한다.
  - json:/costs:/cmd: : 보고 숫자의 소수 자릿수 d 로 원천 값을 ROUND_HALF_UP 한 문자열과 같아야 한다.
    원천 값이 정수가 아닌데 d = 0 이면 «자릿수 부족»으로 불일치(0.4 를 0 으로 통과시키지 않는다).
  - doc: : 보고 숫자 문자열(부호·쉼표 그대로)이 파일 안에 숫자 경계로 나타나면 일치.

■ 숫자가 아닌 토큰(세지 않음) — 먼저 공백으로 지운다
  - 인라인 코드 `…`, 태그 〔…〕 자체
  - 날짜 YYYY-MM-DD·YYYY-MM-DDTHH:MM, «YYYY년», «M월 D일», «M/D», 시각 HH:MM
  - 절·장 번호: §1.2, «3절», «2장», 줄 처음 목록 번호(«1. », «## 2. »), 마크다운 표 첫 칸의 번호
  - 쪽·행·표·그림: «13쪽», «2~3쪽», «8·9행», «52행»(뒤에 한글이 바로 이어지지 않을 때), «표 9», «그림 8»
  - 인용 연도: «et al. 2026», «(2006)»
  - 식별자: 글자·하이픈·점에 붙은 숫자는 토큰이 아니다(RQ1·V10·D-V10-1·W-12·P2-1·large-v3·F0·K1s·turn 158 의 158 은 아래 규칙)
  - «turn N», 커밋 해시(7~40자 16진, 글자 포함)
  이 목록 밖 숫자는 모두 세고, 출처가 없으면 «출처 없음»이다.
"""
import argparse
import datetime
import decimal
import glob
import json
import os
import re
import subprocess
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
D = decimal.Decimal

NUM = re.compile(r"(?<![\w.\-/−+])[−+]?\d{1,3}(?:,\d{3})+(?:\.\d+)?(?![\w])|(?<![\w.\-/−+])[−+]?\d+(?:\.\d+)?(?![\w])")
TAG = re.compile(r"〔([^〕]*)〕")
EXCL = [
    r"`[^`]*`",
    r"\d{4}-\d{2}-\d{2}(?:T\d{2}:\d{2}(?::\d{2})?)?",
    r"\d{4}년", r"\d{1,2}월\s*\d{1,2}일", r"(?<![\d.])\d{1,2}/\d{1,2}(?![\d/])", r"(?<!\d)\d{1,2}:\d{2}(?!\d)",
    r"§\s*\d+(?:\.\d+)*", r"\d+\s*(?:절|장)(?![가-힣])",
    r"^\s*(?:#+\s*)?\d+\.\s", r"^\|\s*\d+\s*\|",
    r"\d+\s*~\s*\d+\s*쪽", r"\d+(?:·\d+)+\s*(?:행|쪽|절)", r"\d+\s*(?:쪽|행)(?![가-힣])",
    r"(?:표|그림|Table|Figure)\s*\d+", r"turn\s*\d+",
    r"(?<=et al\. )(?:19|20)\d{2}", r"\((?:19|20)\d{2}\)",
    r"\b(?=[0-9a-f]*[a-f])[0-9a-f]{7,40}\b",
]
EXCL_RE = [re.compile(p, re.M) for p in EXCL]


def macros():
    m = {}
    for line in open(os.path.join(ROOT, "paper/numbers_v2.tex"), encoding="utf-8"):
        g = re.match(r"\\newcommand\{\\(\w+)\}\{(.*)\}\s*$", line.strip())
        if g:
            m[g.group(1)] = g.group(2).replace("$-$", "−").replace("$+$", "+")
    return m


def costs(kind):
    t = D(0)
    for line in open(os.path.join(ROOT, "results/v2/costs.jsonl"), encoding="utf-8"):
        line = line.strip()
        if not line:
            continue
        d = json.loads(line)
        p = d.get("provider", "")
        if kind == "gemini" and p != "gemini":
            continue
        if kind == "claude" and not p.startswith("anthropic"):
            continue
        if kind == "v10" and d.get("ts", "") < "2026-11-30T18:20":
            continue
        t += D(str(d.get("cost_usd") or 0))
    return t


def fact(name):
    if name == "pages":
        out = subprocess.run(["pdfinfo", os.path.join(ROOT, "paper/main.pdf")], capture_output=True, text=True).stdout
        return D(re.search(r"Pages:\s+(\d+)", out).group(1))
    if name == "ckpt_gb":   # du -sk 를 GB(10^9) 로
        out = subprocess.run(["du", "-sk", os.path.join(ROOT, "ckpt")], capture_output=True, text=True).stdout
        return D(out.split()[0]) * 1024 / D(10) ** 9
    if name == "ckpt_gib":
        out = subprocess.run(["du", "-sk", os.path.join(ROOT, "ckpt")], capture_output=True, text=True).stdout
        return D(out.split()[0]) / D(1024 * 1024)
    if name == "rv9_dirs":
        return D(len(glob.glob("/private/tmp/rv9_*")))
    if name == "review_rows":
        s = open(os.path.join(ROOT, "reports/review_v2_resolution.md"), encoding="utf-8").read()
        return D(len(re.findall(r"^\|\s*[A-Z]+\d*-\d+", s, re.M)))
    if name == "review_open":
        s = open(os.path.join(ROOT, "reports/review_v2_resolution.md"), encoding="utf-8").read()
        return D(len(re.findall(r"\|\s*open\s*\|", s, re.I)))
    if name == "macro_count":
        return D(len(macros()))
    if name == "costs_lines":
        return D(sum(1 for l in open(os.path.join(ROOT, "results/v2/costs.jsonl")) if l.strip()))
    raise KeyError(name)


def jget(path, key):
    d = json.load(open(os.path.join(ROOT, path), encoding="utf-8"))
    for k in key.split("."):
        if isinstance(d, list):
            d = d[int(k)]
        else:
            d = d[k]
    return d


def ndec(tok):
    return len(tok.split(".")[1]) if "." in tok else 0


def to_dec(tok):
    return D(tok.replace("−", "-").replace(",", "").replace("+", ""))


def check(tok, src, M):
    """(갈래, 일치여부, 설명)"""
    if src.startswith("\\"):
        name = src[1:]
        if name not in M:
            return "macro", False, f"매크로 없음 {name}"
        want = M[name]
        return "macro", tok == want, f"매크로 {want}"
    if src.startswith("json:"):
        body = src[5:]
        scale = 1
        if body.endswith("*100"):
            body, scale = body[:-4], 100
        path, key = body.rsplit(":", 1)
        v = D(str(jget(path, key))) * scale
        kind = "json"
    elif src.startswith("costs:"):
        v, kind = costs(src[6:]), "other"
    elif src.startswith("cmd:"):
        v, kind = fact(src[4:]), "other"
    elif src.startswith("doc:"):
        text = open(os.path.join(ROOT, src[4:]), encoding="utf-8").read().replace("$-$", "−")
        ok = re.search(r"(?<![\d.])" + re.escape(tok) + r"(?![\d])", text) is not None
        return "other", ok, f"doc {src[4:]}"
    else:
        return "unknown", False, f"출처 형식 모름 {src}"
    d = ndec(tok)
    if d == 0 and v != v.to_integral_value():
        return kind, False, f"자릿수 부족(원천 {v})"
    q = v.quantize(D(1).scaleb(-d), rounding=decimal.ROUND_HALF_UP)
    return kind, q == to_dec(tok), f"원천 {v} → {q}"


def blank(s, pats):
    for p in pats:
        s = p.sub(lambda m: " " * len(m.group(0)), s)
    return s


def run(report):
    M = macros()
    lines = open(report, encoding="utf-8").read().split("\n")
    res = []  # dict(line, tok, src, kind, ok, note)
    in_code = False
    for ln, raw in enumerate(lines, 1):
        if raw.strip().startswith("```"):
            in_code = not in_code
            continue
        if in_code:
            continue
        raw = blank(raw, [EXCL_RE[0]])          # 인라인 코드 안의 태그·숫자는 보지 않는다
        tags = list(TAG.finditer(raw))
        clean = blank(raw, [TAG] + EXCL_RE)
        prev = 0
        spans = [(t.start(), t.end(), [x.strip() for x in t.group(1).split(";") if x.strip()]) for t in tags]
        spans.append((len(raw), len(raw), []))
        for st, en, srcs in spans:
            toks = [m.group(0) for m in NUM.finditer(clean[prev:st])]
            k = len(srcs)
            if k > len(toks):
                res.append(dict(line=ln, tok="(없음)", src=";".join(srcs), kind="unknown", ok=False,
                                note=f"태그 출처 {k}개 > 앞 숫자 {len(toks)}개"))
                srcs = srcs[:len(toks)]
                k = len(toks)
            head, tail = toks[:len(toks) - k], toks[len(toks) - k:]
            for t in head:
                res.append(dict(line=ln, tok=t, src="", kind="none", ok=False, note="출처 없음"))
            for t, s in zip(tail, srcs):
                try:
                    kind, ok, note = check(t, s, M)
                except Exception as e:  # noqa
                    kind, ok, note = "unknown", False, f"오류 {e!r}"
                res.append(dict(line=ln, tok=t, src=s, kind=kind, ok=ok, note=note))
            prev = en
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("report", nargs="?", default=os.path.join(ROOT, "REPORT_KO_v2.md"))
    ap.add_argument("--md")
    a = ap.parse_args()
    res = run(a.report)
    cnt = {"macro": 0, "json": 0, "other": 0}
    bad = [r for r in res if r["kind"] != "none" and not r["ok"]]
    none = [r for r in res if r["kind"] == "none"]
    for r in res:
        if r["ok"]:
            cnt[r["kind"]] = cnt.get(r["kind"], 0) + 1
    summary = (f"숫자 토큰 {len(res)} · 매크로 일치 {cnt['macro']} · JSON 일치 {cnt['json']} · "
               f"비원고(장부·명령·문서) 일치 {cnt['other']} · 출처 없음 {len(none)} · 불일치 {len(bad)}")
    print(summary)
    for r in none + bad:
        print(f"  L{r['line']}  {r['tok']}  [{r['src'] or '-'}]  {r['note']}")
    if a.md:
        with open(a.md, "w", encoding="utf-8") as f:
            f.write(f"<!-- 생성: scripts/v2/v10_report_numbers.py {os.path.relpath(a.report, ROOT)} · "
                    f"{datetime.datetime.now().strftime('%Y-%m-%d %H:%M')} -->\n")
            f.write(f"- {summary}\n\n| 줄 | 숫자 | 출처 | 갈래 | 판정 | 비고 |\n|---|---|---|---|---|---|\n")
            for r in res:
                f.write(f"| {r['line']} | {r['tok']} | `{r['src'] or '-'}` | {r['kind']} | {'○' if r['ok'] else '✗'} | {r['note']} |\n")
    sys.exit(0 if not bad and not none else 1)


if __name__ == "__main__":
    main()
