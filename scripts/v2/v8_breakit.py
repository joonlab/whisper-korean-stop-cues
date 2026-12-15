#!/usr/bin/env python3
"""v8_breakit.py — 수치·인용·문구 검사 사슬을 일부러 깨뜨려 잡히는지 본다 (V8 turn 149).

시험마다: 대상 파일을 scratch 사본으로 떠 두고 → 고치고 → v8_numbers.py --check · v8_lint.py all · check_v2.py V8 을 돌리고
→ 사본에서 내용을 되돌린다(rm 없음). 판정기(tools/verify/check_v2.py)는 읽기만 한다.
출력: reports/v8_breakit.md
usage: .venv/bin/python scripts/v2/v8_breakit.py <scratch 폴더 절대경로>
"""
import os, shutil, subprocess, sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
PY = os.path.join(ROOT, ".venv/bin/python")
SCR = sys.argv[1]
os.makedirs(SCR, exist_ok=True)


def P(rel):
    return os.path.join(ROOT, rel)


def run():
    env = dict(os.environ, RELAY_ROOT=ROOT)
    out = {}
    for name, cmd in (("numbers --check", [PY, P("scripts/v2/v8_numbers.py"), "--check"]),
                      ("v8_lint", ["/usr/bin/python3", P("scripts/v2/v8_lint.py"), "all"]),
                      ("check_v2 V8", ["/usr/bin/python3", P("tools/verify/check_v2.py"), "V8"])):
        r = subprocess.run(cmd, capture_output=True, text=True, env=env)
        txt = (r.stdout + r.stderr).strip().splitlines()
        out[name] = (r.returncode, [l for l in txt if l.strip()][-6:])
    return out


def mutate(rel, old, new):
    t = open(P(rel), encoding="utf-8").read()
    assert t.count(old) >= 1, (rel, old)
    open(P(rel), "w", encoding="utf-8").write(t.replace(old, new, 1))


TESTS = [
    ("a", "claims 한 행 값을 반올림 경계 밖으로(0.58 → 0.57, tex·claims 둘 다 같게 바꿔 JSON 대조만 남김)",
     [("paper/claims_v2.csv", "RqOneShareWlThreeClean,0.58,", "RqOneShareWlThreeClean,0.57,"),
      ("paper/numbers_v2.tex", "\\newcommand{\\RqOneShareWlThreeClean}{0.58}", "\\newcommand{\\RqOneShareWlThreeClean}{0.57}")]),
    ("b", "claims 한 행의 source key 를 없는 키로",
     [("paper/claims_v2.csv", "rq1.wl3|clean|test.share_of_char_errors.delta,", "rq1.wl3|clean|test.share_of_char_errors.deltaX,")]),
    ("c", "본문에 손 숫자 한 줄(«12.3\\%»)",
     [("paper/sec/04_rq1.tex", "Series confusions were rare.", "Series confusions were rare. In one subset the share was 12.3\\%.")]),
    ("d", "장부·bib 에 없는 인용 키",
     [("paper/sec/04_rq1.tex", "Series confusions were rare.", "Series confusions were rare \\citep{ghost2026missing}.")]),
    ("e", "금지 문구(placeholder)를 주석이 아닌 본문에",
     [("paper/sec/04_rq1.tex", "Series confusions were rare.", "Series confusions were rare (placeholder).")]),
]

KEYS = {"a": "원고", "b": "못 읽음", "c": "handnum", "d": "인용", "e": "자리표시자"}


def main():
    rows = []
    for tid, desc, muts in TESTS:
        backups = []
        for rel, _, _ in muts:
            b = os.path.join(SCR, f"breakit_{tid}_" + rel.replace("/", "__"))
            if rel not in [r for r, _ in backups]:
                shutil.copyfile(P(rel), b)
                backups.append((rel, b))
        try:
            for rel, old, new in muts:
                mutate(rel, old, new)
            res = run()
        finally:
            for rel, b in backups:
                shutil.copyfile(b, P(rel))
        cells = []
        for name in ("numbers --check", "v8_lint", "check_v2 V8"):
            rc, lines = res[name]
            hit = [l for l in lines if KEYS[tid] in l or ("FAIL" in l and tid in "ab" and name != "v8_lint")]
            cells.append(f"rc={rc}; " + (" / ".join(l.strip()[:110] for l in (hit or lines[-2:]))).replace("|", "/"))
        rows.append(f"| {tid} | {desc} | " + " | ".join(cells) + " |")
        print(tid, [res[n][0] for n in res])
    out = ["# V8 깨뜨리기 (turn 149, scripts/v2/v8_breakit.py)", "",
           "- 시험마다 대상 파일을 scratch 사본으로 떠 두고 고친 뒤 세 검사를 돌리고, 사본에서 되돌렸다. 판정기 파일은 읽기만 했다.",
           "- 칸: 종료 코드(rc, 0 = 통과)와 그 시험에 해당하는 출력 줄. 잡았으면 rc≠0 이고 줄에 원인이 나온다.", "",
           "| 시험 | 내용 | v8_numbers --check | v8_lint all | check_v2 V8 |", "|---|---|---|---|---|"] + rows
    open(P("reports/v8_breakit.md"), "w", encoding="utf-8").write("\n".join(out) + "\n")


if __name__ == "__main__":
    main()
