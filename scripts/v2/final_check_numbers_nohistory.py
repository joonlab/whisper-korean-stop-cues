#!/usr/bin/env python3
"""final_check_numbers_nohistory.py — git 이력이 없는 공개 사본에서 숫자 매크로를 대조한다.

usage: python scripts/v2/final_check_numbers_nohistory.py

v8_numbers.py --check 는 별칭(results/v2/stats/v8_paper_alias.json)을 다시 계산하면서 계획 문서의
첫 커밋 해시·날짜를 `git log`·`git show` 로 읽는다. 이력이 없는 사본에서는 그 git 호출만 돌 수 없다.
여기서는
  1. HASHES.md(계획 커밋 대응표)의 SHA-256 이 prereg_at_commit/ 아래 파일과 같은지 본다.
  2. v8_numbers 의 git() 을 HASHES.md 로 답하는 함수로 바꾼 뒤 원래 check() 를 그대로 부른다.
     (별칭의 4층 합·모델 버전·호출 날짜 등은 원래 코드가 원자료 JSON 에서 다시 계산한다.)
레포(이력 있음)에서는 v8_numbers.py --check 를 쓴다. 이 파일은 공개 사본용이다.
"""
import hashlib
import os
import re
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "scripts/v2"))
import v8_numbers as V  # noqa: E402


def hashes_table():
    rows = []
    for l in open(os.path.join(ROOT, "HASHES.md"), encoding="utf-8"):
        m = re.match(r"\| (.+?) \| (\w{7}) \| `(\w{40})` \| (\d{4}-\d\d-\d\d \d\d:\d\d:\d\d [+-]\d{4}) \| `([^`]+)` \| (\w+) \| `(\w{16})…` \|", l)
        if m:
            rows.append(dict(short=m.group(2), full=m.group(3), date=m.group(4), doc=m.group(5), sha16=m.group(7)))
    return rows


def main():
    rows = hashes_table()
    if not rows:
        print("HASHES.md 를 읽지 못함")
        return 1
    errs = []
    for r in rows:
        f = os.path.join(ROOT, "prereg_at_commit", r["short"], r["doc"])
        got = hashlib.sha256(open(f, "rb").read()).hexdigest()[:16] if os.path.exists(f) else None
        if got != r["sha16"]:
            errs.append(f"{r['doc']}@{r['short']}: sha {got} ≠ HASHES {r['sha16']}")
    first = {r["doc"]: r["full"] for r in rows}
    date = {r["full"]: r["date"] for r in rows}

    def git(*a):
        a = list(a)
        if a[:3] == ["log", "--format=%H", "--reverse"] and a[3] == "--":
            return first.get(a[4], "")
        if a[:3] == ["show", "-s", "--format=%ci"]:
            return date.get(a[3], "")
        if a == ["rev-parse", "HEAD"]:
            return "no-history"
        raise RuntimeError(f"이력 없이 답할 수 없는 git 호출: {a}")

    V.git = git
    rc = V.check()
    if errs:
        print(f"HISTORY-FREE CHECK FAIL {len(errs)}건")
        for e in errs:
            print("  - " + e)
        return 1
    print(f"HISTORY-FREE CHECK: 계획 문서 {len(rows)}개 SHA-256 일치, 별칭은 원래 build_alias() 로 다시 계산")
    return rc


if __name__ == "__main__":
    sys.exit(main())
