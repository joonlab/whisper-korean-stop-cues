#!/usr/bin/env python3
"""V3 turn 112: 사전등록 문서가 가리키는 sha256·커밋 해시를 실제 파일·git 과 대조한다(동결 직전 점검).

규칙
  - 줄에 64자리 16진수가 있으면, 같은 줄의 백틱 경로들 가운데 실제 파일의 sha256 이 그 값과 같은 것이 하나라도 있으면 «일치».
    경로가 없거나 어느 것과도 다르면 «불일치/경로 없음». JSON 안의 값(sha256_of_strata)은 그 JSON 키를 읽어 대조한다.
  - «커밋 xxxxxxx» 꼴의 7~40자리 해시는 git cat-file 로 존재를 확인한다.
  - 자리표시자 grep: TODO|TBD|채울|____|XXX|… (줄임표; 잘린 해시 포함)
usage: <ROOT>/.venv/bin/python <ROOT>/scripts/v2/prereg_verify_refs.py <문서>... → stdout 표 + results/v2/prereg_refs_check.json
"""
import hashlib, json, os, re, subprocess, sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
HEX64 = re.compile(r"\b[0-9a-f]{64}\b")
PATH = re.compile(r"`([A-Za-z0-9_./-]+\.(?:py|json|txt|csv|md))`")
COMMIT = re.compile(r"커밋 ([0-9a-f]{7,40})\b")
PH = re.compile(r"TODO|TBD|채울|____|XXX|…")


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def main(docs):
    rows, commits, ph = [], [], []
    for d in docs:
        for n, line in enumerate(open(d, encoding="utf-8"), 1):
            for m in PH.finditer(line):
                ph.append(dict(doc=os.path.basename(d), line=n, hit=m.group(0)))
            for h in HEX64.findall(line):
                paths = PATH.findall(line)
                res = []
                for p in paths:
                    fp = os.path.join(ROOT, p)
                    if os.path.isfile(fp):
                        s = sha(fp)
                        if s == h:
                            res.append((p, "일치(파일)"))
                        elif p.endswith(".json"):
                            try:
                                js = json.load(open(fp, encoding="utf-8"))
                                if js.get("sha256_of_strata") == h:
                                    res.append((p, "일치(JSON 키 sha256_of_strata)"))
                            except Exception:  # noqa
                                pass
                ok = [r for r in res if r[1].startswith("일치")]
                rows.append(dict(doc=os.path.basename(d), line=n, sha=h, matched_path=ok[0][0] if ok else None,
                                 status=ok[0][1] if ok else ("경로 없음" if not paths else "불일치")))
            for c in COMMIT.findall(line):
                r = subprocess.run(["git", "-C", ROOT, "cat-file", "-t", c], capture_output=True, text=True)
                commits.append(dict(doc=os.path.basename(d), line=n, commit=c, exists=r.stdout.strip() == "commit"))
    out = dict(command="scripts/v2/prereg_verify_refs.py " + " ".join(os.path.relpath(d, ROOT) for d in docs),
               git_commit=subprocess.run(["git", "-C", ROOT, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip(),
               sha_refs=rows, commit_refs=commits, placeholders=ph,
               summary=dict(sha_total=len(rows), sha_matched=sum(r["matched_path"] is not None for r in rows),
                            commits_total=len(commits), commits_exist=sum(c["exists"] for c in commits), placeholders=len(ph)))
    json.dump(out, open(os.path.join(ROOT, "results", "v2", "prereg_refs_check.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("| 문서 | 줄 | sha256(앞 12) | 대조 경로 | 결과 |\n|---|---|---|---|---|")
    for r in rows:
        print(f"| {r['doc']} | {r['line']} | {r['sha'][:12]} | {r['matched_path'] or '-'} | {r['status']} |")
    print("\n커밋 참조:", {c["commit"]: c["exists"] for c in commits})
    print("자리표시자:", ph)
    print("요약:", out["summary"])


if __name__ == "__main__":
    main([os.path.abspath(a) for a in sys.argv[1:]])
