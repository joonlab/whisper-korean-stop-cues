"""V9 검수 원문의 인용문 실재 확인 (turn 152).

표 행의 «quoted text» 열(5번째 열)을 원고 텍스트에서 찾는다.
- 원고 텍스트: pdftotext(읽기 순서, -layout 아님) 출력. 하이픈 줄바꿈을 잇고 공백·따옴표·합자를 정규화한다.
- 심은 결함은 검수자가 본 사본에만 있으므로, 비밀 파일의 (old→new) 를 같은 정규화로 적용한 텍스트에서도 찾는다.
- 인용에 «/» 로 이어 붙인 여러 조각이 있으면 조각마다 찾는다.
사용: /usr/bin/python3 -I v9_quote_check.py <raw.md> <role> <out.md>
"""
import json
import re
import subprocess
import sys
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def norm(s: str) -> str:
    s = unicodedata.normalize("NFKC", s)
    s = s.replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"')
    s = s.replace("−", "-").replace("–", "-").replace("—", "-")
    s = re.sub(r"(\w)-\s*\n\s*(\w)", r"\1\2", s)  # 하이픈 줄바꿈
    s = re.sub(r"[`*$\\]", "", s)
    s = re.sub(r"\s+", " ", s)
    return s.strip().lower()


def main():
    raw, role, out = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3])
    pdf_txt = subprocess.run(["pdftotext", str(ROOT / "paper/main.pdf"), "-"], capture_output=True,
                             check=True).stdout.decode()
    clean = norm(pdf_txt)
    # 심은 결함의 new 조각(정규화, 끝 반쪽 낱말 제외)을 기록해 두고, NOT FOUND 가 그 조각을 품으면 «planted» 로 표시
    sp = ROOT / f"review/v2/phase9_{role}_planted_secret.txt"
    # 2라운드(turn 155)는 심은 결함이 없다: role 에 r2_ 를 붙이면 비밀 파일을 읽지 않는다.
    sec = json.loads(sp.read_text(encoding="utf-8")) if not role.startswith("r2_") else {"repl": []}
    planted_frags = [re.sub(r"\s\S*-$", "", norm(n)) for _o, n in sec["repl"]]
    rows = []
    for line in raw.read_text(encoding="utf-8").splitlines():
        if not line.startswith("|") or re.match(r"\|\s*:?-", line) or line.startswith("| id"):
            continue
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) < 5:
            continue
        rid, quote = cells[0], cells[3]
        frags = [f.strip().strip('"').strip("`").strip('"') for f in re.split(r'"\s*/\s*"|\s/\s', quote)]
        res = []
        for f in frags:
            nf = norm(f).strip('"').strip("'").strip(".").strip()
            nf = re.sub(r"^(\.\.\.|…)\s*|\s*(\.\.\.|…)$", "", nf)
            nf = re.sub(r"\s\S*-$", "", nf)  # 줄 끝 하이픈으로 끊긴 반쪽 낱말
            if not nf:
                continue
            parts = [p.strip() for p in re.split(r"\s*(?:\.\.\.|…)\s*", nf) if p.strip()]
            ok = all(p in clean for p in parts)
            if not ok and any(pf[:25] in nf or nf[:25] in pf for pf in planted_frags):
                ok = "planted"
            res.append((f, ok))
        rows.append((rid, cells[1], res))
    lines = [f"# 인용문 실재 확인: {raw.name}", "",
             "- 원고: `paper/main.pdf` 읽기 순서 텍스트(pdftotext 기본), 하이픈 줄바꿈 잇기·공백 접기·NFKC·따옴표/대시 정규화.",
             "- found=원고에 그대로 있음. NOT FOUND 는 손으로 확인한 결과를 정리본에 적는다(심은 결함 문장은 사본에만 있다).",
             "", "| id | severity | 인용 조각 | 결과 |", "|---|---|---|---|"]
    nf_count = 0
    for rid, sev, res in rows:
        for f, ok in res:
            nf_count += 0 if ok else 1
            tag = "planted(사본에만 있음)" if ok == "planted" else ("found" if ok else "**NOT FOUND**")
            lines.append(f"| {rid} | {sev.strip('*')} | {f[:90].replace('|', '/')} | {tag} |")
    lines += ["", f"- 행 {len(rows)}, 조각 {sum(len(r[2]) for r in rows)}, NOT FOUND {nf_count}."]
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"rows {len(rows)} frags {sum(len(r[2]) for r in rows)} not_found {nf_count}")


if __name__ == "__main__":
    main()
