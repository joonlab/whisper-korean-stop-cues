"""V9 마감 점검(turn 156): reports/v9_plan.md 완료 기준 A~F 중 스크립트로 셀 수 있는 것을 센다. 결과는 표준 출력(JSON)."""
import csv, hashlib, json, re, subprocess
from pathlib import Path
R = Path(__file__).resolve().parents[2]
def sh(*a): return subprocess.run(["git", "-C", str(R)] + list(a), capture_output=True, text=True).stdout.strip()
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def first_commit_time(rel): 
    o = sh("log", "--format=%ct %h", "--reverse", "--", rel).splitlines()
    return o[0] if o else None
out = {}
for tag, inp in (("r1", "review/v2/phase9_inputs"), ("r2", "review/v2/phase9r2_inputs"), ("r3", "review/v2/phase9r3_inputs")):
    m = R / inp / "MANIFEST.json"
    if not m.exists(): continue
    man = json.loads(m.read_text())
    bad = [k for k, v in man["sha256"].items() if sha(R / inp / k) != v]
    out[f"{tag}_manifest_sha_mismatch"] = bad
    out[f"{tag}_manifest_first_commit"] = first_commit_time(f"{inp}/MANIFEST.json")
for role in ("tacl", "phon", "recalc"):
    out[f"r1_{role}_review_first_commit"] = first_commit_time(f"review/v2/raw/phase9_{role}_review.json")
    out[f"r1_{role}_secret_sha_first_commit"] = first_commit_time(f"review/v2/phase9_{role}_planted_secret.sha256.txt")
    sp = R / f"review/v2/phase9_{role}_planted_secret.txt"
    out[f"r1_{role}_secret_sha_equal"] = sha(sp) == (R / f"review/v2/phase9_{role}_planted_secret.sha256.txt").read_text().strip()
    for tag, pre in (("r1", "phase9"), ("r2", "phase9r2"), ("r3", "phase9r3")):
        j = R / f"review/v2/raw/{pre}_{role}_review.json"; md = R / f"review/v2/{pre}_{role}_raw.md"
        if j.exists() and md.exists():
            out[f"{tag}_{role}_raw_md_equals_json"] = json.loads(j.read_text())["result"].strip() == md.read_text().strip()
res = (R / "reports/review_v2_resolution.md").read_text()
st = {}
for l in res.splitlines():
    m = re.match(r"^\| ((?:[TPRWS]|T2|P2|T3|P3)-\d+|R2) \|", l)
    if m:
        cells = [c.strip() for c in l.split(" | ")]
        s = cells[4].strip("* ") if not m.group(1).startswith(("T2", "P2", "T3", "P3", "R2")) else cells[3].strip("* ")
        st[m.group(1)] = (cells[1], s)
out["resolution_rows"] = len(st)
out["resolution_status_counts"] = dict(__import__("collections").Counter(s for _, s in st.values()))
out["resolution_bad_status"] = [k for k, (_, s) in st.items() if s not in ("fixed", "partly", "rejected", "wontfix", "planted-detected", "fixed(해당 없음)", "fixed**(해당 없음)")]
out["resolution_open_major_critical"] = [k for k, (sev, s) in st.items() if ("major" in sev or "critical" in sev) and s == "open"]
cost = 0.0
for l in (R / "results/v2/costs.jsonl").read_text().splitlines():
    d = json.loads(l)
    if re.search(r"turn 15[1-6]", d.get("note", "")): cost += d["cost_usd"]
out["stage_cost_turn151_156"] = round(cost, 4)
log = (R / "paper/main.log").read_text(errors="replace")
out["log_badness10000"] = log.count("badness 10000"); out["log_underfull_vbox"] = len(re.findall(r"Underfull \\vbox", log))
out["pdf_pages"] = int(re.search(r"Pages:\s+(\d+)", subprocess.run(["/opt/homebrew/bin/pdfinfo", str(R / "paper/main.pdf")], capture_output=True, text=True).stdout).group(1))
print(json.dumps(out, ensure_ascii=False, indent=1))
