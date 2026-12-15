#!/usr/bin/env python3
"""V0 MFA 연기 정렬 (turn 098, 계획서 §3). Zeroth dev 3발화를 korean_mfa 로 정렬하고 음소 tier 를 요약한다.

정렬 입력(.lab = 정답 전사)과 TextGrid(단어 tier = 전사)는 코퍼스 원문이라 git 제외 경로 data/cache/v2_mfa_smoke/ 에만 둔다.
커밋되는 요약 results/v2/phase0/mfa_smoke.json 에는 음소 기호·시간만 싣는다(단어 tier 는 개수만).
MFA 는 전용 conda env 의 절대경로로 부르고, 그 프로세스에만 PATH 앞에 env bin 을 붙인다(시스템·.venv 무변경).
usage: .venv/bin/python scripts/v2/mfa_smoke.py
"""
import json
import os
import re
import subprocess
import time

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
MFA_BIN = os.path.expanduser("~/miniconda3/envs/mfa312/bin")
WORK = os.path.join(ROOT, "data", "cache", "v2_mfa_smoke")
OUTJ = os.path.join(ROOT, "results", "v2", "phase0", "mfa_smoke.json")
# korean_mfa 음소 중 파열음·파찰음(평·격·경, 유성 이음 포함) — 계열 판정용
STOP_CAT = {}
for base in ("p", "t", "k", "tɕ"):
    STOP_CAT[base] = "lenis"            # 어두 평음은 무성 무기 [p t k tɕ]
    STOP_CAT[base + "ʰ"] = "aspirated"
    STOP_CAT[base + "͈"] = "fortis"
for v in ("b", "d", "ɡ", "dʑ"):
    STOP_CAT[v] = "lenis_voiced"        # 모음 사이 평음의 유성 이음


def git_commit():
    r = subprocess.run(["git", "-C", ROOT, "rev-parse", "HEAD"], capture_output=True, text=True)
    return r.stdout.strip()


def parse_textgrid(path):
    """MFA long-format TextGrid → {tier_name: [(xmin, xmax, text), ...]}"""
    tiers, cur, buf = {}, None, {}
    for line in open(path, encoding="utf-8"):
        s = line.strip()
        m = re.match(r'name = "(.*)"', s)
        if m:
            cur = m.group(1)
            tiers[cur] = []
            continue
        m = re.match(r"(xmin|xmax) = ([\d.]+)", s)
        if m and cur is not None:
            buf[m.group(1)] = float(m.group(2))
            continue
        m = re.match(r'text = "(.*)"', s)
        if m and cur is not None:
            tiers[cur].append((buf.get("xmin"), buf.get("xmax"), m.group(1)))
    return tiers


def strip_mod(ph):
    return ph.replace("ʲ", "").replace("ʷ", "").replace("ː", "")


def main():
    man = [json.loads(l) for l in open(os.path.join(ROOT, "data", "manifest.jsonl"), encoding="utf-8")]
    dev = [d for d in man if d["dataset"] == "zeroth" and d["split"] == "dev"]
    spk = dev[0]["speaker"].split(":")[1]
    items = [d for d in dev if d["speaker"].split(":")[1] == spk][:3]
    corpus = os.path.join(WORK, "corpus", spk)
    out = os.path.join(WORK, "aligned")
    os.makedirs(corpus, exist_ok=True)
    for d in items:
        src = os.path.join(ROOT, d["audio"])
        dst = os.path.join(corpus, d["id"] + ".wav")
        if not os.path.exists(dst):
            os.symlink(src, dst)
        with open(os.path.join(corpus, d["id"] + ".lab"), "w", encoding="utf-8") as f:
            f.write(d["ref"])
    env = dict(os.environ, PATH=MFA_BIN + ":/usr/bin:/bin:/usr/sbin:/sbin")
    cmd = [os.path.join(MFA_BIN, "mfa"), "align", os.path.join(WORK, "corpus"), "korean_mfa", "korean_mfa", out,
           "--clean", "--num_jobs", "2", "--overwrite"]
    t0 = time.time()
    r = subprocess.run(cmd, env=env, capture_output=True, text=True)
    elapsed = time.time() - t0
    log = os.path.join(ROOT, "results", "v2", "phase0", "logs", "mfa_align_smoke.log")
    with open(log, "w") as f:
        f.write("$ " + " ".join(cmd) + "\n" + r.stdout[-20000:] + "\n--- stderr ---\n" + r.stderr[-20000:])
    res = dict(command=".venv/bin/python scripts/v2/mfa_smoke.py", mfa_cmd=" ".join(cmd).replace(ROOT + "/", ""),
               git_commit=git_commit(), rc=r.returncode, elapsed_sec=round(elapsed, 1),
               speaker=f"zeroth:{spk}", utt_ids=[d["id"] for d in items], aligned_dir=os.path.relpath(out, ROOT),
               log=os.path.relpath(log, ROOT), utts=[])
    for d in items:
        tg = os.path.join(out, spk, d["id"] + ".TextGrid")
        if not os.path.exists(tg):
            res["utts"].append(dict(id=d["id"], textgrid=None))
            continue
        tiers = parse_textgrid(tg)
        words = tiers.get("words", [])
        phones = [p for p in tiers.get("phones", []) if p[2]]
        stops = []
        for i, (a, b, ph) in enumerate(phones):
            cat = STOP_CAT.get(strip_mod(ph))
            if cat:
                nxt = phones[i + 1][2] if i + 1 < len(phones) else None
                prev_gap = (a - phones[i - 1][1]) if i > 0 else None
                stops.append(dict(phone=ph, category=cat, start=round(a, 3), dur_ms=round((b - a) * 1000, 1),
                                  next_phone=nxt, after_pause=bool(i == 0 or (prev_gap is not None and prev_gap > 0.05))))
        durs = [(b - a) * 1000 for a, b, _ in phones]
        res["utts"].append(dict(
            id=d["id"], textgrid=os.path.relpath(tg, ROOT), n_words=len([w for w in words if w[2]]),
            n_oov_words=sum(1 for w in words if w[2] in ("<unk>", "spn")),
            n_phones=len(phones), n_spn_phones=sum(1 for p in phones if p[2] == "spn"),
            phone_dur_ms=dict(min=round(min(durs), 1), median=round(sorted(durs)[len(durs) // 2], 1),
                              max=round(max(durs), 1)) if durs else None,
            n_distinct_phones=len({p[2] for p in phones}),
            stops=stops))
    allst = [s for u in res["utts"] for s in u.get("stops", [])]
    bycat = {}
    for s in allst:
        bycat.setdefault(s["category"], []).append(s["dur_ms"])
    res["stop_dur_ms_by_category"] = {k: dict(n=len(v), median=round(sorted(v)[len(v) // 2], 1),
                                              min=min(v), max=max(v)) for k, v in sorted(bycat.items())}
    res["status"] = "ok" if r.returncode == 0 and all(u.get("textgrid") for u in res["utts"]) else "failed"
    json.dump(res, open(OUTJ, "w"), ensure_ascii=False, indent=1)
    print(json.dumps({k: res[k] for k in ("status", "rc", "elapsed_sec", "stop_dur_ms_by_category")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
