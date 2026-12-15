#!/usr/bin/env python3
"""V0 AutoVOT 연기 측정 (turn 098, 계획서 §3·§8).

A. 동봉 시험 데이터(영어, 수동 VOT tier 있음) 사본에서 기본 모델로 decode → 수동값과의 오차(바이너리 동작 확인용).
B. MFA 연기 정렬(results/v2/phase0/mfa_smoke.json) 첫 발화의 평·격·경 파열음 4개 주변 창으로 decode.
AutoVOT 는 입력 TextGrid 를 덮어쓰므로 사본만 쓴다(data/cache/v2_autovot_smoke/, git 제외). 원문 없음.
AutoVOT: ~/opt/autovot (태그 0.94.1, LGPL-3.0), 전용 venv ~/opt/autovot/.venv.
usage: .venv/bin/python scripts/v2/autovot_smoke.py
"""
import glob
import json
import os
import re
import shutil
import subprocess

import soundfile as sf

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
AV = os.path.expanduser("~/opt/autovot")
AVPY = os.path.join(AV, ".venv", "bin", "python")
AVBIN = os.path.join(AV, "autovot", "bin")
MODEL = os.path.join(AVBIN, "models", "vot_predictor.amanda.max_num_instances_1000.model")
WORK = os.path.join(ROOT, "data", "cache", "v2_autovot_smoke")
OUTJ = os.path.join(ROOT, "results", "v2", "phase0", "autovot_smoke.json")
LOG = os.path.join(ROOT, "results", "v2", "phase0", "logs", "autovot_smoke.log")


def run(args, logf):
    env = dict(os.environ, PATH=AVBIN + ":" + os.path.join(AV, ".venv", "bin") + ":/usr/bin:/bin")
    r = subprocess.run([AVPY, os.path.join(AVBIN, "auto_vot_decode.py")] + args, env=env,
                       capture_output=True, text=True)
    logf.write("$ auto_vot_decode.py " + " ".join(a.replace(ROOT + "/", "") for a in args) + "\n")
    logf.write(r.stdout[-8000:] + "\n--- stderr ---\n" + r.stderr[-8000:] + "\n")
    return r.returncode


def tiers_of(path):
    """long-format TextGrid → {tier: [(xmin, xmax, text)]}"""
    tiers, cur, buf = {}, None, {}
    for line in open(path, encoding="utf-8", errors="replace"):
        s = line.strip()
        m = re.match(r'name = "(.*)"', s)
        if m:
            cur = m.group(1).strip()
            tiers[cur] = []
            continue
        m = re.match(r"(xmin|xmax) = ([\d.]+)", s)
        if m and cur:
            buf[m.group(1)] = float(m.group(2))
            continue
        m = re.match(r'text = "(.*)"', s)
        if m and cur:
            tiers[cur].append((buf.get("xmin"), buf.get("xmax"), m.group(1).strip()))
    return tiers


def write_window_tg(path, dur, wins):
    iv = []
    t = 0.0
    for a, b in wins:
        if a > t:
            iv.append((t, a, ""))
        iv.append((a, b, "stop"))
        t = b
    if t < dur:
        iv.append((t, dur, ""))
    lines = ['File type = "ooTextFile"', 'Object class = "TextGrid"', "", "xmin = 0", f"xmax = {dur}",
             "tiers? <exists>", "size = 1", "item []:", "    item [1]:", '        class = "IntervalTier"',
             '        name = "window"', "        xmin = 0", f"        xmax = {dur}",
             f"        intervals: size = {len(iv)}"]
    for k, (a, b, x) in enumerate(iv, 1):
        lines += [f"        intervals [{k}]:", f"            xmin = {a}", f"            xmax = {b}",
                  f'            text = "{x}"']
    open(path, "w").write("\n".join(lines) + "\n")


def main():
    os.makedirs(WORK, exist_ok=True)
    res = dict(command=".venv/bin/python scripts/v2/autovot_smoke.py", autovot_dir=AV, autovot_tag="0.94.1",
               model=os.path.basename(MODEL), git_commit=subprocess.run(
                   ["git", "-C", ROOT, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip())
    with open(LOG, "w") as logf:
        # ---- A. 동봉 영어 시험 데이터
        da = os.path.join(WORK, "A_bundled")
        os.makedirs(da, exist_ok=True)
        wl, tl = [], []
        for tg in sorted(glob.glob(os.path.join(AVBIN, "test_data_in", "*.TextGrid"))):
            wav = tg[:-9] + ".wav"
            if os.path.exists(wav):
                shutil.copy(tg, da)
                shutil.copy(wav, da)
                wl.append(os.path.join(da, os.path.basename(wav)))
                tl.append(os.path.join(da, os.path.basename(tg)))
        open(os.path.join(da, "wavs.txt"), "w").write("\n".join(wl) + "\n")
        open(os.path.join(da, "tgs.txt"), "w").write("\n".join(tl) + "\n")
        rc_a = run(["--vot_tier", "vot", "--vot_mark", "vot", os.path.join(da, "wavs.txt"),
                    os.path.join(da, "tgs.txt"), MODEL], logf)
        errs, sgn = [], []
        for tg in tl:
            t = tiers_of(tg)
            man = [(a, b) for a, b, x in t.get("vot", []) if x]
            pred = [(a, b) for a, b, x in t.get("AutoVOT", []) if x == "pred"]
            for (ma, mb) in man:
                near = [p for p in pred if p[0] < mb and p[1] > ma]  # 구간이 겹치는 예측
                if near:
                    pa, pb = near[0]
                    errs.append(abs((pb - pa) - (mb - ma)) * 1000)
                    sgn.append(((pb - pa) - (mb - ma)) * 1000)
        res["A_bundled_english"] = dict(rc=rc_a, n_files=len(tl), n_matched=len(errs),
                                        mae_ms=round(sum(errs) / len(errs), 2) if errs else None,
                                        mean_signed_ms=round(sum(sgn) / len(sgn), 2) if sgn else None,
                                        note="동봉 시험 데이터·기본 모델: 바이너리가 도는지 확인용. 동봉 vot 구간은 10 ms 격자이고 "
                                             "예측보다 일관되게 길어, 정밀 수동 VOT 인지 확인하지 못했다 → 정확도 지표로 쓰지 않는다")
        # ---- B. 한국어 파열음 4개
        ms = json.load(open(os.path.join(ROOT, "results", "v2", "phase0", "mfa_smoke.json")))
        u = ms["utts"][0]
        picks, seen = [], set()
        for s in u["stops"]:
            if s["category"] in ("lenis", "aspirated", "fortis") and (s["category"] not in seen or len(picks) < 4):
                if all(abs(s["start"] - p["start"]) > 0.15 for p in picks):
                    picks.append(s)
                    seen.add(s["category"])
            if len(picks) >= 4:
                break
        db = os.path.join(WORK, "B_korean")
        os.makedirs(db, exist_ok=True)
        src = os.path.join(ROOT, "data", "audio", "zeroth", "dev", u["id"] + ".wav")
        wav = os.path.join(db, u["id"] + ".wav")
        shutil.copy(src, wav)
        info = sf.info(wav)
        dur = info.frames / info.samplerate
        # 창: MFA 파열음 시작 −20 ms ~ 다음 음소(모음) 시작 +30 ms
        wins = [(round(max(0, p["start"] - 0.02), 3), round(p["start"] + p["dur_ms"] / 1000 + 0.03, 3)) for p in picks]
        tg = os.path.join(db, u["id"] + ".TextGrid")
        write_window_tg(tg, dur, wins)
        open(os.path.join(db, "wavs.txt"), "w").write(wav + "\n")
        open(os.path.join(db, "tgs.txt"), "w").write(tg + "\n")
        csvp = os.path.join(db, "pred.csv")
        rc_b = run(["--window_tier", "window", "--window_mark", "stop", "--csv_file", csvp,
                    os.path.join(db, "wavs.txt"), os.path.join(db, "tgs.txt"), MODEL], logf)
        preds = [(a, b) for a, b, x in tiers_of(tg).get("AutoVOT", []) if x == "pred"]
        out = []
        for p, (wa, wb) in zip(picks, wins):
            inwin = [q for q in preds if wa - 1e-3 <= q[0] <= wb + 1e-3]
            out.append(dict(phone=p["phone"], category=p["category"], mfa_start=p["start"], mfa_dur_ms=p["dur_ms"],
                            window=[wa, wb], autovot_vot_ms=round((inwin[0][1] - inwin[0][0]) * 1000, 1) if inwin else None,
                            autovot_burst=round(inwin[0][0], 3) if inwin else None))
        res["B_korean"] = dict(rc=rc_b, utt_id=u["id"], samplerate=info.samplerate, channels=info.channels,
                               tokens=out, csv=os.path.relpath(csvp, ROOT) if os.path.exists(csvp) else None)
    res["log"] = os.path.relpath(LOG, ROOT)
    res["status"] = "ok" if rc_a == 0 and rc_b == 0 and any(t["autovot_vot_ms"] for t in res["B_korean"]["tokens"]) else "failed"
    json.dump(res, open(OUTJ, "w"), ensure_ascii=False, indent=1)
    print(json.dumps(dict(status=res["status"], A=res["A_bundled_english"], B=res["B_korean"]["tokens"]), ensure_ascii=False))


if __name__ == "__main__":
    main()
