#!/usr/bin/env python3
"""V2 봉인 합성 격자 (turn 106 지시 1). 측정기(phase2_lib.py)를 동결한 커밋 뒤에 한 번만 돌린다.

Part 1(turn 105)과 다른 생성 매개변수:
  VOT 5·15·…·115 ms (12) — Part 1 의 0·10·…·120 과 겹치지 않음
  파열 모양 2: 'double'(1.5 ms 펄스 두 개, 6 ms 간격 — 연구개음의 이중 파열 흉내) / 'long'(6 ms, 1.5 kHz 고역 통과, 감쇠 τ 2 ms)
    파열 세기는 둘 다 모음 최대 진폭 −8 dB
  모음 2: /i/ (300·2300·3000 Hz) / /o/ (450·800·2800 Hz) — Part 1 은 /a/
  F0 궤적 2: 남 100 Hz → 상승 15 % / 여 240 Hz → 하강 20 %, 둘 다 주기 지터 1 %
  기식 세기: 모음 RMS −10 dB(Part 1 −14 dB), 기식 끝으로 갈수록 세짐(0.7→1.0)
  배경 2: 없음 / 분홍잡음 SNR 20 dB (Part 1 은 백색 25 dB)
  폐쇄 90 ms (Part 1 70 ms), 앞 휴지 120 ms
  «MFA 창»: 10 ms 격자 반올림에 더해 시작·끝 경계에 균등 ±10 ms 오차를 준다(정렬 오차 흉내)
  시드 2개(7, 8) → 12 × 2 × 2 × 2 × 2 × 2 = 384 자극
측정기는 phase2_lib 를 그대로 부른다(A v2 = landmark_a version=2, AutoVOT 15 ms·5 ms). 이 결과로 측정기를 고치지 않는다.
출력: results/v2/phase2/synthetic_check.json 에 part3_heldout 키(같은 파일의 다른 키는 그대로), heldout_rows.csv.
usage: <ROOT>/.venv/bin/python <ROOT>/scripts/v2/phase2_heldout.py
"""
import csv
import hashlib
import json
import os
import sys

import numpy as np
import parselmouth
import scipy.signal as sps
import soundfile as sf

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import phase2_lib as L  # noqa: E402

ROOT = L.ROOT
SR = 16000
WORK = os.path.join(ROOT, "data", "cache", "v2_phase2_heldout")
OUT = os.path.join(ROOT, "results", "v2", "phase2")
VOTS = list(range(5, 116, 10))
BURSTS = ("double", "long")
VOWELS = {"i": [(300, 60), (2300, 100), (3000, 150)], "o": [(450, 70), (800, 80), (2800, 140)]}
F0S = {"male100_rise": (100.0, +0.15), "female240_fall": (240.0, -0.20)}
NOISE = {"none": None, "pink_snr20": 20.0}
SEEDS = [7, 8]


def res(x, f, bw):
    r = np.exp(-np.pi * bw / SR)
    th = 2 * np.pi * f / SR
    return sps.lfilter([1 - r], [1, -2 * r * np.cos(th), r * r], x)


def form(x, fm):
    for f, bw in fm:
        x = res(x, f, bw)
    return x


def pink(n, rng):
    w = rng.standard_normal(n)
    b = [0.049922035, -0.095993537, 0.050612699, -0.004408786]
    a = [1, -2.494956002, 2.017265875, -0.522189400]
    return sps.lfilter(b, a, w)


def vowel(f0, slope, fm, dur, rng):
    n = int(dur * SR)
    t = np.arange(n) / SR
    f = f0 * (1 + slope * t / dur)
    src = np.zeros(n)
    ph, k = 0.0, 0
    while True:
        per = 1.0 / np.interp(ph, t, f) * (1 + 0.01 * rng.standard_normal())
        ph += per
        k = int(ph * SR)
        if k >= n:
            break
        src[k] = 1.0
    src = sps.lfilter([1], [1, -1.88, 0.884], src)
    src = np.diff(src, prepend=0)
    y = form(src, fm)
    env = np.ones(n)
    a = int(0.012 * SR)
    env[:a] = 0.5 - 0.5 * np.cos(np.pi * np.arange(a) / a)
    env[-int(0.02 * SR):] = np.linspace(1, 0, int(0.02 * SR))
    y = y * env
    return y / (np.max(np.abs(y)) + 1e-12)


def stim(vot, burst, vk, fk, nk, seed):
    rng = np.random.default_rng(int(hashlib.sha256(f"{vot}{burst}{vk}{fk}{nk}{seed}".encode()).hexdigest()[:8], 16))
    f0, slope = F0S[fk]
    fm = VOWELS[vk]
    pre, clo = 0.120, 0.090
    tb = pre + clo
    tv = tb + vot / 1000.0
    x = np.zeros(int((tv + 0.25 + 0.1) * SR) + 1)
    v = vowel(f0, slope, fm, 0.25, rng)
    iv = int(round(tv * SR))
    x[iv:iv + len(v)] += v
    vr = np.sqrt(np.mean(v[int(0.03 * SR):] ** 2))
    ib = int(round(tb * SR))
    amp = 10 ** (-8 / 20)
    if burst == "double":
        nb = int(0.0015 * SR)
        for off in (0, int(0.006 * SR)):
            p = rng.standard_normal(nb)
            x[ib + off:ib + off + nb] += amp * p / (np.max(np.abs(p)) + 1e-12)
        bend = ib + int(0.006 * SR) + nb
    else:
        nb = int(0.006 * SR)
        b, a = sps.butter(2, 1500 / (SR / 2), btype="high")
        p = sps.lfilter(b, a, rng.standard_normal(nb)) * np.exp(-np.arange(nb) / (0.002 * SR))
        x[ib:ib + nb] += amp * p / (np.max(np.abs(p)) + 1e-12)
        bend = ib + nb
    alen = iv - bend
    if alen > 0:
        asp = form(rng.standard_normal(alen + 400), fm)[400:]
        asp = asp / (np.sqrt(np.mean(asp ** 2)) + 1e-12) * vr * 10 ** (-10 / 20) * np.linspace(0.7, 1.0, alen)
        x[bend:iv] += asp
    if NOISE[nk] is not None:
        nz = pink(len(x), rng)
        x = x + nz / (np.sqrt(np.mean(nz ** 2)) + 1e-12) * vr * 10 ** (-NOISE[nk] / 20)
    x = x / (np.max(np.abs(x)) + 1e-12) * 0.8
    st = np.floor((tb - clo) * 100) / 100 + rng.uniform(-0.01, 0.01)
    vs = np.round(tv * 100) / 100 + rng.uniform(-0.01, 0.01)
    vs = max(vs, st + 0.02)
    return x, tb, tv, st, vs


def stats(err, thr=20.0):
    n = len(err)
    e = np.array([x for x in err if x is not None])
    out = dict(n=n, n_measured=int(len(e)), fail_rate=round(1 - len(e) / n, 3) if n else None)
    if len(e):
        out.update(bias_ms=round(float(e.mean()), 1), mae_ms=round(float(np.abs(e).mean()), 1),
                   median_abs_err_ms=round(float(np.median(np.abs(e))), 1),
                   gross_err_rate=round(float((np.abs(e) > thr).sum() + (n - len(e))) / n, 3))
    return out


def main():
    os.makedirs(WORK, exist_ok=True)
    log = os.path.join(OUT, "heldout_autovot.log")
    open(log, "w").close()
    rows, items = [], []
    for vot in VOTS:
        for bk in BURSTS:
            for vk in VOWELS:
                for fk in F0S:
                    for nk in NOISE:
                        for sd in SEEDS:
                            x, tb, tv, st, vs = stim(vot, bk, vk, fk, nk, sd)
                            sid = f"h{vot:03d}_{bk}_{vk}_{fk}_{nk}_s{sd}"
                            wav = os.path.join(WORK, sid + ".wav")
                            sf.write(wav, x, SR, subtype="PCM_16")
                            w0, w1, se = st - 0.02, vs + 0.03, vs + 0.08
                            snd = parselmouth.Sound(x, sampling_frequency=SR)
                            fl, ce = L.speaker_f0_range([snd])[:2]
                            A = L.landmark_a(x, SR, w0, w1, snd=snd, floor=fl, ceiling=ce, search_end=se)
                            rows.append(dict(id=sid, vot=vot, burst=bk, vowel=vk, f0=fk, noise=nk, seed=sd, a=A["vot"],
                                             a_fail=A.get("fail") or "", wav=wav))
                            items.append((wav, len(x) / SR, [(round(w0, 4), round(w1, 4))]))
    o15, rc15 = L.autovot_batch(items, os.path.join(WORK, "av15"), log, min_vot=15)
    o5, rc5 = L.autovot_batch(items, os.path.join(WORK, "av5"), log, min_vot=5)
    for r, (wav, _, _) in zip(rows, items):
        r["av15"], r["av5"] = o15[wav][0][2], o5[wav][0][2]

    def err(rr, k):
        return [None if r[k] is None else r[k] - r["vot"] for r in rr]
    resd = {}
    for m in ("a", "av15", "av5"):
        resd[m] = dict(overall=stats(err(rows, m)))
        resd[m]["by_range"] = {nm: stats(err([r for r in rows if lo <= r["vot"] <= hi], m))
                               for nm, (lo, hi) in (("short_5_35", (5, 35)), ("mid_45_75", (45, 75)), ("long_85_115", (85, 115)))}
        resd[m]["by_vot"] = {str(v): stats(err([r for r in rows if r["vot"] == v], m)) for v in VOTS}
        for fac, lv in (("burst", BURSTS), ("vowel", VOWELS), ("f0", F0S), ("noise", NOISE)):
            resd[m]["by_" + fac] = {k: stats(err([r for r in rows if r[fac] == k], m)) for k in lv}
    resd["a_fail_reasons"] = {k: sum(1 for r in rows if r["a_fail"] == k) for k in ("no_burst", "no_voicing")}
    p = os.path.join(OUT, "synthetic_check.json")
    d = json.load(open(p, encoding="utf-8"))
    d["part3_heldout"] = dict(
        command=".venv/bin/python scripts/v2/phase2_heldout.py", git_commit=L.git_commit(),
        measurer_file_sha256=hashlib.sha256(open(os.path.join(ROOT, "scripts", "v2", "phase2_lib.py"), "rb").read()).hexdigest(),
        design=dict(vot_ms=VOTS, burst=BURSTS, vowels={k: [f for f, _ in v] for k, v in VOWELS.items()}, f0=F0S, noise=NOISE,
                    seeds=SEEDS, n_stimuli=len(rows), burst_db=-8, aspiration_db_re_vowel=-10, closure_ms=90,
                    window_boundary_jitter_ms="uniform ±10 (start, end)"),
        autovot_rc={"15": rc15, "5": rc5}, results=resd,
        rule="측정기 동결 커밋 뒤 한 번만 실행. 이 결과로 측정기를 고치지 않는다.")
    json.dump(d, open(p, "w"), ensure_ascii=False, indent=1, default=float)
    with open(os.path.join(OUT, "heldout_rows.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "vot_true", "burst", "vowel", "f0", "noise", "seed", "vot_landmark_a_ms", "vot_autovot15_ms", "vot_autovot5_ms", "a_fail"])
        for r in rows:
            w.writerow([r["id"], r["vot"], r["burst"], r["vowel"], r["f0"], r["noise"], r["seed"],
                        *[None if r[k] is None else round(r[k], 1) for k in ("a", "av15", "av5")], r["a_fail"]])
    print(json.dumps({m: resd[m]["by_range"] for m in ("a", "av15", "av5")}, ensure_ascii=False))
    print(json.dumps({m: {k: (v.get("bias_ms"), v.get("mae_ms"), v.get("fail_rate")) for k, v in resd[m]["by_burst"].items()} for m in ("a", "av15")}))


if __name__ == "__main__":
    main()
