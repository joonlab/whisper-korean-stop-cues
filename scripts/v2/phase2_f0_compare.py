#!/usr/bin/env python3
"""V2 F0 추정 대안 비교 (turn 105 지시 2, 갈림길 2). 연기 20발화(Zeroth dev clean, 화자 20)에서
  ac1 = parselmouth 자기상관 1단계(75–600 Hz) / ac2 = 화자별 2단계(floor 0.75·q15, ceiling 1.5·q85) / pyin = librosa.pyin(60–500 Hz)
를 10 ms 간격으로 돌려 (a) 옥타브 점프 비율(연속 유성 프레임 사이 |log2 비| > 0.6), (b) 유성 프레임 수, (c) ac2 와 pyin 의 같은 프레임 차(반음),
(d) 토큰 W1 창(유성 시작 +10~30 ms) F0 의 ac2↔pyin 차, (e) 계산 시간을 낸다. 출력 results/v2/phase2/smoke/f0_compare.json.
usage: <ROOT>/.venv/bin/python <ROOT>/scripts/v2/phase2_f0_compare.py
"""
import csv
import json
import os
import sys
import time

import numpy as np
import parselmouth
import soundfile as sf

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import phase2_lib as L  # noqa: E402

ROOT = L.ROOT
OUT = os.path.join(ROOT, "results", "v2", "phase2", "smoke")


def jumps(f):
    v = f > 0
    pairs = v[1:] & v[:-1]
    if pairs.sum() == 0:
        return 0, 0
    r = np.abs(np.log2(f[1:][pairs] / f[:-1][pairs]))
    return int((r > 0.6).sum()), int(pairs.sum())


def main():
    import librosa
    toks = list(csv.DictReader(open(os.path.join(OUT, "tokens_smoke.csv"), encoding="utf-8")))
    utts = sorted({t["token_id"].split("#")[0] for t in toks})
    agg = {m: dict(jumps=0, pairs=0, voiced=0, sec=0.0) for m in ("ac1", "ac2", "pyin")}
    frame_diff, tok_diff = [], []
    for u in utts:
        x, sr = sf.read(os.path.join(ROOT, "data", "audio", "zeroth", "dev", u + ".wav"), dtype="float64")
        x = x if x.ndim == 1 else x.mean(axis=1)
        snd = parselmouth.Sound(x, sampling_frequency=sr)
        t0 = time.time()
        p1 = snd.to_pitch_ac(time_step=0.01, pitch_floor=75, pitch_ceiling=600)
        agg["ac1"]["sec"] += time.time() - t0
        f1 = p1.selected_array["frequency"]
        t0 = time.time()
        fl, ce, _ = L.speaker_f0_range([snd])
        p2 = snd.to_pitch_ac(time_step=0.01, pitch_floor=fl, pitch_ceiling=ce)
        agg["ac2"]["sec"] += time.time() - t0
        f2, tt = p2.selected_array["frequency"], p2.xs()
        t0 = time.time()
        fp, vf, vp = librosa.pyin(x.astype(np.float32), fmin=60, fmax=500, sr=sr, frame_length=1024, hop_length=160)
        agg["pyin"]["sec"] += time.time() - t0
        fp = np.nan_to_num(fp) * vf
        pt = np.arange(len(fp)) * 160 / sr
        for m, f in (("ac1", f1), ("ac2", f2), ("pyin", fp)):
            j, n = jumps(np.asarray(f))
            agg[m]["jumps"] += j
            agg[m]["pairs"] += n
            agg[m]["voiced"] += int((np.asarray(f) > 0).sum())
        fpi = np.interp(tt, pt, fp)
        both = (f2 > 0) & (fpi > 0)
        frame_diff += (12 * np.log2(f2[both] / fpi[both])).tolist()
        tt1, f21 = L.voicing_track(snd, fl, ce, step=0.001)
        f2v = f21 > 0
        fp1 = np.interp(tt1, pt, fp) * f2v * (np.interp(tt1, pt, (fp > 0).astype(float)) > 0.5)
        for t in toks:
            if not t["token_id"].startswith(u + "#") or t["onset_a"] in ("", "None"):
                continue
            on = float(t["onset_a"])
            a = L.f0_at(tt1, f21, on + 0.010, on + 0.030)   # 1 ms 간격 ac2 (본 측정과 같은 설정)
            b = L.f0_at(tt1, fp1, on + 0.010, on + 0.030)   # pyin 10 ms 값을 1 ms 로 보간
            if a and b:
                tok_diff.append(12 * np.log2(a / b))
    fd, td = np.abs(np.array(frame_diff)), np.abs(np.array(tok_diff))
    res = dict(command=".venv/bin/python scripts/v2/phase2_f0_compare.py", git_commit=L.git_commit(), n_utts=len(utts),
               per_method={m: dict(voiced_frames=v["voiced"], octave_jump_rate=round(v["jumps"] / max(1, v["pairs"]), 4),
                                   n_jumps=v["jumps"], sec=round(v["sec"], 2)) for m, v in agg.items()},
               ac2_vs_pyin_frames=dict(n=int(len(fd)), median_abs_st=round(float(np.median(fd)), 3),
                                       share_gt1st=round(float((fd > 1).mean()), 4), share_gt6st=round(float((fd > 6).mean()), 4)),
               ac2_vs_pyin_token_w1=dict(n=int(len(td)), median_abs_st=round(float(np.median(td)), 3) if len(td) else None,
                                         share_gt1st=round(float((td > 1).mean()), 4) if len(td) else None),
               note="W1 창은 F0 창이 짧아(20 ms) pyin(64 ms 프레임)은 창 안 프레임이 2~3개뿐이다. 이 비교는 방법 선택용 연기 수치다.")
    json.dump(res, open(os.path.join(OUT, "f0_compare.json"), "w"), ensure_ascii=False, indent=1)
    print(json.dumps(res, ensure_ascii=False))


if __name__ == "__main__":
    main()
