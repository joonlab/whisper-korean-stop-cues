#!/usr/bin/env python3
"""V2 측정기 공용 모듈 (turn 105).

측정기 세 개 — 모두 «창(window)» 하나를 받아 VOT(ms)를 낸다. 창은 실음성에서는 MFA 파열음 구간에서 만든다.
  A  landmark_a : 파열 = 2 kHz 고역 에너지(5 ms 창, 1 ms 간격)의 dB 상승률 최대 프레임
                  유성 시작 = parselmouth 자기상관 Pitch(1 ms 간격) 가 파열 뒤 처음 20 ms 이상 연속 유성인 지점
  B  landmark_b : 파열 = 스펙트럴 플럭스(양의 변화 합) 최대 프레임,
                  유성 시작 = librosa.pyin voiced_flag 가 파열 뒤 처음 3 프레임 연속 참인 지점 (A 와 특징량·추정기 모두 다름)
  AV autovot    : AutoVOT 0.94.1 기본 모델(영어 학습) — ~/opt/autovot, 창 tier 를 넣어 decode
F0: parselmouth 자기상관, 화자별 2단계(1단계 75–600 Hz → 화자 분위수로 floor/ceiling 재설정).
이 모듈은 오디오 파일·TextGrid 를 data/cache/ 아래에만 쓴다. 전사 원문은 다루지 않는다(호출자가 토큰 ID 만 넘긴다).
"""
import os
import re
import subprocess

import numpy as np
import parselmouth
import scipy.signal as sps

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
AV = os.path.expanduser("~/opt/autovot")
AVPY = os.path.join(AV, ".venv", "bin", "python")
AVBIN = os.path.join(AV, "autovot", "bin")
AV_MODEL = os.path.join(AVBIN, "models", "vot_predictor.amanda.max_num_instances_1000.model")
SR = 16000


def git_commit():
    return subprocess.run(["git", "-C", ROOT, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()


# ------------------------------------------------------------------ 랜드마크 A
def hf_energy_db(x, sr, t0, t1, cutoff=2000.0, win=0.005, hop=0.001):
    """[t0,t1] 구간의 고역(>cutoff) 에너지 dB 열과 프레임 중심 시각."""
    b, a = sps.butter(4, cutoff / (sr / 2), btype="high")
    i0, i1 = max(0, int((t0 - win) * sr)), min(len(x), int((t1 + win) * sr))
    y = sps.filtfilt(b, a, x[i0:i1]) if i1 - i0 > 30 else np.zeros(max(1, i1 - i0))
    w, h = int(win * sr), int(hop * sr)
    times, e = [], []
    for s in range(0, max(1, len(y) - w), h):
        seg = y[s:s + w]
        e.append(10 * np.log10(np.mean(seg ** 2) + 1e-12))
        times.append((i0 + s + w / 2) / sr)
    return np.array(times), np.array(e)


def burst_a(x, sr, t0, t1):
    """창 [t0,t1] 에서 고역 에너지 3 ms 상승량이 가장 큰 프레임 = 파열. 상승량이 6 dB 미만이면 None(파열 없음)."""
    tt, e = hf_energy_db(x, sr, t0, t1)
    if len(e) < 6:
        return None, 0.0
    d = e[3:] - e[:-3]
    m = (tt[3:] >= t0) & (tt[3:] <= t1)
    if not m.any():
        return None, 0.0
    idx = np.where(m)[0]
    k = idx[np.argmax(d[idx])]
    rise = float(d[k])
    if rise < 6.0:
        return None, rise
    return float(tt[k + 3] - 0.0025), rise  # 상승 구간 앞쪽(5 ms 창 반폭 보정)


def voicing_track(snd, floor=75.0, ceiling=600.0, step=0.001):
    p = snd.to_pitch_ac(time_step=step, pitch_floor=floor, pitch_ceiling=ceiling, voicing_threshold=0.45)
    f = p.selected_array["frequency"]
    t = p.xs()
    return t, f


def voice_onset_from_track(t, f, after, until, min_run=0.020, step=0.001):
    need = max(1, int(round(min_run / step)))
    v = f > 0
    idx = np.where((t >= after) & (t <= until))[0]
    run = 0
    for k in idx:
        run = run + 1 if v[k] else 0
        if run >= need:
            return float(t[k - need + 1])
    return None


def lf_energy_db(x, sr, t0, t1, cutoff=400.0, win=0.010, hop=0.001):
    b, a = sps.butter(4, cutoff / (sr / 2), btype="low")
    i0, i1 = max(0, int((t0 - win) * sr)), min(len(x), int((t1 + win) * sr))
    y = sps.filtfilt(b, a, x[i0:i1]) if i1 - i0 > 30 else np.zeros(max(1, i1 - i0))
    w, h = int(win * sr), int(hop * sr)
    tt, e = [], []
    for s0 in range(0, max(1, len(y) - w), h):
        e.append(10 * np.log10(np.mean(y[s0:s0 + w] ** 2) + 1e-12))
        tt.append((i0 + s0 + w / 2) / sr)
    return np.array(tt), np.array(e)


def landmark_a(x, sr, w0, w1, snd=None, floor=75.0, ceiling=600.0, search_end=None, version=2):
    """창 [w0,w1] — 파열은 창 안에서, 유성 시작은 파열 뒤 search_end(기본 w1+0.15) 까지.
    version 1(turn 105 1차): 유성 시작 = Pitch 유성 20 ms 연속 시작.
    version 2(turn 105 2차, 정본): 그 조건 + 시작 프레임의 저역(<400 Hz) 에너지가 탐색 구간 최대 −15 dB 이상.
      이유: 합성 1차에서 포먼트를 지난 기식 잡음에 Pitch 가 가짜 유성을 잡아(여성 F0·긴 VOT) 유성 시작을 앞당겼다.
      성대 진동은 저역(F0·보이스 바) 에너지를 동반하고 기식 잡음은 거의 없다는 점을 쓴다."""
    if snd is None:
        snd = parselmouth.Sound(x, sampling_frequency=sr)
    b, rise = burst_a(x, sr, w0, w1)
    if b is None:
        return dict(vot=None, burst=None, onset=None, rise_db=rise, fail="no_burst")
    se = search_end or (w1 + 0.15)
    t, f = voicing_track(snd, floor, ceiling)
    if version >= 2:
        lt, le = lf_energy_db(x, sr, b, se + 0.05)
        ref = le[(lt >= b) & (lt <= se + 0.05)].max() if ((lt >= b) & (lt <= se + 0.05)).any() else None
        if ref is not None:
            lf_ok = np.interp(t, lt, le, left=-200, right=-200) >= ref - 15.0
            f = np.where(lf_ok, f, 0.0)
    on = voice_onset_from_track(t, f, b - 0.0005, se)
    if on is None:
        return dict(vot=None, burst=b, onset=None, rise_db=rise, fail="no_voicing")
    t0, f0 = voicing_track(snd, floor, ceiling) if version >= 2 else (t, f)
    pre = (t0 >= b - 0.02) & (t0 < b)
    prevoiced = bool(pre.any() and np.mean(f0[pre] > 0) > 0.8)
    return dict(vot=(on - b) * 1000.0, burst=b, onset=on, rise_db=rise, prevoiced=prevoiced, fail=None)


# ------------------------------------------------------------------ 랜드마크 B
def landmark_b(x, sr, w0, w1, search_end=None, fmin=70.0, fmax=500.0):
    import librosa
    i0 = max(0, int((w0 - 0.01) * sr))
    i1 = min(len(x), int(((search_end or (w1 + 0.15)) + 0.04) * sr))
    y = x[i0:i1].astype(np.float32)
    if len(y) < 800:
        return dict(vot=None, fail="short")
    n_fft, hop = 128, 16  # 8 ms 창, 1 ms 간격
    S = np.abs(librosa.stft(y, n_fft=n_fft, hop_length=hop, center=True))
    L = np.log(S + 1e-6)
    flux = np.maximum(L[:, 1:] - L[:, :-1], 0).sum(axis=0)
    ft = (np.arange(1, S.shape[1]) * hop) / sr + i0 / sr
    m = (ft >= w0) & (ft <= w1)
    if not m.any():
        return dict(vot=None, fail="no_burst")
    k = np.where(m)[0][np.argmax(flux[m])]
    b = float(ft[k])
    fl = 640  # 40 ms
    f0, vf, vp = librosa.pyin(y, fmin=fmin, fmax=fmax, sr=sr, frame_length=fl, hop_length=hop, center=True)
    pt = np.arange(len(vf)) * hop / sr + i0 / sr
    # turn 105 2차: voiced_flag(HMM 결정)는 1 ms 간격에서 유성 시작을 수십 ms 늦게 켠다(합성 1차 편향 +80 ms) →
    # 유성 확률 voiced_prob ≥ 0.25 가 5 ms 연속인 첫 지점으로 바꾼다.
    idx = np.where(pt >= b)[0]
    run = 0
    for j in idx:
        run = run + 1 if vp[j] >= 0.25 else 0
        if run >= 5:
            on = float(pt[j - 4])
            return dict(vot=(on - b) * 1000.0, burst=b, onset=on, fail=None)
    return dict(vot=None, burst=b, onset=None, fail="no_voicing")


# ------------------------------------------------------------------ AutoVOT
def write_window_tg(path, dur, wins, mark="stop"):
    import math
    dur = math.floor(dur * 1e4) / 1e4  # 구간 끝이 파일 끝을 넘지 않게(반올림 넘침으로 AutoVOT 가 묶음 전체를 멈춘 적 있음)
    wins = [(max(0.005, round(a, 4)), min(dur, round(b, 4))) for a, b in wins]  # 0초 시작 창 + 신뢰도 0 예측이면 AutoVOT 가 길이 0 구간으로 죽는다
    iv, t = [], 0.0
    for a, b in sorted(wins):
        if a > t + 1e-6:
            iv.append((t, a, ""))
        iv.append((max(a, t), b, mark))
        t = b
    if t < dur:
        iv.append((t, dur, ""))
    L = ['File type = "ooTextFile"', 'Object class = "TextGrid"', "", "xmin = 0", f"xmax = {dur:.4f}",
         "tiers? <exists>", "size = 1", "item []:", "    item [1]:", '        class = "IntervalTier"',
         '        name = "window"', "        xmin = 0", f"        xmax = {dur:.4f}", f"        intervals: size = {len(iv)}"]
    for k, (a, b, x) in enumerate(iv, 1):
        L += [f"        intervals [{k}]:", f"            xmin = {a:.4f}", f"            xmax = {b:.4f}",
              f'            text = "{x}"']
    open(path, "w").write("\n".join(L) + "\n")


def read_tiers(path):
    tiers, cur, buf = {}, None, {}
    for line in open(path, encoding="utf-8", errors="replace"):
        s = line.strip()
        m = re.match(r'name = "(.*)"', s)
        if m:
            cur = m.group(1).strip()
            tiers[cur] = []
            continue
        m = re.match(r"(xmin|xmax) = ([\d.eE+-]+)", s)
        if m and cur:
            buf[m.group(1)] = float(m.group(2))
            continue
        m = re.match(r'text = "(.*)"', s)
        if m and cur:
            tiers[cur].append((buf.get("xmin"), buf.get("xmax"), m.group(1).strip()))
    return tiers


def autovot_batch(items, workdir, logpath, _retry=True, min_vot=5):
    """min_vot: AutoVOT --min_vot_length(ms). 기본값 15 는 한국어 경음(짧은 VOT)에 바닥을 만든다 → 5 와 15 를 둘 다 재서 turn 105 합성 점검으로 정한다.
    items: [(wav_path, dur, [(w0,w1),...])] → {wav_path: [(w0,w1,vot_ms or None, burst)]}.
    AutoVOT 는 TextGrid 를 덮어쓰므로 workdir 에 새로 쓴 TextGrid 만 넘긴다."""
    os.makedirs(workdir, exist_ok=True)
    wl, tl = [], []
    for wav, dur, wins in items:
        tg = os.path.join(workdir, os.path.splitext(os.path.basename(wav))[0] + ".TextGrid")
        write_window_tg(tg, dur, wins)
        wl.append(wav)
        tl.append(tg)
    open(os.path.join(workdir, "wavs.txt"), "w").write("\n".join(wl) + "\n")
    open(os.path.join(workdir, "tgs.txt"), "w").write("\n".join(tl) + "\n")
    env = dict(os.environ, PATH=AVBIN + ":" + os.path.join(AV, ".venv", "bin") + ":/usr/bin:/bin")
    args = [AVPY, os.path.join(AVBIN, "auto_vot_decode.py"), "--window_tier", "window", "--window_mark", "stop",
            "--min_vot_length", str(int(min_vot)), os.path.join(workdir, "wavs.txt"), os.path.join(workdir, "tgs.txt"), AV_MODEL]
    r = subprocess.run(args, env=env, capture_output=True, text=True)
    with open(logpath, "a") as f:
        f.write("$ auto_vot_decode.py --min_vot_length %d (n=%d) rc=%d\n" % (min_vot, len(wl), r.returncode))
        f.write(r.stdout[-3000:] + "\n--- stderr ---\n" + r.stderr[-3000:] + "\n")
    if r.returncode != 0 and _retry and len(items) > 1:
        # 한 파일 오류가 묶음 전체를 멈추므로 파일별로 다시
        out, rcs = {}, []
        for k, it in enumerate(items):
            o, rc1 = autovot_batch([it], os.path.join(workdir, f"single_{k:04d}"), logpath, _retry=False, min_vot=min_vot)
            out.update(o)
            rcs.append(rc1)
        return out, max(rcs)
    out = {}
    for (wav, dur, wins), tg in zip(items, tl):
        preds = [(a, b) for a, b, x in read_tiers(tg).get("AutoVOT", []) if x == "pred"] if r.returncode == 0 else []
        res = []
        for w0, w1 in wins:
            inw = [p for p in preds if w0 - 1e-3 <= p[0] <= w1 + 1e-3]
            res.append((w0, w1, (inw[0][1] - inw[0][0]) * 1000.0 if inw else None, inw[0][0] if inw else None))
        out[wav] = res
    return out, r.returncode


# ------------------------------------------------------------------ F0
def speaker_f0_range(snds, lo=75.0, hi=600.0):
    """1단계: 넓은 범위로 화자 전체 F0 → floor=0.75·q15, ceiling=1.5·q85 (반올림). 유성 프레임이 적으면 기본값."""
    vals = []
    for s in snds:
        p = s.to_pitch_ac(time_step=0.01, pitch_floor=lo, pitch_ceiling=hi)
        f = p.selected_array["frequency"]
        vals.extend(f[f > 0].tolist())
    if len(vals) < 50:
        return lo, hi, len(vals)
    q15, q85 = np.percentile(vals, [15, 85])
    return max(50.0, 0.75 * q15), min(700.0, 1.5 * q85), len(vals)


def f0_at(t, f, a, b):
    m = (t >= a) & (t <= b) & (f > 0)
    return float(np.median(f[m])) if m.sum() >= 3 else None


def octave_fix(v, ref):
    """화자 중앙값 ref 대비 한 옥타브(±0.6 oct 밖) 벗어난 값은 ×2/÷2 로 접고, 접어도 벗어나면 None."""
    if v is None or ref is None:
        return v, False
    r = np.log2(v / ref)
    if abs(r) <= 0.6:
        return v, False
    v2 = v * (2.0 ** -np.round(r))
    return (v2, True) if abs(np.log2(v2 / ref)) <= 0.6 else (None, True)


def hz_to_st(v, ref=100.0):
    return None if v is None else 12.0 * np.log2(v / ref)
