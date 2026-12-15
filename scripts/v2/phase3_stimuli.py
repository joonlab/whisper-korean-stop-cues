#!/usr/bin/env python3
"""V4 ④ (turn 115): RQ3 자극 만들기와 조작 확인 — prereg/v2_phase3.md §2(재합성 점검)·§4(조작).

항목 = results/v2/phase3/candidates_final_split.csv 의 후보 토큰 237개(③ 몰림 뒤 split).
자극 = 항목마다 VOT 7단계(25·40·50·60·75·85·100 ms) × F0 5단계(−6.5·−3.25·0·+3.25·+6.5 반음) = 35개.

조작 (규칙 판 RULES[rev], 첫 판 rev0 = reports/phase3_plan.md §2.3 «첫 판»)
  기준 시각: 원 토큰의 A v2 파열 b·유성 시작 o (tokens.csv burst_a·onset_a). 원 VOT = vot_landmark_ms.
  VOT 줄이기: D = 원 − 목표. 구간 [m − D/2, m + D/2] (m = (b+o)/2) 를 잘라 낸다. 시작·끝은 ±zc_ms 안 상승 영교차.
  VOT 늘리기: D = 목표 − 원. m 을 가운데로 한 20 ms 조각(시작·끝 상승 영교차)을 조각 바로 뒤에 반복해 끼운다.
              남는 길이는 같은 조각의 앞부분을 상승 영교차에서 잘라 쓴다. 이음매는 영교차에서 그대로 붙인다(rev0: 교차 페이드 없음).
  F0: VOT 편집 뒤 신호에서 [모음 시작 − 0.3 s, 모음 끝 + 0.3 s] 를 잘라 parselmouth Manipulation(시간 간격 psola_step,
      floor·ceiling = 화자 범위, FLEURS 는 발화 범위)을 만든다. PitchTier 를 [모음 시작, 모음 끝 − 10 ms) 에서 s 반음,
      [모음 끝 − 10 ms, 모음 끝) 에서 s → 0 선형(반음), 그 밖 0 으로 곱하고 overlap-add 재합성.
      재합성 신호에서 [모음 시작 − 30 ms, 모음 끝 + 30 ms] 만 가져와 5 ms 올림 코사인 교차 페이드로 끼운다(«나머지 문장은 그대로»).
      «모음» = 조건 5 와 같은 구간(MFA 파열음 뒤 첫 음소 시작 ~ 핵모음 끝), VOT 편집만큼 밀린 시각.
  0 단계(이동 0)도 같은 PSOLA 를 거친다(35자극의 처리 경로를 같게).
재합성 점검(§2): VOT 편집 없이 이동 0 PSOLA 만 한 자극을 같은 코드로 재서 |F0(W1) 차| ≤ 0.5 반음·|VOT 차| ≤ 5 ms. 못 맞추면 항목 제외.
재측정(«같은 측정 코드»): phase2_lib.landmark_a(창 [MFA 시작 − 20 ms, 모음 시작' + 30 ms], 유성 탐색 모음 시작' + 80 ms,
      화자 floor·ceiling) — phase2_measure.measure_utt 와 같은 인자. F0 = voicing_track(1 ms) 의 W1(유성 시작 + 10~30 ms) 중앙값 →
      octave_fix(화자 중앙값). 측정 F0 이동 = 12·log2(F0_W1(자극) / F0_W1(원 토큰)). 유성 프레임 비율 = 목표 모음 구간 1 ms 프레임 중 유성.
독립 점검(판정에 안 씀): AutoVOT(min_vot 15, 1회, 같은 창) · Praat cc 추적기 W1 이동 · 이음매 스펙트럼 거리 · 반복 조각 주기성.

단계
  make      : 자극 wav(PCM16, data/cache/v2_phase3_stimuli/rev<k>/) + A v2·F0 재측정 → results/v2/phase3/work/rev<k>_rows.jsonl
  autovot   : 같은 창으로 AutoVOT → rev<k>_autovot.json
  known     : V2 합성 자극(phase2_synthetic.stimulus, 참값 아는 것)에 같은 VOT·F0 조작 → known_answer_rev<k>.csv
  summarize : stimuli_manifest.csv · 제외 수 · 깨뜨리기 통계 → results/v2/phase3/manipulation_check_rev<k>.json, 그림
usage(절대경로): /usr/bin/python3 ~/.claude/skills/relay/scripts/relay_lock.py heavy -- <ROOT>/.venv/bin/python <ROOT>/scripts/v2/phase3_stimuli.py make --rev 0
"""
import argparse
import csv
import hashlib
import json
import os
import subprocess
import sys
import time
from collections import Counter, defaultdict
from multiprocessing import Pool

os.environ["PHASE2_EXT"] = "1"
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402
import phase2_lib as L  # noqa: E402

ROOT = L.ROOT
P3 = os.path.join(ROOT, "results", "v2", "phase3")
WORK = os.path.join(P3, "work")
SR = 16000
VOT_GRID = [25, 40, 50, 60, 75, 85, 100]
F0_GRID = [-6.5, -3.25, 0.0, 3.25, 6.5]
CENTRAL = dict(vot=[40, 50, 60, 75, 85], f0=[-3.25, 0.0, 3.25])
RULES = {
    0: dict(zc_ms=2.0, crossfade_ms=0.0, chunk_ms=20.0, psola_step=0.01, splice_pad=0.03, splice_xf=0.005, crop=0.30,
            note="첫 판: reports/phase3_plan.md §2.3 «첫 판» 열"),
    1: dict(zc_ms=2.0, crossfade_ms=2.0, chunk_ms=20.0, psola_step=0.01, splice_pad=0.03, splice_xf=0.005, crop=0.30,
            insert="multi_position", asp_margin_ms=5.0, wide_range=True, wide_st=6.5,
            note="prereg/v2_amend_2.md: 넓힌 공통 측정 범위(D-V4-6) · 서로 다른 위치 조각(D-V4-7) · 이음매 2 ms 선형 교차 페이드(D-V4-8)"),
}
WIDE_ST = 6.5
TOKENS = {"zeroth": "results/v2/phase2/cachefix_ext/tokens.csv", "fleurs": "results/v2/phase3/fleurs_dev/tokens.csv"}
METAS = {"zeroth": "results/v2/phase2/cachefix_ext/measure_meta.json", "fleurs": "results/v2/phase3/fleurs_dev/measure_meta.json"}


def git_head():
    return subprocess.run(["git", "-C", ROOT, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()


def stim_dir(rev):
    return os.path.join(ROOT, "data", "cache", "v2_phase3_stimuli", f"rev{rev}")


# ------------------------------------------------------------------ 입력
def load_items():
    fin = {r["token_id"]: r for r in csv.DictReader(open(os.path.join(P3, "candidates_final_split.csv"), encoding="utf-8"))}
    cand = {r["token_id"]: r for r in csv.DictReader(open(os.path.join(P3, "candidates.csv"), encoding="utf-8")) if r["token_id"] in fin}
    tok, rng = {}, {}
    for k in TOKENS:
        for r in csv.DictReader(open(os.path.join(ROOT, TOKENS[k]), encoding="utf-8")):
            if r["token_id"] in fin:
                tok[r["token_id"]] = r
        rng.update(json.load(open(os.path.join(ROOT, METAS[k]), encoding="utf-8"))["speaker_ranges"])
    audio = {}
    for l in open(os.path.join(ROOT, "data", "manifest.jsonl"), encoding="utf-8"):
        d = json.loads(l)
        audio[d["id"]] = d["audio"]
    for l in open(os.path.join(ROOT, "data", "cache", "v2_phase2", "train_ref.jsonl"), encoding="utf-8"):
        d = json.loads(l)
        audio[d["id"]] = d["audio"]
    items = []
    for tid in sorted(fin):
        t, c = tok[tid], cand[tid]
        assert "/test/" not in audio[t["utt_id"]]
        items.append(dict(item_id=tid, stratum=fin[tid]["stratum"], unit=fin[tid]["unit"], split=fin[tid]["split"],
                          category=fin[tid]["category"], utt_id=t["utt_id"], audio=audio[t["utt_id"]], speaker=t["speaker"],
                          rng=rng[t["speaker"]], start=float(t["mfa_start"]), vstart=float(t["mfa_vowel_start"]),
                          vend=float(c["syll_end"]), burst=float(t["burst_a"]), onset=float(t["onset_a"]),
                          vot0=float(t["vot_landmark_ms"]), f0w1_tok=float(t["f0_onset_w1_hz"]) if t["f0_onset_w1_hz"] else None))
    return items


# ------------------------------------------------------------------ 신호 처리
def zc(x, i, rad):
    """i 에서 가장 가까운 상승 영교차(x[j-1] < 0 <= x[j]), ±rad 표본 안. 없으면 i."""
    lo, hi = max(1, i - rad), min(len(x) - 1, i + rad)
    if hi <= lo:
        return i
    seg = np.where((x[lo - 1:hi - 1] < 0) & (x[lo:hi] >= 0))[0] + lo
    return int(seg[np.argmin(np.abs(seg - i))]) if len(seg) else i


def xjoin(a, b, n):
    """a 끝 n 표본과 b 앞 n 표본을 선형 교차 페이드로 겹쳐 잇는다. 길이 = len(a) + len(b) − n."""
    if n <= 0:
        return np.concatenate([a, b])
    w = np.linspace(0.0, 1.0, n)
    return np.concatenate([a[:-n], a[-n:] * (1 - w) + b[:n] * w, b[n:]])


def edit_vot_multi(x, it, target, R):
    """amend_2: 줄이기 = 가운데 절단(이음매 교차 페이드), 늘리기 = 기식 안 서로 다른 위치의 20 ms 조각을 시간순으로.
    교차 페이드 n 표본은 앞 조각을 n 만큼 길게 뽑아 메운다 → 순 편집 길이 = Σ(조각 길이) 또는 −(i1 − i0)."""
    b, o, v0 = it["burst"], it["onset"], it["vot0"]
    m = (b + o) / 2
    rad = int(R["zc_ms"] / 1000 * SR)
    n = int(round(R["crossfade_ms"] / 1000 * SR))
    D = target - v0
    if abs(D) < 0.5:
        return x.copy(), (lambda t: t), [], dict(delta_ms=0.0, n_rep=0, chunk_ms=None, edit_at=m, overlap=0, lag=None)
    if D < 0:
        i0 = zc(x, int(round((m + D / 2000) * SR)), rad)
        i1 = zc(x, i0 + int(round(-D / 1000 * SR)), rad)
        y = xjoin(x[:i0 + n], x[i1:], n)
        dt = -(i1 - i0) / SR
        t0 = i0 / SR
        sh = (lambda t, t0=t0, dt=dt, t1=i1 / SR: t + dt if t >= t1 else (t0 if t > t0 else t))
        return y, sh, [i0 + n // 2], dict(delta_ms=dt * 1000, n_rep=0, chunk_ms=None, edit_at=t0, overlap=0, lag=None)
    Lc = int(round(R["chunk_ms"] / 1000 * SR))
    need = int(round(D / 1000 * SR))
    K = int(np.ceil(need / Lc))
    mg = R["asp_margin_ms"] / 1000
    r0, r1 = b + mg, o - mg
    if (r1 - r0) * SR < Lc:
        r0, r1 = b, o
    i_r0, i_r1 = int(round(r0 * SR)), int(round(r1 * SR))
    starts = []
    for k in range(1, K + 1):
        c = i_r0 + k * (i_r1 - i_r0) / (K + 1)
        s0 = int(round(c - Lc / 2))
        s0 = max(i_r0, min(s0, i_r1 - Lc))
        starts.append(s0)
    overlap = int(any(starts[k + 1] - starts[k] < Lc for k in range(K - 1)))
    p = zc(x, int(round(m * SR)), rad)
    y = x[:p + n]
    seams, pos, total = [], p, 0
    for k, s0 in enumerate(starts):
        want = min(Lc, need - total)
        if want <= 0:
            break
        a0 = zc(x, s0, rad)
        a1 = zc(x, a0 + want, rad) if want > 2 * rad else a0 + want
        a1 = max(a0 + 1, a1)
        seams.append(pos)
        y = xjoin(y, x[a0:a1 + n], n)
        pos += a1 - a0
        total += a1 - a0
    seams.append(pos)
    y = xjoin(y, x[p:], n)
    dt = total / SR
    sh = (lambda t, t1=p / SR, dt=dt: t + dt if t >= t1 else t)
    return y, sh, [s_ + n // 2 for s_ in seams], dict(delta_ms=dt * 1000, n_rep=len(seams) - 1, chunk_ms=Lc / SR * 1000,
                                                       edit_at=p / SR, overlap=overlap, lag=Lc)


def edit_vot(x, it, target, R):
    """→ (y, shift(t)→t', seams[표본], info). shift 는 편집점 뒤 시각을 밀어 준다."""
    if R.get("insert") == "multi_position":
        return edit_vot_multi(x, it, target, R)
    b, o, v0 = it["burst"], it["onset"], it["vot0"]
    m = (b + o) / 2
    rad = int(R["zc_ms"] / 1000 * SR)
    D = target - v0
    if abs(D) < 0.5:
        return x.copy(), (lambda t: t), [], dict(delta_ms=0.0, n_rep=0, chunk_ms=None, edit_at=m)
    if D < 0:
        i0 = zc(x, int(round((m + D / 2000) * SR)), rad)
        i1 = zc(x, i0 + int(round(-D / 1000 * SR)), rad)
        y = np.concatenate([x[:i0], x[i1:]])
        dt = -(i1 - i0) / SR
        t0 = i0 / SR
        sh = (lambda t, t0=t0, dt=dt, t1=i1 / SR: t + dt if t >= t1 else (t0 if t > t0 else t))
        return y, sh, [i0], dict(delta_ms=dt * 1000, n_rep=0, chunk_ms=None, edit_at=t0)
    c0 = zc(x, int(round((m - R["chunk_ms"] / 2000) * SR)), rad)
    c1 = zc(x, c0 + int(round(R["chunk_ms"] / 1000 * SR)), rad)
    chunk = x[c0:c1]
    Lc = len(chunk)
    need = int(round(D / 1000 * SR))
    n = need // Lc
    rem = need - n * Lc
    parts, seams, pos = [], [], c1
    for _ in range(n):
        parts.append(chunk)
        seams.append(pos)
        pos += Lc
    if rem > 0:
        k = zc(chunk, rem, rad) if rem < Lc - 1 else rem
        k = max(1, min(k, Lc))
        parts.append(chunk[:k])
        seams.append(pos)
        pos += k
    seams.append(pos)   # 끼운 조각 끝 → 원 신호 x[c1:] 로 넘어가는 이음매
    ins = np.concatenate(parts) if parts else np.zeros(0)
    y = np.concatenate([x[:c1], ins, x[c1:]])
    dt = len(ins) / SR
    sh = (lambda t, t1=c1 / SR, dt=dt: t + dt if t >= t1 else t)
    if R["crossfade_ms"] > 0:
        y = crossfade_seams(y, seams, R["crossfade_ms"])
    return y, sh, seams, dict(delta_ms=dt * 1000, n_rep=n + (1 if rem > 0 else 0), chunk_ms=Lc / SR * 1000, edit_at=c1 / SR,
                              chunk=(c0, c1))


def crossfade_seams(y, seams, ms):
    raise NotImplementedError("교차 페이드는 rev0 에 없다. 수정 판에서 정의하고 stim_rules.json 에 적는다")


def psola(y, it, vs, ve, st, R):
    import parselmouth
    from parselmouth.praat import call
    a0 = max(0, int((vs - R["crop"]) * SR))
    a1 = min(len(y), int((ve + R["crop"]) * SR))
    seg = parselmouth.Sound(y[a0:a1], sampling_frequency=SR)
    fl, ce = it["rng"]["floor"], it["rng"]["ceiling"]
    man = call(seg, "To Manipulation", R["psola_step"], fl, ce)
    pt = call(man, "Extract pitch tier")
    a, e = vs - a0 / SR, ve - a0 / SR
    r = e - 0.010
    call(pt, "Formula", f"self * 2^((if x >= {a:.6f} and x < {r:.6f} then {st} else if x >= {r:.6f} and x < {e:.6f} "
                         f"then {st}*({e:.6f}-x)/0.01 else 0 fi fi)/12)")
    call([man, pt], "Replace pitch tier")
    out = call(man, "Get resynthesis (overlap-add)").values[0]
    z = y.copy()
    p0 = max(a0, int((vs - R["splice_pad"]) * SR))
    p1 = min(a1, int((ve + R["splice_pad"]) * SR))
    nx = int(R["splice_xf"] * SR)
    w = np.ones(p1 - p0)
    ramp = 0.5 - 0.5 * np.cos(np.linspace(0, np.pi, nx))
    w[:nx] = ramp
    w[-nx:] = ramp[::-1]
    o = out[p0 - a0:p1 - a0]
    if len(o) < len(w):
        o = np.concatenate([o, y[p0 + len(o):p1]])
    z[p0:p1] = y[p0:p1] * (1 - w) + o * w
    return z, (p0, p1)


# ------------------------------------------------------------------ 측정 («같은 측정 코드»)
def octfix(v, ref, tol):
    """phase2_lib.octave_fix 와 같은 규칙, 허용 폭 tol(옥타브)만 인자로."""
    if v is None or ref is None:
        return v
    r = np.log2(v / ref)
    if abs(r) <= tol:
        return v
    v2 = v * (2.0 ** -np.round(r))
    return v2 if abs(np.log2(v2 / ref)) <= tol else None


def measure(x, it, vs, ve, wide=False):
    """wide=False: V2 측정 그대로(rev0). wide=True: amend_2 §1.1 넓힌 공통 범위 — 목표 단계와 무관하게 모든 자극에 같은 범위."""
    import parselmouth
    snd = parselmouth.Sound(x, sampling_frequency=SR)
    fl, ce, smed = it["rng"]["floor"], it["rng"]["ceiling"], it["rng"]["median"]
    if wide:
        fl, ce = fl * 2 ** (-WIDE_ST / 12), ce * 2 ** (WIDE_ST / 12)
        fix = (lambda v: octfix(v, smed, 0.6 + WIDE_ST / 12))
    else:
        fix = (lambda v: L.octave_fix(v, smed)[0])
    w0, w1, se = it["start"] - 0.02, vs + 0.03, vs + 0.08
    A = L.landmark_a(x, SR, w0, w1, snd=snd, floor=fl, ceiling=ce, search_end=se)
    pt, pf = L.voicing_track(snd, fl, ce, step=0.001)
    on = A["onset"] if A.get("onset") else vs
    f1 = fix(L.f0_at(pt, pf, on + 0.010, on + 0.030))
    pc = snd.to_pitch_cc(time_step=0.001, pitch_floor=fl, pitch_ceiling=ce)
    fc = fix(L.f0_at(pc.xs(), pc.selected_array["frequency"], on + 0.010, on + 0.030))
    m = (pt >= vs) & (pt < ve)
    vr = float(np.mean(pf[m] > 0)) if m.any() else None
    return dict(vot=A["vot"], burst=A.get("burst"), onset=A.get("onset"), fail=A.get("fail") or "", f0_ac=f1, f0_cc=fc,
                voiced_ratio=vr, win=(round(w0, 4), round(w1, 4)))


def spec_db(x, c):
    n = 160
    if c - n < 0 or c + n > len(x):
        return None
    w = np.hanning(n)
    a = 20 * np.log10(np.abs(np.fft.rfft(x[c - n:c] * w)) + 1e-9)
    b = 20 * np.log10(np.abs(np.fft.rfft(x[c:c + n] * w)) + 1e-9)
    return float(np.sqrt(np.mean((a - b) ** 2)))


def periodicity(x, a, b, lag):
    seg = x[a:b]
    if lag is None or len(seg) <= lag + 40:
        return None
    u, v = seg[:-lag], seg[lag:]
    return float(np.dot(u, v) / (np.linalg.norm(u) * np.linalg.norm(v) + 1e-12))


def st(a, b):
    return None if (a is None or b is None) else 12 * np.log2(a / b)


def do_item(args):
    it, rev = args
    R = RULES[rev]
    x, sr = sf.read(os.path.join(ROOT, it["audio"]), dtype="float64")
    x = x if x.ndim == 1 else x.mean(axis=1)
    assert sr == SR
    d = os.path.join(stim_dir(rev), it["item_id"].replace("#", "_"))
    os.makedirs(d, exist_ok=True)
    wide = bool(R.get("wide_range"))
    base = measure(x, it, it["vstart"], it["vend"], wide)
    it_tok = it
    base_fallback = 0
    if wide:   # amend_2: 편집 기준(파열·유성 시작·원 VOT)과 «원값»을 넓힌 범위로 다시 잰 값으로 통일
        if base["vot"] is not None and base["burst"] is not None and base["onset"] is not None:
            it = dict(it, burst=base["burst"], onset=base["onset"], vot0=base["vot"])
        else:
            base_fallback = 1
    import parselmouth
    pt0, pf0 = L.voicing_track(parselmouth.Sound(x, sampling_frequency=SR), it["rng"]["floor"], it["rng"]["ceiling"], step=0.001)
    utt_p99 = float(np.percentile(pf0[pf0 > 0], 99)) if (pf0 > 0).sum() > 20 else None
    # 재합성 점검(§2): VOT 편집 없음, 이동 0
    z, _ = psola(x, it, it["vstart"], it["vend"], 0.0, R)
    refs = []
    if wide:   # 기준 자극(채점 점검용): 원 음성 그대로 · 이동 0 재합성
        rp = os.path.join(d, it["item_id"].replace("#", "_") + "_ref_resynth0.wav")
        sf.write(rp, z, SR, subtype="PCM_16")
        z, _ = sf.read(rp, dtype="float64")
        refs = [dict(item_id=it["item_id"], kind="original", wav=it["audio"], wav_sha256=hashlib.sha256(open(os.path.join(ROOT, it["audio"]), "rb").read()).hexdigest()),
                dict(item_id=it["item_id"], kind="resynth0", wav=os.path.relpath(rp, ROOT), wav_sha256=hashlib.sha256(open(rp, "rb").read()).hexdigest())]
    rs = measure(z, it, it["vstart"], it["vend"], wide)
    chk = dict(dvot=None if rs["vot"] is None else rs["vot"] - it["vot0"], df0=st(rs["f0_ac"], base["f0_ac"]))
    chk["pass"] = bool(chk["dvot"] is not None and chk["df0"] is not None and abs(chk["dvot"]) <= 5 and abs(chk["df0"]) <= 0.5)
    rows = []
    for tv in VOT_GRID:
        y, sh, seams, info = edit_vot(x, it, tv, R)
        vs, ve = sh(it["vstart"]), sh(it["vend"])
        seam_d = [spec_db(y, s) for s in seams]
        seam_base = spec_db(x, int(round(((it["burst"] + it["onset"]) / 2) * SR)))
        per = per0 = None
        if info.get("lag"):
            lag = info["lag"]
            per = periodicity(y, int(it["burst"] * SR), int(sh(it["onset"]) * SR), lag)
            per0 = periodicity(x, int(it["burst"] * SR), int(it["onset"] * SR), lag)
        elif info.get("chunk"):
            c0, c1 = info["chunk"]
            lag = c1 - c0
            per = periodicity(y, int(it["burst"] * SR), int(sh(it["onset"]) * SR), lag)
            per0 = periodicity(x, int(it["burst"] * SR), int(it["onset"] * SR), lag)
        for s in F0_GRID:
            z, (p0, p1) = psola(y, it, vs, ve, s, R)
            peak = float(np.max(np.abs(z)))
            sid = f"{it['item_id'].replace('#', '_')}_v{tv:03d}_f{s:+.2f}"
            path = os.path.join(d, sid + ".wav")
            sf.write(path, z, SR, subtype="PCM_16")
            zr, _ = sf.read(path, dtype="float64")
            mm = measure(zr, it, vs, ve, wide)
            # 진단(판정에 안 씀): 화자 floor·ceiling·중앙값을 이동량만큼 옮겨 잰 판. 큰 하향 이동이 측정 하한 밖으로 나가는지 본다
            k_ = 2 ** (s / 12)
            its = dict(it, rng=dict(floor=it["rng"]["floor"] * k_, ceiling=min(it["rng"]["ceiling"] * k_, 900.0), median=it["rng"]["median"] * k_))
            ms_ = measure(zr, its, vs, ve) if s != 0 else mm
            tgt_hz = None if base["f0_ac"] is None else base["f0_ac"] * 2 ** (s / 12)
            rows.append(dict(
                stim_id=sid, item_id=it["item_id"], source_token=it["item_id"], split=it["split"], stratum=it["stratum"],
                category=it["category"], unit=it["unit"], target_vot_ms=tv, target_f0_st=s, vot0_ms=it["vot0"],
                actual_delta_ms=round(info["delta_ms"], 2), intended_vot_ms=round(it["vot0"] + info["delta_ms"], 2),
                n_rep=info["n_rep"], chunk_overlap=info.get("overlap", 0), vot0_tokens_csv=it_tok["vot0"], chunk_ms=None if info["chunk_ms"] is None else round(info["chunk_ms"], 2),
                measured_vot_ms=None if mm["vot"] is None else round(mm["vot"], 2), a_fail=mm["fail"],
                f0_w1_base_hz=None if base["f0_ac"] is None else round(base["f0_ac"], 2),
                f0_w1_hz=None if mm["f0_ac"] is None else round(mm["f0_ac"], 2),
                measured_f0_st=None if st(mm["f0_ac"], base["f0_ac"]) is None else round(st(mm["f0_ac"], base["f0_ac"]), 3),
                measured_f0_cc_st=None if st(mm["f0_cc"], base["f0_cc"]) is None else round(st(mm["f0_cc"], base["f0_cc"]), 3),
                diag_scaled_vot_ms=None if ms_["vot"] is None else round(ms_["vot"], 2),
                diag_scaled_f0_st=None if st(ms_["f0_ac"], base["f0_ac"]) is None else round(st(ms_["f0_ac"], base["f0_ac"]), 3),
                diag_scaled_voiced_ratio=None if ms_["voiced_ratio"] is None else round(ms_["voiced_ratio"], 3),
                voiced_ratio=None if mm["voiced_ratio"] is None else round(mm["voiced_ratio"], 3),
                voiced_ratio_base=None if base["voiced_ratio"] is None else round(base["voiced_ratio"], 3),
                win0=mm["win"][0], win1=mm["win"][1], vowel_start=round(vs, 4), vowel_end=round(ve, 4),
                seam_spec_db_max=None if not [v for v in seam_d if v is not None] else round(max(v for v in seam_d if v is not None), 2),
                seam_spec_db_base=None if seam_base is None else round(seam_base, 2), n_seams=len(seams),
                seam_t=[round(s_ / SR, 4) for s_ in seams],
                periodicity=None if per is None else round(per, 3), periodicity_base=None if per0 is None else round(per0, 3),
                psola_splice=(round(p0 / SR, 4), round(p1 / SR, 4)), peak=round(peak, 4),
                target_f0_hz=None if tgt_hz is None else round(tgt_hz, 1), spk_ceiling_hz=round(it["rng"]["ceiling"], 1),
                utt_p99_hz=None if utt_p99 is None else round(utt_p99, 1),
                wav=os.path.relpath(path, ROOT), wav_sha256=hashlib.sha256(open(path, "rb").read()).hexdigest(),
                dur_s=round(len(z) / SR, 4)))
    return dict(item_id=it["item_id"], stratum=it["stratum"], split=it["split"], category=it["category"],
                base=dict(vot_tokens_csv=it_tok["vot0"], vot_remeasured=base["vot"], f0w1_tokens_csv=it["f0w1_tok"], f0w1_remeasured=base["f0_ac"],
                          wide=int(wide), fallback_to_tokens_csv=base_fallback),
                resynth=dict(vot=rs["vot"], f0=rs["f0_ac"], **chk), refs=refs, rows=rows)


def cmd_make(a):
    items = load_items()
    if a.limit:
        items = items[:a.limit]
    os.makedirs(WORK, exist_ok=True)
    t0 = time.time()
    nw = min(a.workers, os.cpu_count() or 4, len(items))
    out = os.path.join(WORK, f"rev{a.rev}_rows.jsonl" if not a.limit else f"rev{a.rev}_trial.jsonl")
    with Pool(nw) as pool, open(out, "w", encoding="utf-8") as f:
        for k, r in enumerate(pool.imap_unordered(do_item, [(it, a.rev) for it in items])):
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            if k % 20 == 0:
                print(k, round(time.time() - t0, 1), flush=True)
    print("done", len(items), round(time.time() - t0, 1), out)


def cmd_autovot(a):
    res = [json.loads(l) for l in open(os.path.join(WORK, f"rev{a.rev}_rows.jsonl"), encoding="utf-8")]
    batch = [(os.path.join(ROOT, r["wav"]), r["dur_s"], [(r["win0"], r["win1"])]) for it in res for r in it["rows"]]
    log = os.path.join(WORK, f"rev{a.rev}_autovot.log")
    open(log, "w").close()
    wd = os.path.join(ROOT, "data", "cache", "v2_phase3_stimuli", f"av_rev{a.rev}")
    out = {}
    k = 0
    step = 500   # 한 번에 500파일씩(실패 시 파일별 재시도가 묶음 안에서만 돌게)
    from concurrent.futures import ThreadPoolExecutor
    chunks = [batch[i:i + step] for i in range(0, len(batch), step)]

    def run(ci):
        o, rc = L.autovot_batch(chunks[ci], os.path.join(wd, f"b{ci:03d}"), log + f".{ci:03d}", min_vot=15)
        return o
    with ThreadPoolExecutor(min(8, len(chunks))) as ex:
        for o in ex.map(run, range(len(chunks))):
            for wav, lst in o.items():
                out[os.path.relpath(wav, ROOT)] = lst[0][2]
                k += 1
    json.dump(dict(command=f".venv/bin/python scripts/v2/phase3_stimuli.py autovot --rev {a.rev}", git_commit=git_head(),
                   min_vot=15, runs=1, n=len(out), vot=out), open(os.path.join(WORK, f"rev{a.rev}_autovot.json"), "w"))
    print("autovot", len(out))


# ------------------------------------------------------------------ 알려진 답 시험
def cmd_known(a):
    import phase2_synthetic as S
    R = RULES[a.rev]
    rows = []
    wd = os.path.join(ROOT, "data", "cache", "v2_phase3_stimuli", f"known_rev{a.rev}")
    os.makedirs(wd, exist_ok=True)
    av_batch = []
    for vot in (30, 50, 70):
        for f0 in (115.0, 220.0):
            x, tb, tv = S.stimulus(vot, 1.0, f0, None, 0)
            stt, vst = S.mfa_window(tb, tv)
            rng = dict(floor=0.75 * f0 * 0.85, ceiling=1.5 * f0, median=f0)
            it = dict(rng=rng, start=stt, vstart=vst, vend=tv + 0.25)
            wide = bool(R.get("wide_range"))
            base = measure(x, it, vst, it["vend"], wide)
            A = base
            if A["vot"] is None:
                continue
            it.update(burst=A["burst"], onset=A["onset"], vot0=A["vot"])
            for tgt in VOT_GRID:
                y, sh, seams, info = edit_vot(x, it, tgt, R)
                inside = (info["edit_at"] > tb + 0.003) and (info["edit_at"] < tv)
                truth = vot + info["delta_ms"]
                for s in (0.0, 3.25, -3.25, 6.5):
                    z, _ = psola(y, it, sh(vst), sh(it["vend"]), s, R)
                    p = os.path.join(wd, f"k{vot}_{int(f0)}_v{tgt}_f{s:+.2f}.wav")
                    sf.write(p, z, SR, subtype="PCM_16")
                    zr, _ = sf.read(p, dtype="float64")
                    mm = measure(zr, it, sh(vst), sh(it["vend"]), wide)
                    rows.append(dict(src_vot_true=vot, f0=f0, target_vot_ms=tgt, shift_st=s, truth_vot_ms=round(truth, 2),
                                     edit_inside_true_aspiration=int(inside), a_vot_src=round(A["vot"], 2),
                                     measured_a=None if mm["vot"] is None else round(mm["vot"], 2),
                                     f0_ac_st=st(mm["f0_ac"], base["f0_ac"]), f0_cc_st=st(mm["f0_cc"], base["f0_cc"]),
                                     wav=os.path.relpath(p, ROOT)))
                    av_batch.append((p, len(zr) / SR, [mm["win"]]))
    o, rc = L.autovot_batch(av_batch, os.path.join(wd, "av"), os.path.join(WORK, f"known_rev{a.rev}_autovot.log"), min_vot=15)
    for r in rows:
        r["measured_av"] = o.get(os.path.join(ROOT, r["wav"]), [(0, 0, None)])[0][2]
    p = os.path.join(P3, f"known_answer_rev{a.rev}.csv")
    with open(p, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print("known", len(rows), p)


# ------------------------------------------------------------------ 요약
def _slope(pairs):
    """항목 안 기울기: [(item, x, y)] → Σ(x−x̄_i)(y−ȳ_i)/Σ(x−x̄_i)²."""
    by = defaultdict(list)
    for i, x, y in pairs:
        by[i].append((x, y))
    num = den = 0.0
    for v in by.values():
        if len(v) < 2:
            continue
        xs, ys = np.array([a for a, _ in v]), np.array([b for _, b in v])
        num += float(np.sum((xs - xs.mean()) * (ys - ys.mean())))
        den += float(np.sum((xs - xs.mean()) ** 2))
    return None if den == 0 else round(num / den, 4)


def _q(v, qs=(5, 25, 50, 75, 95)):
    v = [x for x in v if x is not None]
    return dict(n=len(v), **{f"q{q}": round(float(np.percentile(v, q)), 3) for q in qs}) if v else dict(n=0)


def _med(v):
    v = [x for x in v if x is not None]
    return None if not v else round(float(np.median(v)), 3)


def cmd_summarize(a):
    res = [json.loads(l) for l in open(os.path.join(WORK, f"rev{a.rev}_rows.jsonl"), encoding="utf-8")]
    avp = os.path.join(WORK, f"rev{a.rev}_autovot.json")
    av = json.load(open(avp))["vot"] if os.path.exists(avp) else {}
    rows = []
    items = {}
    for it in res:
        items[it["item_id"]] = it
        for r in it["rows"]:
            r = dict(r)
            r["vot_autovot_ms"] = av.get(r["wav"])
            r["resynth_pass"] = int(it["resynth"]["pass"])
            ex = ""
            if not it["resynth"]["pass"]:
                ex = "resynth_fail"
            elif r["measured_vot_ms"] is None or abs(r["measured_vot_ms"] - r["target_vot_ms"]) > 15:
                ex = "vot_err"
            elif r["measured_f0_st"] is None or abs(r["measured_f0_st"] - r["target_f0_st"]) > 1.5:
                ex = "f0_err"
            elif r["voiced_ratio"] is None or r["voiced_ratio_base"] is None or r["voiced_ratio_base"] - r["voiced_ratio"] > 0.20:
                ex = "voicing_drop"
            r["exclude_reason"] = ex
            rows.append(r)
    left = Counter(r["item_id"] for r in rows if r["exclude_reason"] == "")
    for r in rows:
        if r["exclude_reason"] == "" and left[r["item_id"]] < 20:
            r["exclude_reason"] = "item_lt20"
        r["excluded"] = int(r["exclude_reason"] != "")
    # 판정기 기준(전 자극, 측정값 있는 것)
    dv_all = [abs(r["measured_vot_ms"] - r["target_vot_ms"]) for r in rows if r["measured_vot_ms"] is not None]
    df_all = [abs(r["measured_f0_st"] - r["target_f0_st"]) for r in rows if r["measured_f0_st"] is not None]
    ok_items = [r for r in rows if r["resynth_pass"]]
    crit = dict(n_stimuli=len(rows), measured_vot_share=round(len(dv_all) / len(rows), 4), measured_f0_share=round(len(df_all) / len(rows), 4),
                median_abs_vot_err_ms=_med(dv_all), median_abs_f0_err_st=_med(df_all),
                median_abs_vot_err_ms_resynth_pass=_med([abs(r["measured_vot_ms"] - r["target_vot_ms"]) for r in ok_items if r["measured_vot_ms"] is not None]),
                median_abs_f0_err_st_resynth_pass=_med([abs(r["measured_f0_st"] - r["target_f0_st"]) for r in ok_items if r["measured_f0_st"] is not None]))
    crit["pass_judge"] = bool(crit["median_abs_vot_err_ms"] is not None and crit["median_abs_vot_err_ms"] <= 10 and crit["median_abs_f0_err_st"] <= 1.0
                              and crit["measured_vot_share"] >= 0.8 and crit["measured_f0_share"] >= 0.8)
    # 제외 수
    strata = ("zeroth_dev", "zeroth_train", "fleurs_dev")
    resyn = {st: dict(n_items=sum(1 for i in items.values() if i["stratum"] == st),
                      fail=sum(1 for i in items.values() if i["stratum"] == st and not i["resynth"]["pass"])) for st in strata}
    ex_by = {st: dict(Counter(r["exclude_reason"] or "kept" for r in rows if r["stratum"] == st)) for st in strata}
    ex_vot = {tv: dict(Counter(r["exclude_reason"] or "kept" for r in rows if r["target_vot_ms"] == tv)) for tv in VOT_GRID}
    ex_f0 = {str(s): dict(Counter(r["exclude_reason"] or "kept" for r in rows if r["target_f0_st"] == s)) for s in F0_GRID}
    kept_items = {st: dict(Counter((items[i]["split"]) for i in left if items[i]["stratum"] == st and left[i] >= 20)) for st in strata}
    kept_items_cat = dict(Counter((items[i]["split"], items[i]["category"]) for i in left if left[i] >= 20))
    # 원 VOT 구간별 오차(걱정 1)
    band = lambda v: "20-40" if v < 40 else ("40-60" if v < 60 else "60+")  # noqa: E731
    by_band = {}
    for b_ in ("20-40", "40-60", "60+"):
        for tv in VOT_GRID:
            e = [r["measured_vot_ms"] - r["target_vot_ms"] for r in ok_items if band(r["vot0_ms"]) == b_ and r["target_vot_ms"] == tv and r["measured_vot_ms"] is not None]
            e0 = [r["measured_vot_ms"] - r["target_vot_ms"] for r in ok_items if band(r["vot0_ms"]) == b_ and r["target_vot_ms"] == tv
                  and r["target_f0_st"] == 0.0 and r["measured_vot_ms"] is not None]
            by_band[f"{b_}|{tv}"] = dict(n=len(e), median_err=_med(e), median_abs_err=_med([abs(x) for x in e]),
                                        n_f0zero=len(e0), median_err_f0zero=_med(e0))
    # 깨뜨리기 (a) 측정기 둘의 조작 기울기
    slopes = dict(
        a_v2_vs_target=_slope([(r["item_id"], r["target_vot_ms"], r["measured_vot_ms"]) for r in ok_items if r["measured_vot_ms"] is not None]),
        autovot_vs_target=_slope([(r["item_id"], r["target_vot_ms"], r["vot_autovot_ms"]) for r in ok_items if r["vot_autovot_ms"] is not None]),
        a_v2_vs_target_f0zero=_slope([(r["item_id"], r["target_vot_ms"], r["measured_vot_ms"]) for r in ok_items if r["measured_vot_ms"] is not None and r["target_f0_st"] == 0]),
        autovot_vs_target_f0zero=_slope([(r["item_id"], r["target_vot_ms"], r["vot_autovot_ms"]) for r in ok_items if r["vot_autovot_ms"] is not None and r["target_f0_st"] == 0]),
        a_v2_vs_f0_target=_slope([(r["item_id"], r["target_f0_st"], r["measured_vot_ms"]) for r in ok_items if r["measured_vot_ms"] is not None]),
        autovot_vs_f0_target=_slope([(r["item_id"], r["target_f0_st"], r["vot_autovot_ms"]) for r in ok_items if r["vot_autovot_ms"] is not None]),
        f0_ac_vs_target=_slope([(r["item_id"], r["target_f0_st"], r["measured_f0_st"]) for r in ok_items if r["measured_f0_st"] is not None]),
        f0_cc_vs_target=_slope([(r["item_id"], r["target_f0_st"], r["measured_f0_cc_st"]) for r in ok_items if r["measured_f0_cc_st"] is not None]),
        f0_ac_vs_vot_target=_slope([(r["item_id"], r["target_vot_ms"], r["measured_f0_st"]) for r in ok_items if r["measured_f0_st"] is not None]))
    kept = [r for r in rows if not r["excluded"]]
    slopes_kept = dict(
        a_v2_vs_target=_slope([(r["item_id"], r["target_vot_ms"], r["measured_vot_ms"]) for r in kept]),
        autovot_vs_target=_slope([(r["item_id"], r["target_vot_ms"], r["vot_autovot_ms"]) for r in kept if r["vot_autovot_ms"] is not None]),
        f0_ac_vs_target=_slope([(r["item_id"], r["target_f0_st"], r["measured_f0_st"]) for r in kept]),
        f0_cc_vs_target=_slope([(r["item_id"], r["target_f0_st"], r["measured_f0_cc_st"]) for r in kept if r["measured_f0_cc_st"] is not None]))
    corr_kept = None
    if kept:
        xv = np.array([r["measured_vot_ms"] for r in kept]); xf = np.array([r["measured_f0_st"] for r in kept])
        corr_kept = round(float(np.corrcoef(xv, xf)[0, 1]), 4)
    av_a = [r["vot_autovot_ms"] - r["measured_vot_ms"] for r in ok_items if r["vot_autovot_ms"] is not None and r["measured_vot_ms"] is not None]
    ac_cc = [r["measured_f0_cc_st"] - r["measured_f0_st"] for r in ok_items if r["measured_f0_cc_st"] is not None and r["measured_f0_st"] is not None]
    # (d) 이음매·주기성
    seam = [r["seam_spec_db_max"] for r in rows if r["seam_spec_db_max"] is not None]
    seam_base = [items[i]["rows"][0]["seam_spec_db_base"] for i in items]
    per = {n: _q([r["periodicity"] for r in rows if r["n_rep"] == n and r["periodicity"] is not None]) for n in sorted({r["n_rep"] for r in rows})}
    per_base = _q([items[i]["rows"][-1]["periodicity_base"] for i in items])
    # 걱정 2: 불가능한 음높이 (화자 floor 는 measure_meta 의 speaker_ranges)
    floor_of = {it_["item_id"]: it_["rng"]["floor"] for it_ in load_items()}
    hi = dict(n_target_above_spk_ceiling=sum(1 for r in rows if r["target_f0_hz"] and r["target_f0_hz"] > r["spk_ceiling_hz"]),
              n_target_above_utt_p99=sum(1 for r in rows if r["target_f0_hz"] and r["utt_p99_hz"] and r["target_f0_hz"] > r["utt_p99_hz"]),
              n_target_above_utt_p99_lenis_plus65=sum(1 for r in rows if r["category"] == "lenis" and r["target_f0_st"] == 6.5 and r["target_f0_hz"] and r["utt_p99_hz"] and r["target_f0_hz"] > r["utt_p99_hz"]),
              n_lenis_plus65=sum(1 for r in rows if r["category"] == "lenis" and r["target_f0_st"] == 6.5),
              n_target_below_spk_floor=sum(1 for r in rows if r["target_f0_hz"] and r["target_f0_hz"] < floor_of[r["item_id"]]),
              n_target_below_spk_floor_by_step={str(s_): sum(1 for r in rows if r["target_f0_st"] == s_ and r["target_f0_hz"] and r["target_f0_hz"] < floor_of[r["item_id"]]) for s_ in F0_GRID})
    # 진단: 측정 범위를 이동만큼 옮기면
    diag = dict(f0_err_now=sum(1 for r in rows if r["exclude_reason"] == "f0_err"),
                f0_err_if_scaled=sum(1 for r in rows if r["resynth_pass"] and r["exclude_reason"] in ("f0_err",) and
                                     (r["diag_scaled_f0_st"] is None or abs(r["diag_scaled_f0_st"] - r["target_f0_st"]) > 1.5)),
                by_f0_step_err_now={str(s): sum(1 for r in rows if r["exclude_reason"] == "f0_err" and r["target_f0_st"] == s) for s in F0_GRID})
    disk = sum(os.path.getsize(os.path.join(ROOT, r["wav"])) for r in rows)
    # rev1 점검: 원 토큰 재측정(넓힌 범위) vs tokens.csv, 조각 겹침, 의도 VOT 대비 오차(교차 페이드 영향), rev0 대비 제외 수
    bd = [it_["base"] for it_ in items.values()]
    base_diff = dict(n=len(bd), fallback=sum(b_.get("fallback_to_tokens_csv", 0) for b_ in bd),
                     vot_missing=sum(1 for b_ in bd if b_["vot_remeasured"] is None),
                     vot_diff_gt5=sum(1 for b_ in bd if b_["vot_remeasured"] is not None and abs(b_["vot_remeasured"] - b_["vot_tokens_csv"]) > 5),
                     vot_diff_gt05=sum(1 for b_ in bd if b_["vot_remeasured"] is not None and abs(b_["vot_remeasured"] - b_["vot_tokens_csv"]) > 0.5),
                     f0_missing=sum(1 for b_ in bd if b_["f0w1_remeasured"] is None),
                     f0_diff_gt1st=sum(1 for b_ in bd if b_["f0w1_remeasured"] and b_["f0w1_tokens_csv"] and abs(st(b_["f0w1_remeasured"], b_["f0w1_tokens_csv"])) > 1),
                     f0_diff_gt01st=sum(1 for b_ in bd if b_["f0w1_remeasured"] and b_["f0w1_tokens_csv"] and abs(st(b_["f0w1_remeasured"], b_["f0w1_tokens_csv"])) > 0.1))
    band2 = lambda v: "20-40" if v < 40 else ("40-60" if v < 60 else "60+")  # noqa: E731
    ov = dict(stimuli=sum(1 for r in rows if r.get("chunk_overlap")),
              items=len({r["item_id"] for r in rows if r.get("chunk_overlap")}),
              by_band={b_: len({r["item_id"] for r in rows if r.get("chunk_overlap") and band2(r["vot0_ms"]) == b_}) for b_ in ("20-40", "40-60", "60+")})
    def _ei(pred):
        return _q([r["measured_vot_ms"] - r["intended_vot_ms"] for r in ok_items if pred(r) and r["measured_vot_ms"] is not None])
    err_int = dict(shorten=_ei(lambda r: r["actual_delta_ms"] < 0), lengthen=_ei(lambda r: r["actual_delta_ms"] > 0),
                   none=_ei(lambda r: r["actual_delta_ms"] == 0))
    cmp = None
    m0p = os.path.join(P3, "stimuli_manifest_rev0.csv")
    if a.rev != 0 and os.path.exists(m0p):
        m0 = list(csv.DictReader(open(m0p, encoding="utf-8")))
        cmp = dict(by_stratum={st_: dict(rev0=dict(Counter(r["exclude_reason"] or "kept" for r in m0 if r["stratum"] == st_)), rev1=ex_by[st_]) for st_ in strata},
                   by_f0_step={str(s_): dict(rev0=dict(Counter(r["exclude_reason"] or "kept" for r in m0 if float(r["target_f0_st"]) == s_)), rev1=ex_f0[str(s_)]) for s_ in F0_GRID},
                   by_vot_step={str(v_): dict(rev0=dict(Counter(r["exclude_reason"] or "kept" for r in m0 if int(r["target_vot_ms"]) == v_)), rev1=ex_vot[v_]) for v_ in VOT_GRID})
    refs = [rf for it_ in items.values() for rf in it_.get("refs", [])]
    if refs:
        with open(os.path.join(P3, f"reference_manifest_rev{a.rev}.csv"), "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["item_id", "kind", "split", "stratum", "category", "excluded_item", "wav", "wav_sha256"])
            w.writeheader()
            for rf in refs:
                it_ = items[rf["item_id"]]
                w.writerow(dict(rf, split=it_["split"], stratum=it_["stratum"], category=it_["category"],
                                excluded_item=int(left[rf["item_id"]] < 20 or not it_["resynth"]["pass"])))
    out = dict(command=f".venv/bin/python scripts/v2/phase3_stimuli.py summarize --rev {a.rev}", git_commit=git_head(), rev=a.rev,
               rules=RULES[a.rev], judge_criteria=crit, resynth=resyn, exclusions_by_stratum=ex_by, exclusions_by_vot_step=ex_vot,
               exclusions_by_f0_step=ex_f0, items_kept_by_stratum_split=kept_items,
               items_kept_by_split_category={f"{k[0]}|{k[1]}": v for k, v in kept_items_cat.items()},
               n_items_kept=sum(1 for i in left if left[i] >= 20), n_stimuli_kept=len(kept),
               vot_err_by_orig_band=by_band, manip_slopes_resynth_pass=slopes, manip_slopes_kept=slopes_kept,
               corr_measured_vot_f0_kept=corr_kept,
               autovot_minus_a=_q(av_a), f0_cc_minus_ac_st=_q(ac_cc), seam_spec_db=_q(seam), seam_spec_db_base=_q(seam_base),
               periodicity_by_nrep=per, periodicity_base=per_base, high_f0=hi, diag_scaled_range=diag,
               peak_over_0_99=sum(1 for r in rows if r["peak"] > 0.99), disk_bytes_wav=disk,
               base_remeasure_vs_tokens_csv=base_diff, chunk_overlap=ov, vot_err_vs_intended=err_int, compare_rev0=cmp)
    json.dump(out, open(os.path.join(P3, f"manipulation_check_rev{a.rev}.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    cols = ["stim_id", "source_token", "item_id", "split", "stratum", "category", "unit", "target_vot_ms", "measured_vot_ms",
            "target_f0_st", "measured_f0_st", "vot0_ms", "vot0_tokens_csv", "chunk_overlap", "actual_delta_ms", "intended_vot_ms", "n_rep", "chunk_ms", "a_fail",
            "vot_autovot_ms", "measured_f0_cc_st", "f0_w1_base_hz", "f0_w1_hz", "target_f0_hz", "voiced_ratio", "voiced_ratio_base",
            "seam_spec_db_max", "seam_spec_db_base", "n_seams", "periodicity", "periodicity_base", "diag_scaled_vot_ms", "diag_scaled_f0_st",
            "resynth_pass", "exclude_reason", "excluded", "peak", "dur_s", "wav", "wav_sha256"]
    with open(os.path.join(P3, "stimuli_manifest.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    with open(os.path.join(P3, f"resynth_check_rev{a.rev}.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["item_id", "stratum", "split", "category", "vot_tokens_csv", "vot_remeasured", "f0w1_tokens_csv", "f0w1_remeasured",
                    "resynth_vot", "resynth_f0", "dvot_ms", "df0_st", "pass"])
        for i in sorted(items):
            it = items[i]
            b, rs = it["base"], it["resynth"]
            w.writerow([i, it["stratum"], it["split"], it["category"], b["vot_tokens_csv"], b["vot_remeasured"], b["f0w1_tokens_csv"],
                        b["f0w1_remeasured"], rs["vot"], rs["f0"], rs["dvot"], rs["df0"], int(rs["pass"])])
    if not a.no_figs:
        figs(rows, items, a.rev)
    print(json.dumps(dict(judge=crit, n_items_kept=out["n_items_kept"], n_stimuli_kept=len(kept), resynth=resyn), ensure_ascii=False))


def figs(rows, items, rev):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    od = os.path.join(ROOT, "figures", "v2")
    os.makedirs(od, exist_ok=True)
    top, seen = [], set()   # 이음매 거리 상위 — 항목마다 하나씩(같은 항목의 F0 단계 5개가 같은 이음매를 공유한다)
    for r in sorted([r for r in rows if r["seam_spec_db_max"] is not None], key=lambda r: -r["seam_spec_db_max"]):
        if r["item_id"] not in seen:
            seen.add(r["item_id"])
            top.append(r)
        if len(top) == 6:
            break
    fig, axs = plt.subplots(3, 2, figsize=(10, 9))
    for ax, r in zip(axs.ravel(), top):
        x, _ = sf.read(os.path.join(ROOT, r["wav"]), dtype="float64")
        t0 = max(0.0, r["seam_t"][0] - 0.06)
        t1 = min(len(x) / SR, r["vowel_end"] + 0.03)
        seg = x[int(t0 * SR):int(t1 * SR)]
        ax.specgram(seg, NFFT=128, Fs=SR, noverlap=112, cmap="Greys")
        for s in r["seam_t"]:
            ax.axvline(s - t0, color="tab:red", lw=0.8, ls="--")
        ax.axvline(r["vowel_start"] - t0, color="tab:blue", lw=0.8)
        ax.set_title(f"VOT {r['vot0_ms']:.0f}→{r['target_vot_ms']} ms, F0 {r['target_f0_st']:+.2f} st, seam {r['seam_spec_db_max']:.1f} dB", fontsize=8)
        ax.set_ylim(0, 8000)
        ax.set_xlabel("s (from window start)", fontsize=7)
        ax.set_ylabel("Hz", fontsize=7)
        ax.tick_params(labelsize=6)
    fig.suptitle("Largest seam spectral discontinuities (red = seams, blue = vowel start)", fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(od, f"phase3_qc_seams_rev{rev}.png"), dpi=130)
    plt.close(fig)
    fig, axs = plt.subplots(1, 3, figsize=(13, 3.8))
    ok = [r for r in rows if r["resynth_pass"]]
    for ax, key, lab in ((axs[0], "measured_vot_ms", "A v2"), (axs[1], "vot_autovot_ms", "AutoVOT")):
        for tv in VOT_GRID:
            v = [r[key] for r in ok if r["target_vot_ms"] == tv and r[key] is not None]
            if v:
                ax.boxplot(v, positions=[tv], widths=5, showfliers=False)
        ax.plot([20, 105], [20, 105], color="tab:red", lw=0.8)
        ax.set_xlim(15, 110)
        ax.set_xlabel("target VOT (ms)")
        ax.set_ylabel(f"measured VOT, {lab} (ms)")
        ax.set_title(lab, fontsize=9)
    for s in F0_GRID:
        v = [r["measured_f0_st"] for r in ok if r["target_f0_st"] == s and r["measured_f0_st"] is not None]
        c = [r["measured_f0_cc_st"] for r in ok if r["target_f0_st"] == s and r["measured_f0_cc_st"] is not None]
        if v:
            axs[2].boxplot(v, positions=[s - 0.4], widths=0.6, showfliers=False)
        if c:
            axs[2].boxplot(c, positions=[s + 0.4], widths=0.6, showfliers=False, boxprops=dict(color="tab:blue"))
    axs[2].plot([-7, 7], [-7, 7], color="tab:red", lw=0.8)
    axs[2].set_xlabel("target F0 shift (st)")
    axs[2].set_ylabel("measured shift (st): black ac, blue cc")
    axs[2].set_xlim(-8, 8)
    axs[2].set_xticks(F0_GRID)
    axs[2].set_xticklabels([f"{v:+.2f}" for v in F0_GRID])
    fig.tight_layout()
    fig.savefig(os.path.join(od, f"phase3_qc_manip_rev{rev}.png"), dpi=130)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["make", "autovot", "known", "summarize"])
    ap.add_argument("--no-figs", action="store_true")
    ap.add_argument("--rev", type=int, default=0)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0, help="시험용: 앞 n 항목만, rev<k>_trial.jsonl 에 씀")
    a = ap.parse_args()
    {"make": cmd_make, "autovot": cmd_autovot, "known": cmd_known, "summarize": cmd_summarize}[a.stage](a)


if __name__ == "__main__":
    main()
