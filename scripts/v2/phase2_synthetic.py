#!/usr/bin/env python3
"""V2 합성 정상성 점검 (turn 105 지시 3). 실음성 측정 전에 측정기가 알려진 VOT 를 얼마나 틀리는지 잰다.

Part 1 순수 합성 CV: VOT 0·10·…·120 ms(13) × 파열 세기 2(강 = 모음 최대 진폭과 같음, 약 = −18 dB) ×
        모음 F0 2(115 Hz 남성 범위, 220 Hz 여성 범위) × 배경 2(없음, 백색잡음 SNR 25 dB) × 잡음 실현 3 = 312 자극.
        구성: 휴지 150 ms → 폐쇄(무음) 70 ms → 파열(3 ms 광대역 잡음, 지수 감쇠 τ=1 ms) →
              기식(성문 마찰 = 백색잡음을 모음 포먼트 필터에 통과, 모음 RMS −14 dB, VOT−3 ms 길이) →
              모음 /a/(성문 펄스열 F0 하강 10 % → 포먼트 700/1220/2600 Hz 직렬 공진기, 250 ms, 시작 10 ms 상승) → 휴지 100 ms.
        참값 VOT = 모음(유성) 시작 − 파열 시작. VOT 0 은 파열과 유성 시작이 같은 시각.
        «MFA 창» 모사: 파열음 구간 = [폐쇄 시작, 유성 시작] 을 10 ms 격자로 반올림 → 창 [시작−20 ms, 모음 시작+30 ms].
        ±20 ms 경계 흔들기 4종도 같이 잰다.
Part 2 실음성 기반: phase2_smoke 의 Zeroth dev clean 격음 토큰에서 기식 구간 가운데를 잘라 내거나(−10·−20·−30 ms)
        복제해 늘린다(+10·+20·+40 ms). 원 VOT 는 모르므로 참값은 «변화량 Δ»다. 측정기별 (측정 VOT 변화 − Δ) 를 잰다.
        조작 구간은 AutoVOT 와 랜드마크 A 의 기식 구간 교집합 안쪽(양끝 8 ms 여유)으로 — 한 측정기의 경계에만 맞춘 조작을 피한다.
출력: results/v2/phase2/synthetic_check.json (+ synthetic_rows.csv). 오디오는 data/cache/v2_phase2_synth/ 에만.
usage: <ROOT>/.venv/bin/python <ROOT>/scripts/v2/phase2_synthetic.py
"""
import csv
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
WORK = os.path.join(ROOT, "data", "cache", "v2_phase2_synth")
OUT = os.path.join(ROOT, "results", "v2", "phase2")
SMOKE = os.path.join(OUT, "smoke", "tokens_smoke.csv")
VOTS = list(range(0, 121, 10))
BURSTS = {"strong": 1.0, "weak": 10 ** (-18 / 20)}
F0S = {"male115": 115.0, "female220": 220.0}
NOISE = {"none": None, "white_snr25": 25.0}
SEEDS = [0, 1, 2]
JIT = [(-0.02, -0.02), (0.02, 0.02), (-0.02, 0.02), (0.02, -0.02)]
FORM = [(700, 80), (1220, 90), (2600, 120)]


def resonator(x, f, bw, sr=SR):
    r = np.exp(-np.pi * bw / sr)
    th = 2 * np.pi * f / sr
    a = [1, -2 * r * np.cos(th), r * r]
    b = [1 - r]  # 대략 이득 보정
    return sps.lfilter(b, a, x)


def formants(x):
    for f, bw in FORM:
        x = resonator(x, f, bw)
    return x


def vowel(f0, dur, rng):
    n = int(dur * SR)
    t = np.arange(n) / SR
    f = f0 * (1 - 0.10 * t / dur)
    ph = np.cumsum(f / SR)
    src = np.zeros(n)
    idx = np.where(np.diff(np.floor(ph + rng.uniform(0, 1))) > 0)[0] + 1
    src[idx] = 1.0
    src = sps.lfilter([1], [1, -1.9, 0.9025], src)  # 성문 펄스 저역 성형(이중 극 0.95)
    src = np.diff(src, prepend=0)                  # 입술 방사
    y = formants(src)
    env = np.ones(n)
    k = int(0.010 * SR)
    env[:k] = 0.5 - 0.5 * np.cos(np.pi * np.arange(k) / k)
    k2 = int(0.020 * SR)
    env[-k2:] = np.linspace(1, 0, k2)
    y = y * env
    return y / (np.max(np.abs(y)) + 1e-12)


def stimulus(vot_ms, burst, f0, snr, seed):
    rng = np.random.default_rng(seed * 1000 + int(vot_ms) + int(f0))
    pre, clo = 0.150, 0.070
    tb = pre + clo
    tv = tb + vot_ms / 1000.0
    total = tv + 0.250 + 0.100
    x = np.zeros(int(total * SR) + 1)
    v = vowel(f0, 0.250, rng)
    iv = int(round(tv * SR))
    x[iv:iv + len(v)] += v
    vr = np.sqrt(np.mean(v[int(0.03 * SR):] ** 2))
    ib = int(round(tb * SR))
    nb = int(0.003 * SR)
    bn = rng.standard_normal(nb) * np.exp(-np.arange(nb) / (0.001 * SR))
    x[ib:ib + nb] += burst * bn / (np.max(np.abs(bn)) + 1e-12)
    asp_len = int(round((vot_ms / 1000.0 - 0.003) * SR))
    if asp_len > 0:
        a = formants(rng.standard_normal(asp_len + 400))[400:]
        a = a / (np.sqrt(np.mean(a ** 2)) + 1e-12) * vr * 10 ** (-14 / 20)
        e = np.linspace(1.0, 0.6, asp_len)
        x[ib + nb:ib + nb + asp_len] += a * e
    if snr is not None:
        nz = rng.standard_normal(len(x))
        x = x + nz * vr * 10 ** (-snr / 20)
    x = x / (np.max(np.abs(x)) + 1e-12) * 0.8
    return x, tb, tv


def mfa_window(tb, tv):
    st = np.floor((tb - 0.070) * 100) / 100
    vs = np.round(tv * 100) / 100
    if vs <= st + 0.01:
        vs = st + 0.02
    return st, vs


def stats(err, fail, thr=20.0):
    e = np.array([x for x in err if x is not None])
    nf = sum(1 for x in err if x is None) + 0
    n = len(err)
    out = dict(n=n, n_measured=int(len(e)), fail_rate=round(nf / n, 3) if n else None)
    if len(e):
        out.update(bias_ms=round(float(e.mean()), 1), mae_ms=round(float(np.abs(e).mean()), 1),
                   median_abs_err_ms=round(float(np.median(np.abs(e))), 1),
                   gross_err_rate=round(float((np.abs(e) > thr).sum() + nf) / n, 3))
    return out


def part1(log):
    os.makedirs(os.path.join(WORK, "p1"), exist_ok=True)
    rows, av_items = [], []
    for vot in VOTS:
        for bk, bl in BURSTS.items():
            for fk, f0 in F0S.items():
                for nk, snr in NOISE.items():
                    for sd in SEEDS:
                        x, tb, tv = stimulus(vot, bl, f0, snr, sd)
                        sid = f"v{vot:03d}_{bk}_{fk}_{nk}_s{sd}"
                        wav = os.path.join(WORK, "p1", sid + ".wav")
                        sf.write(wav, x, SR, subtype="PCM_16")
                        st, vs = mfa_window(tb, tv)
                        w0, w1, se = st - 0.02, vs + 0.03, vs + 0.08
                        snd = parselmouth.Sound(x, sampling_frequency=SR)
                        fl, ce = (60, 250) if f0 < 150 else (120, 450)
                        A = L.landmark_a(x, SR, w0, w1, snd=snd, floor=fl, ceiling=ce, search_end=se)
                        B = L.landmark_b(x, SR, w0, w1, search_end=se)
                        jit = [L.landmark_a(x, SR, w0 + a, w1 + b, snd=snd, floor=fl, ceiling=ce, search_end=se + b)["vot"] for a, b in JIT]
                        rows.append(dict(id=sid, vot_true=vot, burst=bk, f0=fk, noise=nk, seed=sd,
                                         a=A["vot"], a_fail=A.get("fail") or "", a_burst_err_ms=None if A.get("burst") is None else (A["burst"] - tb) * 1000,
                                         a_onset_err_ms=None if A.get("onset") is None else (A["onset"] - tv) * 1000,
                                         b=B["vot"], a_jit=jit, win=(w0, w1), wav=wav, dur=len(x) / SR, tb=tb))
                        av_items.append((wav, len(x) / SR, [(round(w0, 4), round(w1, 4))]))
    out, rc = L.autovot_batch(av_items, os.path.join(WORK, "p1_av"), log)
    o15, _ = L.autovot_batch(av_items, os.path.join(WORK, "p1_av15"), log, min_vot=15)
    for r, (wav, _, _) in zip(rows, av_items):
        v = out[wav][0]
        r["av"] = v[2]
        r["av15"] = o15[wav][0][2]
        r["av_burst_err_ms"] = None if v[3] is None else (v[3] - r["tb"]) * 1000
    for j, (a, b) in enumerate(JIT):
        items = [(wav, d, [(round(w[0][0] + a, 4), round(w[0][1] + b, 4))]) for wav, d, w in av_items]
        oj, _ = L.autovot_batch(items, os.path.join(WORK, f"p1_av_j{j}"), log)
        for r, (wav, _, _) in zip(rows, items):
            r.setdefault("av_jit", [None] * len(JIT))[j] = oj[wav][0][2]
    return rows, rc


def summarize_p1(rows):
    def err(rr, k):
        return [None if r[k] is None else r[k] - r["vot_true"] for r in rr]
    res = {}
    for m in ("av", "av15", "a", "b"):
        res[m] = dict(overall=stats(err(rows, m), None))
        res[m]["by_range"] = {nm: stats(err([r for r in rows if lo <= r["vot_true"] <= hi], m), None)
                              for nm, (lo, hi) in (("short_0_30", (0, 30)), ("mid_40_70", (40, 70)), ("long_80_120", (80, 120)))}
        res[m]["by_vot"] = {str(v): stats(err([r for r in rows if r["vot_true"] == v], m), None) for v in VOTS}
        for fac, levels in (("burst", BURSTS), ("f0", F0S), ("noise", NOISE)):
            res[m]["by_" + fac] = {lv: stats(err([r for r in rows if r[fac] == lv], m), None) for lv in levels}
        res[m]["by_burst_x_range"] = {f"{bk}|{nm}": stats(err([r for r in rows if r["burst"] == bk and lo <= r["vot_true"] <= hi], m), None)
                                      for bk in BURSTS for nm, (lo, hi) in (("short_0_30", (0, 30)), ("long_80_120", (80, 120)))}
    # 랜드마크 구성요소 오차
    res["a_components"] = dict(
        burst_err_ms=stats([r["a_burst_err_ms"] for r in rows], None),
        onset_err_ms=stats([r["a_onset_err_ms"] for r in rows], None))
    res["av_components"] = dict(burst_err_ms=stats([r["av_burst_err_ms"] for r in rows], None))
    # 경계 흔들기: 기준 창 대비 변화
    jit = {}
    for m, base, jk in (("a", "a", "a_jit"), ("av", "av", "av_jit")):
        jit[m] = []
        for j, (a, b) in enumerate(JIT):
            d = [r[jk][j] - r[base] for r in rows if r[base] is not None and r[jk][j] is not None]
            jit[m].append(dict(shift_start_ms=int(a * 1000), shift_end_ms=int(b * 1000), n=len(d),
                               median_abs_change_ms=round(float(np.median(np.abs(d))), 1) if d else None,
                               share_change_gt5ms=round(float(np.mean(np.abs(np.array(d)) > 5)), 3) if d else None,
                               n_lost=sum(1 for r in rows if r[base] is not None and r[jk][j] is None)))
    res["jitter_pm20ms"] = jit
    # 측정기 간 일치: 두 측정기 차이가 참값 오차를 얼마나 드러내나
    both = [r for r in rows if r["a"] is not None and r["av"] is not None]
    if both:
        dd = np.array([abs(r["a"] - r["av"]) for r in both])
        ea = np.array([abs(r["a"] - r["vot_true"]) for r in both])
        eav = np.array([abs(r["av"] - r["vot_true"]) for r in both])
        res["a_vs_av_disagreement"] = dict(n=len(both), mae_between_ms=round(float(dd.mean()), 1),
                                           corr_disagreement_with_max_true_err=round(float(np.corrcoef(dd, np.maximum(ea, eav))[0, 1]), 3))
    return res


# ------------------------------------------------------------------ Part 2
def splice(x, sr, c0, c1, delta_ms, xf=0.002):
    """[c0,c1] (기식 안쪽) 에서 가운데 |Δ| 를 잘라 내거나(Δ<0), 가운데 조각을 복제해 끼운다(Δ>0). 이음매 2 ms 교차 페이드."""
    n_x = int(xf * sr)
    d = int(round(abs(delta_ms) / 1000 * sr))
    mid = int((c0 + c1) / 2 * sr)
    if delta_ms < 0:
        a, b = mid - d // 2, mid - d // 2 + d
        left, right = x[:a + n_x], x[b:]
    else:
        seg_len = min(d, int((c1 - c0) * sr) - 2 * n_x)
        if seg_len <= n_x * 2:
            return None
        reps = int(np.ceil((d + 2 * n_x) / seg_len))
        seg = x[mid - seg_len // 2: mid - seg_len // 2 + seg_len]
        ins = np.tile(seg, reps + 1)[:d + 2 * n_x]  # 교차 페이드 두 번에 n_x 씩 겹치므로 d + 2·n_x 를 끼워야 순증가가 정확히 d
        left = np.concatenate([x[:mid], np.zeros(0)])
        right = x[mid:]
        # left + ins (교차 페이드) + right
        out = cross(left, ins, n_x)
        return cross(out, right, n_x)
    return cross(left, right, n_x)


def cross(a, b, n):
    if n <= 0 or len(a) < n or len(b) < n:
        return np.concatenate([a, b])
    w = np.linspace(1, 0, n)
    mid = a[-n:] * w + b[:n] * (1 - w)
    return np.concatenate([a[:-n], mid, b[n:]])


def part2(log):
    if not os.path.exists(SMOKE):
        return dict(status="smoke 없음 — phase2_smoke.py 먼저"), []
    toks = list(csv.DictReader(open(SMOKE, encoding="utf-8")))

    def f(v):
        return None if v in ("", "None", None) else float(v)
    cand = []
    for t in toks:
        if t["category"] != "aspirated":
            continue
        ba, oa, bav, vav = f(t["burst_a"]), f(t["onset_a"]), f(t["burst_autovot"]), f(t["vot_autovot_ms"])
        if None in (ba, oa, bav, vav):
            continue
        c0 = max(ba, bav) + 0.008
        c1 = min(oa, bav + vav / 1000) - 0.008
        if c1 - c0 >= 0.015:
            cand.append((t, c0, c1))
    os.makedirs(os.path.join(WORK, "p2"), exist_ok=True)
    deltas = [-30, -20, -10, 10, 20, 40]
    recs, av_items = [], []
    audio = {}
    for t, c0, c1 in cand:
        utt = t["token_id"].split("#")[0]
        if utt not in audio:
            x, sr = sf.read(os.path.join(ROOT, "data", "audio", "zeroth", "dev", utt + ".wav"), dtype="float64")
            audio[utt] = (x if x.ndim == 1 else x.mean(axis=1), sr)
        x, sr = audio[utt]
        st, vs = f(t["mfa_start"]), f(t["mfa_vowel_start"])
        spk_fl, spk_ce = f(t["spk_f0_floor"]), f(t["spk_f0_ceiling"])
        for dl in [0] + deltas:
            if dl < 0 and abs(dl) / 1000 > (c1 - c0) - 0.004:
                continue
            y = x if dl == 0 else splice(x, sr, c0, c1, dl)
            if y is None:
                continue
            # 창: 기준 창의 끝을 Δ 만큼 이동(조작 지점이 창 안이므로 모음 시작이 Δ 만큼 밀린다)
            lo = max(0, int((st - 0.3) * sr))
            hi = min(len(y), int((vs + dl / 1000 + 0.4) * sr))
            seg = y[lo:hi]
            off = lo / sr
            w0, w1 = st - 0.02 - off, vs + dl / 1000 + 0.03 - off
            se = vs + dl / 1000 + 0.08 - off
            snd = parselmouth.Sound(seg, sampling_frequency=sr)
            A = L.landmark_a(seg, sr, w0, w1, snd=snd, floor=spk_fl, ceiling=spk_ce, search_end=se)
            B = L.landmark_b(seg, sr, w0, w1, search_end=se)
            sid = t["token_id"].replace("#", "_") + f"_d{dl:+d}"
            wav = os.path.join(WORK, "p2", sid + ".wav")
            sf.write(wav, seg, sr, subtype="PCM_16")
            av_items.append((wav, len(seg) / sr, [(round(w0, 4), round(w1, 4))]))
            recs.append(dict(token_id=t["token_id"], speaker=t["speaker"], delta=dl, a=A["vot"], b=B["vot"], wav=wav))
    out, rc = L.autovot_batch(av_items, os.path.join(WORK, "p2_av"), log)
    o15, _ = L.autovot_batch(av_items, os.path.join(WORK, "p2_av15"), log, min_vot=15)
    for r, (wav, _, _) in zip(recs, av_items):
        r["av"] = out[wav][0][2]
        r["av15"] = o15[wav][0][2]
    res = dict(n_candidate_tokens=len(cand), n_speakers=len({t["speaker"] for t, _, _ in cand}),
               n_aspirated_in_smoke=sum(1 for t in toks if t["category"] == "aspirated"), deltas_ms=deltas)
    for m in ("av", "av15", "a", "b"):
        base = {r["token_id"]: r[m] for r in recs if r["delta"] == 0}
        per = {}
        allerr = []
        for dl in deltas:
            e = []
            for r in recs:
                if r["delta"] != dl:
                    continue
                b0 = base.get(r["token_id"])
                e.append(None if (b0 is None or r[m] is None) else (r[m] - b0) - dl)
            allerr += e
            per[str(dl)] = stats(e, None, thr=10.0)
        res[m] = dict(overall=stats(allerr, None, thr=10.0), by_delta=per,
                      shorten=stats([x for dl in deltas if dl < 0 for x in [None]] and
                                    [((r[m] - base[r["token_id"]]) - r["delta"]) if (r[m] is not None and base.get(r["token_id"]) is not None) else None
                                     for r in recs if r["delta"] < 0], None, thr=10.0),
                      lengthen=stats([((r[m] - base[r["token_id"]]) - r["delta"]) if (r[m] is not None and base.get(r["token_id"]) is not None) else None
                                      for r in recs if r["delta"] > 0], None, thr=10.0))
    res["note"] = ("참값은 조작량 Δ 뿐이다(원 VOT 미지). 조작 구간을 두 측정기 기식 구간의 교집합 안쪽에 잡았으므로 "
                   "두 측정기가 둘 다 파열을 크게 놓친 토큰은 후보에서 빠진다 → 이 점검은 «측정기가 기식 길이 변화를 따라가는가»만 본다. "
                   "gross_err_rate 기준은 |오차|>10 ms (V4 판정 기준 중앙값 ≤10 ms 와 맞춤).")
    return res, recs


def main():
    os.makedirs(OUT, exist_ok=True)
    log = os.path.join(OUT, "synthetic_autovot.log")
    open(log, "w").close()
    rows, rc1 = part1(log)
    p1 = summarize_p1(rows)
    p2, recs = part2(log)
    res = dict(command=".venv/bin/python scripts/v2/phase2_synthetic.py", git_commit=L.git_commit(),
               measurers=dict(av="AutoVOT 0.94.1 기본 모델(영어 학습), --min_vot_length 5 — 판정기 열 vot_autovot_ms 후보",
                              av15="같은 AutoVOT, 기본값 --min_vot_length 15 (비교용)",
                              a="랜드마크 A v2: 2 kHz 고역 에너지 3 ms 상승 최대 + parselmouth ac 유성 20 ms 연속 & 저역(<400 Hz) 에너지 ≥ 최대−15 dB — 판정기 열 vot_landmark_ms",
                              b="랜드마크 B v2: 스펙트럴 플럭스 최대 + pyin voiced_prob ≥ 0.25 5 ms 연속 — 셋째 추정기 후보"),
               revision_note="1차 실행(synthetic_check_round1.json)에서 A 의 유성 시작이 기식 잡음에 가짜 유성으로 앞당겨지고(여성 F0·긴 VOT), B 는 pyin voiced_flag 가 늦게 켜져 +80 ms 편향이었다. 두 규칙을 고친 2차가 이 파일이다. 합성 격자에 맞춘 수정이므로 Part 2(실음성 기반)와 실음성 일치도가 독립 점검이다.",
               part1_design=dict(vot_ms=VOTS, burst_db={"strong": 0, "weak": -18}, f0_hz=F0S, noise=NOISE, seeds=SEEDS,
                                 n_stimuli=len(rows), aspiration_db_re_vowel=-14, closure_ms=70, burst_ms=3,
                                 mfa_window="파열음 구간 [폐쇄 시작, 유성 시작] 10 ms 격자 반올림 → 창 [시작−20, 모음 시작+30] ms, 유성 탐색 모음 시작+80 ms 까지",
                                 autovot_rc=rc1),
               part1=p1, part2_real_based=p2,
               caveat="Part 1 은 «측정기가 내가 만든 신호를 읽는가»만 보인다. 평음 유성화·이중 파열·약한 기식 같은 실음성 실패는 Part 2 와 V2 본 측정의 제외 규칙으로만 다룬다.")
    json.dump(res, open(os.path.join(OUT, "synthetic_check.json"), "w"), ensure_ascii=False, indent=1, default=float)
    with open(os.path.join(OUT, "synthetic_rows.csv"), "w", newline="") as fo:
        w = csv.writer(fo)
        w.writerow(["part", "id", "vot_true_or_delta", "burst", "f0", "noise", "seed", "vot_autovot_ms", "vot_autovot15_ms", "vot_landmark_a_ms", "vot_landmark_b_ms", "a_fail"])
        for r in rows:
            w.writerow([1, r["id"], r["vot_true"], r["burst"], r["f0"], r["noise"], r["seed"],
                        *[None if r[k] is None else round(r[k], 1) for k in ("av", "av15", "a", "b")], r["a_fail"]])
        for r in recs:
            w.writerow([2, r["token_id"], r["delta"], "", "", "", "",
                        *[None if r[k] is None else round(r[k], 1) for k in ("av", "av15", "a", "b")], ""])
    brief = {m: p1[m]["by_range"] for m in ("av", "av15", "a", "b")}
    print(json.dumps(brief, ensure_ascii=False))
    print(json.dumps({m: p2.get(m, {}).get("overall") for m in ("av", "av15", "a", "b")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
