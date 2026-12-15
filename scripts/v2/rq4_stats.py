#!/usr/bin/env python3
"""RQ4 집계·확증 통계 (prereg/v2_phase4.md 가 가리키는 코드, turn 110 에 사전등록 전 커밋).

하위 명령
  count <hyp.jsonl> <out.jsonl>
      발화마다 V1 과 같은 코드(phase1_run.analyze_utt, 정렬 E, 표기 관행 목록)로 센다:
      ser(계열 혼동, series_onset·series_onset+coda), opp_sp(철자판 기회, opp:spelling|all|all),
      ser_ac(표면판 acoustic 혼동), opp_sf(표면판 기회), coda_sub(양쪽 종성·대표음 다름, phase1_posthoc 과 같은 규칙),
      opp_coda(정답 음절 중 종성 있는 수), D1(공백 포함 편집 수), N(정답 길이). 원문은 쓰지 않는다.
  stats <counts_dir> <out.json> [--split test|dev]
      counts_dir/<condition>__<size>__s<seed>__<layer>.jsonl 을 모두 읽어 사전등록 §6 의 확증·보조 분석을 한다.
  selftest
      합성 자료로 1종 오류(귀무)·검출(대립)·Holm/그래프 절차를 점검한다(test 자료 없음).

고정 값(사전등록 §6)
  조건: zeroshot std aux f0 aux_shuf · 크기: 1h 10h full · 층: clean noisy
  확증 대비 K1 = std − aux, K2 = std − f0, K3 = aux_shuf − aux (모두 «오류율이 줄었다» 방향, 단측)
  확증 지표: ser/opp_sp(철자판 계열 혼동 기회당 오류율), coda_sub/opp_coda(종성 교체율). clean·noisy 합산(같은 발화 = 같은 군집).
  확증 크기: CONFIRM_SIZE(아래 규칙, V5 축소 분기). 다른 크기는 기술.
  시드: 조건마다 시드별 발화 오류 수의 평균을 발화 값으로 쓴다(시드는 재표집하지 않는다). 시드 사이 SD 는 따로 보고.
  p 값: 군집 부호 뒤집기(Zeroth = 화자, FLEURS = 발화). 통계량 = Σ_c d_c / Σ 기회, d_c = 군집 c 의 (A − B) 오류 수 합.
        뒤집기 100,000회 몬테카를로(numpy default_rng(20261126)), p = (#{T* ≥ T} + 1) / (100,001).
  CI : 상대 감소 = 1 − rate_B / rate_A (귀무 0, «위험비»가 아니다). (i) 데이터셋 층화 군집 부트스트랩 B=10,000 백분위 95%,
       (ii) 묶음 잭나이프(Zeroth 화자 10묶음 + FLEURS 발화를 ID 정렬 순서로 10묶음, t_19) 95%. 판정에는 둘 중 넓은 쪽을 쓴다.
  다중성: 그래프 순차 기각 절차. 처음 가중치 K1s K1c K2s K2c 각 1/4, K3s K3c 0, α=0.05.
          K1m 이 기각되면 그 가중치를 K3m 으로 모두 넘긴다. K2m 이 기각되면 다른 지표의 K2 로 넘긴다(이미 기각이면 남은 가설에 균등).
          K3m 이 기각되면 남은 가설에 균등. 가설 i 는 p_i ≤ w_i·α 일 때 기각, 기각마다 가중치를 다시 나눈다.
          축소로 빠진 가설: 처음 가중치를 처음 가중치 > 0 인 남은 가설에 균등하게 더하고, 빠진 가설로 가는 전이는 버린다.
  SESOI: RR 0.20. CER 비열등 한계: +0.15 pp (CER_B − CER_A 의 판정 CI 상한 < 0.15 pp → 비열등).
"""
import glob, json, math, os, subprocess, sys
from collections import defaultdict

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SEED = 20261126
NFLIP, NBOOT = 100000, 10000
ALPHA, SESOI, NI_MARGIN_PP = 0.05, 0.20, 0.15
CONTRASTS = {"K1": ("std", "aux"), "K2": ("std", "f0"), "K3": ("aux_shuf", "aux")}
METRICS = {"s": ("ser", "opp_sp"), "c": ("coda_sub", "opp_coda")}
SECONDARY = {"surface": ("ser_ac", "opp_sf")}
SIZES = ("1h", "10h", "full")


def git_head():
    return subprocess.run(["git", "-C", ROOT, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()


# ------------------------------------------------------------------ count
def count(hyp_path, out_path):
    import phase1_lib as L
    import phase1_run as RUN
    man, _ = RUN.load_meta()
    conv = RUN.load_conventions()
    typer, mfa = RUN.Typer(), L.load_mfa_dict()
    n = 0
    with open(out_path, "w", encoding="utf-8") as fo:
        for line in open(hyp_path, encoding="utf-8"):
            d = json.loads(line)
            m = man[d["id"]]
            rn = L.normalize(m["ref"])
            hn = L.normalize(d.get("hyp") or "") if d.get("status", "ok") == "ok" else ""
            rec, rows, _s, _c, _e = RUN.analyze_utt(rn, hn, conv, typer, mfa)
            RUN.finish_rec(rec)
            cs = 0
            for r in rows:
                if r["error_class"] == "coda_diff":
                    rc, hc = L.decompose(r["ref_syllable"])[2], L.decompose(r["hyp_syllable"])[2]
                    cs += bool(rc and hc)
            fo.write(json.dumps(dict(id=d["id"], dataset=m["dataset"], cluster=str(RUN.cluster_of(m)), status=d.get("status", "ok"),
                                     ser=rec["ser"], opp_sp=rec["opp:spelling|all|all"], ser_ac=rec["ser_acoustic"],
                                     opp_sf=rec["opp:surface|all|all"], coda_sub=cs,
                                     opp_coda=sum(1 for ch in rn if L.is_hangul(ch) and L.decompose(ch)[2]),
                                     D1=rec["D1"], N=rec["N"])) + "\n")
            n += 1
    print("counted", n, "→", out_path)


# ------------------------------------------------------------------ 통계 도구
def load_counts(d):
    runs = defaultdict(dict)   # (cond, size, layer) → seed → {id: rec}
    for p in sorted(glob.glob(os.path.join(d, "*.jsonl"))):
        cond, size, seed, layer = os.path.basename(p)[:-6].split("__")
        runs[(cond, size, layer)][seed] = {r["id"]: r for r in map(json.loads, open(p, encoding="utf-8"))}
    return runs


def utt_means(runs, cond, size, layers, key):
    """발화 → (dataset, cluster, 시드 평균 오류 수 합(층 합산), 기회 합)."""
    out = {}
    for lay in layers:
        seeds = runs.get((cond, size, lay))
        if not seeds:
            return None
        ids = set.intersection(*[set(v) for v in seeds.values()])
        for i in ids:
            recs = [seeds[s][i] for s in sorted(seeds)]
            e = float(np.mean([r[key[0]] for r in recs]))
            o = recs[0][key[1]]
            if i in out:
                ds, cl, e0, o0 = out[i]
                out[(i)] = (ds, cl, e0 + e, o0 + o)
            else:
                out[i] = (recs[0]["dataset"], recs[0]["cluster"], e, o)
    return out


def per_seed_rate(runs, cond, size, layers, key):
    rates = []
    seeds = set.intersection(*[set(runs[(cond, size, l)]) for l in layers]) if all((cond, size, l) in runs for l in layers) else set()
    for s in sorted(seeds):
        e = sum(r[key[0]] for l in layers for r in runs[(cond, size, l)][s].values())
        o = sum(r[key[1]] for l in layers for r in runs[(cond, size, l)][s].values())
        rates.append(e / o if o else None)
    return rates


def clusters(a, b):
    """A·B 발화값 → 군집 배열 (dataset, a_err, b_err, opp)."""
    ids = sorted(set(a) & set(b))
    cl = defaultdict(lambda: [None, 0.0, 0.0, 0.0])
    for i in ids:
        ds, c, ea, o = a[i]
        cl[c][0] = ds
        cl[c][1] += ea
        cl[c][2] += b[i][2]
        cl[c][3] += o
    keys = sorted(cl)
    return keys, np.array([cl[k][0] for k in keys]), np.array([[cl[k][1], cl[k][2], cl[k][3]] for k in keys])


def signflip_p(M, rng, nflip=NFLIP):
    """군집 16개 이하면 2^n 정확 열거(Zeroth 만 판 = 1,024), 아니면 몬테카를로."""
    d = M[:, 0] - M[:, 1]
    T = d.sum() / M[:, 2].sum()
    if len(d) <= 16:
        import itertools
        s = np.array(list(itertools.product([-1.0, 1.0], repeat=len(d))))
        Ts = (s @ d) / M[:, 2].sum()
        return float(T), float(np.mean(Ts >= T - 1e-15))
    s = rng.choice([-1.0, 1.0], size=(nflip, len(d)))
    Ts = (s @ d) / M[:, 2].sum()
    return float(T), float((np.sum(Ts >= T - 1e-15) + 1) / (nflip + 1))


def rel_red(M):
    ra, rb = M[:, 0].sum() / M[:, 2].sum(), M[:, 1].sum() / M[:, 2].sum()
    return (1 - rb / ra) if ra > 0 else float("nan"), ra, rb


def boot_ci(M, ds, rng, nboot=NBOOT):
    idx = {k: np.where(ds == k)[0] for k in sorted(set(ds))}
    vals = []
    for _ in range(nboot):
        pick = np.concatenate([rng.choice(v, size=len(v), replace=True) for v in idx.values()])
        vals.append(rel_red(M[pick])[0])
    vals = np.array([v for v in vals if np.isfinite(v)])
    return [float(np.quantile(vals, 0.025)), float(np.quantile(vals, 0.975))] if len(vals) else [None, None]


def jack_ci(M, ds, keys):
    z = np.where(ds == "zeroth")[0]
    f = np.where(ds != "zeroth")[0]
    f = f[np.argsort(np.array(keys)[f])]
    groups = [[i] for i in z] + [list(g) for g in np.array_split(f, 10) if len(g)]
    G = len(groups)
    full = rel_red(M)[0]
    th = []
    for g in groups:
        keep = np.setdiff1d(np.arange(len(M)), g)
        th.append(rel_red(M[keep])[0])
    th = np.array(th)
    se = math.sqrt((G - 1) / G * np.sum((th - th.mean()) ** 2))
    from scipy.stats import t as tdist
    q = tdist.ppf(0.975, G - 1)
    return [float(full - q * se), float(full + q * se)], G


def clean_only(runs, a, b, size, key, rng):
    """사전 지정 민감도: clean 층만(noisy 의 babble 원천 화자 누설을 뺀 판)."""
    ua, ub = utt_means(runs, a, size, ("clean",), key), utt_means(runs, b, size, ("clean",), key)
    if ua is None or ub is None:
        return None
    keys, ds, M = clusters(ua, ub)
    T, p = signflip_p(M, rng)
    return dict(rel_reduction=rel_red(M)[0], p_signflip_one_sided=p, events_A=float(M[:, 0].sum()), events_B=float(M[:, 1].sum()))


def sent_group_clusters(ua):
    """민감도: FLEURS 군집을 발화 대신 문장 묶음(manifest sent_group)으로."""
    man = {}
    for l in open(os.path.join(ROOT, "data", "manifest.jsonl"), encoding="utf-8"):
        d = json.loads(l)
        man[d["id"]] = d.get("sent_group")
    return {i: (v[0], v[1] if v[0] == "zeroth" else str(man.get(i)), v[2], v[3]) for i, v in ua.items()}


def cer_diff(runs, a, b, size, layers):
    ua = utt_means(runs, a, size, layers, ("D1", "N"))
    ub = utt_means(runs, b, size, layers, ("D1", "N"))
    if ua is None or ub is None:
        return None
    keys, ds, M = clusters(ua, ub)
    d = (M[:, 1].sum() - M[:, 0].sum()) / M[:, 2].sum() * 100   # CER_B − CER_A (pp)
    rng = np.random.default_rng(SEED + 7)
    idx = {k: np.where(ds == k)[0] for k in sorted(set(ds))}
    vals = []
    for _ in range(NBOOT):
        pick = np.concatenate([rng.choice(v, size=len(v), replace=True) for v in idx.values()])
        Mp = M[pick]
        vals.append((Mp[:, 1].sum() - Mp[:, 0].sum()) / Mp[:, 2].sum() * 100)
    lo, hi = float(np.quantile(vals, 0.025)), float(np.quantile(vals, 0.975))
    # 잭나이프(6.2 와 같은 묶음) — 판정 CI = 넓은 쪽
    z = np.where(ds == "zeroth")[0]
    fl = np.where(ds != "zeroth")[0]
    fl = fl[np.argsort(np.array(keys)[fl])]
    groups = [[i] for i in z] + [list(g) for g in np.array_split(fl, 10) if len(g)]
    G = len(groups)
    th = np.array([(lambda Mk: (Mk[:, 1].sum() - Mk[:, 0].sum()) / Mk[:, 2].sum() * 100)(M[np.setdiff1d(np.arange(len(M)), g)]) for g in groups])
    se = math.sqrt((G - 1) / G * np.sum((th - th.mean()) ** 2))
    from scipy.stats import t as tdist
    q = tdist.ppf(0.975, G - 1)
    jlo, jhi = d - q * se, d + q * se
    dlo, dhi = min(lo, jlo), max(hi, jhi)
    return dict(cer_b_minus_a_pp=round(d, 4), boot95=[round(lo, 4), round(hi, 4)], jack95=[round(jlo, 4), round(jhi, 4)],
                decision_ci=[round(dlo, 4), round(dhi, 4)], margin_pp=NI_MARGIN_PP, noninferior=dhi < NI_MARGIN_PP,
                noninferior_at_0p10_descriptive=dhi < 0.10)


def graph_procedure(p, w, trans, alpha=ALPHA):
    """p: {h: p}, w: {h: 가중치}, trans: {h: {g: 비율}}. 반환 기각 집합(순서대로)."""
    H = [h for h in p if p[h] is not None]
    lost = sum(v for h, v in w.items() if h not in H)       # 축소 분기로 빠진 가설의 처음 가중치
    live = [h for h in H if w.get(h, 0.0) > 0]
    w = {h: w.get(h, 0.0) + (lost / len(live) if h in live else 0.0) for h in H}   # 처음 가중치 > 0 인 남은 가설에 균등. 빠진 가설로 가는 전이는 버린다
    G = {h: {g: trans.get(h, {}).get(g, 0.0) for g in H if g != h} for h in H}
    rej = []
    while True:
        cand = [h for h in H if h not in rej and p[h] <= w[h] * alpha + 1e-15]
        if not cand:
            return rej
        j = min(cand, key=lambda h: p[h])
        rej.append(j)
        rest = [h for h in H if h not in rej]
        nw, nG = {}, {}
        for l in rest:
            nw[l] = w[l] + w[j] * G[j].get(l, 0.0)
        for l in rest:
            nG[l] = {}
            for k in rest:
                if k == l:
                    continue
                den = 1 - G[l].get(j, 0.0) * G[j].get(l, 0.0)
                nG[l][k] = (G[l].get(k, 0.0) + G[l].get(j, 0.0) * G[j].get(k, 0.0)) / den if den > 0 else 0.0
        w, G = nw, nG
        H = rest + rej


WEIGHTS = {"K1s": .25, "K1c": .25, "K2s": .25, "K2c": .25, "K3s": 0.0, "K3c": 0.0}
TRANS = {"K1s": {"K3s": 1.0}, "K1c": {"K3c": 1.0},
         "K2s": {"K2c": 1.0}, "K2c": {"K2s": 1.0},
         "K3s": {"K1c": 1 / 3, "K2s": 1 / 3, "K2c": 1 / 3}, "K3c": {"K1s": 1 / 3, "K2s": 1 / 3, "K2c": 1 / 3}}


def verdict_sentence(h, rej, ci_lo, ci_hi):
    """사전등록 §6.6 의 결과별 문장 규칙."""
    if h.startswith("K3"):
        if rej:
            return "보조 헤드 이득은 라벨을 섞은 대조군보다 크다 → «음성학 라벨 내용의 효과»라고 쓸 수 있다"
        return "라벨을 섞은 대조군과 구분되지 않는다 → «지식 효과»를 주장하지 않는다. 이득이 있었다면 «다중과제 정규화와 구분되지 않는 개선»으로만 쓴다"
    if rej:
        s = "확증: 표준 미세조정보다 오류율이 낮다"
        if ci_lo is not None and ci_lo >= SESOI:
            s += f"(판정 CI 하한 ≥ SESOI {SESOI:.0%})"
        return s
    if ci_hi is not None and ci_hi < SESOI:
        return f"검출 안 됨, 그리고 상대 감소 ≥ {SESOI:.0%} 인 효과는 배제된다(판정 CI 상한 < SESOI)"
    return f"검출 안 됨, 상대 감소 ≥ {SESOI:.0%} 효과도 배제 못 함 — «효과 없음»이 아니라 «이 평가셋으로 결론 불가»"


def stats(cdir, out, split="test"):
    if split == "test":
        r_ = subprocess.run(["git", "-C", ROOT, "log", "--format=%H", "--", "prereg/v2_phase4.md"], capture_output=True, text=True)
        if not r_.stdout.strip():
            sys.exit("prereg/v2_phase4.md 미커밋 — test 통계 금지")
    runs = load_counts(cdir)
    plan = json.load(open(os.path.join(ROOT, "results", "v2", "phase5_pilot", "pilot.json"), encoding="utf-8")).get("plan", {}) \
        if os.path.exists(os.path.join(ROOT, "results", "v2", "phase5_pilot", "pilot.json")) else {}
    have = {s for (c, s, l) in runs}
    confirm_size = "full" if "full" in have else ("10h" if "10h" in have else None)
    seeds_n = {k: len(v) for k, v in runs.items()}
    res = dict(command=f".venv/bin/python scripts/v2/rq4_stats.py stats {os.path.relpath(cdir, ROOT)} {os.path.relpath(out, ROOT)} --split {split}",
               git_commit=git_head(), split=split, confirm_size=confirm_size, seeds_per_run={"|".join(k): v for k, v in seeds_n.items()}, v5_plan=plan,
               rule="확증 크기 = 실행된 것 중 full, 없으면 10h. 1h 만 있으면 확증 없음(모두 기술). 시드 1개뿐인 조건이 확증 대비에 있으면 그 대비는 확증에서 뺀다.")
    layers = ("clean", "noisy")
    rng = np.random.default_rng(SEED)
    tests = {}
    for kname, (a, b) in CONTRASTS.items():
        for mk, key in METRICS.items():
            h = kname + mk
            if confirm_size is None:
                tests[h] = dict(status="확증 없음(1h 만 실행)")
                continue
            ua, ub = utt_means(runs, a, confirm_size, layers, key), utt_means(runs, b, confirm_size, layers, key)
            if ua is None or ub is None:
                tests[h] = dict(status="조건 없음(V5 축소)")
                continue
            if min(seeds_n.get((c, confirm_size, l), 0) for c in (a, b) for l in layers) < 2:
                tests[h] = dict(status="시드 1개 — 확증에서 뺌(기술만)")
                continue
            keys, ds, M = clusters(ua, ub)
            T, p = signflip_p(M, rng)
            est, ra, rb = rel_red(M)
            bci = boot_ci(M, ds, rng)
            jci, G = jack_ci(M, ds, keys)
            lo = min(x for x in (bci[0], jci[0]) if x is not None)
            hi = max(x for x in (bci[1], jci[1]) if x is not None)
            tests[h] = dict(status="검정", A=a, B=b, metric=key, rate_A=ra, rate_B=rb, events_A=float(M[:, 0].sum()), events_B=float(M[:, 1].sum()),
                            opp=float(M[:, 2].sum()), n_clusters=len(keys), rel_reduction=est, p_signflip_one_sided=p, boot95=bci, jack95=jci, jack_groups=G,
                            decision_ci=[lo, hi], seed_rates_A=per_seed_rate(runs, a, confirm_size, layers, key),
                            seed_rates_B=per_seed_rate(runs, b, confirm_size, layers, key),
                            by_dataset={dn: dict(zip(("rel_reduction", "rate_A", "rate_B"), rel_red(M[ds == dn])),
                                                 opp=float(M[ds == dn, 2].sum()), p_signflip_one_sided=signflip_p(M[ds == dn], rng)[1])
                                        for dn in sorted(set(ds))},
                            opp_share_zeroth=float(M[ds == "zeroth", 2].sum() / M[:, 2].sum()),
                            leave_one_speaker_out={k: rel_red(M[np.array(keys) != k])[0] for k, d_ in zip(keys, ds) if d_ == "zeroth"},
                            without_speaker_118=rel_red(M[np.array(keys) != "zeroth:118"])[0],
                            clean_only=clean_only(runs, a, b, confirm_size, key, rng),
                            fleurs_sent_group_clusters=(lambda k2, d2, M2: dict(rel_reduction=rel_red(M2)[0], p_signflip_one_sided=signflip_p(M2, rng)[1],
                                                                                 n_clusters=len(k2)))(*clusters(sent_group_clusters(ua), sent_group_clusters(ub))),
                            events_share_noisy=(lambda co: None if not co else 1 - (co["events_A"] + co["events_B"]) / max(1e-9, float(M[:, 0].sum() + M[:, 1].sum())))(
                                clean_only(runs, a, b, confirm_size, key, rng)))
    pv = {h: (t.get("p_signflip_one_sided") if t.get("status") == "검정" else None) for h, t in tests.items()}
    rej = graph_procedure(pv, WEIGHTS, TRANS)
    for h, t in tests.items():
        t["rejected"] = h in rej
        if t.get("status") == "검정":
            t["sentence"] = verdict_sentence(h, h in rej, *t["decision_ci"])
            if h in rej and (t.get("events_share_noisy") or 0) > 0.5:
                t["sentence"] += " · 검정력은 주로 noisy 층에서 나왔다"
            sg = t.get("fleurs_sent_group_clusters") or {}
            if h in rej and sg.get("p_signflip_one_sided", 0) > 0.05:
                t["sentence"] += " · FLEURS 군집 정의(발화 대 문장 묶음)에 결과가 민감하다"
            co = t.get("clean_only")
            if h in rej and co and co["rel_reduction"] == co["rel_reduction"] and co["rel_reduction"] < 0:
                t["sentence"] += " · clean 만 판은 반대 방향 — noisy 층(배경 화자 누설 가능)이 이끈 결과일 수 있다"
    for m in METRICS:
        k1, k3 = tests.get("K1" + m, {}), tests.get("K3" + m, {})
        if k1.get("status") == "검정" and k3.get("status") != "검정":
            k1["sentence"] += " · 라벨을 섞은 대조군이 없어 지식 효과로 귀속할 수 없다"
    res["confirmatory"] = tests
    res["rejection_order"] = rej
    res["cer_noninferiority"] = {k: cer_diff(runs, a, b, confirm_size, layers) for k, (a, b) in (("K1", CONTRASTS["K1"]), ("K2", CONTRASTS["K2"]))} \
        if confirm_size else None
    # 기술: 크기별·층별·표면판, 제로샷 대비
    desc = {}
    for size in SIZES:
        for lay in (("clean",), ("noisy",), layers):
            for cond in ("zeroshot", "std", "aux", "f0", "aux_shuf"):
                for mk, key in list(METRICS.items()) + list(SECONDARY.items()):
                    u = utt_means(runs, cond, size, lay, key) if cond != "zeroshot" else utt_means(runs, cond, "0h", lay, key)
                    if u is None:
                        continue
                    e = sum(v[2] for v in u.values()); o = sum(v[3] for v in u.values())
                    desc[f"{cond}|{size if cond != 'zeroshot' else '0h'}|{'+'.join(lay)}|{mk}"] = dict(rate=e / o if o else None, events=e, opp=o)
    res["descriptive_rates"] = desc
    json.dump(res, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=float)
    print(json.dumps({h: (t.get("status"), t.get("rel_reduction"), t.get("p_signflip_one_sided"), t.get("rejected")) for h, t in tests.items()}, ensure_ascii=False))


# ------------------------------------------------------------------ selftest (합성, test 자료 없음)
def selftest():
    rng = np.random.default_rng(1)
    ok = True
    # 그래프 절차: 모두 작은 p → 모두 기각, K1 만 작은 p → K1 다음 K3 차례
    r = graph_procedure({h: 1e-4 for h in WEIGHTS}, WEIGHTS, TRANS)
    ok &= set(r) == set(WEIGHTS)
    r = graph_procedure({"K1s": 0.004, "K1c": 0.9, "K2s": 0.9, "K2c": 0.9, "K3s": 0.006, "K3c": 0.9}, WEIGHTS, TRANS)
    ok &= r == ["K1s", "K3s"]   # K1s ≤ .0125 기각 → K3s 가중 .25 → .006 ≤ .0125 기각
    r = graph_procedure({"K1s": 0.02, "K1c": 0.9, "K2s": 0.9, "K2c": 0.9, "K3s": 0.001, "K3c": 0.9}, WEIGHTS, TRANS)
    ok &= r == []               # K1s 가 안 되면 K3s 는 가중 0
    r = graph_procedure({"K1s": 0.02, "K1c": 0.9, "K2s": None, "K2c": None, "K3s": 0.9, "K3c": 0.9}, WEIGHTS, TRANS)
    ok &= r == ["K1s"]          # K2 가 빠지면 K1s 가중 0.5 → 0.02 ≤ 0.025 기각
    print("graph", ok)
    # 부호 뒤집기 1종 오류: 군집 392(Zeroth 10 + FLEURS 382), 귀무(A·B 같은 분포)
    def make(eff):
        ds = np.array(["zeroth"] * 10 + ["fleurs"] * 382)
        opp = np.where(ds == "zeroth", 46 * 21.4, 22.5)
        lam = opp * 0.004 * np.where(ds == "zeroth", rng.gamma(1, 1, len(ds)), 1)
        a = rng.poisson(lam); b = rng.binomial(a, 1 - eff) + rng.poisson(lam * 0.1 * (eff > 0))
        if eff == 0:
            b = rng.poisson(lam)
        return ds, np.c_[a, b, opp].astype(float)
    rej0 = rej1 = 0
    R = 300
    for _ in range(R):
        ds, M = make(0.0)
        rej0 += signflip_p(M, rng, 4000)[1] < 0.05
        ds, M = make(0.5)
        rej1 += signflip_p(M, rng, 4000)[1] < 0.05
    print("signflip type1", rej0 / R, "power(RR≈0.4)", rej1 / R)
    ok &= rej0 / R < 0.09
    ds, M = make(0.5)
    keys = [f"{i:04d}" for i in range(len(M))]
    print("rel_reduction", rel_red(M)[0], "boot", boot_ci(M, ds, rng, 2000), "jack", jack_ci(M, ds, keys))
    print("SELFTEST", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "count":
        count(sys.argv[2], sys.argv[3])
    elif cmd == "stats":
        sp = sys.argv[sys.argv.index("--split") + 1] if "--split" in sys.argv else "test"
        stats(os.path.abspath(sys.argv[2]), os.path.abspath(sys.argv[3]), sp)
    elif cmd == "selftest":
        sys.exit(selftest())
    else:
        sys.exit(__doc__)
