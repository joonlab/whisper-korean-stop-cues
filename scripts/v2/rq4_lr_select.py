#!/usr/bin/env python3
"""V5 학습률·최대 스텝·인내 선택 (turn 120). prereg/v2_phase4.md §4 + D-V5-1·3.

입력: results/v2/phase5_pilot/lr<값>_curve.json (rq4_train.py, 100 스텝마다 dev 손실·dev CER, 250 추가 평가)
      results/v2/phase5_pilot/zeroshot_dev.json
규칙(§4·D-V5-3):
  - 후보 lr {3e-6, 1e-5, 3e-5} × 최대 스텝 S {250, 500, 1000, 2000} × 인내 p {2, 4}.
  - 한 (lr, S, p) 의 평가 열 = 100 의 배수 ≤ S 와 S 자신. 인내: dev 손실 최저 갱신이 p 번 연속 없으면 멈춤.
    고른 체크포인트 = 멈춘 시점까지 dev 손실 최저. 그 체크포인트의 dev CER(D1 ÷ N, 426발화)로 비교.
  - S 가 실행한 최대 스텝보다 크면: 그 실행이 인내로 S 전에 멈췄거나(같은 체크포인트), 마지막 평가 전에 손실 최저가 나와
    인내가 그 뒤 평가에서 소진됐으면 같다. 그렇지 않으면 «미확정»(이어 돌려야 함)으로 표시한다.
  - 동점: dev CER 최솟값에서 0.05 pp 안이면 lr 작은 것 → S 짧은 것 → p 짧은 것.
  - 반분 점검: 같은 규칙을 Zeroth dev 200 만의 CER, FLEURS dev 226 만의 CER 로 따로 적용(체크포인트 선택은 전체 dev 손실 그대로).
  - 손실 최저 대 CER 최저: lr 마다 곡선에서 두 지점과 CER 차이.
  - 정의 점검: zeroshot 전사를 rq4_stats.py count(정본 경로)로 다시 세어 D1·N 이 학습 스크립트 값과 같은지.
실행: .venv/bin/python scripts/v2/rq4_lr_select.py → results/v2/phase5_pilot/lr_search.json
"""
import json, os, subprocess, sys, tempfile

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
P = os.path.join(ROOT, "results", "v2", "phase5_pilot")
LRS = ["1e-06", "3e-06", "1e-05", "3e-05"]
INTERVAL = 50  # D-V5-6 (turn 121): 평가 간격·인내 단위 50 스텝. t120 판은 100 (lr_search_t120.json)
CURVE = {"1e-06": "lr1e-06_curve.json", "3e-06": "lr3e-06_i50_curve.json",
         "1e-05": "lr1e-05_curve.json", "3e-05": "lr3e-05_curve.json"}
GUARD = {"1e-06": "guard_lr1e-06.json", "3e-06": "guard_lr3e-06_i50.json",
         "1e-05": "guard_lr1e-05.json", "3e-05": "guard_lr3e-05.json"}
SS = [250, 500, 1000, 2000]
PS = [2, 4]
TIE = 0.05


def git_commit():
    r = subprocess.run(["git", "-C", ROOT, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    d = subprocess.run(["git", "-C", ROOT, "status", "--porcelain", "--", "scripts/v2/rq4_lr_select.py"],
                       capture_output=True, text=True).stdout.strip()
    return r + ("-dirty" if d else "")


def simulate(evals, S, p, key):
    """evals: step→eval 기록. 평가 열 = INTERVAL 배수 ≤ S 와 S. 빠진 평가 지점은
    양옆 평가의 dev 손실이 모두 그때까지 최저보다 크면 «최저 갱신 아님»으로 가정하고(assumed 에 기록) 세고, 아니면 미확정."""
    ran = max(evals)
    seq = [s for s in range(INTERVAL, S + 1, INTERVAL)]
    if S % INTERVAL:
        seq.append(S)
    best, bad, stop, assumed, final = None, 0, None, [], True
    for s in seq:
        if s not in evals:
            if s > ran:
                final = False
                break
            lo, hi = evals.get(s - INTERVAL), evals.get(s + INTERVAL)
            if best is not None and lo and hi and lo["dev_loss"] > evals[best]["dev_loss"] and hi["dev_loss"] > evals[best]["dev_loss"]:
                assumed.append(s)
                bad += 1
                if bad >= p:
                    stop = s
                    break
                continue
            final = False
            break
        if best is None or evals[s]["dev_loss"] < evals[best]["dev_loss"]:
            best, bad = s, 0
        else:
            bad += 1
        if bad >= p:
            stop = s
            break
    if stop is not None:
        final = True
    elif final:
        stop = S
    return dict(lr_S_p=None, chosen_step=best, stop_step=stop, determined=final, assumed_missing=assumed,
                cer=evals[best].get(key) if best is not None else None, dev_loss=evals[best]["dev_loss"] if best else None)


def boot_diff(hyp_b, hyp_a, B=2000, seed=20261126, dataset=None):
    """dev CER 차이(B − A, pp) 와 짝지은 부트스트랩 95% 백분위 CI 두 가지: 발화 단위, 군집 단위(Zeroth = 화자, FLEURS = 발화).
    기술용(선택 근거 아님). hyp 파일의 발화별 D1·N 을 쓴다."""
    import numpy as np
    man = {json.loads(l)["id"]: json.loads(l) for l in open(os.path.join(ROOT, "data", "manifest.jsonl"), encoding="utf-8")}
    a = {r["id"]: r for r in map(json.loads, open(os.path.join(ROOT, hyp_a), encoding="utf-8"))}
    b = {r["id"]: r for r in map(json.loads, open(os.path.join(ROOT, hyp_b), encoding="utf-8"))}
    ids = sorted(a)
    assert sorted(b) == ids and len(ids) == 426
    if dataset:
        ids = [i for i in ids if man[i]["dataset"] == dataset]
    d = np.array([b[i]["D1"] - a[i]["D1"] for i in ids], dtype=float)
    n = np.array([a[i]["N"] for i in ids], dtype=float)
    assert all(a[i]["N"] == b[i]["N"] for i in ids)
    pt = 100 * d.sum() / n.sum()
    rng = np.random.default_rng(seed)
    k = rng.integers(0, len(ids), size=(B, len(ids)))
    u = 100 * d[k].sum(1) / n[k].sum(1)
    cl = {}
    for j, i in enumerate(ids):
        m = man[i]
        cl.setdefault(m["speaker"] if m["dataset"] == "zeroth" else i, []).append(j)
    cls = list(cl.values())
    dc = np.array([d[c].sum() for c in cls])
    nc = np.array([n[c].sum() for c in cls])
    kc = rng.integers(0, len(cls), size=(B, len(cls)))
    c = 100 * dc[kc].sum(1) / nc[kc].sum(1)
    return dict(diff_pp=round(float(pt), 4), utt_boot95=[round(float(np.percentile(u, 2.5)), 4), round(float(np.percentile(u, 97.5)), 4)],
                cluster_boot95=[round(float(np.percentile(c, 2.5)), 4), round(float(np.percentile(c, 97.5)), 4)], n_clusters=len(cls),
                B=B, seed=seed, a=hyp_a, b=hyp_b, dataset=dataset or "all", n_utts=len(ids),
                note="기술용. dev 426, 시드 0 실행 하나, 같은 dev 로 체크포인트·하이퍼파라미터를 고른 뒤의 값이라 낙관 쪽으로 치우친다(선택 편향). 군집 CI 를 주로 본다")


def choose(rows, key):
    ok = [r for r in rows if r["determined"] and r[key] is not None]
    if not ok:
        return None, []
    m = min(r[key] for r in ok)
    tied = [r for r in ok if r[key] <= m + TIE]
    tied.sort(key=lambda r: (float(r["lr"]), r["S"], r["p"]))
    return tied[0], tied


def main():
    zs = json.load(open(os.path.join(P, "zeroshot_dev.json")))
    z = zs["evals"][0]
    out = dict(rule="prereg/v2_phase4.md §4 + decisions D-V5-1·3·6·6a", interval=INTERVAL, tie_pp=TIE, candidates=dict(lr=LRS, max_steps=SS, patience=PS),
               zeroshot=dict(dev_cer=z["dev_cer_all"], dev_cer_zeroth=z["dev_cer_zeroth"], dev_cer_fleurs=z["dev_cer_fleurs"],
                             D1=z["dev_D1_all"], N=z["dev_N_all"], n=426, dev_loss=z["dev_loss"],
                             exclusion_threshold_pp=round(z["dev_cer_all"] + 5, 4), hyp=z["dev_hyp"]),
               runs={}, combos=[], command=".venv/bin/python scripts/v2/rq4_lr_select.py", git_commit=git_commit())
    # 정본 경로(rq4_stats count)로 zeroshot D1·N 재계산
    sys.path.insert(0, os.path.join(ROOT, "scripts", "v2"))
    sys.path.insert(0, os.path.join(ROOT, "src"))
    import rq4_stats
    with tempfile.NamedTemporaryFile("w", suffix=".jsonl", delete=False) as tf:
        tmp = tf.name
    rq4_stats.count(os.path.join(ROOT, z["dev_hyp"]), tmp)
    cnt = [json.loads(l) for l in open(tmp)]
    os.unlink(tmp)
    D1, N = sum(r["D1"] for r in cnt), sum(r["N"] for r in cnt)
    out["zeroshot"]["canonical_count"] = dict(D1=D1, N=N, cer=round(100 * D1 / N, 4), equal_to_train_script=(D1 == z["dev_D1_all"] and N == z["dev_N_all"]))
    # t119 연기 측정 CER(공백 제거판) 을 사전등록 정의로 다시
    try:
        from textnorm import normalize
        man = {json.loads(l)["id"]: json.loads(l) for l in open(os.path.join(ROOT, "data", "manifest.jsonl"), encoding="utf-8")}
        sm = [json.loads(l) for l in open(os.path.join(P, "smoke_b8gc_devhyp.jsonl"), encoding="utf-8")]
        sys.path.insert(0, os.path.join(ROOT, "scripts", "v2"))
        from rq4_train import lev
        d1 = sum(lev(normalize(man[h["id"]]["ref"]), normalize(h["hyp"])) for h in sm)
        n = sum(len(normalize(man[h["id"]]["ref"])) for h in sm)
        out["t119_smoke_cer"] = dict(reported_nospace_pct=9.796, prereg_definition_pct=round(100 * d1 / n, 4), D1=d1, N=n,
                                     note="t119 smoke_b8gc.json 의 cer_nospace 는 공백 제거 후 편집 거리(사전등록 D1÷N 과 다름). 보고는 사전등록 정의 값만")
    except FileNotFoundError:
        pass
    for lr in LRS:
        f = os.path.join(P, CURVE[lr])
        if not os.path.isfile(f):
            out["runs"][lr] = dict(status="missing")
            continue
        c = json.load(open(f))
        ev = {e["step"]: e for e in c["evals"]}
        g = json.load(open(os.path.join(P, GUARD[lr])))
        evl = c["evals"]
        tr_steps = sum(i["n_steps"] for i in c["intervals"])
        info_t = dict(guard_rc=g["rc"], guard_elapsed_h=round(g["elapsed_sec"] / 3600, 3), guard_wired_base_gb=g["wired_base_gb"],
                      guard_wired_peak_gb=g["wired_peak_gb"],
                      sec_per_step_mean=round(sum(i["sec_per_step"] * i["n_steps"] for i in c["intervals"]) / tr_steps, 3),
                      dev_loss_sec_mean=round(sum(e["dev_loss_sec"] for e in evl) / len(evl), 1),
                      decode_sec_mean=round(sum(e.get("decode_sec") or 0 for e in evl) / len(evl), 1),
                      save_sec_max=max([v for e in evl for v in e["save_sec"].values()] or [0]), n_evals=len(evl),
                      sec_per_step_by_interval=[(i["to_step"], i["sec_per_step"], i["wired_max_gb"]) for i in c["intervals"]],
                      soft_trims=c.get("soft_trims"))
        info = dict(curve_file=CURVE[lr], eval_steps=sorted(e["step"] for e in c["evals"]), timing=info_t, status=c["status"], final_step=c.get("final_step"), diverged_at=c.get("diverged_at"),
                    sec_per_step_change=c.get("sec_per_step_first_vs_last_interval"),
                    wired_max_gb=max([i["wired_max_gb"] for i in c["intervals"]] or [None]))
        if ev:
            sl = min(ev, key=lambda s: ev[s]["dev_loss"])
            sc = min((s for s in ev if ev[s].get("dev_cer_all") is not None), key=lambda s: ev[s]["dev_cer_all"])
            info.update(loss_min_step=sl, loss_min_cer=ev[sl].get("dev_cer_all"), cer_min_step=sc, cer_min=ev[sc]["dev_cer_all"],
                        cer_gap_pp=round(ev[sl]["dev_cer_all"] - ev[sc]["dev_cer_all"], 4),
                        loss_min_is_last_eval=(sl == max(ev)),
                        curve=[dict(step=s, dev_loss=ev[s]["dev_loss"], cer=ev[s].get("dev_cer_all"),
                                    cer_zeroth=ev[s].get("dev_cer_zeroth"), cer_fleurs=ev[s].get("dev_cer_fleurs")) for s in sorted(ev)])
        out["runs"][lr] = info
        if c["status"] == "diverged" or not ev:
            continue
        for S in SS:
            for p in PS:
                r = simulate(ev, S, p, "dev_cer_all")
                r.update(lr=lr, S=S, p=p, cer_all=r.pop("cer"))
                b = r["chosen_step"]
                r["cer_zeroth"] = ev[b].get("dev_cer_zeroth") if b else None
                r["cer_fleurs"] = ev[b].get("dev_cer_fleurs") if b else None
                r.pop("lr_S_p")
                out["combos"].append(r)
    for key, name in (("cer_all", "selected"), ("cer_zeroth", "selected_zeroth_half"), ("cer_fleurs", "selected_fleurs_half")):
        best, tied = choose(out["combos"], key)
        out[name] = best
        out[name + "_tied"] = [dict(lr=t["lr"], S=t["S"], p=t["p"], v=t[key]) for t in tied]
    s, sz, sf = out["selected"], out["selected_zeroth_half"], out["selected_fleurs_half"]
    if s and sz and sf:
        out["halves_agree"] = dict(lr=(s["lr"] == sz["lr"] == sf["lr"]), S=(s["S"] == sz["S"] == sf["S"]), p=(s["p"] == sz["p"] == sf["p"]))
    if s:
        grid_first = INTERVAL
        out["boundary_flags"] = dict(
            lr_at_grid_min=(s["lr"] == min(LRS, key=float)),
            chosen_step_is_first_grid_eval=(s["chosen_step"] == grid_first),
            all_S_p_same_checkpoint=len({(r["chosen_step"]) for r in out["combos"] if r["lr"] == s["lr"]}) == 1,
            note="고른 체크포인트가 격자의 첫 평가(100)이고 lr 도 격자 최솟값이면, 최적이 탐색 범위 밖(더 작은 lr·더 이른 스텝)에 있을 수 있다")
        out["domain_split_selected_vs_zeroshot"] = dict(
            zeroth=dict(zeroshot=out["zeroshot"]["dev_cer_zeroth"], selected=s["cer_zeroth"], diff_pp=round(s["cer_zeroth"] - out["zeroshot"]["dev_cer_zeroth"], 4)),
            fleurs=dict(zeroshot=out["zeroshot"]["dev_cer_fleurs"], selected=s["cer_fleurs"], diff_pp=round(s["cer_fleurs"] - out["zeroshot"]["dev_cer_fleurs"], 4)),
            all=dict(zeroshot=out["zeroshot"]["dev_cer"], selected=s["cer_all"], diff_pp=round(s["cer_all"] - out["zeroshot"]["dev_cer"], 4)))
    if s:
        sel_curve = json.load(open(os.path.join(P, CURVE[s["lr"]])))
        hyp_sel = next(e["dev_hyp"] for e in sel_curve["evals"] if e["step"] == s["chosen_step"])
        out["dev_ci_descriptive"] = dict(selected_vs_zeroshot=boot_diff(hyp_sel, out["zeroshot"]["hyp"]),
                                         selected_vs_zeroshot_zeroth=boot_diff(hyp_sel, out["zeroshot"]["hyp"], dataset="zeroth"),
                                         selected_vs_zeroshot_fleurs=boot_diff(hyp_sel, out["zeroshot"]["hyp"], dataset="fleurs"),
                                         label="dev 426, 시드 1개, 선택용 값 — 확증 아님")
    out["undetermined"] = [dict(lr=r["lr"], S=r["S"], p=r["p"]) for r in out["combos"] if not r["determined"]]
    json.dump(out, open(os.path.join(P, "lr_search.json"), "w"), ensure_ascii=False, indent=1)
    print(json.dumps(dict(zeroshot=out["zeroshot"]["dev_cer"], canonical=out["zeroshot"]["canonical_count"], selected=s,
                          halves=out.get("halves_agree"), undetermined=out["undetermined"][:6]), ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
