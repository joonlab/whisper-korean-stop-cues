#!/usr/bin/env python3
"""V6 (turn 125, V4 인계 4항 — 미세조정 모델 채점 전에 커밋): 미세조정 모델의 RQ3 단서 비중 분석.

정의(prereg/v2_phase3.md §3·§6·§7 + amend_1·2·3, v2_phase4.md §8)
  자료: results/v2/phase3/ft/scores_<name>.csv (score-ft, CPU, split=confirm, 층 zeroth_dev·fleurs_dev 만 — §3).
        모델 목록은 results/v2/phase3/models_ft.json(1h·10h × 조건 × 시드 = 24, dev_check 제외 반영 — D-V6-10). 자극은 rev1(amend_2).
  D-V6-10(turn 126 감독, 채점 전): 24 모델 모두 채점·적합, 단계 맞추기는 24 묶음 안에서. 조건 묶음은 «조건@크기».
        보조 가설 주 판 = 확증 크기(10h), 1h 판은 기술(auxiliary_hypothesis_other_sizes_descriptive).
  모형: phase3_analyze.py 와 같은 식·같은 함수(fit·wf0·bootstrap). L ~ 1 + VOT_n + F0_n + (1 + VOT_n + F0_n | item), REML lbfgs
        → ① (1|item) → ② 항목 고정효과 OLS. 단계 맞추기는 «V6 미세조정 모델끼리»(§6): 하나라도 내려가면 모두 같은 단계.
        사전학습 모델의 확증값은 다시 적합하지 않는다(§6). zeroshot whisper-small 은 같은 항목으로 기술 비교만 한다(같은 단계).
  부트스트랩: 항목 군집 B = 2,000, 시드 20261126, 모든 모델(시드 포함)에 같은 항목 표본. 실패 반복은 빼고 세고,
        미세조정 모델 중 하나라도 실패 > 10% 면 묶음 전체를 다음 단계로(② 에서도 넘으면 그대로).
  시드 평균(§7): 조건의 w_F0 = 시드별 w_F0 의 평균. CI 는 부트스트랩 반복마다 같은 항목 표본으로 시드 평균을 다시 구한 분포의
        95% 백분위. 한 반복에서 그 조건의 시드 중 하나라도 적합에 실패하면 그 반복은 그 조건에서 뺀다(빠진 수를 적는다).
  보조 가설(§7, Holm 군 밖): Δ = w_F0(f0) − w_F0(std) > 0. 단측 p = (#{Δ* ≤ 0} + 1)/(n_ok + 1), 95% CI.
  기술 대비(판정어 없음): aux − std, aux − aux_shuf, 각 조건 − zeroshot(whisper-small, 같은 항목).
  amend_3 기술 판(모델마다, 조건은 시드 평균): 포화 점검 (i) 가운데 격자 (ii) 분수 응답 GLM, 항목 절편 분위, 끝 뒤집힘,
        항목 기울기와 |절편| 스피어먼, 부분 판(상호작용·줄임 이음매 공변량·Zeroth 만 화자 군집·평음만·격음만, 항목 부트스트랩).
  판정어: 조건별 시드 평균 β 의 CI 에 H3a·H3b 모양(«사전 기준 충족(방향)» / «충족 안 됨»)만. 미세조정 모델에 H3c(Holm)는 없고,
        보조 가설은 CI·단측 p 만(판정어 없음 — §7 이 문턱을 정하지 않았다).
시험: --dryrun 은 사전학습 develop 채점(cpu·mps)을 가짜 조건·시드로 묶어 코드 경로만 돈다(출력 results/v2/phase3/develop/ft_analysis_dryrun/).
usage: /usr/bin/python3 ~/.claude/skills/relay/scripts/relay_lock.py heavy -- <ROOT>/.venv/bin/python <ROOT>/scripts/v2/rq3_ft_analyze.py --split confirm
"""
import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_k, "1")
import argparse  # noqa: E402
import csv  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from multiprocessing import Pool  # noqa: E402

import numpy as np  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import phase3_analyze as A  # noqa: E402

ROOT, P3 = A.ROOT, A.P3
FT = os.path.join(P3, "ft")
STRATA = ("zeroth_dev", "fleurs_dev")
COND = ("std", "aux", "f0", "aux_shuf")


def load_rows(path, split, check_cpu=True):
    man = {r["stim_id"]: r for r in csv.DictReader(open(os.path.join(P3, "stimuli_manifest.csv"), encoding="utf-8"))}
    rows = []
    for r in csv.DictReader(open(path, encoding="utf-8")):
        if r["split"] != split or r["stratum"] not in STRATA:
            continue
        m = man[r["stim_id"]]
        assert m["excluded"] == "0" and m["split"] == split
        if check_cpu:
            assert r["backend"] == "cpu", "confirm 은 CPU"
        seam = float(m["seam_spec_db_max"]) if (m["seam_spec_db_max"] not in ("", "None") and float(m["actual_delta_ms"]) < 0) else 0.0
        rows.append(dict(stim=r["stim_id"], item=r["item_id"], L=float(r["L"]), vot_n=float(m["measured_vot_ms"]) / A.VOT_SD,
                         f0_n=float(m["measured_f0_st"]) / A.F0_SD, tv=int(m["target_vot_ms"]), tf=float(m["target_f0_st"]),
                         cat=m["category"], stratum=m["stratum"], unit=m["unit"], seam_short=seam))
    return rows


def groups_from_models_ft(split):
    d = json.load(open(os.path.join(P3, "models_ft.json"), encoding="utf-8"))
    g = {}
    for sz in d["sizes"]:   # D-V6-10: 미세조정 24 모델 전부(1h·10h), 단계 맞추기도 24 묶음 안에서
        for c in COND:
            g[f"{c}@{sz}"] = [(e["name"], os.path.join(FT, f"scores_{e['name']}.csv")) for e in d["entries"] if e["condition"] == c and e["size"] == sz]
    zs = ("zeroshot", os.path.join(P3, "scores_whisper-small.csv"))
    return g, zs, d


def groups_dryrun():
    dv = os.path.join(P3, "develop")
    p = lambda m, b: os.path.join(dv, f"scores_{m}_{b}.csv")  # noqa: E731
    g = {"std@10h": [("dry_std_s0", p("whisper-small", "cpu")), ("dry_std_s1", p("whisper-small", "mps"))],
         "aux@10h": [("dry_aux_s0", p("whisper-large-v3-turbo", "cpu")), ("dry_aux_s1", p("whisper-large-v3-turbo", "mps"))],
         "f0@10h": [("dry_f0_s0", p("whisper-large-v3", "cpu")), ("dry_f0_s1", p("whisper-large-v3", "mps"))],
         "aux_shuf@10h": [("dry_auxshuf_s0", p("whisper-small", "cpu"))],   # 시드 1개 경로 시험
         "std@1h": [("dry1_std_s0", p("whisper-small", "mps"))], "aux@1h": [], "f0@1h": [("dry1_f0_s0", p("whisper-large-v3-turbo", "cpu"))],
         "aux_shuf@1h": []}
    return g, ("zeroshot", p("whisper-small", "cpu")), dict(note="dryrun: 사전학습 develop 채점을 가짜 조건·시드로 묶음 — 결과 아님", confirm_size="10h", sizes=["1h", "10h"])


def seed_mean(names, per_model_vals):
    """per_model_vals[name] = 부트스트랩 반복별 값(None = 실패) → 반복별 시드 평균(하나라도 None 이면 None)."""
    B = len(per_model_vals[names[0]])
    out = []
    for b in range(B):
        v = [per_model_vals[n][b] for n in names]
        out.append(None if any(x is None for x in v) else float(np.mean(v)))
    return out


def summarize_dist(point, dist, greater_than_zero_p=False):
    ok = [x for x in dist if x is not None]
    s = dict(point=None if point is None else round(float(point), 4), n_boot_ok=len(ok), n_boot_dropped=len(dist) - len(ok))
    if ok:
        s["ci"] = A.ci(ok)
        if greater_than_zero_p:
            s["p_onesided_gt0"] = round((sum(x <= 0 for x in ok) + 1) / (len(ok) + 1), 6)
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="confirm", choices=["confirm", "develop"])
    ap.add_argument("--dryrun", action="store_true")
    ap.add_argument("--B", type=int, default=2000)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    if a.dryrun:
        a.split = "develop"
    elif a.split != "confirm":
        sys.exit("develop 은 --dryrun 으로만(코드 시험)")
    if a.split == "confirm" and a.B != 2000:
        sys.exit("confirm 은 B=2000(§6)")
    groups, zs, meta = groups_dryrun() if a.dryrun else groups_from_models_ft(a.split)
    outdir = os.path.join(P3, "develop", "ft_analysis_dryrun") if a.dryrun else FT
    os.makedirs(outdir, exist_ok=True)
    t0 = time.time()
    GK = list(groups)
    confirm = meta.get("confirm_size", "10h")
    ft_names = [n for c in GK for n, _ in groups[c]]
    paths = {n: p for c in GK for n, p in groups[c]}
    paths[zs[0]] = zs[1]
    rows = {n: load_rows(p, a.split, check_cpu=not a.dryrun) for n, p in paths.items()}
    items = sorted({r["item"] for r in rows[ft_names[0]]})
    for n in rows:
        assert sorted({r["item"] for r in rows[n]}) == items, f"{n}: 항목 집합이 다르다"
    n_seeds = {c: len(groups[c]) for c in GK}
    log = {}
    # 1) 점추정 단계 맞추기(미세조정 모델끼리)
    point, si = {}, None
    for k, st in enumerate(A.STAGES):
        point[st] = {n: A.fit(rows[n], st) for n in rows}
        log[f"point_{st}"] = {n: (r.get("why") or "ok") for n, r in point[st].items()}
        if all(point[st][n]["ok"] for n in ft_names):
            si = k
            break
    if si is None:
        sys.exit("세 단계 모두 점추정 실패")
    with Pool(a.workers) as pool:
        while True:
            st = A.STAGES[si]
            if st not in point:
                point[st] = {n: A.fit(rows[n], st) for n in rows}
                log[f"point_{st}"] = {n: (r.get("why") or "ok") for n, r in point[st].items()}
            if not all(point[st][n]["ok"] for n in ft_names) and si < len(A.STAGES) - 1:
                si += 1
                continue
            boots, n_units = A.bootstrap(pool, rows, st, a.B, workers=a.workers)
            fr = {n: sum(not r["ok"] for r in boots[n]) / a.B for n in rows}
            log[f"boot_fail_{st}"] = fr
            if max(fr[n] for n in ft_names) > 0.10 and si < len(A.STAGES) - 1:
                si += 1
                continue
            break
        stage = A.STAGES[si]
        pt = point[stage]
        wv = {n: [A.wf0(r["beta"]) if r["ok"] else None for r in boots[n]] for n in rows}
        bv = {(n, c): [r["beta"][c] if r["ok"] else None for r in boots[n]] for n in rows for c in ("vot_n", "f0_n")}
        # 2) 모델(시드)별
        models = []
        for n in list(ft_names) + [zs[0]]:
            s = A.summarize_boot(pt[n], boots[n], a.B)
            cond = next((c for c in GK if any(n == x for x, _ in groups[c])), "zeroshot")
            models.append(dict(name=n, condition=cond, point_ok=pt[n]["ok"], why=pt[n].get("why"),
                               vot_coef=None if not pt[n]["ok"] else round(pt[n]["beta"]["vot_n"], 4),
                               f0_coef=None if not pt[n]["ok"] else round(pt[n]["beta"]["f0_n"], 4),
                               w_f0=None if not pt[n]["ok"] else round(A.wf0(pt[n]["beta"]), 4), **s))
        # 3) 조건별 시드 평균
        cond_w, cond_res = {}, {}
        for c in GK + ["zeroshot"]:
            names = [n for n, _ in groups[c]] if c != "zeroshot" else [zs[0]]
            if not names:
                cond_res[c] = dict(n_seeds=0, note="실행 없음")
                continue
            okp = all(pt[n]["ok"] for n in names)
            pw = float(np.mean([A.wf0(pt[n]["beta"]) for n in names])) if okp else None
            dist = seed_mean(names, wv)
            cond_w[c] = (pw, dist)
            res = dict(n_seeds=len(names), seeds=names, w_f0_seed_mean=summarize_dist(pw, dist),
                       w_f0_by_seed={n: (round(A.wf0(pt[n]["beta"]), 4) if pt[n]["ok"] else None) for n in names})
            ws = [A.wf0(pt[n]["beta"]) for n in names if pt[n]["ok"]]
            if len(ws) > 1:
                res["w_f0_seed_range"] = [round(min(ws), 4), round(max(ws), 4)]
                res["w_f0_seed_sd"] = round(float(np.std(ws, ddof=1)), 4)
            for co, key in (("vot_n", "beta_vot"), ("f0_n", "beta_f0")):
                pb = float(np.mean([pt[n]["beta"][co] for n in names])) if okp else None
                d = seed_mean(names, {n: bv[(n, co)] for n in names})
                sm = summarize_dist(pb, d)
                sm["criterion"] = ("사전 기준 충족(방향)" if sm.get("ci") and sm["ci"][0] > 0 else "충족 안 됨")
                res[key + "_seed_mean"] = sm
            if len(names) == 1 and c != "zeroshot":
                res["seed_note"] = "시드 1개 — 학습 잡음을 가를 수 없다(v2_phase4 §6.7 분기 2 와 같은 취지로 표시)"
            cond_res[c] = res

        def contrast(c1, c2, p_gt0=False):
            if c1 not in cond_w or c2 not in cond_w:
                return dict(note="조건 없음")
            (p1, d1), (p2, d2) = cond_w[c1], cond_w[c2]
            d = [None if (x is None or y is None) else x - y for x, y in zip(d1, d2, strict=True)]
            return summarize_dist(None if (p1 is None or p2 is None) else p1 - p2, d, greater_than_zero_p=p_gt0)
        aux_hyp = contrast(f"f0@{confirm}", f"std@{confirm}", p_gt0=True)
        aux_hyp.update(hypothesis=f"w_F0(f0) − w_F0(std) > 0, 확증 크기 {confirm} (v2_phase3 §7 미세조정 연결 가설, 보조·Holm 군 밖, D-V6-10 주 판)",
                       report="§7 문언대로 CI 와 단측 p 만 보고한다. 사전등록이 판정 문턱을 정하지 않았으므로 판정어를 붙이지 않는다")
        sizes = sorted({k.split("@")[1] for k in GK})
        aux_hyp_other = {sz: contrast(f"f0@{sz}", f"std@{sz}", p_gt0=True) for sz in sizes if sz != confirm}
        descr = {}
        for sz in sizes:
            descr[f"aux − std @{sz}"] = contrast(f"aux@{sz}", f"std@{sz}")
            descr[f"aux − aux_shuf @{sz}"] = contrast(f"aux@{sz}", f"aux_shuf@{sz}")
            for c in COND:
                descr[f"{c}@{sz} − zeroshot"] = contrast(f"{c}@{sz}", "zeroshot")
        # 4) amend_3 기술 판
        def sub_boot(sel=None, extra=(), unit_key="item"):
            rr = {n: [r for r in rows[n] if (sel is None or sel(r))] for n in rows}
            pts = {n: A.fit(rr[n], stage, extra) for n in rows}
            bb, nu = A.bootstrap(pool, rr, stage, a.B, unit_key=unit_key, extra=extra, workers=a.workers)
            per = {}
            for n in rows:
                s_ = A.summarize_boot(pts[n], bb[n], a.B, extra)
                per[n] = dict(point_ok=pts[n]["ok"], n_units=nu, n_stimuli=len(rr[n]),
                              beta=None if not pts[n]["ok"] else {k: round(v, 4) for k, v in pts[n]["beta"].items()},
                              w_f0=None if not pts[n]["ok"] else round(A.wf0(pts[n]["beta"]), 4), **s_)
            wvv = {n: [A.wf0(r["beta"]) if r["ok"] else None for r in bb[n]] for n in rows}
            by_c = {}
            for c in GK + ["zeroshot"]:
                names = [n for n, _ in groups[c]] if c != "zeroshot" else [zs[0]]
                if names:
                    okp = all(pts[n]["ok"] for n in names)
                    by_c[c] = summarize_dist(float(np.mean([A.wf0(pts[n]["beta"]) for n in names])) if okp else None, seed_mean(names, wvv))
            return dict(per_model=per, w_f0_seed_mean_by_condition=by_c)
        subsets = dict(interaction_vot_x_f0=sub_boot(extra=("vot_x_f0",)), seam_short_covariate=sub_boot(extra=("seam_short",)),
                       zeroth_only_speaker_cluster=sub_boot(sel=lambda r: r["stratum"].startswith("zeroth"), unit_key="unit"),
                       lenis_items_only=sub_boot(sel=lambda r: r["cat"] == "lenis"),
                       aspirated_items_only=sub_boot(sel=lambda r: r["cat"] == "aspirated"))
    for m in models:
        n = m["name"]
        icpt = A.item_intercepts(rows[n])
        cats = {r["item"]: r["cat"] for r in rows[n]}
        central = [r for r in rows[n] if r["tv"] in A.CENTRAL_VOT and r["tf"] in A.CENTRAL_F0]
        sat_i = A.fit(central, stage)
        w_i = None if not sat_i["ok"] else round(A.wf0(sat_i["beta"]), 4)
        bd = A.boundary(rows[n], icpt)
        m["saturation"] = dict(central_grid=dict(ok=sat_i["ok"], n_stimuli=len(central), w_f0=w_i,
                                                 diff_from_main=None if (w_i is None or m["w_f0"] is None) else round(w_i - m["w_f0"], 4),
                                                 flag_statement=bool(w_i is not None and m["w_f0"] is not None and abs(w_i - m["w_f0"]) > 0.1)),
                               fractional_glm=A.glm_fractional(rows[n]))
        m["descriptive"] = dict(
            item_intercept_q={c: [round(float(x), 3) for x in np.percentile([icpt[i] for i in icpt if cats[i] == c], [5, 25, 50, 75, 95])]
                              for c in ("lenis", "aspirated") if any(cats[i] == c for i in icpt)},
            corner_flips=A.flips(rows[n]), item_slopes_vs_abs_intercept=A.item_slopes_corr(rows[n], icpt),
            boundary_n_undefined={k: v["n_undefined_item_step"] for k, v in bd.items()})
    sat_by_c = {}
    for c in GK + ["zeroshot"]:
        ms = [m for m in models if m["condition"] == c]
        ws = [m["saturation"]["central_grid"]["w_f0"] for m in ms]
        if ms and all(w is not None for w in ws):
            mw = float(np.mean(ws))
            main_w = cond_res[c]["w_f0_seed_mean"]["point"]
            sat_by_c[c] = dict(central_grid_w_f0_seed_mean=round(mw, 4), diff_from_main=None if main_w is None else round(mw - main_w, 4),
                               flag_statement=bool(main_w is not None and abs(mw - main_w) > 0.1))
    res = dict(command=" ".join([".venv/bin/python", "scripts/v2/rq3_ft_analyze.py"] + sys.argv[1:]), git_commit=A.git_head(),
               split=a.split, dryrun=a.dryrun, strata=list(STRATA), n_items=len(items), n_stimuli=len(rows[ft_names[0]]),
               prereg=["prereg/v2_phase3.md §3·§6·§7", "prereg/v2_amend_1.md", "prereg/v2_amend_2.md", "prereg/v2_amend_3.md", "prereg/v2_phase4.md §8"],
               models_ft=meta if a.dryrun else dict(file="results/v2/phase3/models_ft.json", built_at=meta.get("built_at"), confirm_size=meta.get("confirm_size")),
               n_seeds_by_condition=n_seeds, seed=A.SEED, B=a.B, stage=stage, stage_log=log, stage_family="V6 미세조정 모델(zeroshot 은 맞추기에 넣지 않음)",
               conditions=cond_res, auxiliary_hypothesis_f0_vs_std=aux_hyp, auxiliary_hypothesis_other_sizes_descriptive=aux_hyp_other, confirm_size=confirm, descriptive_contrasts=descr,
               saturation_by_condition=sat_by_c, subsets=subsets, models=models, ideal_observer_w_f0=A.W_IDEAL,
               determinism_note="시드 차이 = 학습 시드 효과 + MPS 비결정성(같은 시드라도 비트 동일 보장 없음). 채점은 CPU fp32 배치 1(결정적)",
               seconds=round(time.time() - t0, 1))
    out = os.path.join(outdir, "rq3_ft_cue_weights.json")
    json.dump(res, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("done", a.split, "dryrun" if a.dryrun else "", "stage", stage, "B", a.B, "seconds", res["seconds"], "→", os.path.relpath(out, ROOT))


if __name__ == "__main__":
    main()
