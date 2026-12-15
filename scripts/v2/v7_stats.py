#!/usr/bin/env python3
"""V7 통계 공통부와 소비자 (reports/phase5_plan.md, 계획 커밋 4840162).

공통부
  save_json()      : results/v2/stats/<name>.json 저장. command·git_commit·analysis_status·plan_commit 을 강제한다.
                     analysis_status ∈ {confirmatory, prespecified_secondary, post_hoc, reexpression} (D-V7-1).
  난수 규약        : 옛 src/stats/primary.py 문서 규약을 독립 구현한다.
                     gen() = numpy Generator(PCG64(0)) — 분석마다 새로. sign_matrix(U,B) = gen().integers(0,2,(B,U))*2-1,
                     boot_index(U,B) = gen().integers(0,U,(B,U)). 단위 순서 = 키 문자열 오름차순.
  비율 통계량      : T = Σd/Σn (단위 합). ci95 = 단위 부트스트랩 백분위(하한 int(0.025B), 상한 ceil(0.975B)-1).
                     p 양측 = (1+#{|T*| ≥ |t|-1e-12})/(1+B). T3 식 비열등: 단측 (1+#{T*(d-m·n) ≤ t+1e-12})/(1+B), p = min(1, 2·단측).
                     역전 CI = 격자(1e-5) 위 {Δ : p(Δ) > α}.
  정확 부호 뒤집기 : 단위 ≤ 16 이면 2^U 조합을 모두 열거(p = #{|T*| ≥ |t|}/2^U), 역전 CI 도 같은 방식.
  Holm             : 단계 하강, p 동률은 이름순(옛 src/stats/holm.py 와 같은 규칙). m_k = 그 차례에 남은 가설 수.
  assert_parts()   : 부분 합 = 전체 합 검사.

소비자
  f    : 옛 확인 가족 T1~T3(g38f·g35fl)의 delta·ci95·p·m_k·p_holm·ci_holm 재계산 → 옛 값과 대조 assert,
         Holm 동률 처리 민감도, CL280·Zeroth 10 군집 판, Zeroth 10 정확 부호 뒤집기 CI(post_hoc 대안).
         → results/v2/stats/old_f_cluster_holm.json
  jkl  : (j) condition G 기준값 · (k) Jev·Gemini 버전과 사용 날짜 · (l) FLEURS 오염 진단 재표현
         → results/v2/stats/old_jkl_reexpress.json

재현:
  ./.venv/bin/python \
    ./scripts/v2/v7_stats.py f
옛 results/ 는 읽기만 한다.
"""
import hashlib
import itertools
import json
import math
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUTDIR = ROOT / "results" / "v2" / "stats"
PLAN_COMMIT = "4840162f70ebc4334d62ea035391f76dbb177cf2"
STATUSES = {"confirmatory", "prespecified_secondary", "post_hoc", "reexpression"}
B_DEFAULT = 10000
STEP = 1e-5
EPS = 1e-12
RNG_TAG = "np_pcg64_seed0"


# ---------------------------------------------------------------- 저장
def git_head():
    return subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()


def sha256(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def save_json(name, body, analysis_status, inputs=(), defined_after_test_seen=None):
    if analysis_status not in STATUSES:
        raise ValueError("analysis_status 값이 4단계 밖: %r" % analysis_status)
    if analysis_status == "post_hoc" and defined_after_test_seen is not True:
        raise ValueError("post_hoc 은 defined_after_test_seen=True 가 필요하다(phase5_plan 1절)")
    gc = git_head()
    if not gc:
        raise RuntimeError("git_commit 을 읽지 못했다")
    # turn 143(D-V7-23): command 는 실제로 실행한 스크립트(sys.argv[0])로 적는다 — 전에는 이 파일 경로를 적어,
    # 다른 스크립트가 save_json 을 부르면 틀린 명령이 기록됐다
    out = {"command": " ".join([str(Path(sys.executable)), str(Path(sys.argv[0]).resolve())] + sys.argv[1:]),
           "git_commit": gc, "analysis_status": analysis_status, "plan_commit": PLAN_COMMIT,
           "created": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
           "inputs_sha256": {str(Path(f).resolve().relative_to(ROOT)): sha256(f) for f in inputs}}
    if defined_after_test_seen is not None:
        out["defined_after_test_seen"] = bool(defined_after_test_seen)
    out.update(body)
    OUTDIR.mkdir(parents=True, exist_ok=True)
    p = OUTDIR / (name + ".json")
    p.write_text(json.dumps(out, ensure_ascii=False, indent=1, sort_keys=False) + "\n", encoding="utf-8")
    print("저장", p.relative_to(ROOT))
    return p


def assert_parts(parts, total, tol=1e-9, what=""):
    s = float(sum(parts))
    if abs(s - float(total)) > tol:
        raise AssertionError("부분 합 %.12g ≠ 전체 %.12g (%s)" % (s, total, what))
    return True


# ---------------------------------------------------------------- 난수·통계
def gen(seed=0):
    return np.random.Generator(np.random.PCG64(seed))


def sign_matrix(U, B=B_DEFAULT, seed=0):
    return (gen(seed).integers(0, 2, size=(B, U)) * 2 - 1).astype(np.float64)


def boot_index(U, B=B_DEFAULT, seed=0):
    return gen(seed).integers(0, U, size=(B, U))


def exact_sign_matrix(U):
    if U > 16:
        raise ValueError("정확 열거는 단위 16 이하만")
    return np.array(list(itertools.product((1.0, -1.0), repeat=U)), dtype=np.float64)


def pct(v_sorted, q):
    B = len(v_sorted)
    k = int(q * B) if q < 0.5 else int(math.ceil(q * B)) - 1
    return float(v_sorted[min(B - 1, max(0, k))])


def unit_sums(units, d, n):
    keys = sorted(set(str(u) for u in units))
    pos = {k: j for j, k in enumerate(keys)}
    idx = np.array([pos[str(u)] for u in units])
    D = np.bincount(idx, weights=np.asarray(d, float), minlength=len(keys))
    N = np.bincount(idx, weights=np.asarray(n, float), minlength=len(keys))
    return keys, D, N


def boot_ci(D, N, I):
    dist = np.sort(D[I].sum(1) / N[I].sum(1))
    return [pct(dist, 0.025), pct(dist, 0.975)], float(dist.std(ddof=1))


def p_two(D, N, S, exact=False):
    sN = N.sum()
    t = D.sum() / sN
    T = (S @ D) / sN
    c = int(np.sum(np.abs(T) >= abs(t) - EPS))
    return c / S.shape[0] if exact else (1 + c) / (1 + S.shape[0])


def p_one_lower(D, N, S, margin, exact=False):
    Dm = D - margin * N
    sN = N.sum()
    t = Dm.sum() / sN
    T = (S @ Dm) / sN
    c = int(np.sum(T <= t + EPS))
    return c / S.shape[0] if exact else (1 + c) / (1 + S.shape[0])


def invert_ci(D, N, S, alpha, exact=False, step=STEP):
    """격자 {k·step} 위 {Δ : p(Δ) > alpha}. 반환 (lo, hi, 끊김 여부)."""
    a, b, sN = S @ D, S @ N, N.sum()
    est = D.sum() / sN
    W = 8 * max(float(np.std(a / sN)), step * 10)
    for _ in range(10):
        ks = np.arange(int(math.floor((est - W) / step)), int(math.ceil((est + W) / step)) + 1)
        acc = np.zeros(len(ks), dtype=bool)
        for s0 in range(0, len(ks), 256):
            g = ks[s0:s0 + 256] * step
            t = (D.sum() - g * sN) / sN
            T = (a[:, None] - g[None, :] * b[:, None]) / sN
            c = np.sum(np.abs(T) >= np.abs(t)[None, :] - EPS, axis=0)
            p = c / S.shape[0] if exact else (1 + c) / (1 + S.shape[0])
            acc[s0:s0 + 256] = p > alpha
        if acc[0] or acc[-1]:
            W *= 2
            continue
        nz = np.nonzero(acc)[0]
        if len(nz) == 0:
            return None, None, False
        return (round(float(ks[nz[0]] * step), 10), round(float(ks[nz[-1]] * step), 10),
                bool(len(nz) != nz[-1] - nz[0] + 1))
    raise RuntimeError("invert_ci 격자 범위 초과")


def holm(pvals, order_override=None):
    order = order_override or sorted(pvals, key=lambda k: (pvals[k], k))
    m, run, out = len(order), 0.0, {}
    for j, k in enumerate(order):
        mk = m - j
        run = max(run, min(1.0, mk * pvals[k]))
        out[k] = (run, mk)
    return out


def ratio_test(units, d, n, margin=None, alpha_ci=None, exact=False, B=B_DEFAULT):
    keys, D, N = unit_sums(units, d, n)
    U = len(keys)
    S = exact_sign_matrix(U) if exact else sign_matrix(U, B)
    r = {"delta": float(D.sum() / N.sum()), "n_units": U}
    if not exact:
        r["ci95"], r["boot_sd"] = boot_ci(D, N, boot_index(U, B))
    if margin is None:
        r["p"] = p_two(D, N, S, exact)
    else:
        po = p_one_lower(D, N, S, margin, exact)
        r.update({"p_one_sided": po, "p": min(1.0, 2 * po)})
    if alpha_ci is not None:
        lo, hi, disc = invert_ci(D, N, S, alpha_ci, exact)
        r.update({"ci_inv": [lo, hi], "ci_inv_alpha": alpha_ci, "ci_inv_disconnected": disc})
    r["_DNS"] = (D, N, S, exact)
    return r


# ---------------------------------------------------------------- 옛 자료 로딩(읽기 전용)
def old_items(llm):
    sys.path.insert(0, str(ROOT / "src"))
    from stats.data import Data, layer_items  # noqa: E402
    if not hasattr(old_items, "_D"):
        old_items._D = Data()
    return old_items._D, layer_items(old_items._D, llm, unit="A2", conds=("C0", "C2", "C6"))


def contrasts(items):
    e = lambda c: np.array([it["e_" + c] for it in items], float)  # noqa: E731
    n = np.array([it["n"] for it in items], float)
    Bc = np.array([it["B"] for it in items], float)
    return {"T1": e("C6") - ((1 - Bc) * e("C0") + Bc * e("C2")), "T2": e("C6") - e("C0"), "T3": e("C6") - e("C2")}, n


# ---------------------------------------------------------------- (f)
def close(a, b, tol):
    if a is None or b is None:
        return a is b
    if isinstance(a, list):
        return len(a) == len(b) and all(close(x, y, tol) for x, y in zip(a, b))
    return abs(float(a) - float(b)) <= tol


TOL = {"delta": 1e-12, "ci95": 1e-12, "boot_sd": 1e-12, "p": 1e-15, "p_holm": 1e-15, "m_k": 0, "ci_holm": 1e-9,
       "ci_inv": 1e-9, "p_one_sided": 1e-15}


def cmd_f():
    t0 = time.time()
    SP = json.loads((ROOT / "results/stats_primary.json").read_text(encoding="utf-8"))
    A7 = json.loads((ROOT / "results/stats_a7.json").read_text(encoding="utf-8"))
    dp = float(json.loads((ROOT / "results/prereg_values.json").read_text(encoding="utf-8"))["delta_pooled"])
    checks, body = [], {"delta_pooled_margin": dp}
    fams = {}
    for llm, suf in (("g38f", ""), ("g35fl", "_g35fl")):
        D, items = old_items(llm)
        d, n = contrasts(items)
        units = [it["unit"] for it in items]
        res = {T: ratio_test(units, d[T], n, margin=dp if T == "T3" else None) for T in ("T1", "T2", "T3")}
        h = holm({T: res[T]["p"] for T in res})
        for T, r in res.items():
            Dm, Nm, S, _ = r["_DNS"]
            r["p_holm"], r["m_k"] = h[T]
            r["ci_holm"] = list(invert_ci(Dm, Nm, S, 0.05 / r["m_k"])[:2])
            # 동률·차례 민감도: 같은 단위에서 α/1·α/2·α/3 의 역전 CI
            r["ci_inv_by_level"] = {str(m): list(invert_ci(Dm, Nm, S, 0.05 / m)[:2]) for m in (1, 2, 3)}
            old = SP[T + suf]
            for k in ("delta", "ci95", "boot_sd", "p", "p_holm", "m_k", "ci_holm") + (("p_one_sided",) if T == "T3" else ()):
                ok = close(r[k], old[k], TOL[k])
                checks.append({"key": "stats_primary.%s.%s" % (T + suf, k), "new": r[k], "old": old[k], "tol": TOL[k],
                               "ok": bool(ok)})
            assert r["n_units"] == old["n_units"] == 727, (T, r["n_units"])
        # 동률 처리: T1·T2 p 동률이면 순서를 바꿔 본다
        alt = None
        if res["T1"]["p"] == res["T2"]["p"]:
            order = ["T2", "T1"] + [k for k in sorted(res, key=lambda k: (res[k]["p"], k)) if k not in ("T1", "T2")]
            ha = holm({T: res[T]["p"] for T in res}, order_override=order)
            alt = {}
            for T in res:
                Dm, Nm, S, _ = res[T]["_DNS"]
                pa, ma = ha[T]
                lo, hi = invert_ci(Dm, Nm, S, 0.05 / ma)[:2]
                rej = pa < 0.05
                alt[T] = {"m_k": ma, "p_holm": pa, "ci_holm": [lo, hi], "rejected": bool(rej),
                          "rejected_default_order": bool(res[T]["p_holm"] < 0.05)}
        for T, r in res.items():
            r.pop("_DNS")
        fams[llm] = {"family": res, "tie_swap_T1_T2": alt,
                     "tie_note": "p 값이 부호 뒤집기 B=10,000 의 하한 1/10,001 에 붙어 있으면 동률이 생긴다(옛 holm.py 는 이름순)"}

        # 군집 판 (CL280: FLEURS sent_group ∪ Zeroth speaker, 옛 A7 D-34 와 같은 단위)
        cl = [D.man[it["id"]]["sent_group"] if it["dataset"] == "fleurs" else D.man[it["id"]]["speaker"] for it in items]
        if llm == "g38f":
            c280 = {}
            for T in ("T1", "T2", "T3"):
                r = ratio_test(cl, d[T], n, margin=dp if T == "T3" else None, alpha_ci=0.05 / res[T]["m_k"])
                r.pop("_DNS")
                c280[T] = r
                for k in ("delta", "ci95", "p", "ci_inv"):
                    checks.append({"key": "stats_a7.cluster280.%s.%s" % (T, k), "new": r[k], "old": A7["cluster280"][T][k],
                                   "tol": TOL[k], "ok": bool(close(r[k], A7["cluster280"][T][k], TOL[k]))})
                assert r["n_units"] == 280
            # Zeroth 10 (부트스트랩 판 = 옛 zeroth10 재현) + 정확 부호 뒤집기 판(대안)
            zm = [j for j, it in enumerate(items) if it["dataset"] == "zeroth"]
            spk = [D.man[items[j]["id"]]["speaker"] or "" for j in zm]
            z10, z10x = {}, {}
            for T in ("T1", "T2", "T3"):
                dz, nz = d[T][zm], n[zm]
                r = ratio_test(spk, dz, nz, margin=dp if T == "T3" else None)
                r.pop("_DNS")
                z10[T] = r
                for k in ("delta", "ci95", "p"):
                    checks.append({"key": "stats_a7.zeroth10.%s.%s" % (T, k), "new": r[k], "old": A7["zeroth10"][T][k],
                                   "tol": TOL[k], "ok": bool(close(r[k], A7["zeroth10"][T][k], TOL[k]))})
                x = ratio_test(spk, dz, nz, margin=dp if T == "T3" else None, alpha_ci=0.05, exact=True)
                x.pop("_DNS")
                x["method"] = "정확 부호 뒤집기(2^10 = 1,024 조합 열거), 역전 CI 격자 1e-5, α = 0.05 양측"
                x["analysis_status_item"] = "post_hoc"   # V7 에서 더한 대안 CI(옛 계획에 없음)
                bw = z10[T]["ci95"][1] - z10[T]["ci95"][0]
                x["width_ratio_exact_over_boot"] = float((x["ci_inv"][1] - x["ci_inv"][0]) / bw)
                # 화자별 단위 기여(어느 화자가 값을 끄는가)
                keys, Du, Nu = unit_sums(spk, dz, nz)
                x["per_speaker_delta"] = {k: float(a / b) for k, a, b in zip(keys, Du, Nu)}
                assert_parts(Du, dz.sum(), what="zeroth10 %s 단위 합" % T)
                z10x[T] = x
            # 비교 기준: 같은 Zeroth 항목의 A2(발화) 단위 부트스트랩
            z_a2 = {}
            for T in ("T1", "T2", "T3"):
                r = ratio_test([items[j]["unit"] for j in zm], d[T][zm], n[zm], margin=dp if T == "T3" else None)
                r.pop("_DNS")
                z_a2[T] = {"delta": r["delta"], "ci95": r["ci95"], "n_units": r["n_units"]}
            body["cluster280_g38f"] = c280
            body["zeroth_only_g38f"] = {"utterance_A2_bootstrap": z_a2, "speaker10_bootstrap": z10,
                                        "speaker10_exact_signflip": z10x}
    body["families"] = fams
    bad = [c for c in checks if not c["ok"]]
    body["reproduction"] = {"n_checks": len(checks), "n_fail": len(bad), "tolerance": TOL,
                            "tolerance_note": "같은 난수 규약·같은 알고리즘이라 값이 같아야 한다. ci_holm·ci_inv 는 1e-5 격자 위 값이라 "
                                              "1e-9(반올림) 이내, 나머지는 부동소수 1e-12 이내.",
                            "checks": checks}
    # (f) 설명: T3 Holm CI 가 보정 전 CI 와 같은 이유
    g = fams["g38f"]["family"]
    body["why_T3_holm_equals_ci95"] = {
        "p_holm_inputs": {T: g[T]["p"] for T in g}, "m_k": {T: g[T]["m_k"] for T in g},
        "ci95_bootstrap_percentile": g["T3"]["ci95"], "ci_holm_signflip_inversion": g["T3"]["ci_holm"],
        "ci_inv_at_alpha_over_1_2_3": g["T3"]["ci_inv_by_level"],
        "explanation": ("T3 의 Holm 입력 p 는 비열등 단측 p 의 2배(2/10,001)라서 T1·T2(둘 다 하한 1/10,001)보다 크고, 동률 처리와 무관하게 "
                        "마지막(m_k = 1)이다. 그래서 ci_holm 은 α/1 = 0.05 수준이다. ci_holm 은 부호 뒤집기 검정을 1e-5 격자에서 뒤집은 구간이고 "
                        "ci95 는 단위 부트스트랩 백분위라 방법이 다르다. 두 구간은 727단위에서 거의 같게 나왔을 뿐이다(차이는 아래 diff)."),
        "diff_lo_hi": [g["T3"]["ci_holm"][0] - g["T3"]["ci95"][0], g["T3"]["ci_holm"][1] - g["T3"]["ci95"][1]],
        "T3_noninferior_at_each_level": {m: bool(v[1] is not None and v[1] < dp) for m, v in g["T3"]["ci_inv_by_level"].items()}}
    inputs = [ROOT / "results/stats_primary.json", ROOT / "results/stats_a7.json", ROOT / "results/prereg_values.json",
              ROOT / "data/manifest.jsonl"]
    save_json("old_f_cluster_holm", body, "prespecified_secondary", inputs=inputs)
    print("검사 %d · 실패 %d · %.0fs" % (len(checks), len(bad), time.time() - t0))
    for c in bad:
        print("  FAIL", c["key"], c["new"], c["old"])
    if bad:
        sys.exit(1)


# ---------------------------------------------------------------- (j)(k)(l)
def cmd_jkl():
    SP = json.loads((ROOT / "results/stats_primary.json").read_text(encoding="utf-8"))
    A7 = json.loads((ROOT / "results/stats_a7.json").read_text(encoding="utf-8"))
    body = {"j_condition_G": {}, "k_model_versions": {}, "l_contamination": A7["contam"]}
    for suf in ("", "_g35fl"):
        body["j_condition_G"]["T3" + suf] = SP["T3" + suf]["G"]
    # (k) 버전 문자열과 사용 날짜: 옛 장부 costs.jsonl 의 provider·model·ts
    agg = {}
    for line in open(ROOT / "results/costs.jsonl", encoding="utf-8"):
        if not line.strip():
            continue
        r = json.loads(line)
        k = (r.get("provider"), r.get("model"))
        a = agg.setdefault(k, {"n_rows": 0, "n_calls": 0, "cost_usd": 0.0, "first_ts": r["ts"], "last_ts": r["ts"],
                               "dates": Counter()})
        a["n_rows"] += 1
        a["n_calls"] += int(r.get("n_calls") or 1)
        a["cost_usd"] += float(r.get("cost_usd") or 0)
        a["first_ts"], a["last_ts"] = min(a["first_ts"], r["ts"]), max(a["last_ts"], r["ts"])
        a["dates"][r["ts"][:10]] += 1
    body["k_model_versions"] = {"%s|%s" % k: dict(v, cost_usd=round(v["cost_usd"], 6), dates=dict(sorted(v["dates"].items())))
                                for k, v in sorted(agg.items(), key=lambda kv: str(kv[0]))}
    body["k_note"] = "ts 는 장부 원문(+09:00). 날짜는 KST 기준 앞 10자."
    save_json("old_jkl_reexpress", body, "reexpression",
              inputs=[ROOT / "results/stats_primary.json", ROOT / "results/stats_a7.json", ROOT / "results/costs.jsonl"])


# ---------------------------------------------------------------- (b) Jev 비용 분리
def cmd_b():
    CT = json.loads((ROOT / "results/cost_total.json").read_text(encoding="utf-8"))
    A7 = json.loads((ROOT / "results/stats_a7.json").read_text(encoding="utf-8"))
    rows, pooled = [], {}
    for r in CT["rows"]:
        assert_parts([r["gemini_usd"], r["jev_usd"]], r["total_usd"], tol=1.5e-6,   # cost_total 은 값마다 소수 6자리 반올림 → 세 값 오차 합 ≤ 1.5e-6
                     what="%s %s %s %s" % (r["cond"], r["engine"], r["noise"], r["llm"]))
        x = dict(r)
        x["jev_share"] = (r["jev_usd"] / r["total_usd"]) if r["total_usd"] > 0 else None
        x["total_usd_per_1000_utts"] = 1000 * r["total_usd"] / r["n"]
        x["gemini_usd_per_1000_utts"] = 1000 * r["gemini_usd"] / r["n"]
        x["jev_usd_per_1000_utts"] = 1000 * r["jev_usd"] / r["n"]
        rows.append(x)
        k = "%s/%s" % (r["llm"], r["cond"])
        p = pooled.setdefault(k, {"gemini_usd": 0.0, "jev_usd": 0.0, "total_usd": 0.0, "n_utts": 0, "n_layers": 0})
        p["gemini_usd"] += r["gemini_usd"]; p["jev_usd"] += r["jev_usd"]; p["total_usd"] += r["total_usd"]
        p["n_utts"] += r["n"]; p["n_layers"] += 1
    checks = []
    for k, p in pooled.items():
        p["jev_share"] = p["jev_usd"] / p["total_usd"] if p["total_usd"] > 0 else None
        p["total_usd_per_1000_utts"] = 1000 * p["total_usd"] / p["n_utts"]
        if k in A7["cost"] and isinstance(A7["cost"][k], dict) and "gemini_usd" in A7["cost"][k]:
            for f in ("gemini_usd", "jev_usd", "total_usd"):
                ok = abs(p[f] - A7["cost"][k][f]) <= 1e-6
                checks.append({"key": "stats_a7.cost.%s.%s" % (k, f), "new": p[f], "old": A7["cost"][k][f], "ok": ok})
    bad = [c for c in checks if not c["ok"]]
    body = {"definition": CT["_def"], "rows": rows, "pooled_4_layers": pooled,
            "reproduction": {"n_checks": len(checks), "n_fail": len(bad), "tol_usd": 1e-6, "checks": checks},
            "sum_assert_tol_usd": 1.5e-6, "sum_assert_note": "cost_total.json 은 gemini·jev·total 을 각각 소수 6자리로 반올림해 저장했다. 합 검사는 반올림 한계 1.5e-6 안에서 본다.",
            "note": "Jev 비용은 라우팅 여부와 무관하게 점수를 매긴 839발화 전부(발화당 3회 호출 평균)의 값이고, 같은 값이 두 LLM 행에 똑같이 적힌다(cost_total._def)."}
    save_json("old_b_jev_cost", body, "reexpression", inputs=[ROOT / "results/cost_total.json", ROOT / "results/stats_a7.json"])
    print("검사 %d · 실패 %d" % (len(checks), len(bad)))
    if bad:
        sys.exit(1)


# ---------------------------------------------------------------- (d) 공백 처리 민감도
def cmd_d():
    import re
    import unicodedata
    sys.path.insert(0, str(ROOT / "src"))
    sys.path.insert(0, str(ROOT / "scripts/e6"))
    from stats.data import Data, normalize  # noqa: E402
    from stats.layers import load_layers  # noqa: E402
    import build_stats_sens as BS  # noqa: E402
    keep_re = re.compile(r"(?<=\d)[.,](?=\d)")

    def nfc(s):
        return unicodedata.normalize("NFC", str(s))

    def lower_punct(s):
        s = "".join(c.lower() if "LATIN" in unicodedata.name(c, "") else c for c in nfc(s))
        keep = {m.start() for m in keep_re.finditer(s)}
        return "".join(c for i, c in enumerate(s) if i in keep or unicodedata.category(c)[0] not in "PS")

    VAR = {"nfc_only": nfc, "nfc_strip": lambda s: nfc(s).strip(), "nfc_lower_punct": lower_punct,
           "nfc_strip_collapse": lambda s: " ".join(nfc(s).split()), "m3": normalize}
    AM10 = json.loads((ROOT / "results/exploratory/e8b_am10.json").read_text(encoding="utf-8"))
    SP = json.loads((ROOT / "results/stats_primary.json").read_text(encoding="utf-8"))
    dp = float(json.loads((ROOT / "results/prereg_values.json").read_text(encoding="utf-8"))["delta_pooled"])
    D = Data()
    body, checks = {"llm": "g38f", "split": "test", "unit": "A2", "margin": dp, "variants": {}}, []
    for llm in ("g38f", "g35fl"):
        Ls = load_layers(D, llm)
        nL = len(Ls[0].ids)
        units = np.concatenate([L.units for L in Ls])
        lay = np.concatenate([np.full(nL, L.name, dtype=object) for L in Ls])
        Bv = np.concatenate([np.full(nL, L.B) for L in Ls])
        res = {}
        for name, f in VAR.items():
            E, N = {c: [] for c in ("C0", "C2", "C6")}, []
            lead = {c: 0 for c in E}
            for L in Ls:
                rr = [f(D.man[i]["ref"]) for i in L.ids]
                for c, full in (("C0", "C0_raw"), ("C2", "C2_llm_all"), ("C6", "C6_route_ling_jev")):
                    raw = D.runs(full, L.e, L.n_, llm)
                    outs = [str(raw[i]["out"]) for i in L.ids]
                    lead[c] += sum(o.startswith(" ") for o in outs)
                    E[c].append(BS.edits(rr, [f(o) for o in outs]))
                N.append(np.array([max(len(x), 1) for x in rr], dtype=float))
            E = {c: np.concatenate(v) for c, v in E.items()}
            n = np.concatenate(N)
            con = {"T1": E["C6"] - ((1 - Bv) * E["C0"] + Bv * E["C2"]), "T2": E["C6"] - E["C0"], "T3": E["C6"] - E["C2"]}
            v = {"pooled": {}, "by_layer": {}, "leading_space_rows_raw": lead, "cer": {}}
            for c in E:
                v["cer"][c] = float(E[c].sum() / n.sum())
            for T, d in con.items():
                r = ratio_test(units, d, n, margin=dp if T == "T3" else None)
                r.pop("_DNS")
                r.pop("p", None); r.pop("p_one_sided", None)          # post_hoc: p 를 싣지 않는다(D-V7-1)
                v["pooled"][T] = r
                for Ln in sorted(set(lay)):
                    m = lay == Ln
                    x = ratio_test(units[m], d[m], n[m])
                    v["by_layer"].setdefault(Ln, {})[T] = {"delta": x["delta"], "ci95": x["ci95"], "n_units": x["n_units"]}
            v["T3_ci95_upper_below_margin"] = bool(v["pooled"]["T3"]["ci95"][1] < dp)
            res[name] = v
            if llm == "g38f":
                o = AM10["T3_normalization"][name]
                for k in ("delta", "ci95"):
                    checks.append({"key": "e8b_am10.T3_normalization.%s.%s" % (name, k), "new": v["pooled"]["T3"][k],
                                   "old": o[k], "tol": 2e-4, "ok": bool(close(v["pooled"]["T3"][k], o[k], 2e-4)),
                                   "exact": bool(close(v["pooled"]["T3"][k], o[k], 1e-12))})
                if name == "nfc_only":
                    for c in ("C0", "C2", "C6"):
                        checks.append({"key": "e8b_am10.leading_space.%s" % c, "new": lead[c],
                                       "old": AM10["leading_space_rows_raw_outputs"][c], "tol": 0,
                                       "ok": lead[c] == AM10["leading_space_rows_raw_outputs"][c], "exact": True})
                if name == "m3":
                    for T in ("T1", "T2", "T3"):
                        checks.append({"key": "stats_primary.%s.delta(m3)" % T, "new": v["pooled"][T]["delta"],
                                       "old": SP[T]["delta"], "tol": 1e-12,
                                       "ok": bool(close(v["pooled"][T]["delta"], SP[T]["delta"], 1e-12)), "exact": True})
        body["variants"][llm] = res
    bad = [c for c in checks if not c["ok"]]
    body["reproduction"] = {"n_checks": len(checks), "n_fail": len(bad), "checks": checks,
                            "tolerance_note": "AM-10 대조 허용 오차 2e-4(지시문). 'exact' 는 1e-12 이내 여부."}
    body["eval_normalization_fact"] = "src/textnorm.normalize 4단계: 연속 공백을 하나로, 앞뒤 공백 제거(원고 방법 절에 적을 사실)."
    body["variant_defs"] = {"nfc_only": "NFC 만", "nfc_strip": "NFC + 앞뒤 공백 제거", "nfc_lower_punct": "NFC + 라틴 소문자 + 기호·문장부호 제거(공백 유지)",
                            "nfc_strip_collapse": "NFC + 연속 공백 하나로 + 앞뒤 제거", "m3": "사전등록 1차 정규화"}
    save_json("old_d_whitespace", body, "post_hoc", defined_after_test_seen=True,
              inputs=[ROOT / "results/exploratory/e8b_am10.json", ROOT / "results/stats_primary.json", ROOT / "src/textnorm.py"])
    print("검사 %d · 실패 %d" % (len(checks), len(bad)))
    if bad:
        for c in bad:
            print("  FAIL", c)
        sys.exit(1)


# ---------------------------------------------------------------- E1 진단 (D-V7-10)
def cmd_e1():
    sys.path.insert(0, str(ROOT / "scripts/v2"))
    import phase2_analyze as A  # noqa: E402
    out = {}
    for tag, d in (("test", ROOT / "results/v2/phase2/test"), ("devtrain_cachefix", ROOT / "results/v2/phase2/cachefix_ext")):
        A.OUT = str(d)
        rows = A.load()
        rep = A.replication(rows)
        e = {}
        for key in ("A|main", "AV15|main", "A|fill_autovot", "A|autovot_noexcl"):
            x = rep[key]["E1"]
            e[key] = {"n": x["n"], "median_ms": x["median_ms"], "fortis_minus_lenis": x["fortis_minus_lenis"],
                      "fortis_minus_aspirated": x["fortis_minus_aspirated"], "verdict": x["verdict"]}
            if "E1_initial_all" in rep[key]:
                y = rep[key]["E1_initial_all"]
                e[key]["initial_all"] = {"n": y["n"], "fortis_minus_lenis": y["fortis_minus_lenis"],
                                         "fortis_minus_aspirated": y["fortis_minus_aspirated"], "verdict": y["verdict"]}
        ap = [r for r in rows if r["category"] in A.CATS and r["position"] == "initial_after_pause"]
        e["after_pause_tokens"] = {"n_by_category": dict(Counter(r["category"] for r in ap)),
                                   "n_speakers": len({r["speaker"] for r in ap}),
                                   "exclude_reason_by_category": {c: dict(Counter(r["exclude_reason"] or "(포함)" for r in ap if r["category"] == c))
                                                                  for c in A.CATS},
                                   "fortis_by_speaker_included": dict(Counter(r["speaker"] for r in ap if r["category"] == "fortis" and r["exclude_reason"] == ""))}
        e["final"] = rep["final"]
        out[tag] = e
    body = {"question": "E1(경음 VOT 가 평음·격음보다 짧다, 휴지 뒤 어두, 화자 군집 부트스트랩 CI 상한 < 0)이 dev+train «재현»에서 test «측정기 의존 (A 부분 · AutoVOT 재현)»으로 바뀐 이유",
            "results": out,
            "sentence_rule": "원고는 사전 규칙 결과 «다름(E1)»을 먼저 쓰고, 이 진단은 그 뒤 한 문장(D-V7-10)."}
    save_json("v2_e1_diag", body, "post_hoc", defined_after_test_seen=True,
              inputs=[ROOT / "results/v2/phase2/test/tokens.csv", ROOT / "results/v2/phase2/cachefix_ext/tokens.csv"])


# ---------------------------------------------------------------- 옛 test 층 배열(a·c·e 공용)
def _old(llm, split="test"):
    sys.path.insert(0, str(ROOT / "src"))
    from stats.data import Data  # noqa: E402
    from stats.layers import load_layers  # noqa: E402
    if split != "test":
        raise ValueError("load_layers 는 test 전용")
    if not hasattr(_old, "D"):
        _old.D = Data()
    return _old.D, load_layers(_old.D, llm)


def _cat(Ls, f):
    return np.concatenate([np.asarray(f(L)) for L in Ls])


def _ci(units, d, n, margin=None):
    r = ratio_test(units, d, n, margin=margin)
    r.pop("_DNS"); r.pop("p", None); r.pop("p_one_sided", None)
    return {"delta": r["delta"], "ci95": r["ci95"], "n_units": r["n_units"]}


# ---------------------------------------------------------------- (a) 비용 맞춘 무작위
def costmatched(L, budget, c2_cost):
    Bcm = 1.0 if c2_cost <= 0 else min(1.0, max(0.0, budget / c2_cost))
    return Bcm, (1 - Bcm) * L.ed["C0"] + Bcm * L.ed["C2"]


def cmd_a():
    CT = json.loads((ROOT / "results/cost_total.json").read_text(encoding="utf-8"))
    cost = {(r["cond"], r["engine"], r["noise"], r["llm"]): r for r in CT["rows"]}
    body = {"definition": ("예산 = 층마다 C6 총비용(Gemini+Jev). B_cm = min(1, 예산 / 그 층 C2 Gemini 비용). "
                           "무작위 기댓값 e = (1−B)·e_C0 + B·e_C2 (옛 EC3 와 같은 식, B 만 다름). 시드 200 모의는 확인용."),
            "assumption_check": {}, "by_llm": {}}
    for llm in ("g38f", "g35fl"):
        D, Ls = _old(llm)
        units = _cat(Ls, lambda L: L.cl280)
        a2 = _cat(Ls, lambda L: L.units)
        n = _cat(Ls, lambda L: L.nref)
        e6 = _cat(Ls, lambda L: L.ed["C6"])
        lay, er, ec3 = {}, [], []
        sim = {"seeds": 200, "by_layer": {}}
        ac = {}
        for L in Ls:
            r6 = cost[("C6_route_ling_jev", L.e, L.n_, llm)]
            r2 = cost[("C2_llm_all", L.e, L.n_, llm)]
            budget = r6["gemini_usd"] + r6["jev_usd"]
            Bcm, e_r = costmatched(L, budget, r2["gemini_usd"])
            er.append(e_r)
            ec3.append((1 - L.B) * L.ed["C0"] + L.B * L.ed["C2"])
            lay[L.name] = {"budget_usd": budget, "c2_gemini_usd": r2["gemini_usd"], "B_cm": Bcm, "B_C6_call_rate": L.B,
                           "B_cm_capped_at_1": bool(budget >= r2["gemini_usd"]),
                           "cer_C0": float(L.ed["C0"].sum() / L.nref.sum()), "cer_C2": float(L.ed["C2"].sum() / L.nref.sum()),
                           "cer_C6": float(L.ed["C6"].sum() / L.nref.sum()),
                           "E_cer_random_costmatched": float(e_r.sum() / L.nref.sum())}
            # 모의: 크기 round(B·N) 무작위 부분집합(시드 0..199)
            N = len(L.ids)
            k = int(round(Bcm * N))
            vals = []
            for s in range(200):
                pick = np.zeros(N, bool)
                pick[gen(s).permutation(N)[:k]] = True
                vals.append(float(np.where(pick, L.ed["C2"], L.ed["C0"]).sum() / L.nref.sum()))
            sim["by_layer"][L.name] = {"k": k, "mean": float(np.mean(vals)), "min": float(min(vals)), "max": float(max(vals))}
            # 가정 확인: C2 runs 의 가드 거부·실패 → out 이 C0 와 같은 행(합성은 그 out 을 그대로 쓴다)
            rr = D.runs("C2_llm_all", L.e, L.n_, llm)
            ac[L.name] = {"n": N, "guard_rejected": sum(bool(rr[i].get("guard_rejected")) for i in L.ids),
                          "status_failed": sum(rr[i].get("status") == "failed" for i in L.ids),
                          "parse_fail": sum(rr[i].get("parse_ok") is False for i in L.ids),
                          "llm_called": sum(bool(rr[i].get("llm_called")) for i in L.ids)}
        er, ec3 = np.concatenate(er), np.concatenate(ec3)
        body["by_llm"][llm] = {
            "by_layer": lay, "simulation_200_seeds": sim,
            "pooled": {"E_cer_random_costmatched": float(er.sum() / n.sum()), "cer_C6": float(e6.sum() / n.sum()),
                       "E_cer_random_callrate_matched_EC3": float(ec3.sum() / n.sum())},
            "C6_minus_random_costmatched": {"CL280": _ci(units, e6 - er, n), "A2": _ci(a2, e6 - er, n)},
            "C6_minus_EC3_callrate_matched": {"CL280": _ci(units, e6 - ec3, n), "A2": _ci(a2, e6 - ec3, n),
                                              "old_stats_primary_T1_delta": json.loads((ROOT / "results/stats_primary.json").read_text())[
                                                  "T1" + ("" if llm == "g38f" else "_g35fl")]["delta"]}}
        body["assumption_check"][llm] = ac
        t1 = body["by_llm"][llm]["C6_minus_EC3_callrate_matched"]
        assert abs(t1["A2"]["delta"] - t1["old_stats_primary_T1_delta"]) < 1e-12, "EC3 재현 실패"
    body["note_g35fl"] = "g35fl 은 네 층 모두 C6 총비용 ≥ C2 비용이라 B_cm = 1: 같은 돈이면 전체 교정을 할 수 있다(위 by_layer.B_cm_capped_at_1)."
    body["assumption_note"] = ("합성은 호출된 발화에 C2 runs 의 out 을 쓴다. 가드 거부·실패·파싱 실패 행의 out 은 이미 C0 원문이라 "
                               "«호출했지만 C0 와 같은 출력»으로 들어간다. 이 행은 C2 비용(시도 비용)도 그대로 진다.")
    save_json("old_a_costmatched", body, "post_hoc", defined_after_test_seen=True,
              inputs=[ROOT / "results/cost_total.json", ROOT / "results/stats_synth.json", ROOT / "results/stats_primary.json"])


# ---------------------------------------------------------------- (c) 싼 교정기 라우터
def cmd_c():
    CT = json.loads((ROOT / "results/cost_total.json").read_text(encoding="utf-8"))
    SP = json.loads((ROOT / "results/stats_primary.json").read_text(encoding="utf-8"))
    A7 = json.loads((ROOT / "results/stats_a7.json").read_text(encoding="utf-8"))
    body = {"by_llm": {}, "old_auroc_prespecified_secondary": {"stats_primary.jev_vs_logprob": SP["jev_vs_logprob"],
                                                              "stats_a7.jev_logprob": A7["jev_logprob"]},
            "status_note": "CER·비용 비교는 post_hoc(점추정+CI). 옛 AUROC 는 사전 지정 2차(M5)라 그대로 인용."}
    for llm in ("g35fl", "g38f"):
        D, Ls = _old(llm)
        cl, a2 = _cat(Ls, lambda L: L.cl280), _cat(Ls, lambda L: L.units)
        n = _cat(Ls, lambda L: L.nref)
        E = {c: _cat(Ls, lambda L, c=c: L.ed[c]) for c in ("C0", "C2", "C4", "C5", "C6")}
        cost = {}
        for c in ("C2_llm_all", "C4_route_logprob", "C5_route_jev", "C6_route_ling_jev"):
            rows = [r for r in CT["rows"] if r["cond"] == c and r["llm"] == llm]
            assert len(rows) == 4
            cost[c] = {k: sum(r[k] for r in rows) for k in ("gemini_usd", "jev_usd", "total_usd")}
        cr = {c: float(E[c].sum() / n.sum()) for c in E}
        calls = {c: float(np.mean(_cat(Ls, lambda L, c=c: L.called[c]))) for c in ("C4", "C5", "C6")}
        body["by_llm"][llm] = {
            "cer": cr, "call_rate": calls, "cost_4layers": cost,
            "C5_minus_C4": {"CL280": _ci(cl, E["C5"] - E["C4"], n), "A2": _ci(a2, E["C5"] - E["C4"], n)},
            "C6_minus_C4": {"CL280": _ci(cl, E["C6"] - E["C4"], n), "A2": _ci(a2, E["C6"] - E["C4"], n)},
            "total_cost_diff_usd": {"C5_minus_C4": cost["C5_route_jev"]["total_usd"] - cost["C4_route_logprob"]["total_usd"],
                                    "C6_minus_C4": cost["C6_route_ling_jev"]["total_usd"] - cost["C4_route_logprob"]["total_usd"]}}
    save_json("old_c_cheap_router", body, "post_hoc", defined_after_test_seen=True,
              inputs=[ROOT / "results/cost_total.json", ROOT / "results/stats_primary.json", ROOT / "results/stats_a7.json"])


# ---------------------------------------------------------------- (e) 꼬리 환각 몫·가드
def _tail(h, r):
    sys.path.insert(0, str(ROOT / "scripts/v2"))
    from v7_decode_select import tail_excess  # noqa: E402
    return tail_excess(h, r)


def decompose(e0, e0p, eX, Lx, target):
    """부록 B. 반환 {G, tail, body_T, outside}. target·Lx 는 발화별. 세 항 합 = G assert."""
    gain = e0 - eX
    k = (Lx < 4) & target
    tail = float(((e0 - e0p) * k).sum())
    body_T = float((gain * target).sum() - tail)
    out = float((gain * ~target).sum())
    G = float(gain.sum())
    assert_parts([tail, body_T, out], G, tol=1e-6, what="이득 분해")
    return {"G_edits": G, "tail_deletion": tail, "target_rest": body_T, "outside_target": out,
            "tail_share_of_G": tail / G if G else None, "n_target": int(target.sum()), "n_target_tail_deleted": int(k.sum())}


def _logs(run_id):
    out = {}
    with open(ROOT / ("results/llm_logs/correct_%s.jsonl" % run_id), encoding="utf-8") as f:
        for line in f:
            if '"purpose": "correct"' not in line:
                continue
            r = json.loads(line)
            if r.get("cond") not in ("C2_llm_all", "C6_route_ling_jev"):
                continue
            out[(r["cond"], r["engine"], r["noise"], r["llm"], r["utt_id"])] = {
                "status": r["status"], "parse_ok": r["parse_ok"], "parsed": r["parsed"]}
    return out


def cmd_e(inject=None):
    sys.path.insert(0, str(ROOT / "src"))
    sys.path.insert(0, str(ROOT / "scripts/e6"))
    from rapidfuzz.distance import Levenshtein  # noqa: E402  (build_stats_sens 와 같은 구현)
    from stats.data import Data, normalize  # noqa: E402
    import build_stats_sens as BS  # noqa: E402
    logs = {"test": _logs("e5_test_v1"), "dev": _logs("e5_devc2_v1")}
    body = {"definition": "reports/phase5_plan.md 부록 B (커밋 c1189c6)", "by_llm": {}, "guard": {}, "examples": []}
    for llm in ("g38f", "g35fl"):
        D, Ls = _old(llm)
        res = {"layers": {}}
        pooled = {"AM1": {c: [] for c in ("C2", "C6")}, "TH": {c: [] for c in ("C2", "C6")}}
        for L in Ls:
            c0p, aff, rows = BS.c0prime(L.e, L.n_, L.ids)
            e0p = BS.edits(L.ref, [normalize(x) for x in c0p])
            am1 = np.array([any(s["seek"] != min(t["seek"] for t in rows[i]["segments"]) and s["no_speech_prob"] > 0.6
                                for s in rows[i]["segments"]) if rows[i]["segments"] else False for i in L.ids])
            rns = [r.replace(" ", "") for r in L.ref]
            h0 = [h.replace(" ", "") for h in L.out["C0"]]
            L0 = np.array([_tail(h, r) for h, r in zip(h0, rns)])
            if inject and L.name == inject["layer"] and llm == inject["llm"]:
                # 깨뜨리기: AM-1 대상이 아니고 C0 꼬리가 없던 발화 N개에 «감사합니다»를 심고, C2 는 그것을 지운 것처럼
                cand = [j for j in range(len(L.ids)) if not am1[j] and L0[j] < 4][:inject["N"]]
                for j in cand:
                    h0[j] = h0[j] + "감사합니다"
                    L0[j] = _tail(h0[j], rns[j])
                    am1[j] = True
                    e0p[j] = L.ed["C0"][j]
                    L.ed["C0"][j] = float(Levenshtein.distance(L.ref[j], L.out["C0"][j] + " 감사합니다"))
                    inject.setdefault("added", {})[L.ids[j]] = float(L.ed["C0"][j] - e0p[j])
                    L.ns["C0"][j] = float(Levenshtein.distance(rns[j], h0[j]))
                inject["ids"] = [L.ids[j] for j in cand]
            lay = {"n_am1_target": int(am1.sum()), "n_am1_c0prime_affected": int(aff), "n_th_tail_target_C0": int((L0 >= 4).sum())}
            for c in ("C2", "C6"):
                hx = [h.replace(" ", "") for h in L.out[c]]
                Lx = np.array([_tail(h, r) for h, r in zip(hx, rns)])
                lay[c + "_AM1"] = decompose(L.ed["C0"], e0p, L.ed[c], Lx, am1)
                # TH-tail 판: 공백 없는 편집, C0″ = 끝 L 글자 뺀 C0
                e0pp = np.array([float(Levenshtein.distance(r, h[:len(h) - l] if l else h)) for h, r, l in zip(h0, rns, L0)])
                lay[c + "_TH"] = decompose(L.ns["C0"], e0pp, L.ns[c], Lx, L0 >= 4)
                pooled["AM1"][c].append(lay[c + "_AM1"]); pooled["TH"][c].append(lay[c + "_TH"])
            res["layers"][L.name] = lay
        res["pooled"] = {}
        for kind in pooled:
            for c in ("C2", "C6"):
                P = pooled[kind][c]
                s = {k: sum(p[k] for p in P) for k in ("G_edits", "tail_deletion", "target_rest", "outside_target",
                                                       "n_target", "n_target_tail_deleted")}
                s["tail_share_of_G"] = s["tail_deletion"] / s["G_edits"] if s["G_edits"] else None
                res["pooled"]["%s_%s" % (c, kind)] = s
        body["by_llm"][llm] = res
        if inject:
            continue
        # 가드: test(C2·C6) · dev(C2)
        g = {}
        for split in ("test", "dev"):
            Dd = D if split == "test" else Data(split="dev")
            conds = ("C2_llm_all", "C6_route_ling_jev") if split == "test" else ("C2_llm_all",)
            for cond in conds:
                E_g, E_n, N, U, rej_tail_deleted, n_rej, n_rej_target = [], [], [], [], 0, 0, 0
                for (e, nz) in [(x.e, x.n_) for x in Ls]:
                    rr = Dd.runs(cond, e, nz, llm)
                    st = {r["id"]: r for r in BS_rows(e, nz)}
                    for i in Dd.ids:
                        ref = Dd.ref_n(i)
                        src = st[i]["hyp"]
                        lg = logs[split].get((cond, e, nz, llm, i))
                        cand = lg["parsed"] if (lg and lg["status"] == "ok" and lg["parse_ok"]) else None
                        out_ng = cand if cand is not None else src
                        out_g = rr[i]["out"]
                        E_g.append(Levenshtein.distance(ref, normalize(str(out_g))))
                        E_n.append(Levenshtein.distance(ref, normalize(str(out_ng))))
                        N.append(max(len(ref), 1))
                        man = Dd.man[i]
                        U.append(man["speaker"] if man["dataset"] == "zeroth" else man["sent_group"])
                        if rr[i].get("guard_rejected"):
                            n_rej += 1
                            segs = st[i]["segments"]
                            is_t = bool(segs) and any(s["seek"] != min(t["seek"] for t in segs) and s["no_speech_prob"] > 0.6 for s in segs)
                            n_rej_target += is_t
                            r0 = ref.replace(" ", "")
                            Lc = _tail(normalize(cand).replace(" ", ""), r0) if cand is not None else None
                            L0x = _tail(normalize(src).replace(" ", ""), r0)
                            deleted = Lc is not None and Lc < 4 and L0x >= 4
                            rej_tail_deleted += deleted
                            if deleted and len(body["examples"]) < 6:
                                body["examples"].append({"split": split, "llm": llm, "cond": cond, "layer": "%s_%s" % (e, nz),
                                                         "id": i, "change_rate": rr[i].get("change_rate"),
                                                         "c0_tail": normalize(src)[-24:], "rejected_output_tail": normalize(cand)[-24:],
                                                         "ref_len": len(ref), "c0_len": len(normalize(src)), "out_len": len(normalize(cand))})
                E_g, E_n, N = np.array(E_g, float), np.array(E_n, float), np.array(N, float)
                g["%s/%s" % (split, cond)] = {
                    "n_items": len(N), "cer_guard": float(E_g.sum() / N.sum()), "cer_noguard": float(E_n.sum() / N.sum()),
                    "noguard_minus_guard": _ci(U, E_n - E_g, N), "n_guard_rejected": n_rej,
                    "n_rejected_in_am1_target": n_rej_target, "n_rejected_where_raw_output_deleted_tail": rej_tail_deleted}
        body["guard"][llm] = g
    if inject:
        return body
    save_json("old_e_tail_guard", body, "post_hoc", defined_after_test_seen=True,
              inputs=[ROOT / "results/llm_logs/correct_e5_test_v1.jsonl", ROOT / "results/llm_logs/correct_e5_devc2_v1.jsonl",
                      ROOT / "results/stats_sens.json"])


def BS_rows(e, n):
    p = ROOT / "stt" / e / n / "hyp.jsonl"
    return [json.loads(x) for x in open(p, encoding="utf-8") if x.strip()]


# ---------------------------------------------------------------- (g) 디코딩 기준선 test
def cmd_g():
    from rapidfuzz.distance import Levenshtein  # noqa: E402
    sys.path.insert(0, str(ROOT / "src"))
    sys.path.insert(0, str(ROOT / "scripts/v2"))
    from textnorm import normalize  # noqa: E402
    import v7_decode_select as VS  # noqa: E402
    man = {}
    for l in open(ROOT / "data/manifest.jsonl", encoding="utf-8"):
        x = json.loads(l)
        man[x["id"]] = x
    ids = sorted(i for i, x in man.items() if x["split"] == "test")
    LAY = ["wl3_clean", "wl3_noisy", "wl3t_clean", "wl3t_noisy"]
    TB = ROOT / "results/v2/decode_baseline/test"

    def jl(p):
        return {json.loads(l)["id"]: json.loads(l) for l in open(p, encoding="utf-8") if l.strip()}

    def src(s, L):
        e, n = L.split("_")
        if s == "B_t0":
            return jl(ROOT / "stt" / e / n / "hyp.jsonl"), jl(ROOT / "results/runs" / ("C2_llm_all__%s__%s__g35fl.jsonl" % (e, n)))
        return jl(TB / s / L / "hyp.jsonl"), jl(TB / s / L / "c2_g35fl.jsonl")

    S = ["B_t0", "D1", "D2_a1_p400"]
    arr = {}
    body = {"split": "test", "llm": "g35fl", "cond": "C2_llm_all", "settings": {}, "n_items": 4 * len(ids)}
    files = []
    for s in S:
        E0, E2, N, U, NS0, NS2, L0, L2 = [], [], [], [], [], [], [], []
        per = {}
        for L in LAY:
            h, c2 = src(s, L)
            files += []
            c = {"th_tail_utts": 0, "th_tail_chars_all": 0, "th_tail_chars_in_tail_utts": 0, "th_phrase_utts": 0, "am1_utts": 0, "empty": 0, "failed": 0,
                 "wall_s": 0.0, "audio_sec": 0.0, "c2_guard_rejected": 0, "c2_called": 0}
            e0l, e2l, nl = [], [], []
            for i in ids:
                r = h[i]
                ok = r.get("status", "ok") == "ok"
                hyp = r["hyp"] if ok else ""
                rn = normalize(man[i]["ref"]); h0 = normalize(hyp); h2 = normalize(str(c2[i]["out"]))
                e0 = float(Levenshtein.distance(rn, h0)); e2 = float(Levenshtein.distance(rn, h2)); n = float(max(len(rn), 1))
                e0l.append(e0); e2l.append(e2); nl.append(n)
                rs, h0s, h2s = rn.replace(" ", ""), h0.replace(" ", ""), h2.replace(" ", "")
                NS0.append(float(Levenshtein.distance(rs, h0s))); NS2.append(float(Levenshtein.distance(rs, h2s)))
                l0 = VS.tail_excess(h0s, rs); l2 = VS.tail_excess(h2s, rs)
                L0.append(l0); L2.append(l2)
                # turn 142 정의 대조(D-V7-22): «꼬리 글자»를 두 키로 나눈다 — 모든 발화의 L 합 / L ≥ 4 인 대상 발화의 L 합
                c["th_tail_utts"] += l0 >= 4; c["th_tail_chars_all"] += l0; c["th_tail_chars_in_tail_utts"] += l0 if l0 >= 4 else 0
                c["th_phrase_utts"] += any(h0s.endswith(ph) and not rs.endswith(ph) for ph in VS.PHRASES)
                c["am1_utts"] += VS.am1(r.get("segments") or [])
                c["empty"] += h0 == ""; c["failed"] += not ok
                c["wall_s"] += r.get("wall_s") or 0.0; c["audio_sec"] += r.get("audio_sec") or 0.0
                c["c2_guard_rejected"] += bool(c2[i].get("guard_rejected")); c["c2_called"] += bool(c2[i].get("llm_called"))
                U.append(str(man[i]["speaker"] if man[i]["dataset"] == "zeroth" else man[i]["sent_group"]))
            e0l, e2l, nl = map(np.array, (e0l, e2l, nl))
            c.update(cer_C0=float(e0l.sum() / nl.sum()), cer_C2=float(e2l.sum() / nl.sum()),
                     gain=float((e0l - e2l).sum() / nl.sum()), rtf=c["wall_s"] / c["audio_sec"] if c["audio_sec"] else None)
            per[L] = c
            E0.append(e0l); E2.append(e2l); N.append(nl)
        arr[s] = {"E0": np.concatenate(E0), "E2": np.concatenate(E2), "N": np.concatenate(N), "U": U,
                  "NS0": np.array(NS0), "NS2": np.array(NS2), "L0": np.array(L0), "L2": np.array(L2)}
        a = arr[s]
        body["settings"][s] = {"per_layer": per,
                               "pooled": {"cer_C0": float(a["E0"].sum() / a["N"].sum()), "cer_C2": float(a["E2"].sum() / a["N"].sum()),
                                          "gain_C0_minus_C2": float((a["E0"] - a["E2"]).sum() / a["N"].sum()),
                                          "th_tail_utts": sum(per[L]["th_tail_utts"] for L in LAY),
                                          "th_tail_chars_all": sum(per[L]["th_tail_chars_all"] for L in LAY),
                                          "th_tail_chars_in_tail_utts": sum(per[L]["th_tail_chars_in_tail_utts"] for L in LAY),
                                          "am1_utts": sum(per[L]["am1_utts"] for L in LAY), "empty": sum(per[L]["empty"] for L in LAY)}}
        # 꼬리 삭제 몫(TH-tail 판, 부록 B): C0″ = 끝 L 글자 뺀 C0
    for s in S:
        a = arr[s]
        assert a["U"] == arr["B_t0"]["U"]
    for s in S:
        a, b = arr[s], arr["B_t0"]
        U = a["U"]
        d = {}
        lay_idx = np.repeat(np.arange(4), len(ids))
        if s != "B_t0":
            d = {"C0_minus_B_t0": _ci(U, a["E0"] - b["E0"], a["N"]), "C2_minus_B_t0": _ci(U, a["E2"] - b["E2"], a["N"]),
                 "gain_minus_B_t0_gain": _ci(U, (a["E0"] - a["E2"]) - (b["E0"] - b["E2"]), a["N"]),
                 "by_layer": {}}
            for k, L in enumerate(LAY):
                m = lay_idx == k
                Um = [u for u, mm in zip(U, m) if mm]
                d["by_layer"][L] = {"C0_minus_B_t0": _ci(Um, (a["E0"] - b["E0"])[m], a["N"][m]),
                                    "gain_minus_B_t0_gain": _ci(Um, ((a["E0"] - a["E2"]) - (b["E0"] - b["E2"]))[m], a["N"][m])}
        d["gain_ci_CL280"] = _ci(U, a["E0"] - a["E2"], a["N"])
        # 이득 분해(TH-tail 판, 공백 없는 편집)
        tgt = a["L0"] >= 4
        # C0″ 편집은 C0 를 끝 L 글자 줄였을 때의 편집: L 만큼 삽입이 사라진다고 보는 근사 대신 직접 계산하지 않고,
        # 최적 정렬 정의상 e(C0″) = e(C0) − L (L 은 최적 정렬의 끝 삽입 길이) 이다.
        e0pp = a["NS0"] - a["L0"] * tgt
        body["settings"][s]["tail_decomposition_TH"] = decompose(a["NS0"], e0pp, a["NS2"], a["L2"], tgt)
        body["settings"][s].update(d)
    # RTF 기계 상태 보정(D-V7-13): 같은 날 B_t0 dev wl3 clean
    rc = jl(ROOT / "results/v2/decode_baseline/rtf_recheck/B_t0/wl3_clean/hyp.jsonl")
    old = jl(ROOT / "stt/wl3/clean/hyp.jsonl")
    dv = [i for i in rc]
    same = sum(old[i]["hyp"] == rc[i]["hyp"] for i in dv)
    r_new = sum(rc[i]["wall_s"] for i in dv) / sum(rc[i]["audio_sec"] for i in dv)
    r_old = sum(old[i]["wall_s"] for i in dv) / sum(old[i]["audio_sec"] for i in dv)
    body["rtf_recheck_B_t0_dev_wl3_clean"] = {"n": len(dv), "rtf_today": r_new, "rtf_2026_10_26": r_old, "ratio_today_over_old": r_new / r_old,
                                              "hyp_identical": same,
                                              "note": "같은 설정·같은 발화를 오늘 다시 잰 값. 새 설정의 RTF 를 옛 B_t0 와 비교할 때 이 비율로 기계 상태 차이를 가늠한다(기술 각주)."}
    # 재교정 비용
    cost = 0.0; n_calls = 0; models = set()
    lp = ROOT / "results/v2/llm_logs/correct_v7g_test_g35fl.jsonl"
    for l in open(lp, encoding="utf-8"):
        r = json.loads(l); cost += float(r.get("cost_usd") or 0); n_calls += 1; models.add(r.get("model"))
    body["recorrection"] = {"log": str(lp.relative_to(ROOT)), "n_calls": n_calls, "cost_usd": cost, "models": sorted(m for m in models if m)}
    body["note"] = ("이득이 큰 설정은 입력 C0 가 더 나빴을 수 있다: 이득 비교는 C0·C2 절대값과 함께 읽는다(부록 B). "
                    "e(C0″) = e(C0) − L 은 L 이 최적 정렬 가운데 끝 삽입이 가장 긴 정렬의 끝 삽입 길이라는 정의에서 나온다.")
    save_json("old_g_decoding", body, "post_hoc", defined_after_test_seen=True,
              inputs=[ROOT / "results/v2/decode_baseline/dev/selection.json", lp])


# ---------------------------------------------------------------- (h) 비용–CER 파레토
def cmd_h():
    M = json.loads((ROOT / "results/metrics.json").read_text(encoding="utf-8"))
    CT = json.loads((ROOT / "results/cost_total.json").read_text(encoding="utf-8"))
    cost = {(r["cond"], r["engine"], r["noise"], r["llm"]): r for r in CT["rows"]}
    pts, checks = [], []
    for r in M:
        if r["split"] != "test" or r["dataset"] != "ALL":
            continue
        k = (r["cond"], r["engine"], r["noise"], r["llm"])
        c = cost[k]
        ok = abs(float(r["cost_usd"]) - c["gemini_usd"]) <= 1e-6
        checks.append({"key": "|".join(k), "metrics_cost_usd": r["cost_usd"], "cost_total_gemini_usd": c["gemini_usd"], "ok": ok})
        pts.append({"cond": r["cond"], "layer": "%s_%s" % (r["engine"], r["noise"]), "llm": r["llm"], "n": r["n"],
                    "cer": r["cer"], "cer_ci95": r["cer_ci95"], "llm_call_rate": r["llm_call_rate"],
                    "gemini_usd": c["gemini_usd"], "jev_usd": c["jev_usd"], "total_usd": c["total_usd"],
                    "total_usd_per_1000": 1000 * c["total_usd"] / r["n"], "gemini_usd_per_1000": 1000 * c["gemini_usd"] / r["n"],
                    "deployable": r["cond"] != "C7_route_oracle"})
    bad = [c for c in checks if not c["ok"]]
    front = {}
    for L in sorted({p["layer"] for p in pts}):
        for basis in ("total_usd_per_1000", "gemini_usd_per_1000"):
            P = [p for p in pts if p["layer"] == L and p["deployable"]]
            nd = [p for p in P if not any((q[basis] <= p[basis] and q["cer"] <= p["cer"]) and (q[basis] < p[basis] or q["cer"] < p["cer"]) for q in P)]
            front.setdefault(L, {})[basis] = sorted(["%s|%s" % (p["cond"], p["llm"]) for p in nd])
    body = {"points": pts, "nondominated_deployable": front, "n_points": len(pts),
            "reproduction": {"n_checks": len(checks), "n_fail": len(bad), "checks": checks},
            "jev_note": ("Jev 비용은 조건(C5·C6)마다 한 번 든다. 같은 값이 g38f·g35fl 두 점에 똑같이 들어가는데, 두 점은 서로 다른 구성(각자 Jev 를 부름)이라 "
                         "점 하나 안에서 이중으로 더해지지 않는다(cost_total._def, total = gemini + jev)."),
            "oracle_note": "C7(오라클)은 정답을 써서 라우팅하므로 비지배 집합 계산에서 뺐다(점은 남김)."}
    save_json("old_h_pareto", body, "reexpression", inputs=[ROOT / "results/metrics.json", ROOT / "results/cost_total.json"])
    print("점 %d · 대조 실패 %d" % (len(pts), len(bad)))
    if bad:
        sys.exit(1)


# ---------------------------------------------------------------- (i) 오류 분류 + RQ1·RQ2 군집 CI
# 자모5 «계열»은 series_onset+vowel 을 포함한다(V1 RQ1 정의 FAMILIES["series"] 보다 넓다)
JAMO5 = {"series": ("series_onset", "series_onset+coda", "series_onset+vowel"), "coda": ("coda_diff", "coda_neutral"),
         "vowel": ("vowel",), "other_sub": ("onset_other", "multi", "nonhangul"),
         "insdel_space": ("insertion", "deletion", "space_sub", "space_del", "space_ins")}
J_OF = {c: g for g, cs in JAMO5.items() for c in cs}


def cmd_i():
    sys.path.insert(0, str(ROOT / "scripts/v2"))
    import phase1_run as P1R  # noqa: E402
    L = P1R.L
    man = {}
    for l in open(ROOT / "data/manifest.jsonl", encoding="utf-8"):
        x = json.loads(l)
        man[x["id"]] = x
    conv = P1R.load_conventions()
    typer, mfa = P1R.Typer(), L.load_mfa_dict()
    V1 = json.loads((ROOT / "results/v2/phase1/summary.json").read_text(encoding="utf-8"))
    LAY = [("wl3", "clean"), ("wl3", "noisy"), ("wl3t", "clean"), ("wl3t", "noisy")]
    KT = ["a_nonword", "b_realword", "c_particle", "d_spacing", "e_num_prop", "f_insdel", "none"]
    cross = {k: {g: 0 for g in JAMO5} for k in KT}
    d1_total = 0
    rq1 = {}
    upd = []          # (split, layer, unit, D1, ser, opp)
    rq2 = {}          # (layer, cond, llm) → per-utt arrays
    fix5 = {}
    runs = {}
    for split in ("dev", "test"):
        for e, n in LAY:
            lay = "%s|%s" % (e, n)
            hyp = {json.loads(l)["id"]: json.loads(l)["hyp"] for l in open(ROOT / "stt" / e / n / "hyp.jsonl", encoding="utf-8")}
            ids = sorted(i for i, d in man.items() if d["split"] == split)
            conds = [("C2", "g38f"), ("C2", "g35fl"), ("C6", "g38f"), ("C6", "g35fl")] if split == "test" else []
            for cond, llm in conds:
                name = {"C2": "C2_llm_all", "C6": "C6_route_ling_jev"}[cond]
                runs[(lay, cond, llm)] = {json.loads(l)["id"]: json.loads(l)["out"]
                                          for l in open(ROOT / "results/runs" / ("%s__%s__%s__%s.jsonl" % (name, e, n, llm)), encoding="utf-8")}
            for uid in ids:
                d = man[uid]
                rn, hn = L.normalize(d["ref"]), L.normalize(hyp[uid])
                rec, rows, series, cls0, et = P1R.analyze_utt(rn, hn, conv, typer, mfa)
                opp = sum(v for k, v in rec.items() if k.startswith("opp:spelling|"))
                unit = d["speaker"] if d["dataset"] == "zeroth" else d["sent_group"]
                upd.append((split, lay, str(unit), rec["D1"], rec["ser"], opp))
                if split != "test":
                    continue
                for r in rows:
                    kt = r["kiwi_type"] if r["kiwi_type"] != "lead" else "f_insdel"
                    cross[kt if kt in cross else "none"][J_OF[r["error_class"]]] += 1
                d1_total += rec["D1"]
                ins0 = sum(1 for r in rows if r["error_class"] in ("insertion", "space_ins"))
                for cond, llm in conds:
                    on = L.normalize(runs[(lay, cond, llm)][uid])
                    st, _mk = P1R.states_E(rn, on)
                    c = fix5.setdefault((cond, llm), {g: {k: 0 for k in ("fixed", "kept", "changed_to_other_error", "new", "new_from_other_error")} for g in JAMO5})
                    # RQ2 계열 고침·새로 만듦은 V1 정의(FAMILIES["series"] = series_onset·series_onset+coda)로 센다 —
                    # 분모 rec["ser"] 와 같은 정의(turn 141 과장 점검 지적 3·17: 자모5 «series» 는 +vowel 을 포함해 정의가 달랐다)
                    fam = P1R.FAMILIES["series"]
                    ser_f = sum(1 for i in set(cls0) | set(st) if rn[i] != " " and cls0.get(i) in fam and st.get(i) is None)
                    ser_n = sum(1 for i in set(cls0) | set(st) if rn[i] != " " and st.get(i) in fam and cls0.get(i) is None)
                    for i in set(cls0) | set(st):
                        if rn[i] == " ":
                            continue
                        a, b = cls0.get(i), st.get(i)
                        for g, mem in JAMO5.items():
                            ia, ib = a in mem, b in mem
                            if ia and b is None:
                                c[g]["fixed"] += 1
                            elif ia and ib:
                                c[g]["kept"] += 1
                            elif ia:
                                c[g]["changed_to_other_error"] += 1
                            elif ib and a is None:
                                c[g]["new"] += 1
                            elif ib:
                                c[g]["new_from_other_error"] += 1
                    _r, rows_o, _s, _c, _e = P1R.analyze_utt(rn, on, conv, typer, mfa, want_rows=True)
                    insX = sum(1 for r in rows_o if r["error_class"] in ("insertion", "space_ins"))
                    c["insdel_space"].setdefault("insertion_ops_C0", 0)
                    c["insdel_space"].setdefault("insertion_ops_out", 0)
                    c["insdel_space"]["insertion_ops_C0"] += ins0
                    c["insdel_space"]["insertion_ops_out"] += insX
                    rq2.setdefault((lay, cond, llm), []).append((str(unit), rec["ser"], ser_f, ser_n, opp))
            print(split, lay, "끝", flush=True)
    assert sum(sum(v.values()) for v in cross.values()) == d1_total, "교차표 합 ≠ Σ D1"
    for (cond, llm), c in fix5.items():
        for g, v in c.items():
            den = v["fixed"] + v["kept"] + v["changed_to_other_error"]
            v["fix_rate"] = v["fixed"] / den if den else None
            v["worse_count"] = v["new"] + v["new_from_other_error"]
    # RQ1 군집 CI
    checks = []
    for split in ("dev", "test"):
        for e, n in LAY:
            lay = "%s|%s" % (e, n)
            rr = [x for x in upd if x[0] == split and x[1] == lay]
            units = [x[2] for x in rr]
            D1 = np.array([x[3] for x in rr], float); ser = np.array([x[4] for x in rr], float); opp = np.array([x[5] for x in rr], float)
            sh = _ci(units, ser, D1); po = _ci(units, ser, opp)
            v1 = V1["share_of_char_errors"]["%s|%s" % (lay, split)]["all"]
            v1o = V1["per_opportunity_rate"]["%s|%s" % (lay, split)]["all"]["series_per_opp_spelling"]
            ok = (int(ser.sum()) == v1["num"] and int(D1.sum()) == v1["den"] and int(opp.sum()) == v1o["den"])
            checks.append({"key": "%s|%s" % (lay, split), "num": int(ser.sum()), "den_D1": int(D1.sum()), "den_opp": int(opp.sum()),
                           "v1": [v1["num"], v1["den"], v1o["den"]], "ok": ok})
            rq1["%s|%s" % (lay, split)] = {"share_of_char_errors": dict(sh, num=int(ser.sum()), den=int(D1.sum()), v1_ci_utt_clusters=[v1["lo"], v1["hi"]]),
                                           "per_opportunity_spelling": dict(po, num=int(ser.sum()), den=int(opp.sum()), v1_ci_utt_clusters=[v1o["lo"], v1o["hi"]])}
    rq2o = {}
    for (lay, cond, llm), rows in rq2.items():
        units = [x[0] for x in rows]
        s0 = np.array([x[1] for x in rows], float); f = np.array([x[2] for x in rows], float)
        nw = np.array([x[3] for x in rows], float); opp = np.array([x[4] for x in rows], float)
        rq2o["%s|%s|%s" % (lay, cond, llm)] = {"series_C0": int(s0.sum()), "fixed": int(f.sum()), "new": int(nw.sum()),
                                              "fixed_share_of_C0_series": _ci(units, f, np.maximum(s0, 0)) if s0.sum() else None,
                                              "net_new_minus_fixed_per_opp": _ci(units, nw - f, opp)}
    bad = [c for c in checks if not c["ok"]]
    save_json("rq1_rq2_cluster_ci", {"rq1": rq1, "rq2_series": rq2o, "unit": "Zeroth 화자 · FLEURS sent_group (CL280 정의)",
                                     "reproduction_v1": {"n_checks": len(checks), "n_fail": len(bad), "checks": checks}},
              "prespecified_secondary", inputs=[ROOT / "results/v2/phase1/summary.json"])
    A7 = json.loads((ROOT / "results/stats_a7.json").read_text(encoding="utf-8"))
    save_json("old_i_errtype", {"cross_kiwi_by_jamo5_C0_test": cross, "sum_equals_D1_total": d1_total,
                                "row_totals_kiwi": {k: sum(v.values()) for k, v in cross.items()},
                                "col_totals_jamo5": {g: sum(cross[k][g] for k in cross) for g in JAMO5},
                                "jamo5_def": JAMO5, "fix_worse_jamo5_test": {"%s|%s" % k: v for k, v in fix5.items()},
                                "kiwi_fix_worse_prespecified_secondary": A7["errtype"].get("fix_worse"),
                                "kiwi_impl_note": ("Kiwi «a_nonword» 는 사전 조회가 아니라 hyp 구역 형태소 중 kiwipiepy oov 플래그가 있는 것이다. "
                                                   "유형은 정답↔C0 어절 구역마다 정해지고(src/stats/errtype.py), 우선순위 f>d>e>c>a>b."),
                                "unit_rule": "reports/phase5_plan.md 부록 D"},
              "post_hoc", inputs=[ROOT / "results/v2/phase1/summary.json", ROOT / "results/stats_a7.json"], defined_after_test_seen=True)
    print("V1 대조 %d · 실패 %d" % (len(checks), len(bad)))
    if bad:
        for c in bad:
            print(" FAIL", c)
        sys.exit(1)


# ---------------------------------------------------------------- rq3·rq4 묶음
def cmd_rq34():
    P3 = ROOT / "results/v2/phase3"
    FT = ROOT / "results/v2/finetune"
    cw = json.loads((P3 / "cue_weights.json").read_text(encoding="utf-8"))
    rq3 = {"source": "results/v2/phase3/cue_weights.json", "models": {}, "between_model_w_f0": cw.get("between_model_w_f0"),
           "holm_family": cw.get("holm_family"), "ideal_observer_w_f0": 0.862}
    for m in cw["models"]:
        rq3["models"][m["name"]] = {k: m.get(k) for k in ("stage", "n_items", "n_stimuli", "vot_coef", "vot_ci", "f0_coef", "f0_ci",
                                                           "w_f0", "w_f0_ci", "p_onesided", "holm_p", "H3a", "H3b", "H3c", "saturation")}
    ftp = P3 / "ft"
    rq3["finetune_files"] = sorted(str(p.relative_to(ROOT)) for p in ftp.glob("*.json")) if ftp.exists() else []
    save_json("rq3_summary", rq3, "confirmatory", inputs=[P3 / "cue_weights.json"] + [ROOT / f for f in rq3["finetune_files"]])
    rc = json.loads((FT / "stats/rq4_confirm.json").read_text(encoding="utf-8"))
    rs = json.loads((FT / "stats/rq4_secondary_last_ckpt.json").read_text(encoding="utf-8"))
    import csv as _csv
    ct = list(_csv.DictReader(open(FT / "cost_table.csv", encoding="utf-8")))
    rq4 = {"source": ["results/v2/finetune/stats/rq4_confirm.json", "results/v2/finetune/stats/rq4_secondary_last_ckpt.json",
                      "results/v2/finetune/cost_table.csv"],
           "confirmatory": rc.get("confirmatory"), "rejection_order": rc.get("rejection_order"),
           "cer_noninferiority": rc.get("cer_noninferiority"), "descriptive_rates": rc.get("descriptive_rates"),
           "secondary_last_ckpt_keys": list(rs.keys()), "cost_table": ct,
           "deviation_notes": "K3 상태 문장·시드 방향 문장은 reports/prereg_deviations.md 편차 2·3(문서 정의 우선)"}
    save_json("rq4_summary", rq4, "confirmatory",
              inputs=[FT / "stats/rq4_confirm.json", FT / "stats/rq4_secondary_last_ckpt.json", FT / "cost_table.csv"])

# ---------------------------------------------------------------- 일부러 깨뜨리기
def cmd_breakit():
    out = {"a_fake_budget": {}, "e_injected_tail": {}}
    D, Ls = _old("g38f")
    CT = json.loads((ROOT / "results/cost_total.json").read_text(encoding="utf-8"))
    for L in Ls:
        c2 = [r for r in CT["rows"] if r["cond"] == "C2_llm_all" and r["engine"] == L.e and r["noise"] == L.n_ and r["llm"] == "g38f"][0]["gemini_usd"]
        c0 = float(L.ed["C0"].sum() / L.nref.sum()); c2c = float(L.ed["C2"].sum() / L.nref.sum())
        rows = {}
        for tag, b in (("zero", 0.0), ("half_C2", 0.5 * c2), ("C2", c2), ("twice_C2", 2 * c2)):
            B, e = costmatched(L, b, c2)
            rows[tag] = {"budget": b, "B_cm": B, "E_cer": float(e.sum() / L.nref.sum())}
        ok = (abs(rows["zero"]["E_cer"] - c0) < 1e-12 and abs(rows["C2"]["E_cer"] - c2c) < 1e-12
              and abs(rows["twice_C2"]["E_cer"] - c2c) < 1e-12 and abs(rows["half_C2"]["E_cer"] - (c0 + c2c) / 2) < 1e-12)
        out["a_fake_budget"][L.name] = dict(rows, cer_C0=c0, cer_C2=c2c, pass_=bool(ok))
    base = cmd_e(inject={"layer": "wl3t_clean", "llm": "g38f", "N": 0})
    N = 20
    inj = {"layer": "wl3t_clean", "llm": "g38f", "N": N}
    hit = cmd_e(inject=inj)
    b0 = base["by_llm"]["g38f"]["layers"]["wl3t_clean"]["C2_AM1"]
    b1 = hit["by_llm"]["g38f"]["layers"]["wl3t_clean"]["C2_AM1"]
    # 기대값: 심은 발화 중 C2 출력의 TH-tail < 4 인 것(= C2 가 «지운» 것)의 추가 편집 합
    _, Ls2 = _old("g38f")
    Lw = [L for L in Ls2 if L.name == "wl3t_clean"][0]
    pos = {i: j for j, i in enumerate(Lw.ids)}
    exp = 0.0
    kept = []
    for i, add in inj["added"].items():
        j = pos[i]
        if _tail(Lw.out["C2"][j].replace(" ", ""), Lw.ref[j].replace(" ", "")) < 4:
            exp += add
        else:
            kept.append(i)
    d_tail = b1["tail_deletion"] - b0["tail_deletion"]
    out["e_injected_tail"] = {"layer": "wl3t_clean", "llm": "g38f", "N": N, "ids": inj.get("ids"),
                              "before": b0, "after": b1, "delta_tail_deletion_edits": d_tail,
                              "expected_delta_edits": exp, "injected_but_C2_tail_ge4": kept,
                              "delta_n_target": b1["n_target"] - b0["n_target"],
                              "delta_n_tail_deleted": b1["n_target_tail_deleted"] - b0["n_target_tail_deleted"],
                              "delta_G": b1["G_edits"] - b0["G_edits"],
                              "pass_": bool(abs(d_tail - exp) < 1e-9 and b1["n_target"] - b0["n_target"] == N
                                            and abs((b1["G_edits"] - b0["G_edits"]) - sum(inj["added"].values())) < 1e-9)}
    # TH-tail 이 놓치는 꼬리 유형 찾기(dev): 상투구로 끝나거나 AM-1 대상인데 L < 4 인 발화
    man = {}
    for l in open(ROOT / "data/manifest.jsonl", encoding="utf-8"):
        x = json.loads(l)
        man[x["id"]] = x
    sys.path.insert(0, str(ROOT / "src"))
    from textnorm import normalize  # noqa: E402
    sys.path.insert(0, str(ROOT / "scripts/v2"))
    import v7_decode_select as VS  # noqa: E402
    miss = {}
    for src_name, path_fn in (("B_t0", lambda L: ROOT / "stt" / L.split("_")[0] / L.split("_")[1] / "hyp.jsonl"),
                              ("D1", lambda L: ROOT / "results/v2/decode_baseline/dev/D1" / L / "hyp.jsonl")):
        for Ln in ("wl3_clean", "wl3_noisy", "wl3t_clean", "wl3t_noisy"):
            for l in open(path_fn(Ln), encoding="utf-8"):
                r = json.loads(l)
                if man[r["id"]]["split"] != "dev":
                    continue
                h = normalize(r["hyp"]).replace(" ", "")
                rr = normalize(man[r["id"]]["ref"]).replace(" ", "")
                Lx = VS.tail_excess(h, rr)
                ph = any(h.endswith(p) and not rr.endswith(p) for p in VS.PHRASES)
                a1 = VS.am1(r.get("segments") or [])
                if (ph or a1) and Lx < 4:
                    kind = "phrase" if ph else "am1_only"
                    lst = miss.setdefault("%s/%s/%s" % (src_name, Ln, kind), [])
                    lst.append({"id": r["id"], "L": Lx, "len_ratio_hyp_ref": round(len(h) / max(1, len(rr)), 3),
                                "hyp_tail": h[-12:], "ref_tail_len": len(rr)})
    out["th_tail_misses_dev"] = {"how": "dev 4층 B_t0·D1 에서 TH-phrase 가 참이거나 AM-1 대상인데 TH-tail L < 4 인 발화를 모두 셌다",
                                 "counts": {k: len(v) for k, v in miss.items()}, "examples": {k: v[:3] for k, v in miss.items()}}
    return out


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    {"f": cmd_f, "jkl": cmd_jkl, "b": cmd_b, "d": cmd_d, "e1": cmd_e1, "a": cmd_a, "c": cmd_c, "e": cmd_e,
     "g": cmd_g, "h": cmd_h, "i": cmd_i, "rq34": cmd_rq34, "breakit": lambda: save_json("v7_breakit", cmd_breakit(), "post_hoc", defined_after_test_seen=True)}.get(
        cmd, lambda: sys.exit("usage: v7_stats.py f|jkl|b|d|e1|a|c|e|breakit"))()
