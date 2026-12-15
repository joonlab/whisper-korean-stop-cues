#!/usr/bin/env python3
"""V6 학습 뒤 3단계 (turn 126): results/v2/finetune/cost_table.csv + cost_table.README.md — prereg/v2_phase4.md §7, amend_4 §2.3, D-V5-9.

행 = 조건 × 크기(zeroshot 은 0h 한 행). 실행 수는 제외(dev_check excluded)를 뺀 포함 실행만 센다(제외된 실행 시간은 따로 열).
열(정의는 README 에 같은 문장으로 적는다 — 원고 방법 절이 그대로 인용)
  condition, size, n_runs, train_hours        학습 자료 오디오 시간(h, 부분집합 실측)
  gpu_hours                                    포함 실행의 학습 MPS 벽시계 평균(h/실행) = train_summary.gpu_hours(성공한 시도 guard elapsed:
                                               학습 + dev 평가 + 체크포인트 저장). 시작 대기·잠금 대기는 넣지 않는다(D-V5-19)
  gpu_hours_sum, gpu_hours_sd, gpu_hours_excluded_runs, gpu_hours_killed_attempts
  usd                                          현금 비용 = 0(로컬 MPS, §7)
  usd_cloud_equiv                              gpu_hours × $5.06879789/h(Google Cloud a2-ultragpu-1g 온디맨드 표 값, 가격 표에 지역 표기 없음 —
                                               ref/pricing.md, amend_4 §2.3). MPS 1 h 를 A100 1 h 로 본 상한 참고값, 환산 계수 가정 없음
  added_params                                 학습 때 더한 파라미터(aux·aux_shuf 헤드 3,076, f0 어댑터 2,304)
  added_params_inference                       추론 때 남는 파라미터(aux 헤드는 떼므로 0, f0 2,304)
  rtf, rtf_excl_f0, rtf_incl_f0                추론 실시간 계수(dev 426 디코딩 ÷ 오디오 시간). rtf = F0 포함판(f0 만 다름)
  prep_cpu_sec_mfa, prep_cpu_sec_f0            준비 비용(CPU 초). aux 계열: 그 크기 라벨을 만든 MFA 정렬 CPU 시간(1h = 1h 정렬 실측,
                                               10h = full 정렬 실측 × 10h/full 오디오 비 — 10h 라벨은 full 정렬에서 잘랐다). f0: F0 추출 RTF × 학습 오디오
  extra_gpu_hours_vs_std                       지식 주입 추가 비용 주 정의의 GPU 부분 = 이 조건 gpu_hours − 같은 크기 std gpu_hours
  wired_peak_gb_max
시험: --runs-dir <시험 폴더>/runs --out <v6_post_test 아래>
usage: /usr/bin/python3 <ROOT>/scripts/v2/rq4_cost_table.py
"""
import argparse, csv, glob, json, os, statistics, subprocess, sys, time

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
P5 = os.path.join(ROOT, "results", "v2", "phase5_pilot")
PRICE = 5.06879789
ADDED = {"zeroshot": (0, 0), "std": (0, 0), "aux": (3076, 0), "aux_shuf": (3076, 0), "f0": (2304, 2304)}
COND = ("zeroshot", "std", "aux", "f0", "aux_shuf")
README = """# cost_table.csv 열 정의 (prereg/v2_phase4.md §7, amend_4 §2.3)

- 한 행 = 조건 × 학습 크기. zeroshot 은 학습이 없어 0h 한 행.
- `n_runs`: 제외 규칙(§4)을 통과한 실행 수. 제외된 실행의 GPU 시간은 `gpu_hours_excluded_runs` 에 따로 적는다.
- `train_hours`: 학습 부분집합 오디오 시간(h).
- `gpu_hours`: 포함 실행 하나당 학습 MPS 벽시계 평균(h). 성공한 시도의 가드 기록 시간이며 학습·dev 평가·체크포인트 저장을 포함한다. 시작 대기와 잠금 대기는 넣지 않는다. 가드가 죽인 시도의 시간은 `gpu_hours_killed_attempts`.
- `usd`: 현금 비용. 로컬 Apple MPS 라 0 이다.
- `usd_cloud_equiv`: 비교용 클라우드 환산 달러 = `gpu_hours` × $5.06879789/h. 단가는 Google Cloud 가격 페이지 GPU 머신 표의 a2-ultragpu-1g(A100 80GB 1장) 온디맨드 값이고, 그 표에는 지역 표기가 없다(ref/pricing.md). MPS 1시간을 A100 1시간으로 셈한 상한 참고값이다. 두 장치의 속도 환산은 하지 않았다.
- `added_params`: 학습 때 더한 파라미터 수. `added_params_inference`: 추론에 남는 수(aux 보조 헤드는 추론에서 떼므로 0).
- `rtf_excl_f0`·`rtf_incl_f0`: dev 426발화 탐욕 디코딩 시간 ÷ 오디오 시간. f0 조건만 F0 추출 시간을 더한 판이 다르다. `rtf` 는 포함판.
- `prep_cpu_sec_mfa`: aux·aux_shuf 라벨용 MFA 정렬 CPU 초(1h 는 1h 정렬 실측, 10h 는 full 정렬 실측을 오디오 시간 비로 나눈 값). `prep_cpu_sec_f0`: f0 조건 F0 추출 CPU 초(학습 풀 실측 RTF × 학습 오디오).
- `extra_gpu_hours_vs_std`: 지식 주입 추가 비용 주 정의(§7)의 GPU 부분 = 이 조건 `gpu_hours` − 같은 크기 std `gpu_hours`. 주 정의 전체는 여기에 준비 비용(MFA 포함)을 더한 것이다.
"""


def jl(p, d=None):
    try:
        return json.load(open(p, encoding="utf-8"))
    except FileNotFoundError:
        return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs-dir", default="results/v2/finetune/runs")
    ap.add_argument("--out", default="results/v2/finetune/cost_table.csv")
    a = ap.parse_args()
    runs_dir = os.path.join(ROOT, a.runs_dir)
    out = os.path.join(ROOT, a.out)
    if os.path.realpath(runs_dir) != os.path.realpath(os.path.join(ROOT, "results", "v2", "finetune", "runs")):
        if not os.path.realpath(out).startswith(os.path.realpath(os.path.join(P5, "v6_post_test")) + os.sep):
            sys.exit("시험 실행 폴더를 쓰면 출력은 v6_post_test 아래만")
    inf = jl(os.path.join(P5, "inference_cost.json"))["rtf"]
    f0c = jl(os.path.join(P5, "f0_cost.json"))["train_pool"]
    mfa1 = jl(os.path.join(P5, "aux_labels_1h", "align_cost.json"))
    mfaf = jl(os.path.join(P5, "aux_labels_full", "align_cost.json"))
    groups = {}
    for d in sorted(glob.glob(os.path.join(runs_dir, "*"))):
        dc, ts, cf = (jl(os.path.join(d, f)) for f in ("dev_check.json", "train_summary.json", "config_used.json"))
        if not (dc and ts and cf):
            continue
        g = groups.setdefault((cf["condition"], cf["size"]), dict(inc=[], exc=[], killed=0.0, th=cf.get("train_hours"), wired=[]))
        (g["exc"] if dc["excluded"] else g["inc"]).append(ts["gpu_hours"])
        g["killed"] += ts.get("gpu_hours_killed_attempts") or 0.0
        if ts.get("wired_peak_gb") is not None:
            g["wired"].append(ts["wired_peak_gb"])
    rows = [dict(condition="zeroshot", size="0h", n_runs=0, train_hours=0, gpu_hours=0, gpu_hours_sum=0, gpu_hours_sd="", gpu_hours_excluded_runs=0,
                 gpu_hours_killed_attempts=0, usd=0, usd_cloud_equiv=0, added_params=0, added_params_inference=0, rtf=inf["std_rtf"],
                 rtf_excl_f0=inf["std_rtf"], rtf_incl_f0=inf["std_rtf"], prep_cpu_sec_mfa=0, prep_cpu_sec_f0=0, extra_gpu_hours_vs_std="",
                 wired_peak_gb_max="")]
    std_gpu = {}
    for (c, sz), g in sorted(groups.items(), key=lambda kv: (kv[0][1], COND.index(kv[0][0]))):
        mean = statistics.mean(g["inc"]) if g["inc"] else None
        if c == "std":
            std_gpu[sz] = mean
    for (c, sz), g in sorted(groups.items(), key=lambda kv: (kv[0][1], COND.index(kv[0][0]))):
        mean = statistics.mean(g["inc"]) if g["inc"] else None
        th = g["th"] or 0
        mfa = 0.0
        if c in ("aux", "aux_shuf"):
            mfa = mfa1["mfa_cpu_sec"] if sz == "1h" else mfaf["mfa_cpu_sec"] * th / mfaf["audio_hours"]
        f0p = f0c["rtf"] * th * 3600 if c == "f0" else 0.0
        rtf_ex = inf["f0_rtf_excl_extract"] if c == "f0" else inf["std_rtf"]
        rtf_in = inf["f0_rtf_incl_extract"] if c == "f0" else inf["std_rtf"]
        rows.append(dict(condition=c, size=sz, n_runs=len(g["inc"]), train_hours=th, gpu_hours=None if mean is None else round(mean, 4),
                         gpu_hours_sum=round(sum(g["inc"]), 4), gpu_hours_sd=round(statistics.stdev(g["inc"]), 4) if len(g["inc"]) > 1 else "",
                         gpu_hours_excluded_runs=round(sum(g["exc"]), 4), gpu_hours_killed_attempts=round(g["killed"], 4), usd=0,
                         usd_cloud_equiv=None if mean is None else round(mean * PRICE, 2), added_params=ADDED[c][0], added_params_inference=ADDED[c][1],
                         rtf=rtf_in, rtf_excl_f0=rtf_ex, rtf_incl_f0=rtf_in, prep_cpu_sec_mfa=round(mfa, 1), prep_cpu_sec_f0=round(f0p, 1),
                         extra_gpu_hours_vs_std="" if (mean is None or std_gpu.get(sz) is None) else round(mean - std_gpu[sz], 4),
                         wired_peak_gb_max=max(g["wired"]) if g["wired"] else ""))
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    open(out.replace(".csv", ".README.md"), "w", encoding="utf-8").write(
        README + f"\n생성: `/usr/bin/python3 scripts/v2/rq4_cost_table.py {' '.join(sys.argv[1:])}` · git "
        + subprocess.run(["git", "-C", ROOT, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip() + f" · {time.strftime('%F %T')}\n")
    print(os.path.relpath(out, ROOT), len(rows), "행")
    return 0


if __name__ == "__main__":
    sys.exit(main())
