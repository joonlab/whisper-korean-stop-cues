#!/usr/bin/env python3
"""v9_review_values.py — V9 1라운드 수정(turn 154)에 필요한 값 중, 기존 JSON 키로 바로 따라갈 수 없는 것만 모은다.

새 추정은 없다. 모두 기존 결과 파일·인용 원문·가격 기록의 재표현(desc)이며, 원천에서 다시 계산해 assert 로 묶는다.
출력: results/v2/stats/v9_review_values.json (command·git_commit·analysis_status 키 포함)
usage: .venv/bin/python scripts/v2/v9_review_values.py
"""
import csv, json, os, re, statistics, subprocess, sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
OUT = os.path.join(ROOT, "results/v2/stats/v9_review_values.json")


def P(rel):
    return os.path.join(ROOT, rel)


def git(*a):
    return subprocess.run(["git", "-C", ROOT] + list(a), capture_output=True, text=True).stdout.strip()


out = {
    "command": ".venv/bin/python scripts/v2/v9_review_values.py",
    "git_commit": git("rev-parse", "HEAD"),
    "analysis_status": "desc",
    "note": "turn 154 V9 수정용 재표현. 새 추정 없음. 각 값의 원천은 source 키에 있다.",
}

# 1. 인용값: Whisper 원 학습 자료의 한국어 음성 인식 시간 (Radford et al. 2023, arXiv v1 p.27 Fig. 11; 장부 MANUAL 확인)
led = {r["key"]: r for r in csv.DictReader(open(P("paper/refs_verified.csv"), encoding="utf-8"))}
manual = open(P("scripts/v2/v8_refs_build.py"), encoding="utf-8").read()
assert "7,993 checked visually" in manual and led["radford2023robust"]["status"] == "verified"
out["cited"] = {"whisper_korean_asr_hours": 7993,
                "source": "Radford et al. 2023 (radford2023robust), arXiv v1 p.27 Figure 11; checked visually (scripts/v2/v8_refs_build.py MANUAL); D-V8-15"}

# 2. A100 시간당 단가 (ref/pricing.md, D-V5-9) 와 rq4 비용표의 환산값 대조
pr = open(P("ref/pricing.md"), encoding="utf-8").read()
m = re.search(r"\*\*\$([0-9.]+)/h\*\*", pr)
price = float(m.group(1))
assert abs(price - 5.06879789) < 1e-9
rq4 = json.load(open(P("results/v2/stats/rq4_summary.json"), encoding="utf-8"))
std10 = [r for r in rq4["cost_table"] if r["condition"] == "std" and r["size"] == "10h"][0]
assert abs(float(std10["gpu_hours"]) * price - float(std10["usd_cloud_equiv"])) < 0.01, std10
out["a100_price"] = {"usd_per_hour": price, "machine": "a2-ultragpu-1g (NVIDIA A100 80GB x1), on-demand",
                     "checked": "2026-11-27, Google Cloud accelerator-optimized pricing page; region not shown on the table",
                     "source": "ref/pricing.md (D-V5-9)"}

# 3. T-24: zero-shot whisper-small 과 모든 미세조정 조건의 계열 혼동 기회당 비율(두 층 합)
dr = rq4["descriptive_rates"]
zs = dr["zeroshot|0h|clean+noisy|s"]["rate"]
ft = {k: v["rate"] for k, v in dr.items() if k.endswith("|clean+noisy|s") and not k.startswith("zeroshot")}
assert len(ft) == 8, ft
assert all(v > zs for v in ft.values()), (zs, ft)
lo_key = min(ft, key=ft.get)
out["t24_series_rate"] = {"zeroshot_pooled": zs, "finetuned_min_pooled": ft[lo_key], "finetuned_min_condition": lo_key,
                          "n_finetuned_conditions": len(ft), "all_finetuned_higher": True,
                          "source": "results/v2/stats/rq4_summary.json descriptive_rates (*|clean+noisy|s)"}

# 4. P-9: 어중 fortis·lenis 의 onset F0(화자 z), dev+train, 제외 규칙 통과 토큰 (그림 8c 와 같은 포함 규칙)
rows = list(csv.DictReader(open(P("results/v2/phase2/cachefix_ext/tokens.csv"), encoding="utf-8")))
def f0z(cat, pos):
    v = [float(r["f0_onset_st_z"]) for r in rows if r["exclude_reason"] == "" and r["category"] == cat
         and r["position"] == pos and r["f0_onset_st_z"] not in ("", None)]
    return statistics.mean(v), len(v)
mf, nf = f0z("fortis", "medial")
ml, nl = f0z("lenis", "medial")
pos_counts = {}
for r in rows:
    if r["exclude_reason"] == "":
        pos_counts[r["position"]] = pos_counts.get(r["position"], 0) + 1
out["p9_medial_f0"] = {"fortis_mean_z": round(mf, 4), "fortis_n": nf, "lenis_mean_z": round(ml, 4), "lenis_n": nl,
                       "included_tokens_by_position": pos_counts,
                       "source": "results/v2/phase2/cachefix_ext/tokens.csv (exclude_reason empty; f0_onset_st_z)"}

# 5. P-3: 자유 전사에서 25 ms 단계 칸의 «other» 비율 (세 모델 × F0 5칸)
fd = json.load(open(P("results/v2/stats/rq3_free_decode.json"), encoding="utf-8"))
o25 = [c["other_rate"] for m_ in fd["models"].values() for c in m_["cells_vot_by_f0"] if c["vot_ms"] == 25.0]
oth = [c["other_rate"] for m_ in fd["models"].values() for c in m_["cells_vot_by_f0"] if c["vot_ms"] != 25.0]
assert len(o25) == 15
out["p3_free_other_25ms"] = {"min": min(o25), "max": max(o25), "max_other_steps": max(oth), "n_cells": len(o25),
                             "source": "results/v2/stats/rq3_free_decode.json models.*.cells_vot_by_f0 (vot_ms == 25)"}

# 6. 사후 분석 계획 커밋(caea4a2)의 날짜 — 부록 표용
pc = json.load(open(P("results/v2/stats/v9_posthoc_rq3.json"), encoding="utf-8"))["plan_commit"]
assert git("log", "--format=%h", "--", "reports/v9_posthoc_plan.md").splitlines()[-1].startswith(pc[:7])
out["posthoc_v9_plan"] = {"commit": pc, "date": git("show", "-s", "--format=%cs", pc), "file": "reports/v9_posthoc_plan.md"}

json.dump(out, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print(json.dumps(out, ensure_ascii=False, indent=1))
