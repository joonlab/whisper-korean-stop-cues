#!/usr/bin/env python3
"""final_derived.py — 건휘 최종본(12-15) 원고의 새 숫자 중 인용값과 그 계산값을 results/v2/stats/final_derived.json 에 쓴다.
원자료는 읽기만 한다. 새 추정은 없다.

usage: /usr/bin/python3 scripts/v2/final_derived.py
근거: 60_건휘수정본/20261215/GH_final_20261215/CLAUDE_CODE_FINAL.md §3.1

값                         출처
cited.*                    Radford et al. 2023 arXiv v1 본문·표 2·부록 E 그림(research/lit/api_cache/e2_public/whisper_2212.04356.txt),
                           Yoon et al. 2026 초록(paper/refs_verified.csv). 원문에서 확인한 값을 그대로 적는다.
whisper_ko_share           results/v2/stats/v9_review_values.json cited.whisper_korean_asr_hours / cited.whisper_total_hours
whisper_en_asr_share       cited.whisper_en_asr_hours / cited.whisper_total_hours (원고 «about two thirds» 확인용)
aux_shared_lr_*            results/v2/phase5_pilot/lambda_search.json runs["0.1"](λ=0.1, 공통 lr 3e-6, aux 1h 시드 0)의 aux_learning.at_chosen
                           — 지시서 §5.3(c) «hardly learned / hardly changed at the shared learning rate» 의 진단값
"""
import hashlib
import json
import os
import subprocess

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
OUT = os.path.join(ROOT, "results/v2/stats/final_derived.json")
TXT = os.path.join(ROOT, "research/lit/api_cache/e2_public/whisper_2212.04356.txt")


def main():
    v9 = json.load(open(os.path.join(ROOT, "results/v2/stats/v9_review_values.json"), encoding="utf-8"))
    ko = v9["cited"]["whisper_korean_asr_hours"]
    # 인용값이 원문 텍스트에 실제로 있는지 확인한다(손으로 옮긴 값의 오타 방지).
    # 원문 텍스트는 저작물이라 git 에서 빠져 있다(.gitignore). 없으면 대조를 건너뛰고 그 사실을 적는다.
    text_checked = os.path.exists(TXT)
    if text_checked:
        txt = open(TXT, encoding="utf-8").read()
        for s in ("680,000 hours of audio", "438,218 hours", "7993", "13.8", "17.6", "16.9", "2.7"):
            assert s in txt, s
    else:
        print("원문 텍스트 없음(git 제외 파일): 인용값 대조 건너뜀")
    total = 680000
    en = 438218
    git = subprocess.run(["git", "-C", ROOT, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    sha = lambda rel: hashlib.sha256(open(os.path.join(ROOT, rel), "rb").read()).hexdigest()
    lam = json.load(open(os.path.join(ROOT, "results/v2/phase5_pilot/lambda_search.json"), encoding="utf-8"))
    assert lam["selected_lambda"] == "0.1" and float(lam["std_reference"]["lr"]) == 3e-06
    sel = lam["runs"]["0.1"]
    ac = sel["aux_learning"]["at_chosen"]
    assert sel["chosen_step"] == 50 and sel["curve"][0]["step"] == 50 and abs(sel["curve"][0]["aux_ce"] - ac["ce"]) < 1e-9
    out = {
        "command": "/usr/bin/python3 scripts/v2/final_derived.py",
        "git_commit": git,
        "analysis_status": "desc",
        "created_by": "scripts/v2/final_derived.py",
        "note": "건휘 최종본(12-15) 새 숫자: 인용값과 그 비율. 원자료 읽기만, 새 추정 없음.",
        "inputs_sha256": {r: sha(r) for r in ("results/v2/stats/v9_review_values.json", "results/v2/phase5_pilot/lambda_search.json")},
        "cited_checked_against_source_text": {"file": "research/lit/api_cache/e2_public/whisper_2212.04356.txt (git-ignored)",
                                              "checked": text_checked},
        "cited": {
            "whisper_total_hours": total,
            "whisper_en_asr_hours": en,
            "whisper_large_v2_wer_switchboard": 13.8,
            "whisper_large_v2_wer_callhome": 17.6,
            "whisper_large_v2_wer_ami_ihm": 16.9,
            "whisper_large_v2_wer_librispeech_clean": 2.7,
            "yoon2026_phon_motivated_lo_pct": 23,
            "yoon2026_phon_motivated_hi_pct": 41,
            "source": "Radford et al. 2023 (radford2023robust) arXiv v1: Sec.1 'Of those 680,000 hours of audio', App. E figure "
                      "'65% English Speech Recognition (438,218 hours)', Table 2 (Whisper Large V2 WER after normalizer); "
                      "Yoon et al. 2026 abstract (23%-41%). Checked 2026-12-15 (CLAUDE_CODE_FINAL.md §3.1-3.2).",
        },
        "whisper_ko_share": {"value": ko / total, "op": "v9_review_values.cited.whisper_korean_asr_hours / cited.whisper_total_hours",
                             "inputs": [ko, total]},
        "aux_shared_lr_ce": {"value": ac["ce"], "op": "lambda_search.json runs['0.1'] aux_learning.at_chosen.ce (lambda 0.1, shared lr 3e-6, aux 1h seed 0, chosen step 50; dev aux_eval frames)",
                             "chosen_step": sel["chosen_step"]},
        "aux_shared_lr_prior": {"value": ac["prior_entropy_ce"], "op": "lambda_search.json runs['0.1'] aux_learning.at_chosen.prior_entropy_ce (class-prior entropy, same frames)"},
        "whisper_en_asr_share": {"value": en / total, "op": "cited.whisper_en_asr_hours / cited.whisper_total_hours",
                                 "inputs": [en, total]},
    }
    json.dump(out, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"ko share {100*ko/total:.3f}% · en ASR share {100*en/total:.2f}% → {os.path.relpath(OUT, ROOT)}")


if __name__ == "__main__":
    main()
