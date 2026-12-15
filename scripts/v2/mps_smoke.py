#!/usr/bin/env python3
"""V0 MPS 연기 시험 (turn 098, 계획서 reports/phase0_plan.md §4). 미세조정이 아니다.

whisper-small(HF PyTorch) 을 mps 에 올리고 Zeroth dev 발화 2개(10초로 자르거나 채움)로
순전파 3스텝(no_grad) + 순전파·역전파·AdamW 갱신 3스텝을 돈다.
폴백은 꺼진 상태(mps_run.sh 가 PYTORCH_ENABLE_MPS_FALLBACK 을 unset)라 미지원 op 는 즉시 예외 → 그대로 실패로 기록.
정답 텍스트는 학습 레이블(teacher forcing)로만 쓰고 출력·로그에 싣지 않는다.

반드시 tools/mps_guard/mps_run.sh 안에서 실행:
  bash tools/mps_guard/mps_run.sh results/v2/phase0/guard_mps_smoke.json -- .venv/bin/python scripts/v2/mps_smoke.py [--batch 2]
출력: results/v2/phase0/mps_smoke.json (또는 --out)
"""
import argparse
import json
import math
import os
import subprocess
import sys
import time
import traceback

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
MODEL = "openai/whisper-small"
REVISION = "973afd24965f72e36ca33b3055d56a652f456b4d"


def git_commit():
    r = subprocess.run(["git", "-C", ROOT, "rev-parse", "HEAD"], capture_output=True, text=True)
    d = subprocess.run(["git", "-C", ROOT, "status", "--porcelain", "--", "scripts/v2/mps_smoke.py"],
                       capture_output=True, text=True)
    return r.stdout.strip() + ("-dirty" if d.stdout.strip() else "")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--seconds", type=float, default=10.0)
    ap.add_argument("--fwd-steps", type=int, default=3)
    ap.add_argument("--bwd-steps", type=int, default=3)
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "v2", "phase0", "mps_smoke.json"))
    a = ap.parse_args()
    res = dict(model=MODEL, revision=REVISION, device="mps", batch=a.batch, audio_seconds=a.seconds,
               env=dict(PYTORCH_MPS_HIGH_WATERMARK_RATIO=os.environ.get("PYTORCH_MPS_HIGH_WATERMARK_RATIO"),
                        PYTORCH_MPS_LOW_WATERMARK_RATIO=os.environ.get("PYTORCH_MPS_LOW_WATERMARK_RATIO"),
                        PYTORCH_ENABLE_MPS_FALLBACK=os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK")),
               command="bash tools/mps_guard/mps_run.sh results/v2/phase0/guard_mps_smoke.json -- "
                       ".venv/bin/python scripts/v2/mps_smoke.py " + " ".join(sys.argv[1:]),
               git_commit=git_commit(), fwd=[], bwd=[], status="started", error=None)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    stage = "import"
    try:
        import numpy as np
        import soundfile as sf
        import torch
        from transformers import WhisperForConditionalGeneration, WhisperProcessor

        res["torch"] = torch.__version__
        res["mps_available"] = torch.backends.mps.is_available()
        dev = torch.device("mps")
        stage = "load_data"
        man = [json.loads(l) for l in open(os.path.join(ROOT, "data", "manifest.jsonl"), encoding="utf-8")]
        items = [d for d in man if d["dataset"] == "zeroth" and d["split"] == "dev"][: a.batch]
        res["utt_ids"] = [d["id"] for d in items]
        n = int(16000 * a.seconds)
        wavs = []
        for d in items:
            x, sr = sf.read(os.path.join(ROOT, d["audio"]), dtype="float32")
            assert sr == 16000
            x = x[:n] if len(x) >= n else np.pad(x, (0, n - len(x)))
            wavs.append(x)
        stage = "load_model"
        proc = WhisperProcessor.from_pretrained(MODEL, revision=REVISION)
        model = WhisperForConditionalGeneration.from_pretrained(MODEL, revision=REVISION).to(dev)
        res["n_params"] = sum(p.numel() for p in model.parameters())
        feats = proc.feature_extractor(wavs, sampling_rate=16000, return_tensors="pt").input_features.to(dev)
        proc.tokenizer.set_prefix_tokens(language="korean", task="transcribe")
        lab = proc.tokenizer([d["ref"] for d in items], return_tensors="pt", padding=True)
        labels = lab.input_ids.masked_fill(lab.attention_mask.eq(0), -100).to(dev)
        res["label_len"] = int(labels.shape[1])

        def sync():
            torch.mps.synchronize()

        def mem():
            return dict(alloc_gb=round(torch.mps.current_allocated_memory() / 2**30, 3),
                        driver_gb=round(torch.mps.driver_allocated_memory() / 2**30, 3))

        stage = "forward"
        model.eval()
        for i in range(a.fwd_steps):
            t0 = time.time()
            with torch.no_grad():
                out = model(input_features=feats, labels=labels)
            sync()
            res["fwd"].append(dict(step=i, sec=round(time.time() - t0, 3), loss=float(out.loss), **mem()))
        stage = "backward"
        model.train()
        opt = torch.optim.AdamW(model.parameters(), lr=1e-5)
        for i in range(a.bwd_steps):
            t0 = time.time()
            out = model(input_features=feats, labels=labels)
            out.loss.backward()
            opt.step()
            opt.zero_grad(set_to_none=True)
            sync()
            res["bwd"].append(dict(step=i, sec=round(time.time() - t0, 3), loss=float(out.loss), **mem()))
        losses = [s["loss"] for s in res["fwd"] + res["bwd"]]
        res["loss_finite"] = all(math.isfinite(x) for x in losses)
        # 첫 스텝은 커널 컴파일·워밍업을 포함하므로 sec_per_step 은 2번째 이후 평균
        f = [s["sec"] for s in res["fwd"][1:]] or [s["sec"] for s in res["fwd"]]
        b = [s["sec"] for s in res["bwd"][1:]] or [s["sec"] for s in res["bwd"]]
        res["sec_per_step"] = dict(forward=round(sum(f) / len(f), 3), train=round(sum(b) / len(b), 3),
                                   note="첫 스텝 제외 평균(워밍업)")
        res["backward_ok"] = True
        res["unsupported_op"] = None
        res["status"] = "ok" if res["loss_finite"] else "nonfinite_loss"
    except Exception as e:  # noqa
        tb = traceback.format_exc()
        res["status"] = "failed"
        res["error"] = dict(stage=stage, type=type(e).__name__, message=str(e)[:2000], traceback_tail=tb[-3000:])
        msg = str(e)
        res["unsupported_op"] = msg[:300] if ("not currently implemented for the MPS" in msg or "MPS" in msg) else None
        res["backward_ok"] = False
    json.dump(res, open(a.out, "w"), ensure_ascii=False, indent=1)
    print(json.dumps({k: res[k] for k in ("status", "sec_per_step", "loss_finite", "unsupported_op") if k in res},
                     ensure_ascii=False))
    sys.exit(0 if res["status"] == "ok" else 1)


if __name__ == "__main__":
    main()
