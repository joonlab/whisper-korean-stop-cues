#!/usr/bin/env python3
"""V5 연기 측정 (turn 119). 하이퍼파라미터 탐색이 아니다. whisper-small std 1h, 짧은 스텝만.

재는 것:
  - 학습 스텝 시간(sec/step, 첫 3스텝 워밍업 제외), 그중 CPU 특징 추출 시간과 MPS 계산 시간을 나눠서
  - 같은 고정 배치(학습 1h 의 앞 8발화)의 손실: 학습 전·후 → «손실이 내려가나»
  - MPS 메모리(torch current/driver), recommended_max_memory
  - 미지원 op(폴백 꺼짐 → 예외로 드러남)
  - --f0-check: 0 초기화 F0 어댑터(선형 2→d_model, 인코더 첫 층 입력에 더함)를 단 모델의 첫 손실이
    std 와 비트 단위로 같은지(같은 배치·같은 가중치). F0 는 parselmouth ac(10 ms)로 실제로 뽑고 시간을 잰다.
  - --dev-eval N: dev(clean) N발화 탐욕 디코딩 시간(beam 1, ko, transcribe, 타임스탬프 없음) · dev CER(textnorm)
  - --save-ckpt: state_dict 저장 시간(스크래치 경로, 커밋하지 않는다)
  - --precision fp32|fp16|bf16: autocast 시험(fp32 가 기본)
정답 텍스트는 teacher forcing 라벨과 dev CER 채점에만 쓰고 출력·로그에 싣지 않는다. test 는 읽지 않는다.

반드시 mps_run.sh 안에서:
  bash tools/mps_guard/mps_run.sh results/v2/phase5_pilot/guard_smoke_b8.json -- \
    .venv/bin/python scripts/v2/rq4_smoke.py --batch 8 --steps 40 --out results/v2/phase5_pilot/smoke_b8.json
"""
import argparse, glob, io, json, math, os, random, subprocess, sys, time, traceback

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "src"))
MODEL = "openai/whisper-small"
REVISION = "973afd24965f72e36ca33b3055d56a652f456b4d"


def git_commit():
    r = subprocess.run(["git", "-C", ROOT, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    d = subprocess.run(["git", "-C", ROOT, "status", "--porcelain", "--", "scripts/v2/rq4_smoke.py"],
                       capture_output=True, text=True).stdout.strip()
    return r + ("-dirty" if d else "")


def load_train(ids):
    import pyarrow.parquet as pq
    import soundfile as sf
    want, out = set(ids), {}
    for pf in sorted(glob.glob(os.path.join(ROOT, "data", "raw", "kresnik__zeroth_korean", "data", "train-*.parquet"))):
        for b in pq.ParquetFile(pf).iter_batches(batch_size=256, columns=["id", "audio", "text"]):
            for r in b.to_pylist():
                if r["id"] in want:
                    x, sr = sf.read(io.BytesIO(r["audio"]["bytes"]), dtype="float32")
                    if x.ndim > 1:
                        x = x.mean(axis=1)
                    assert sr == 16000
                    out[r["id"]] = (x, r["text"])
    return [out[i] for i in ids]


def f0_feats(x, n_frames=1500):
    """parselmouth ac F0 10 ms → 발화 안 z(유성 프레임) + 유성 여부 → 20 ms 로 평균 → 1500 프레임(30 s)으로 0 채움."""
    import numpy as np
    import parselmouth
    snd = parselmouth.Sound(x.astype("float64"), sampling_frequency=16000)
    p = snd.to_pitch_ac(time_step=0.01)
    f = p.selected_array["frequency"]
    v = (f > 0).astype("float32")
    z = np.zeros_like(f, dtype="float32")
    if v.sum() > 1:
        lf = np.log(f[v > 0])
        z[v > 0] = (lf - lf.mean()) / (lf.std() + 1e-6)
    m = len(f) // 2 * 2
    z2 = z[:m].reshape(-1, 2).mean(1)
    v2 = v[:m].reshape(-1, 2).mean(1)
    feat = np.zeros((n_frames, 2), dtype="float32")
    k = min(n_frames, len(z2))
    feat[:k, 0], feat[:k, 1] = z2[:k], v2[:k]
    return feat


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--steps", type=int, default=40)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--precision", default="fp32", choices=["fp32", "fp16", "bf16"])
    ap.add_argument("--grad-ckpt", action="store_true")
    ap.add_argument("--f0-check", action="store_true")
    ap.add_argument("--dev-eval", type=int, default=0)
    ap.add_argument("--dev-batch", type=int, default=16)
    ap.add_argument("--save-ckpt", default="")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = os.path.abspath(a.out)
    res = dict(model=MODEL, revision=REVISION, device="mps", condition="std", subset="1h", seed=0,
               batch=a.batch, steps_requested=a.steps, lr=a.lr, optimizer="AdamW(wd=0, 상수 lr, 워밍업 없음 — 연기 측정용)",
               precision=a.precision, grad_ckpt=a.grad_ckpt, input="30 s 패딩(WhisperFeatureExtractor 기본, 3000 프레임)",
               env={k: os.environ.get(k) for k in ("PYTORCH_MPS_HIGH_WATERMARK_RATIO", "PYTORCH_MPS_LOW_WATERMARK_RATIO",
                                                    "PYTORCH_ENABLE_MPS_FALLBACK")},
               command=" ".join(["bash tools/mps_guard/mps_run.sh <guard> -- .venv/bin/python scripts/v2/rq4_smoke.py"] + sys.argv[1:]),
               git_commit=git_commit(), started=time.strftime("%Y-%m-%dT%H:%M:%S"), steps=[], status="started", error=None)
    stage = "import"

    def dump():
        os.makedirs(os.path.dirname(out), exist_ok=True)
        json.dump(res, open(out, "w"), ensure_ascii=False, indent=1)

    try:
        import numpy as np
        import torch
        from transformers import WhisperForConditionalGeneration, WhisperProcessor
        from textnorm import normalize
        from src.eval.metrics import lev
        res["torch"] = torch.__version__
        import transformers
        res["transformers"] = transformers.__version__
        dev = torch.device("mps")
        res["mps_recommended_max_gb"] = round(torch.mps.recommended_max_memory() / 2**30, 2)
        torch.manual_seed(0)
        random.seed(0)

        stage = "load_data"
        t0 = time.time()
        ids = [l.strip() for l in open(os.path.join(ROOT, "results", "v2", "phase5_pilot", "subset_1h_ids.txt")) if l.strip()]
        data = load_train(ids)
        res["n_train_utts"] = len(data)
        res["load_data_sec"] = round(time.time() - t0, 1)
        proc = WhisperProcessor.from_pretrained(MODEL, revision=REVISION)
        tok = proc.tokenizer
        tok.set_prefix_tokens(language="korean", task="transcribe", predict_timestamps=False)

        def make_batch(items):
            t = time.time()
            feats = proc.feature_extractor([x for x, _ in items], sampling_rate=16000, return_tensors="pt").input_features
            lab = tok([y for _, y in items], return_tensors="pt", padding=True)
            labels = lab.input_ids.masked_fill(lab.attention_mask.eq(0), -100)
            if (labels[:, 0] == model.config.decoder_start_token_id).all():
                labels = labels[:, 1:]
            return feats, labels, time.time() - t

        stage = "load_model"
        model = WhisperForConditionalGeneration.from_pretrained(MODEL, revision=REVISION).to(dev)
        model.config.forced_decoder_ids = None
        res["n_params"] = sum(p.numel() for p in model.parameters())
        d_model = model.config.d_model
        res["added_params"] = dict(aux_head_linear_dmodel_to_4=d_model * 4 + 4, f0_adapter_linear_2_to_dmodel=2 * d_model + d_model)
        if a.grad_ckpt:
            model.gradient_checkpointing_enable()
            model.config.use_cache = False
        ac_dtype = {"fp16": torch.float16, "bf16": torch.bfloat16}.get(a.precision)

        def fwd(feats, labels):
            if ac_dtype is None:
                return model(input_features=feats, labels=labels)
            with torch.autocast(device_type="mps", dtype=ac_dtype):
                return model(input_features=feats, labels=labels)

        fixed = data[:8]
        ff, fl, _ = make_batch(fixed)
        ff, fl = ff.to(dev), fl.to(dev)

        stage = "fixed_loss_before"
        model.eval()
        with torch.no_grad():
            res["fixed_batch_loss_before"] = float(fwd(ff, fl).loss)

        if a.f0_check:
            stage = "f0_check"
            t = time.time()
            f0 = np.stack([f0_feats(x) for x, _ in fixed])
            res["f0_extract_sec_per_utt"] = round((time.time() - t) / len(fixed), 4)
            res["f0_extract_audio_sec"] = round(sum(len(x) for x, _ in fixed) / 16000, 2)
            adapter = torch.nn.Linear(2, d_model).to(dev)
            torch.nn.init.zeros_(adapter.weight)
            torch.nn.init.zeros_(adapter.bias)
            f0t_all = torch.from_numpy(f0).to(dev)
            cur = {"f0": f0t_all}

            def pre_hook(mod, args, kwargs):
                if args:
                    return (args[0] + adapter(cur["f0"]),) + tuple(args[1:]), kwargs
                kwargs = dict(kwargs)
                kwargs["hidden_states"] = kwargs["hidden_states"] + adapter(cur["f0"])
                return args, kwargs

            with torch.no_grad():
                l_std = model(input_features=ff, labels=fl).loss
                h = model.model.encoder.layers[0].register_forward_pre_hook(pre_hook, with_kwargs=True)
                l_f0 = model(input_features=ff, labels=fl).loss
                h.remove()
            res["f0_zero_init"] = dict(loss_std=float(l_std), loss_f0=float(l_f0), bitwise_equal=bool(torch.equal(l_std, l_f0)),
                                       hook="encoder.layers[0] forward_pre_hook: hidden(= conv 출력 + 위치 임베딩) + Linear(2→d)(F0)",
                                       note="둘 다 eval 모드·no_grad·같은 배치. dropout 0 이라 train 모드에서도 같아야 한다")
            # 어댑터에 기울기가 흐르는지(한 번 역전파, 모델은 갱신하지 않음)
            h = model.model.encoder.layers[0].register_forward_pre_hook(pre_hook, with_kwargs=True)
            model.train()
            cur["f0"] = f0t_all[:2]  # 역전파 확인은 2발화(배치 8 역전파는 워터마크 0.3 에서 OOM)
            l = model(input_features=ff[:2], labels=fl[:2]).loss
            l.backward()
            res["f0_zero_init"]["adapter_grad_norm"] = float(adapter.weight.grad.norm())
            h.remove()
            model.zero_grad(set_to_none=True)

        stage = "train"
        model.train()
        opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.0)
        order = list(range(len(data)))
        random.Random(0).shuffle(order)
        pos = 0
        for s in range(a.steps):
            if pos + a.batch > len(order):
                random.Random(s).shuffle(order)
                pos = 0
            items = [data[i] for i in order[pos: pos + a.batch]]
            pos += a.batch
            feats, labels, feat_sec = make_batch(items)
            t = time.time()
            o = fwd(feats.to(dev), labels.to(dev))
            o.loss.backward()
            gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1e9))
            opt.step()
            opt.zero_grad(set_to_none=True)
            torch.mps.synchronize()
            res["steps"].append(dict(step=s, feat_sec=round(feat_sec, 3), mps_sec=round(time.time() - t, 3),
                                     loss=round(float(o.loss), 4), grad_norm=round(gn, 3),
                                     alloc_gb=round(torch.mps.current_allocated_memory() / 2**30, 2),
                                     driver_gb=round(torch.mps.driver_allocated_memory() / 2**30, 2)))
            if not math.isfinite(float(o.loss)):
                raise FloatingPointError(f"손실 비유한 step {s}")
            if s % 10 == 0:
                dump()
        st = res["steps"][3:] or res["steps"]
        res["sec_per_step"] = round(sum(x["feat_sec"] + x["mps_sec"] for x in st) / len(st), 3)
        res["sec_per_step_mps_only"] = round(sum(x["mps_sec"] for x in st) / len(st), 3)
        res["sec_per_step_feat_only"] = round(sum(x["feat_sec"] for x in st) / len(st), 3)
        res["sec_per_step_note"] = "첫 3스텝(워밍업) 제외 평균. 실제 학습은 특징을 미리 계산하거나 DataLoader 작업자로 겹치면 feat 몫이 빠진다"
        res["loss_first10_mean"] = round(sum(x["loss"] for x in res["steps"][:10]) / 10, 4)
        res["loss_last10_mean"] = round(sum(x["loss"] for x in res["steps"][-10:]) / 10, 4)
        res["driver_gb_max"] = max(x["driver_gb"] for x in res["steps"])
        model.eval()
        with torch.no_grad():
            res["fixed_batch_loss_after"] = float(fwd(ff, fl).loss)
        res["loss_decreased_fixed_batch"] = res["fixed_batch_loss_after"] < res["fixed_batch_loss_before"]

        if a.save_ckpt:
            stage = "save_ckpt"
            t = time.time()
            sd = {k: v.detach().cpu() for k, v in model.state_dict().items()}
            torch.save(sd, a.save_ckpt)
            res["ckpt_save_sec"] = round(time.time() - t, 2)
            res["ckpt_bytes"] = os.path.getsize(a.save_ckpt)

        if a.dev_eval:
            stage = "dev_eval"
            man = [json.loads(l) for l in open(os.path.join(ROOT, "data", "manifest.jsonl"), encoding="utf-8")]
            devs = sorted([d for d in man if d["split"] == "dev"], key=lambda d: d["id"])[: a.dev_eval]
            import soundfile as sf
            t = time.time()
            hyps, pairs = [], []
            gen_sec = 0.0
            for i in range(0, len(devs), a.dev_batch):
                chunk = devs[i: i + a.dev_batch]
                wavs = [sf.read(os.path.join(ROOT, d["audio"]), dtype="float32")[0] for d in chunk]
                feats = proc.feature_extractor(wavs, sampling_rate=16000, return_tensors="pt").input_features.to(dev)
                tg = time.time()
                with torch.no_grad():
                    gen = model.generate(feats, language="ko", task="transcribe", num_beams=1, do_sample=False,
                                         return_timestamps=False, max_new_tokens=200)
                torch.mps.synchronize()
                gen_sec += time.time() - tg
                txt = tok.batch_decode(gen, skip_special_tokens=True)
                for d, h in zip(chunk, txt):
                    hyps.append(dict(id=d["id"], hyp=h))
                    pairs.append((normalize(d["ref"]).replace(" ", ""), normalize(h).replace(" ", "")))
            res["dev_eval"] = dict(n_utts=len(devs), batch=a.dev_batch, wall_sec=round(time.time() - t, 1),
                                   generate_sec=round(gen_sec, 1),
                                   audio_sec=round(sum(d["duration"] for d in devs), 1),
                                   cer_nospace=round(sum(lev(r, h) for r, h in pairs) / max(1, sum(len(r) for r, _ in pairs)), 5),
                                   decoding="greedy beam1, ko, transcribe, no timestamps, no prev context",
                                   note=f"학습 {len(res['steps'])}스텝 뒤 체크포인트. 하이퍼파라미터 판단에 쓰지 않는다(연기 측정)")
            hp = out.replace(".json", "_devhyp.jsonl")
            with open(hp, "w", encoding="utf-8") as f:
                for h in hyps:
                    f.write(json.dumps(h, ensure_ascii=False) + "\n")
            res["dev_eval"]["hyp_file"] = os.path.relpath(hp, ROOT)
        res["unsupported_op"] = None
        res["status"] = "ok"
    except Exception as e:  # noqa
        msg = str(e)
        res["status"] = "failed"
        res["error"] = dict(stage=stage, type=type(e).__name__, message=msg[:2000], traceback_tail=traceback.format_exc()[-3000:])
        res["unsupported_op"] = msg[:300] if "not currently implemented for the MPS" in msg else None
    res["ended"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    dump()
    print(json.dumps({k: res.get(k) for k in ("status", "sec_per_step", "sec_per_step_mps_only", "driver_gb_max",
                                              "fixed_batch_loss_before", "fixed_batch_loss_after", "f0_zero_init", "dev_eval")},
                     ensure_ascii=False, default=str))
    sys.exit(0 if res["status"] == "ok" else 1)


if __name__ == "__main__":
    main()
