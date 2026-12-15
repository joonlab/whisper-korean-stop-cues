#!/usr/bin/env python3
"""추론 비용 불변 확인 (turn 122, §7·PLAYBOOK V6 «추론 때 보조 헤드 제거·추론 비용 불변»).

1) aux·aux_shuf: 학습한 체크포인트에서 보조 헤드를 뗀 모델이 std 와 같은 클래스·같은 state_dict 키·같은 파라미터 수인지.
   같은 aux 모델에 헤드를 붙인 채(인코더 출력에 훅) 돌린 출력과 뗀 채 돌린 출력이 비트 단위로 같은지(인코더 출력·생성 토큰).
2) f0: 어댑터 포함 모델로 dev 426 탐욕 디코딩 시간 + F0 추출 시간 → RTF(F0 추출 포함·제외). 같은 조건의 std(zeroshot 가중치) RTF 도.
반드시 mps_run.sh 안에서:
  bash tools/mps_guard/mps_run.sh results/v2/phase5_pilot/guard_inference_cost.json -- .venv/bin/python scripts/v2/rq4_inference_cost.py \
     --aux-ckpt ckpt/lam<λ>/best.pt --f0-ckpt ckpt/smoke_f0/last.pt
출력: results/v2/phase5_pilot/inference_cost.json
"""
import argparse, json, os, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "..", "src"))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
MODEL = "openai/whisper-small"
REVISION = "973afd24965f72e36ca33b3055d56a652f456b4d"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--aux-ckpt", required=True)
    ap.add_argument("--f0-ckpt", required=True)
    ap.add_argument("--bitwise-n", type=int, default=32)
    ap.add_argument("--dev-batch", type=int, default=8)
    a = ap.parse_args()
    import numpy as np
    import soundfile as sf
    import torch
    from transformers import WhisperForConditionalGeneration, WhisperProcessor
    from rq4_train import f0_feats
    dev = torch.device("mps")
    proc = WhisperProcessor.from_pretrained(MODEL, revision=REVISION)
    man = [json.loads(l) for l in open(os.path.join(ROOT, "data", "manifest.jsonl"), encoding="utf-8")]
    devs = sorted([d for d in man if d["split"] == "dev"], key=lambda d: d["id"])
    wavs = [sf.read(os.path.join(ROOT, d["audio"]), dtype="float32")[0] for d in devs]
    audio_sec = sum(len(w) for w in wavs) / 16000
    res = dict(command="bash tools/mps_guard/mps_run.sh results/v2/phase5_pilot/guard_inference_cost.json -- .venv/bin/python scripts/v2/rq4_inference_cost.py "
               + " ".join(sys.argv[1:]),
               git_commit=subprocess.run(["git", "-C", ROOT, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip(),
               dev_n=len(devs), dev_audio_sec=round(audio_sec, 1), decoding="greedy beam1, ko, transcribe, no timestamps, batch %d" % a.dev_batch)

    def load(path):
        m = WhisperForConditionalGeneration.from_pretrained(MODEL, revision=REVISION).to(dev)
        m.config.forced_decoder_ids = None
        m.generation_config.forced_decoder_ids = None
        st = torch.load(os.path.join(ROOT, path), map_location="cpu", weights_only=False) if path else None
        if st:
            m.load_state_dict(st["model"])
        m.eval()
        return m, st

    def gen(m, feats):
        with torch.no_grad():
            return m.generate(feats, language="ko", task="transcribe", num_beams=1, do_sample=False, return_timestamps=False,
                              max_new_tokens=200, use_cache=True)

    std, _ = load(None)
    std_keys = list(std.state_dict().keys())
    std_n = sum(p.numel() for p in std.parameters())
    # ---- 1) aux
    aux, st = load(a.aux_ckpt)
    head = torch.nn.Linear(std.config.d_model, 4).to(dev)
    head.load_state_dict({k.replace("aux_head.", ""): v for k, v in st["extra"].items() if k.startswith("aux_head.")})
    res["aux"] = dict(ckpt=a.aux_ckpt, condition=st["condition"], lam=st["lam"], step=st["step"],
                      same_class=type(aux).__name__ == type(std).__name__, same_state_keys=list(aux.state_dict().keys()) == std_keys,
                      n_params_head_removed=sum(p.numel() for p in aux.parameters()), n_params_std=std_n,
                      n_params_head=sum(p.numel() for p in head.parameters()))
    sub = list(range(min(a.bitwise_n, len(devs))))
    eq_enc = eq_tok = True
    for k in range(0, len(sub), a.dev_batch):
        idx = sub[k:k + a.dev_batch]
        feats = proc.feature_extractor([wavs[i] for i in idx], sampling_rate=16000, return_tensors="pt").input_features.to(dev)
        with torch.no_grad():
            e0 = aux.model.encoder(feats).last_hidden_state.clone()
        g0 = gen(aux, feats)
        cap = {}

        def head_hook(mod, i, o, cap=cap):  # 인코더 출력을 읽기만 한다(반환 None → 출력 그대로)
            cap["logits"] = head(o.last_hidden_state)

        h = aux.model.encoder.register_forward_hook(head_hook)
        with torch.no_grad():
            e1 = aux.model.encoder(feats).last_hidden_state.clone()
        g1 = gen(aux, feats)
        h.remove()
        eq_enc &= bool(torch.equal(e0, e1))
        eq_tok &= g0.shape == g1.shape and bool(torch.equal(g0, g1))
    res["aux"].update(bitwise_n_utts=len(sub), encoder_output_bitwise_equal=eq_enc, generated_tokens_equal=eq_tok,
                      note="헤드는 인코더 출력을 읽기만 한다. 뗀 모델은 std 와 같은 클래스·키·파라미터 수이므로 추론 비용이 std 와 같다")
    del aux
    torch.mps.empty_cache()

    # ---- 2) RTF: std 와 f0
    def decode_all(m, f0=None, adapter=None):
        cur = {"f0": None}
        hk = None
        if adapter is not None:
            def pre(mod, args, kwargs):
                add = adapter(cur["f0"])
                if args:
                    return (args[0] + add,) + tuple(args[1:]), kwargs
                kwargs = dict(kwargs)
                kwargs["hidden_states"] = kwargs["hidden_states"] + add
                return args, kwargs
            hk = m.model.encoder.layers[0].register_forward_pre_hook(pre, with_kwargs=True)
        t0 = time.time()
        for k in range(0, len(devs), a.dev_batch):
            feats = proc.feature_extractor(wavs[k:k + a.dev_batch], sampling_rate=16000, return_tensors="pt").input_features.to(dev)
            if f0 is not None:
                cur["f0"] = torch.from_numpy(np.stack(f0[k:k + a.dev_batch])).to(dev)
            gen(m, feats)
        torch.mps.synchronize()
        if hk:
            hk.remove()
        return time.time() - t0

    t_std = decode_all(std)
    del std
    torch.mps.empty_cache()
    f0m, st = load(a.f0_ckpt)
    adapter = torch.nn.Linear(2, f0m.config.d_model).to(dev)
    adapter.load_state_dict({k.replace("f0_adapter.", ""): v for k, v in st["extra"].items() if k.startswith("f0_adapter.")})
    t0 = time.process_time()
    w0 = time.perf_counter()
    f0 = [f0_feats(w) for w in wavs]
    f0_cpu, f0_wall = time.process_time() - t0, time.perf_counter() - w0
    t_f0 = decode_all(f0m, f0, adapter)
    res["rtf"] = dict(std_decode_sec=round(t_std, 1), std_rtf=round(t_std / audio_sec, 5),
                      f0_ckpt=a.f0_ckpt, f0_step=st["step"], f0_decode_sec=round(t_f0, 1), f0_extract_wall_sec=round(f0_wall, 2), f0_extract_cpu_sec=round(f0_cpu, 2),
                      f0_rtf_excl_extract=round(t_f0 / audio_sec, 5), f0_rtf_incl_extract=round((t_f0 + f0_wall) / audio_sec, 5),
                      f0_adapter_params=sum(p.numel() for p in adapter.parameters()),
                      aux_rtf="std 와 같음(위 1 의 동일성 근거, 따로 재지 않음)",
                      note="F0 추출은 CPU 단일 프로세스, 디코딩은 MPS. 포함판은 두 시간을 단순히 더했다(겹쳐 돌리지 않는 경우)")
    json.dump(res, open(os.path.join(ROOT, "results", "v2", "phase5_pilot", "inference_cost.json"), "w"), ensure_ascii=False, indent=1)
    print(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
