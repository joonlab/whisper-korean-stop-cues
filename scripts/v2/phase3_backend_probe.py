#!/usr/bin/env python3
"""V4 (turn 114) 강제 디코딩 백엔드 비교 시험 — 자극 원천 발화를 쓰지 않는다.

입력: macOS say(Yuna) 로 합성한 무관 한국어 문장 2개(data/cache/v2_phase3_probe/s1.wav·s2.wav, 커밋 안 함).
      W(원 문장)와 W′(첫 음절 초성만 평↔격으로 바꾼 문장)를 이 스크립트 안에 둔다. 데이터셋 정답이 아니다.
백엔드: hf-cpu (transformers, PyTorch CPU fp32) · hf-mps (같은 코드, MPS fp32 — tools/mps_guard/mps_run.sh 로만) · mlx (mlx_whisper fp32)
재는 것
  1. 토큰열: 두 백엔드가 같은 접두 특수 토큰·같은 본문 토큰 ID 를 내는가
  2. 토큰별 log p: 두 백엔드 차의 최댓값
  3. 반복성: 같은 입력 두 번 → 같은 값인가(최대 절대 차)
  4. 접두 공백: 자유 디코딩 첫 본문 토큰이 공백으로 시작하는가 → 강제 디코딩 본문을 «공백+문장»으로 쓸지
  5. 시간: 인코더 1회 + 디코더 2회(W·W′) 의 초
L 의 구성(아래 세 판을 모두 낸다): 접두 4토큰(<|startoftranscript|><|ko|><|transcribe|><|notimestamps|>)은 조건으로만 넣는다.
  sum_text      = 본문 토큰 log p 합
  sum_text_eot  = 본문 + <|endoftext|> log p 합
  sum_prefix    = 접두 3토큰(<|ko|>·<|transcribe|>·<|notimestamps|>)의 log p 합 (W·W′ 에서 같아야 한다 = L 에서 지워진다)
usage: <ROOT>/.venv/bin/python <ROOT>/scripts/v2/phase3_backend_probe.py --backend hf-cpu|hf-mps|mlx --model small|large-v3|large-v3-turbo --out <json>
"""
import argparse
import json
import os
import time

import numpy as np
import soundfile as sf

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PROBE = os.path.join(ROOT, "data", "cache", "v2_phase3_probe")
PAIRS = [("s1.wav", "가방을 샀다", "카방을 샀다"), ("s2.wav", "다리가 너무 아프다", "타리가 너무 아프다")]
HF = {"small": ("openai/whisper-small", "973afd24965f72e36ca33b3055d56a652f456b4d"),
      "large-v3": ("openai/whisper-large-v3", "06f233fe06e710322aca913c1bc4249a0d71fce1"),
      "large-v3-turbo": ("openai/whisper-large-v3-turbo", "41f01f3fe87f28c78e2fbf8b568835947dd65ed9")}  # HF API sha, 2026-11-26 조회
MLX = {"small": "mlx-community/whisper-small-mlx", "large-v3": "mlx-community/whisper-large-v3-mlx",
       "large-v3-turbo": "mlx-community/whisper-large-v3-turbo"}


def load_audio(name):
    x, sr = sf.read(os.path.join(PROBE, name), dtype="float32")
    assert sr == 16000
    return x if x.ndim == 1 else x.mean(axis=1)


def score(prefix, text_ids, eot, logprob_rows):
    """logprob_rows[k] = 위치 k 의 다음 토큰 log 분포. 입력열 = prefix + text + [eot]."""
    seq = prefix + text_ids + [eot]
    lp = [float(logprob_rows[k][seq[k + 1]]) for k in range(len(seq) - 1)]
    npf = len(prefix) - 1
    return dict(tokens=seq, token_logp=lp, sum_prefix=sum(lp[:npf]), sum_text=sum(lp[npf:npf + len(text_ids)]),
                sum_text_eot=sum(lp[npf:]))


class HFBackend:
    def __init__(self, model, device):
        import torch
        from transformers import WhisperForConditionalGeneration, WhisperProcessor
        repo, rev = HF[model]
        self.torch, self.device = torch, device
        self.proc = WhisperProcessor.from_pretrained(repo, revision=rev)
        self.m = WhisperForConditionalGeneration.from_pretrained(repo, revision=rev, torch_dtype=torch.float32).to(device).eval()
        tok = self.proc.tokenizer
        self.prefix = tok.convert_tokens_to_ids(["<|startoftranscript|>", "<|ko|>", "<|transcribe|>", "<|notimestamps|>"])
        self.eot = tok.convert_tokens_to_ids("<|endoftext|>")
        self.tok = tok
        self.revision = getattr(self.m.config, "_commit_hash", None)

    def encode_text(self, s):
        return self.tok.encode(s, add_special_tokens=False)

    def decode_ids(self, ids):
        return self.tok.convert_ids_to_tokens(ids)

    def run(self, audio, texts):
        torch = self.torch
        with torch.no_grad():
            f = self.proc.feature_extractor(audio, sampling_rate=16000, return_tensors="pt").input_features.to(self.device)
            enc = self.m.model.encoder(f).last_hidden_state
            out = []
            for t in texts:
                ids = self.prefix + t + [self.eot]
                d = torch.tensor([ids[:-1]], device=self.device)
                lg = self.m(encoder_outputs=(enc,), decoder_input_ids=d).logits[0].float()
                out.append(torch.log_softmax(lg, -1).cpu().numpy())
            if self.device == "mps":
                torch.mps.synchronize()
            gen = self.m.generate(f, language="ko", task="transcribe", max_new_tokens=40)
        return out, gen[0].tolist()


class MLXBackend:
    def __init__(self, model):
        import mlx.core as mx
        from mlx_whisper import load_models
        from mlx_whisper.tokenizer import get_tokenizer
        self.mx = mx
        self.m = load_models.load_model(MLX[model], dtype=mx.float32)
        self.tok = get_tokenizer(self.m.is_multilingual, num_languages=self.m.num_languages, language="ko", task="transcribe")
        self.prefix = list(self.tok.sot_sequence_including_notimestamps)
        self.eot = self.tok.eot
        self.revision = None

    def encode_text(self, s):
        return self.tok.encode(s)

    def decode_ids(self, ids):
        return [self.tok.decode([i]) for i in ids]

    def run(self, audio, texts):
        mx = self.mx
        from mlx_whisper.audio import N_FRAMES, N_SAMPLES, log_mel_spectrogram, pad_or_trim
        mel = log_mel_spectrogram(audio, n_mels=self.m.dims.n_mels, padding=N_SAMPLES)
        mel = pad_or_trim(mel, N_FRAMES, axis=-2).astype(mx.float32)
        enc = self.m.encoder(mel[None])
        out = []
        for t in texts:
            ids = self.prefix + t + [self.eot]
            lg, _, _ = self.m.decoder(mx.array([ids[:-1]]), enc)
            lp = lg[0] - mx.logsumexp(lg[0], axis=-1, keepdims=True)
            out.append(np.array(lp))
        import mlx_whisper
        r = mlx_whisper.transcribe(audio, path_or_hf_repo=MLX_REPO[0], language="ko", task="transcribe", fp16=False,
                                   condition_on_previous_text=False, without_timestamps=True)
        gen = [t for s in r["segments"] for t in s["tokens"]]
        return out, gen


MLX_REPO = [None]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", required=True, choices=["hf-cpu", "hf-mps", "mlx"])
    ap.add_argument("--model", default="small", choices=list(HF))
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    t0 = time.time()
    if a.backend == "mlx":
        MLX_REPO[0] = MLX[a.model]
        be = MLXBackend(a.model)
    else:
        be = HFBackend(a.model, "mps" if a.backend == "hf-mps" else "cpu")
    load_s = time.time() - t0
    res = dict(backend=a.backend, model=a.model, revision=be.revision, prefix_ids=be.prefix, eot=be.eot, load_s=round(load_s, 2), pairs=[])
    for wav, w, w2 in PAIRS:
        audio = load_audio(wav)
        rec = dict(wav=wav, variants={})
        for var, fmt in (("nospace", "{}"), ("space", " {}")):
            ids = [be.encode_text(fmt.format(w)), be.encode_text(fmt.format(w2))]
            reps, times = [], []
            for _ in range(2):
                t1 = time.time()
                lps, gen = be.run(audio, ids)
                times.append(time.time() - t1)
                reps.append([score(be.prefix, ids[k], be.eot, lps[k]) for k in range(2)])
            rep_diff = max(abs(x - y) for k in range(2) for x, y in zip(reps[0][k]["token_logp"], reps[1][k]["token_logp"]))
            s = reps[0]
            rec["variants"][var] = dict(
                text_ids=ids, text_pieces=[be.decode_ids(i) for i in ids], W=s[0], Wp=s[1],
                L_text=s[1]["sum_text"] - s[0]["sum_text"], L_text_eot=s[1]["sum_text_eot"] - s[0]["sum_text_eot"],
                prefix_equal=abs(s[1]["sum_prefix"] - s[0]["sum_prefix"]) < 1e-9, repeat_max_abs_diff=rep_diff,
                seconds_per_run_incl_generate=[round(t, 3) for t in times])
        rec["free_decode_ids"] = gen
        rec["free_decode_pieces"] = be.decode_ids(gen)
        res["pairs"].append(rec)
    # 순수 강제 디코딩 시간(자유 디코딩 제외): 인코더 1 + 디코더 2, 5회
    audio = load_audio(PAIRS[0][0])
    ids = [be.encode_text(" " + PAIRS[0][1]), be.encode_text(" " + PAIRS[0][2])]
    if a.backend == "mlx":
        mx = be.mx
        from mlx_whisper.audio import N_FRAMES, N_SAMPLES, log_mel_spectrogram, pad_or_trim
        ts = []
        for _ in range(5):
            t1 = time.time()
            mel = pad_or_trim(log_mel_spectrogram(audio, n_mels=be.m.dims.n_mels, padding=N_SAMPLES), N_FRAMES, axis=-2)
            enc = be.m.encoder(mel[None])
            for t in ids:
                lg, _, _ = be.m.decoder(mx.array([be.prefix + t]), enc)
                mx.eval(lg)
            ts.append(time.time() - t1)
    else:
        torch = be.torch
        ts = []
        with torch.no_grad():
            for _ in range(5):
                t1 = time.time()
                f = be.proc.feature_extractor(audio, sampling_rate=16000, return_tensors="pt").input_features.to(be.device)
                enc = be.m.model.encoder(f).last_hidden_state
                for t in ids:
                    lg = be.m(encoder_outputs=(enc,), decoder_input_ids=torch.tensor([be.prefix + t], device=be.device)).logits
                    _ = lg.cpu()
                ts.append(time.time() - t1)
    res["forced_seconds_per_stimulus"] = [round(t, 3) for t in ts]
    res["forced_seconds_median"] = float(np.median(ts))
    json.dump(res, open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(a.backend, a.model, "median s/stim", round(res["forced_seconds_median"], 3))


if __name__ == "__main__":
    main()
