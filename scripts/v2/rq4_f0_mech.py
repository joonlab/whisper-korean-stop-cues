#!/usr/bin/env python3
"""prereg/v2_amend_5.md §1.2 f0 기제 조건 측정 (turn 128). dev 만, test 를 읽지 않는다.

- 발화: dev 426 을 ID 정렬한 뒤 random.Random("20261128:f0_mech").sample(…, 64), 다시 ID 정렬.
- 참 F0: 그 발화의 rq4_train.f0_feats. 섞은 F0: 64발화를 ID 순으로 놓고 i 번째 발화에 (i+1) mod 64 번째 발화의 F0 열(고정 완전 순열).
- 디코딩: §3 설정(탐욕 beam 1, ko, transcribe, 타임스탬프 없음, max_new_tokens 200), 배치 8. 참·섞은 F0 로 각각 한 번.
- 판정: 탐욕 토큰 열(패딩 뺀)이 다른 발화 수 n_changed ≥ 4 면 통과(문턱은 결과 보기 전에 amend_5 에 적었다).
- 기술: 어댑터가 더하는 값의 평균 |·| ÷ 층 0 입력 은닉 평균 |·|(64발화, 참 F0). 판정에 쓰지 않는다.
- --zero-init: 체크포인트 대신 0 초기화 어댑터(위양성 시험 — 0/64 가 나와야 한다).
MPS 는 tools/mps_guard/mps_run.sh 안에서만(환경 변수 확인). cpu 는 시험용.
usage: bash <ROOT>/tools/mps_guard/mps_run.sh <guard> -- <ROOT>/.venv/bin/python <ROOT>/scripts/v2/rq4_f0_mech.py --ckpt ckpt/<run>/best.pt --out <json>
"""
import argparse, json, os, random, subprocess, sys, time

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "scripts", "v2"))
THRESH = 4
N = 64


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="")
    ap.add_argument("--zero-init", action="store_true")
    ap.add_argument("--device", default="mps", choices=["mps", "cpu"])
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.device == "mps" and os.environ.get("PYTORCH_MPS_HIGH_WATERMARK_RATIO") != "0.3":
        sys.exit("MPS 는 mps_run.sh 안에서만")
    out = os.path.join(ROOT, a.out) if not os.path.isabs(a.out) else a.out
    if "/results/v2/finetune/test" in os.path.realpath(out):
        sys.exit("test 경로에 쓰지 않는다")
    import numpy as np
    import soundfile as sf
    import torch
    from rq4_train import f0_feats
    from rq4_test_decode import load_model
    if a.threads:
        torch.set_num_threads(a.threads)
    t0 = time.time()
    if a.zero_init:
        model, proc, tok, f0, cur, meta = load_model("", a.device)
        f0 = torch.nn.Linear(2, model.config.d_model)
        torch.nn.init.zeros_(f0.weight)
        torch.nn.init.zeros_(f0.bias)
        f0.to(a.device).eval()

        def pre_hook(mod, args, kwargs):
            if cur["f0"] is None:
                return None
            add = f0(cur["f0"])
            if args:
                return (args[0] + add,) + tuple(args[1:]), kwargs
            kwargs = dict(kwargs)
            kwargs["hidden_states"] = kwargs["hidden_states"] + add
            return args, kwargs
        model.model.encoder.layers[0].register_forward_pre_hook(pre_hook, with_kwargs=True)
        meta = dict(ckpt=None, step=0, extra=["f0_adapter (0 초기화)"])
    else:
        model, proc, tok, f0, cur, meta = load_model(a.ckpt, a.device)
        if f0 is None:
            sys.exit("f0 어댑터가 없는 체크포인트")
    man = [json.loads(l) for l in open(os.path.join(ROOT, "data", "manifest.jsonl"), encoding="utf-8")]
    devs = sorted([d for d in man if d["split"] == "dev"], key=lambda d: d["id"])
    assert len(devs) == 426
    rows = sorted(random.Random("20261128:f0_mech").sample(devs, N), key=lambda d: d["id"])
    wavs = [sf.read(os.path.join(ROOT, d["audio"]), dtype="float32")[0] for d in rows]
    F = np.stack([f0_feats(x) for x in wavs]).astype("float32")
    Fs = np.roll(F, -1, axis=0)   # i 번째 발화에 i+1 번째 F0
    pad = tok.pad_token_id

    def run(Fx):
        toks, ratios = [], []
        cap = {}
        hk = model.model.encoder.layers[0].register_forward_pre_hook(
            lambda mod, args, kwargs: cap.__setitem__("h", (args[0] if args else kwargs["hidden_states"]).detach()), with_kwargs=True)
        with torch.no_grad():
            for i in range(0, N, 8):
                feats = proc.feature_extractor(wavs[i:i + 8], sampling_rate=16000, return_tensors="pt").input_features.to(a.device)
                fx = torch.from_numpy(Fx[i:i + 8]).to(a.device)
                cur["f0"] = None
                model.model.encoder(feats)            # 어댑터 없이 층 0 입력 크기
                h = cap["h"]
                ratios.append(float(f0(fx).abs().mean() / h.abs().mean()))
                cur["f0"] = fx
                g = model.generate(feats, language="ko", task="transcribe", num_beams=1, do_sample=False,
                                   return_timestamps=False, max_new_tokens=200, use_cache=True)
                cur["f0"] = None
                for r in g.cpu().tolist():
                    toks.append([t for t in r if t != pad])
        hk.remove()
        return toks, float(np.mean(ratios))
    t_true, ratio = run(F)
    t_shuf, _ = run(Fs)
    changed = [rows[i]["id"] for i in range(N) if t_true[i] != t_shuf[i]]
    res = dict(rule="prereg/v2_amend_5.md §1.2: dev 고정 64발화, F0 한 칸 밀기, 탐욕 토큰이 바뀐 발화 ≥ 4 면 통과",
               ckpt=a.ckpt or None, zero_init=a.zero_init, ckpt_step=meta.get("step"), device=a.device, n_utts=N,
               dev_ids=[d["id"] for d in rows], n_changed=len(changed), changed_ids=changed, threshold=THRESH, passed=len(changed) >= THRESH,
               adapter_to_hidden_ratio=ratio, adapter_weight_max_abs=float(f0.weight.abs().max()), adapter_bias_max_abs=float(f0.bias.abs().max()),
               seconds=round(time.time() - t0, 1), command=" ".join(sys.argv).replace(ROOT + "/", ""),
               git_commit=subprocess.run(["git", "-C", ROOT, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip(),
               at=time.strftime("%F %T"))
    os.makedirs(os.path.dirname(out), exist_ok=True)
    json.dump(res, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(json.dumps({k: res[k] for k in ("n_changed", "passed", "adapter_to_hidden_ratio", "seconds")}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
