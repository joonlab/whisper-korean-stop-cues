#!/usr/bin/env python3
"""RQ4 미세조정 본 학습 스크립트 (turn 120 작성, V5 탐색·V6 본 실행 공용). prereg/v2_phase4.md §2·§3·§4, decisions D-V5-1~3.

고정(D-V5-2·3): whisper-small 973afd2 · batch 8 × 누적 2 = 유효 16 · gradient checkpointing · fp32 · 30 s 패딩
              AdamW(wd 0) · 50 스텝 선형 워밍업 뒤 상수 lr(감쇠 없음) · 기울기 노름 자르기 1.0
조건: zeroshot(학습 없음) · std · aux(인코더 마지막 층 → Linear(d,4) 프레임 분류, 손실 + λ·CE) ·
      f0(F0 2차원 → Linear(2,d) 0 초기화, encoder.layers[0] 입력에 더함) · aux_shuf(aux 라벨 열을 고정 완전 순열로 바꿈)
평가: dev 426(v1 dev clean, Zeroth 200·FLEURS 226)만. --eval-every 스텝마다 dev 손실(teacher forcing, 토큰 가중 평균)과
      dev 탐욕 디코딩(beam 1, ko, transcribe, 타임스탬프 없음, 이전 문맥 없음) → CER = D1 ÷ N
      (textnorm M3 정규화, 공백 포함 Levenshtein — rq4_stats.py count 의 D1·N 과 같은 정의).
      test 는 읽지 않는다. 정답은 학습 라벨·dev 채점에만 쓰고 로그에 싣지 않는다.
조기 종료: --patience N(dev 손실 평가 N 번 연속 최저 갱신 없음 → 멈춤). 0 이면 끄고 곡선만 남긴다(탐색용, 인내는 사후 계산).
체크포인트: ckpt/<run>/ (git 제외) — best.pt(dev 손실 최저), step<k>.pt(--save-at), last.pt(옵티마이저 포함, --resume 으로 이어 돌림).
자료 순서: 스텝과 시드만으로 정해지는 순열 흐름(이어 돌려도 같은 순서).

반드시 mps_run.sh 안에서:
  bash tools/mps_guard/mps_run.sh results/v2/phase5_pilot/guard_lr1e-05.json -- .venv/bin/python scripts/v2/rq4_train.py \
     --condition std --size 1h --seed 0 --lr 1e-5 --max-steps 1000 --patience 0 --run lr1e-05 \
     --out-dir results/v2/phase5_pilot/lr_runs --curve results/v2/phase5_pilot/lr1e-05_curve.json
  zeroshot: ... rq4_train.py --condition zeroshot --max-steps 0 --run zeroshot --curve results/v2/phase5_pilot/zeroshot_dev.json
"""
import argparse, glob, io, json, math, os, random, re, subprocess, sys, time

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))
MODEL = "openai/whisper-small"
REVISION = "973afd24965f72e36ca33b3055d56a652f456b4d"
SUBSET_SHA = {"1h": "afc776a2074842c089e5766339be078900a58f9a7d2d1ea4d6f8848104c3fbc8",
              "10h": "e601d9055cad9ce0ce420534f8727cfefd82a57105522128eec7d5525c86b066",
              "full": "faf582e2e77ff3eb8b026a9a98d1834772d98a56cee944c1d453942550ef694a"}
TEXTNORM_SHA = "e0d4fb15bdd6b97dbdd7025d1e4c6f1d3dccf466dcdc909662c733b56b4f7db4"
N_FRAMES = 1500  # 인코더 출력 프레임(20 ms) = 30 s


def sha(p):
    import hashlib
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def git_commit():
    r = subprocess.run(["git", "-C", ROOT, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    d = subprocess.run(["git", "-C", ROOT, "status", "--porcelain", "--", "scripts/v2/rq4_train.py"],
                       capture_output=True, text=True).stdout.strip()
    return r + ("-dirty" if d else "")


def wired_gb():
    out = subprocess.run(["vm_stat"], capture_output=True, text=True).stdout
    page = int(re.search(r"page size of (\d+)", out).group(1))
    return int(re.search(r"Pages wired down:\s+(\d+)", out).group(1)) * page / 1e9


def lev(a, b):
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i] + [0] * len(b)
        for j, cb in enumerate(b, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb))
        prev = cur
    return prev[-1]


def load_train(ids):
    import pyarrow.parquet as pq
    import soundfile as sf
    want, out = set(ids), {}
    for pf in sorted(glob.glob(os.path.join(ROOT, "data", "raw", "kresnik__zeroth_korean", "data", "train-*.parquet"))):
        for b in pq.ParquetFile(pf).iter_batches(batch_size=256, columns=["id", "audio", "text"]):
            for r in b.to_pylist():
                if r["id"] in want:
                    x, sr = sf.read(io.BytesIO(r["audio"]["bytes"]), dtype="int16")
                    assert sr == 16000 and x.ndim == 1, r["id"]
                    out[r["id"]] = (x, r["text"])
    miss = [i for i in ids if i not in out]
    assert not miss, f"오디오 없음 {len(miss)}"
    return [(i,) + out[i] for i in ids]


def f0_feats(x):
    """parselmouth ac F0 10 ms → 발화 안 log-F0 z(유성 프레임) + 유성 여부 → 20 ms 평균 → 1500 프레임(0 채움). §4 f0 행."""
    import numpy as np
    import parselmouth
    snd = parselmouth.Sound(x.astype("float64"), sampling_frequency=16000)
    f = snd.to_pitch_ac(time_step=0.01).selected_array["frequency"]
    v = (f > 0).astype("float32")
    z = np.zeros_like(f, dtype="float32")
    if v.sum() > 1:
        lf = np.log(f[v > 0])
        z[v > 0] = (lf - lf.mean()) / (lf.std() + 1e-6)
    m = len(f) // 2 * 2
    feat = np.zeros((N_FRAMES, 2), dtype="float32")
    k = min(N_FRAMES, m // 2)
    feat[:k, 0] = z[:m].reshape(-1, 2).mean(1)[:k]
    feat[:k, 1] = v[:m].reshape(-1, 2).mean(1)[:k]
    return feat


def derangement(n, seed):
    """고정 시드 완전 순열(어떤 i 도 자기 자신으로 가지 않는다). aux_shuf 용."""
    rng = random.Random(seed)
    while True:
        p = list(range(n))
        rng.shuffle(p)
        if all(p[i] != i for i in range(n)):
            return p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--condition", required=True, choices=["zeroshot", "std", "aux", "f0", "aux_shuf"])
    ap.add_argument("--size", default="1h", choices=["1h", "10h", "full"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--lr-new", type=float, default=None,
                    help="prereg/v2_amend_5.md: 새 모듈(aux_head·f0_adapter) 파라미터 묶음 학습률. 주지 않으면 --lr 과 같다. "
                         "기울기 노름 자르기는 묶음마다 따로 1.0(D-V6-23). 새 모듈이 없는 std·zeroshot 은 묶음이 하나라 옛 동작과 같다")
    ap.add_argument("--device", default="mps", choices=["mps", "cpu"], help="시험 전용 cpu(비트 동일 확인). 본 실행은 mps")
    ap.add_argument("--save-ckpt", default="all", choices=["all", "best", "none"],
                    help="all = best.pt + last.pt(기본, 확증 실행). best = last.pt 안 씀(파일럿: 2차 분석 없음, 디스크). none = 시험 전용")
    ap.add_argument("--max-dev", type=int, default=0, help="시험 전용: dev 발화 수 제한(0 = 426 전부)")
    ap.add_argument("--lam", type=float, default=0.0, help="aux·aux_shuf 보조 손실 가중 λ")
    ap.add_argument("--aux-labels", default="", help="프레임 라벨 디렉터리(<발화ID>.npy, int64 길이 1500, 0평 1격 2경 3해당없음, -100 무시)")
    ap.add_argument("--aux-perm", default="", help="aux_shuf 순열 파일(rq4_aux_labels.py --perm 의 aux_shuf_perm.json)")
    ap.add_argument("--max-steps", type=int, default=1000)
    ap.add_argument("--patience", type=int, default=0)
    ap.add_argument("--run-to-max", action="store_true",
                    help="인내가 다 차도 멈추지 않고 max-steps 까지 학습한다(amend_4 2차 분석용 마지막 체크포인트). 확증용 체크포인트는 "
                         "인내가 다 찬 시점의 best.pt 로 고정하고 그 뒤로는 best.pt 를 갱신하지 않는다 = §4 조기 종료와 같은 선택")
    ap.add_argument("--last-no-opt", action="store_true", help="last.pt 에 옵티마이저 상태를 넣지 않는다(디스크 절약, 이어 돌리기 불가)")
    ap.add_argument("--warmup", type=int, default=50)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--accum", type=int, default=2)
    ap.add_argument("--eval-every", type=int, default=100)
    ap.add_argument("--extra-eval", default="250", help="쉼표 구분 추가 평가 스텝")
    ap.add_argument("--no-decode", action="store_true", help="dev 디코딩을 끄고 손실만")
    ap.add_argument("--decode-every", type=int, default=0, help="0=평가마다 디코딩, N=스텝이 N 의 배수인 평가에서만")
    ap.add_argument("--save-at", default="250,500,1000,2000")
    ap.add_argument("--dev-batch", type=int, default=8)
    ap.add_argument("--empty-cache-every", type=int, default=1, help="N 옵티마이저 스텝마다 mps.empty_cache() (0=끔). 평가 앞뒤에는 항상")
    ap.add_argument("--run", required=True)
    ap.add_argument("--out-dir", default=os.path.join("results", "v2", "phase5_pilot", "lr_runs"))
    ap.add_argument("--curve", required=True)
    ap.add_argument("--resume", default="")
    a = ap.parse_args()

    import numpy as np
    import torch
    import transformers
    from transformers import WhisperForConditionalGeneration, WhisperProcessor
    from textnorm import normalize

    assert sha(os.path.join(ROOT, "src", "textnorm.py")) == TEXTNORM_SHA, "textnorm sha 불일치"
    dev = torch.device(a.device)
    is_mps = a.device == "mps"

    class _M:  # torch.mps 호출을 cpu 시험에서 건너뛴다
        @staticmethod
        def empty_cache():
            if is_mps:
                torch.mps.empty_cache()

        @staticmethod
        def synchronize():
            if is_mps:
                torch.mps.synchronize()

        @staticmethod
        def driver_allocated_memory():
            return torch.mps.driver_allocated_memory() if is_mps else 0
    mps = _M()
    run_dir = os.path.join(ROOT, a.out_dir, a.run)
    ck_dir = os.path.join(ROOT, "ckpt", a.run)
    hyp_dir = os.path.join(run_dir, "dev_hyp")
    for d in (run_dir, ck_dir, hyp_dir):
        os.makedirs(d, exist_ok=True)
    curve_path = os.path.join(ROOT, a.curve) if not os.path.isabs(a.curve) else a.curve
    cmd = "bash tools/mps_guard/mps_run.sh <guard> -- .venv/bin/python scripts/v2/rq4_train.py " + " ".join(sys.argv[1:])

    torch.manual_seed(a.seed)
    proc = WhisperProcessor.from_pretrained(MODEL, revision=REVISION)
    tok = proc.tokenizer
    tok.set_prefix_tokens(language="korean", task="transcribe", predict_timestamps=False)
    model = WhisperForConditionalGeneration.from_pretrained(MODEL, revision=REVISION).to(dev)
    model.config.forced_decoder_ids = None
    model.generation_config.forced_decoder_ids = None
    d_model = model.config.d_model
    start_id = model.config.decoder_start_token_id

    # ---------------- 조건별 추가 모듈
    extra = torch.nn.ModuleDict()
    cur = {"f0": None, "enc": None}
    if a.condition == "f0":
        extra["f0_adapter"] = torch.nn.Linear(2, d_model)
        torch.nn.init.zeros_(extra["f0_adapter"].weight)
        torch.nn.init.zeros_(extra["f0_adapter"].bias)
    if a.condition in ("aux", "aux_shuf"):
        assert a.lam > 0 and a.aux_labels, "aux 조건은 --lam 과 --aux-labels 가 필요하다"
        extra["aux_head"] = torch.nn.Linear(d_model, 4)
    extra.to(dev)

    def pre_hook(mod, args, kwargs):
        if cur["f0"] is None:
            return None
        add = extra["f0_adapter"](cur["f0"])
        if args:
            return (args[0] + add,) + tuple(args[1:]), kwargs
        kwargs = dict(kwargs)
        kwargs["hidden_states"] = kwargs["hidden_states"] + add
        return args, kwargs

    def enc_hook(mod, inp, out):
        cur["enc"] = out.last_hidden_state if hasattr(out, "last_hidden_state") else out[0]

    if "f0_adapter" in extra:
        model.model.encoder.layers[0].register_forward_pre_hook(pre_hook, with_kwargs=True)
    if "aux_head" in extra:
        model.model.encoder.register_forward_hook(enc_hook)

    # ---------------- dev
    man = [json.loads(l) for l in open(os.path.join(ROOT, "data", "manifest.jsonl"), encoding="utf-8")]
    devs = sorted([d for d in man if d["split"] == "dev"], key=lambda d: d["id"])
    assert len(devs) == 426
    if a.max_dev:
        devs = devs[:a.max_dev]
    import soundfile as sf
    dev_wav = [sf.read(os.path.join(ROOT, d["audio"]), dtype="float32")[0] for d in devs]
    dev_f0 = [f0_feats(x) for x in dev_wav] if "f0_adapter" in extra else None
    # aux: dev 보조 손실은 계산하지 않는다(조기 종료는 디코더 dev 손실만, §4)

    def labels_for(texts):
        lab = tok(texts, return_tensors="pt", padding=True)
        labels = lab.input_ids.masked_fill(lab.attention_mask.eq(0), -100)
        if (labels[:, 0] == start_id).all():
            labels = labels[:, 1:]
        return labels

    def set_f0(feats_np):
        cur["f0"] = torch.from_numpy(np.stack(feats_np)).to(dev) if feats_np is not None else None

    def evaluate(step, decode=True):
        mps.empty_cache()
        model.eval()
        t0 = time.time()
        tot, ntok = 0.0, 0
        with torch.no_grad():
            for i in range(0, len(devs), a.dev_batch):
                ch = devs[i: i + a.dev_batch]
                feats = proc.feature_extractor(dev_wav[i: i + a.dev_batch], sampling_rate=16000, return_tensors="pt").input_features.to(dev)
                labels = labels_for([d["ref"] for d in ch]).to(dev)
                set_f0(dev_f0[i: i + a.dev_batch] if dev_f0 else None)
                out = model(input_features=feats, labels=labels)
                n = int((labels != -100).sum())
                tot += float(out.loss) * n
                ntok += n
        mps.synchronize()
        rec = dict(step=step, dev_loss=round(tot / ntok, 6), dev_loss_sec=round(time.time() - t0, 1))
        if decode:
            t0 = time.time()
            rows = []
            with torch.no_grad():
                for i in range(0, len(devs), a.dev_batch):
                    ch = devs[i: i + a.dev_batch]
                    feats = proc.feature_extractor(dev_wav[i: i + a.dev_batch], sampling_rate=16000, return_tensors="pt").input_features.to(dev)
                    set_f0(dev_f0[i: i + a.dev_batch] if dev_f0 else None)
                    gen = model.generate(feats, language="ko", task="transcribe", num_beams=1, do_sample=False,
                                         return_timestamps=False, max_new_tokens=200, use_cache=True)
                    for d, h in zip(ch, tok.batch_decode(gen, skip_special_tokens=True)):
                        rn, hn = normalize(d["ref"]), normalize(h)
                        rows.append(dict(id=d["id"], dataset=d["dataset"], hyp=h, D1=lev(rn, hn), N=len(rn)))
            mps.synchronize()
            rec["decode_sec"] = round(time.time() - t0, 1)
            hp = os.path.join(hyp_dir, f"dev_step{step}.jsonl")
            with open(hp, "w", encoding="utf-8") as f:
                for r in rows:
                    f.write(json.dumps(dict(id=r["id"], hyp=r["hyp"], status="ok", D1=r["D1"], N=r["N"]), ensure_ascii=False) + "\n")
            rec["dev_hyp"] = os.path.relpath(hp, ROOT)
            for name, sel in (("all", rows), ("zeroth", [r for r in rows if r["dataset"] == "zeroth"]),
                              ("fleurs", [r for r in rows if r["dataset"] == "fleurs"])):
                D1, N = sum(r["D1"] for r in sel), sum(r["N"] for r in sel)
                rec[f"dev_cer_{name}"] = round(100 * D1 / N, 4)
                rec[f"dev_D1_{name}"], rec[f"dev_N_{name}"] = D1, N
        set_f0(None)
        if "aux_head" in extra:
            rec["aux_eval"] = aux_eval()
        mps.empty_cache()
        model.train()
        return rec

    def aux_eval(n=64, bs=4):
        """학습 자료 안 고정 64발화: 보조 손실(학습 표적 = aux_shuf 면 섞은 라벨, 그리고 참 라벨), 범주별 재현율, 사전분포 기준선."""
        model.eval()
        rs = random.Random("20261126:aux_eval")
        pick = sorted(rs.sample(range(len(data)), min(n, len(data))))
        conf_t = np.zeros((4, 4), dtype=np.int64)
        conf_r = np.zeros((4, 4), dtype=np.int64)
        ce_t = ce_r = 0.0
        nt = nr = 0
        with torch.no_grad():
            for k in range(0, len(pick), bs):
                items = [data[i] for i in pick[k:k + bs]]
                wavs = [x.astype("float32") / 32768.0 for _, x, _ in items]
                feats = proc.feature_extractor(wavs, sampling_rate=16000, return_tensors="pt").input_features.to(dev)
                set_f0([f0_feats(w) for w in wavs] if "f0_adapter" in extra else None)
                h = model.model.encoder(feats).last_hidden_state
                lg = extra["aux_head"](h).reshape(-1, 4)
                pr = lg.argmax(-1).cpu().numpy()
                for name, ys in (("t", [aux_target(i, min(N_FRAMES, len(x) // 320)) for i, x, _ in items]),
                                 ("r", [labs[i] for i, _, _ in items])):
                    y = torch.from_numpy(np.stack(ys)).to(dev).reshape(-1)
                    ce = torch.nn.functional.cross_entropy(lg, y, ignore_index=-100, reduction="sum")
                    yy = y.cpu().numpy()
                    m = yy != -100
                    cm = conf_t if name == "t" else conf_r
                    np.add.at(cm, (yy[m], pr[m]), 1)
                    if name == "t":
                        ce_t += float(ce); nt += int(m.sum())
                    else:
                        ce_r += float(ce); nr += int(m.sum())
        set_f0(None)
        def summ(cm, ce, n_):
            tot = cm.sum(1)
            prior = tot / max(1, tot.sum())
            ent = float(-(prior[prior > 0] * np.log(prior[prior > 0])).sum())
            return dict(ce=round(ce / max(1, n_), 5), prior_entropy_ce=round(ent, 5), uniform_ce=round(math.log(4), 5),
                        recall={c: (round(float(cm[k, k] / tot[k]), 4) if tot[k] else None) for k, c in enumerate(("lenis", "aspirated", "fortis", "none"))},
                        acc=round(float(np.trace(cm) / max(1, cm.sum())), 4), majority_acc=round(float(tot.max() / max(1, tot.sum())), 4),
                        n_frames=int(cm.sum()), class_frames=[int(v) for v in tot])
        return dict(n_utts=len(pick), target=summ(conf_t, ce_t, nt), true_labels=summ(conf_r, ce_r, nr),
                    note="target = 학습 표적(aux_shuf 는 섞은 라벨), true_labels = 그 발화의 참 라벨. 학습 자료 안(in-sample)")

    curve = dict(run=a.run, condition=a.condition, size=a.size, seed=a.seed, lr=a.lr, lr_new=a.lr_new, device=a.device, max_dev=a.max_dev,
                 clip_rule="묶음마다 노름 1.0(백본·새 모듈 따로, prereg/v2_amend_5.md · D-V6-23)", lam=a.lam, max_steps=a.max_steps,
                 patience=a.patience, warmup=a.warmup, batch=a.batch, accum=a.accum, eff_batch=a.batch * a.accum,
                 optimizer="AdamW(betas 0.9/0.999, eps 1e-8, wd 0)", schedule=f"선형 워밍업 {a.warmup} 스텝 뒤 상수", clip=1.0,
                 precision="fp32", grad_ckpt=True, dev_batch=a.dev_batch, empty_cache_every=a.empty_cache_every, eval_every=a.eval_every, decode_every=a.decode_every, input="30 s 패딩", model=MODEL, revision=REVISION,
                 cer_definition="D1 ÷ N ×100, textnorm(M3, sha e0d4fb15…) 정규화, 공백 포함 Levenshtein = rq4_stats.py count 의 D1·N",
                 decoding="greedy beam1, ko, transcribe, no timestamps, no prev context, max_new_tokens 200",
                 torch=torch.__version__, transformers=transformers.__version__,
                 command=cmd, git_commit=git_commit(), started=time.strftime("%Y-%m-%dT%H:%M:%S"),
                 wired_start_gb=round(wired_gb(), 2), evals=[], intervals=[], status="started",
                 added_params=sum(p.numel() for p in extra.parameters()))

    def dump():
        os.makedirs(os.path.dirname(curve_path), exist_ok=True)
        json.dump(curve, open(curve_path, "w"), ensure_ascii=False, indent=1)

    if a.condition == "zeroshot":
        r = evaluate(0)
        r["wired_gb"] = round(wired_gb(), 2)
        curve["evals"].append(r)
        curve["status"] = "ok"
        curve["ended"] = time.strftime("%Y-%m-%dT%H:%M:%S")
        dump()
        print(json.dumps(r, ensure_ascii=False))
        return 0

    # ---------------- 학습 자료
    ids_file = os.path.join(ROOT, "results", "v2", "phase5_pilot", f"subset_{a.size}_ids.txt")
    assert sha(ids_file) == SUBSET_SHA[a.size], "부분집합 sha 불일치"
    ids = [l.strip() for l in open(ids_file) if l.strip()]
    t0 = time.time()
    data = load_train(ids)
    curve["n_train_utts"] = len(data)
    curve["train_hours"] = round(sum(len(x) for _, x, _ in data) / 16000 / 3600, 4)
    curve["load_data_sec"] = round(time.time() - t0, 1)
    aux_map = None
    if "aux_head" in extra:
        labs = {}
        for i, _, _ in data:
            labs[i] = np.load(os.path.join(ROOT, a.aux_labels, f"zeroth_{i}.npy")).astype("int64")
        if a.condition == "aux_shuf":
            pj = json.load(open(os.path.join(ROOT, a.aux_perm)))
            assert pj["size"] == a.size and pj["n_fixed_points"] == 0
            aux_map = {k.replace("zeroth_", ""): v.replace("zeroth_", "") for k, v in pj["map"].items()}
            curve["aux_perm"] = dict(file=a.aux_perm, map_sha256=pj["map_sha256"])
        curve["aux_labels"] = a.aux_labels

    def aux_target(uid, n_valid):
        src = aux_map[uid] if aux_map else uid
        y = labs[src].copy()
        if aux_map:  # 길이를 이 발화에 맞춘다: 모자라면 «해당 없음»(3), 넘치면 자름
            ys = y[y != -100]
            y = np.full(N_FRAMES, -100, dtype="int64")
            k = min(n_valid, len(ys))
            y[:n_valid] = 3
            y[:k] = ys[:k]
        return y

    per_step = a.batch * a.accum

    def stream_items(step):
        """스텝 step(0부터)의 유효 배치 발화 인덱스. 시드별 에폭 순열을 이어 붙인 흐름."""
        start = step * per_step
        out = []
        while len(out) < per_step:
            ep, off = divmod(start + len(out), len(data))
            perm = list(range(len(data)))
            random.Random(f"{a.seed}:epoch{ep}").shuffle(perm)
            out.append(perm[off])
        return out

    lr_new = a.lr if a.lr_new is None else a.lr_new
    bb_params = list(model.parameters())
    new_params = list(extra.parameters())
    params = bb_params + new_params
    groups = [dict(params=bb_params, lr=a.lr, base_lr=a.lr, name="backbone")]
    if new_params:   # amend_5: 새 모듈은 두 번째 묶음(η_new). std·zeroshot 은 묶음 하나 = 옛 동작
        groups.append(dict(params=new_params, lr=lr_new, base_lr=lr_new, name="new_module"))
    opt = torch.optim.AdamW(groups, lr=a.lr, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0)
    iv_gn = {"backbone": [], "new_module": []}
    model.gradient_checkpointing_enable()
    model.config.use_cache = False
    model.train()
    step0 = 0
    best = dict(step=None, dev_loss=math.inf)
    if a.resume:
        st = torch.load(os.path.join(ROOT, a.resume), map_location="cpu", weights_only=False)
        model.load_state_dict(st["model"])
        extra.load_state_dict(st["extra"])
        opt.load_state_dict(st["opt"])
        step0 = st["step"]
        best = st["best"]
        old = json.load(open(curve_path))
        curve["evals"], curve["intervals"] = old["evals"], old["intervals"]
        curve["resumed_from"] = dict(path=a.resume, step=step0, previous_command=old.get("command"), previous_git=old.get("git_commit"))
        curve["started_first"] = old.get("started_first", old.get("started"))
    if "aux_head" in extra and not a.resume:
        curve["aux_eval_step0"] = aux_eval()
        model.train()
    eval_steps = set(range(a.eval_every, a.max_steps + 1, a.eval_every)) | {a.max_steps}
    eval_steps |= {int(s) for s in a.extra_eval.split(",") if s and int(s) <= a.max_steps}
    save_at = {int(s) for s in a.save_at.split(",") if s}
    wired_max, iv_t, iv_loss, iv_aux = 0.0, [], [], []
    bad = 0
    stopped = None

    def save(path, full):
        t = time.time()
        st = dict(model={k: v.detach().cpu() for k, v in model.state_dict().items()},
                  extra={k: v.detach().cpu() for k, v in extra.state_dict().items()}, step=step, best=best,
                  run=a.run, condition=a.condition, lr=a.lr, lr_new=a.lr_new, lam=a.lam, seed=a.seed, size=a.size)
        if full:
            st["opt"] = opt.state_dict()
        torch.save(st, path)
        return round(time.time() - t, 2)

    step = step0
    for step in range(step0 + 1, a.max_steps + 1):
        t = time.time()
        wf = min(1.0, step / a.warmup)
        lr_now = a.lr * wf
        for g in opt.param_groups:
            g["lr"] = g["base_lr"] * wf
        idx = stream_items(step - 1)
        loss_acc, aux_acc = 0.0, 0.0
        for m in range(a.accum):
            items = [data[k] for k in idx[m * a.batch:(m + 1) * a.batch]]
            wavs = [x.astype("float32") / 32768.0 for _, x, _ in items]
            feats = proc.feature_extractor(wavs, sampling_rate=16000, return_tensors="pt").input_features.to(dev)
            labels = labels_for([y for _, _, y in items]).to(dev)
            set_f0([f0_feats(w) for w in wavs] if "f0_adapter" in extra else None)
            out = model(input_features=feats, labels=labels)
            loss = out.loss
            if "aux_head" in extra:
                tgt = torch.from_numpy(np.stack([aux_target(i, min(N_FRAMES, len(x) // 320)) for i, x, _ in items])).to(dev)
                logits = extra["aux_head"](cur["enc"])
                la = torch.nn.functional.cross_entropy(logits.reshape(-1, 4), tgt.reshape(-1), ignore_index=-100)
                loss = loss + a.lam * la
                aux_acc += float(la.detach()) / a.accum
            (loss / a.accum).backward()
            loss_acc += float(out.loss.detach()) / a.accum
        # D-V6-23: 묶음마다 따로 노름 1.0 자르기. 백본은 백본 기울기만으로 자른다(std 와 같은 규칙). 반환값 = 자르기 전 노름
        gn = float(torch.nn.utils.clip_grad_norm_(bb_params, 1.0))
        iv_gn["backbone"].append(gn)
        if new_params:
            gn_new = float(torch.nn.utils.clip_grad_norm_(new_params, 1.0))
            iv_gn["new_module"].append(gn_new)
            if not math.isfinite(gn_new):
                gn = gn_new
        opt.step()
        opt.zero_grad(set_to_none=True)
        mps.synchronize()
        set_f0(None)
        if a.empty_cache_every and step % a.empty_cache_every == 0:
            mps.empty_cache()
        iv_t.append(time.time() - t)
        iv_loss.append(loss_acc)
        iv_aux.append(aux_acc)
        if not math.isfinite(loss_acc) or not math.isfinite(gn):
            curve["status"] = "diverged"
            curve["diverged_at"] = dict(step=step, loss=loss_acc, grad_norm=gn)
            dump()
            print(json.dumps(curve["diverged_at"]))
            return 3
        if step % 10 == 0:
            w = wired_gb()
            wired_max = max(wired_max, w)
            if w > 25.0:  # 가드(28 GB) 전에 캐시를 비운다. 횟수를 기록
                mps.empty_cache()
                curve["soft_trims"] = curve.get("soft_trims", []) + [dict(step=step, wired_gb=round(w, 2), after_gb=round(wired_gb(), 2))]
        if step in eval_steps:
            r = evaluate(step, decode=(not a.no_decode) and (a.decode_every == 0 or step % a.decode_every == 0))
            r["wired_gb"] = round(wired_gb(), 2)
            sv = {}
            if stopped is None and r["dev_loss"] < best["dev_loss"]:
                best = dict(step=step, dev_loss=r["dev_loss"])
                sv["best"] = save(os.path.join(ck_dir, "best.pt"), False) if a.save_ckpt != "none" else "not_saved"
                bad = 0
            elif stopped is None:
                bad += 1
            if step in save_at:
                sv[f"step{step}"] = save(os.path.join(ck_dir, f"step{step}.pt"), False)
            r["save_sec"] = sv
            r["best_so_far"] = dict(best)
            curve["evals"].append(r)
            curve["intervals"].append(dict(to_step=step, n_steps=len(iv_t), sec_per_step=round(sum(iv_t) / len(iv_t), 3),
                                           sec_per_step_max=round(max(iv_t), 2), train_loss_mean=round(sum(iv_loss) / len(iv_loss), 4),
                                           train_aux_loss_mean=round(sum(iv_aux) / len(iv_aux), 5) if "aux_head" in extra else None,
                                           grad_norm_last=round(gn, 3), lr=lr_now, lr_new=(lr_new * min(1.0, step / a.warmup)) if new_params else None,
                                           clip_preclip_norm_mean={k: (round(sum(v) / len(v), 4) if v else None) for k, v in iv_gn.items()},
                                           clip_preclip_norm_max={k: (round(max(v), 4) if v else None) for k, v in iv_gn.items()},
                                           clip_clipped_share={k: (round(sum(x > 1.0 for x in v) / len(v), 4) if v else None) for k, v in iv_gn.items()},
                                           wired_max_gb=round(wired_max, 2),
                                           mps_driver_gb=round(mps.driver_allocated_memory() / 2**30, 2)))
            iv_t, iv_loss, iv_aux, wired_max = [], [], [], 0.0
            iv_gn = {"backbone": [], "new_module": []}
            dump()
            print(json.dumps({k: r.get(k) for k in ("step", "dev_loss", "dev_cer_all", "dev_loss_sec", "decode_sec", "wired_gb")}
                             | {"sec_per_step": curve["intervals"][-1]["sec_per_step"]}, ensure_ascii=False), flush=True)
            if a.patience and bad >= a.patience and stopped is None:
                stopped = step
                curve["selected"] = dict(best, patience_stop_step=step, file=os.path.relpath(os.path.join(ck_dir, "best.pt"), ROOT),
                                         rule="§4: 인내가 다 찬 시점까지 dev 손실 최저. 그 뒤 best.pt 는 갱신하지 않는다")
                dump()
                if not a.run_to_max:
                    break
    if "selected" not in curve:
        curve["selected"] = dict(best, patience_stop_step=None, file=os.path.relpath(os.path.join(ck_dir, "best.pt"), ROOT),
                                 rule="§4: max-steps 까지 인내가 다 차지 않음 → 전체 dev 손실 최저")
    import hashlib
    hp = hashlib.sha256()
    for k, v in sorted(model.state_dict().items()):
        hp.update(k.encode()); hp.update(v.detach().cpu().contiguous().numpy().tobytes())
    he = hashlib.sha256()
    for k, v in sorted(extra.state_dict().items()):
        he.update(k.encode()); he.update(v.detach().cpu().contiguous().numpy().tobytes())
    curve["final_param_sha256"] = dict(backbone=hp.hexdigest(), new_module=he.hexdigest() if len(extra) else None)
    curve["run_to_max"] = a.run_to_max
    if a.save_ckpt == "all":
        curve["last_save_sec"] = save(os.path.join(ck_dir, "last.pt"), not a.last_no_opt)
        curve["last_ckpt"] = os.path.relpath(os.path.join(ck_dir, "last.pt"), ROOT)
    else:
        curve["last_ckpt"] = None
        curve["save_ckpt"] = a.save_ckpt
    curve["stopped_early_at"] = stopped
    curve["final_step"] = step
    curve["best"] = best
    iv = curve["intervals"]
    if len(iv) >= 2:
        curve["sec_per_step_first_vs_last_interval"] = dict(first=iv[0]["sec_per_step"], last=iv[-1]["sec_per_step"],
                                                            change_pct=round(100 * (iv[-1]["sec_per_step"] / iv[0]["sec_per_step"] - 1), 1))
    curve["status"] = "ok"
    curve["ended"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    dump()
    json.dump(dict(condition=a.condition, seed=a.seed, train_hours=curve["train_hours"], size=a.size, model=MODEL, revision=REVISION,
                   lr=a.lr, lr_new=a.lr_new, lam=a.lam, max_steps=a.max_steps, patience=a.patience, eff_batch=per_step,
                   git_commit=curve["git_commit"], command=cmd, curve=os.path.relpath(curve_path, ROOT)),
              open(os.path.join(run_dir, "config_used.json"), "w"), ensure_ascii=False, indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
