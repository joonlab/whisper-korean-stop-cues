#!/usr/bin/env python3
"""V6 (turn 126): 조건 장치를 일부러 깨뜨려 보는 시험. CPU 만, 작은 규모, dev·학습 자료만(test 오디오를 읽지 않는다).

  f0      (a) 0 초기화 어댑터(rq4_train.py 와 같은 Linear(2,d) 0 초기화·같은 훅) 를 붙인 모델의 출력 = zeroshot 출력인가(로짓 최대 차)
          (b) F0 입력을 무작위로 바꿔도 (a) 가 그대로인가
          (c) 학습된 f0 체크포인트에서 F0 입력을 다른 발화 것으로 섞거나 0 으로 두면 출력이 바뀌는가(안 바뀌면 «어댑터가 배운 것 없음»)
  aux     aux 체크포인트: 보조 헤드 훅을 단 모델과 떼어 낸 모델(= std 구조)의 인코더 출력·탐욕 디코딩 토큰이 비트 단위로 같은가, 키·파라미터 수
  shuf    aux_shuf 순열: 섞은 라벨의 «격» 프레임과 참 라벨 «격» 프레임의 음향(20 ms 로그 에너지·유성 비율·z-logF0) 분포가 다른가,
          섞은 «격» 이 참 «해당 없음» 과 비슷한가. AUC(격 대 해당 없음)와 KS 거리로 숫자로
  overlap 학습 부분집합(1h·10h·full) 대 평가(nonoverlap_eval_ids 839 + dev 426): 발화 ID·정규화 문장·Zeroth 화자 겹침
출력: results/v2/phase5_pilot/v6_post_test/breakit_<시험>.json
usage: <ROOT>/.venv/bin/python <ROOT>/scripts/v2/rq4_breakit.py f0|aux|shuf|overlap [--ckpt …] [--n 8] [--threads 2]
"""
import argparse, json, os, random, subprocess, sys, time

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "scripts", "v2"))
sys.path.insert(0, os.path.join(ROOT, "src"))
OUT = os.path.join(ROOT, "results", "v2", "phase5_pilot", "v6_post_test")
MODEL, REVISION = "openai/whisper-small", "973afd24965f72e36ca33b3055d56a652f456b4d"


def git_head():
    return subprocess.run(["git", "-C", ROOT, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()


def dump(name, d):
    d.update(command=" ".join(sys.argv).replace(ROOT + "/", ""), git_commit=git_head(), at=time.strftime("%F %T"))
    os.makedirs(OUT, exist_ok=True)
    json.dump(d, open(os.path.join(OUT, f"breakit_{name}.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=float)
    print(json.dumps(d, ensure_ascii=False, default=float)[:1500])


def dev_rows(n):
    man = [json.loads(l) for l in open(os.path.join(ROOT, "data", "manifest.jsonl"), encoding="utf-8")]
    rows = sorted([d for d in man if d["split"] == "dev"], key=lambda d: d["id"])
    rs = random.Random("20261128:breakit")
    return sorted(rs.sample(rows, n), key=lambda d: d["id"])


def base(torch):
    from transformers import WhisperForConditionalGeneration, WhisperProcessor
    proc = WhisperProcessor.from_pretrained(MODEL, revision=REVISION)
    tok = proc.tokenizer
    tok.set_prefix_tokens(language="korean", task="transcribe", predict_timestamps=False)
    m = WhisperForConditionalGeneration.from_pretrained(MODEL, revision=REVISION).eval()
    m.config.forced_decoder_ids = None
    m.generation_config.forced_decoder_ids = None
    return proc, tok, m


def add_f0(torch, m, weight=None, bias=None):
    lin = torch.nn.Linear(2, m.config.d_model)
    torch.nn.init.zeros_(lin.weight)
    torch.nn.init.zeros_(lin.bias)
    if weight is not None:
        lin.weight.data.copy_(weight)
        lin.bias.data.copy_(bias)
    cur = {"f0": None}

    def pre_hook(mod, args, kwargs):   # rq4_train.py 와 같은 훅
        if cur["f0"] is None:
            return None
        add = lin(cur["f0"])
        if args:
            return (args[0] + add,) + tuple(args[1:]), kwargs
        kwargs = dict(kwargs)
        kwargs["hidden_states"] = kwargs["hidden_states"] + add
        return args, kwargs
    h = m.model.encoder.layers[0].register_forward_pre_hook(pre_hook, with_kwargs=True)
    return lin, cur, h


def forward(torch, m, proc, tok, wavs, refs):
    feats = proc.feature_extractor(wavs, sampling_rate=16000, return_tensors="pt").input_features
    lab = tok(refs, return_tensors="pt", padding=True)
    labels = lab.input_ids.masked_fill(lab.attention_mask.eq(0), -100)
    if (labels[:, 0] == m.config.decoder_start_token_id).all():
        labels = labels[:, 1:]
    with torch.no_grad():
        out = m(input_features=feats, labels=labels)
        gen = m.generate(feats, language="ko", task="transcribe", num_beams=1, do_sample=False, return_timestamps=False, max_new_tokens=200)
    return out.logits, float(out.loss), (labels != -100), gen


def cmd_f0(a):
    import numpy as np
    import soundfile as sf
    import torch
    from rq4_train import f0_feats
    torch.set_num_threads(a.threads)
    rows = dev_rows(a.n)
    wavs = [sf.read(os.path.join(ROOT, d["audio"]), dtype="float32")[0] for d in rows]
    refs = [d["ref"] for d in rows]
    F = np.stack([f0_feats(x) for x in wavs])
    proc, tok, m = base(torch)
    L0, loss0, mask, g0 = forward(torch, m, proc, tok, wavs, refs)
    lin, cur, h = add_f0(torch, m)
    cur["f0"] = torch.from_numpy(F)
    L1, loss1, _, g1 = forward(torch, m, proc, tok, wavs, refs)
    rng = np.random.default_rng(20261128)
    cur["f0"] = torch.from_numpy(rng.normal(0, 5, F.shape).astype("float32"))
    L2, loss2, _, g2 = forward(torch, m, proc, tok, wavs, refs)
    zero = dict(max_abs_logit_diff_true_f0=float((L1 - L0).abs().max()), max_abs_logit_diff_random_f0=float((L2 - L0).abs().max()),
                loss=[loss0, loss1, loss2], generated_equal=[bool(torch.equal(g0, g1)), bool(torch.equal(g0, g2))],
                expect="모두 0·같음(0 초기화 어댑터는 시작 시점에 출력을 바꾸지 않는다, v2_phase4 §4 f0 행)")
    h.remove()
    trained = {}
    for ck in a.ckpt:
        st = torch.load(os.path.join(ROOT, ck), map_location="cpu", weights_only=False)
        if "f0_adapter.weight" not in st.get("extra", {}):
            trained[ck] = dict(note="f0 어댑터 없음 — 건너뜀")
            continue
        m.load_state_dict(st["model"], strict=True)
        lin, cur, h = add_f0(torch, m, st["extra"]["f0_adapter.weight"], st["extra"]["f0_adapter.bias"])
        res = dict(step=st.get("step"), run=st.get("run"), adapter_weight_abs_sum=float(lin.weight.abs().sum()), adapter_bias_abs_sum=float(lin.bias.abs().sum()),
                   adapter_weight_max_abs=float(lin.weight.abs().max()))
        outs = {}
        for name, f in (("true", F), ("shuffled", np.roll(F, 1, axis=0)), ("zero", np.zeros_like(F)), ("random", rng.normal(0, 1, F.shape).astype("float32"))):
            cur["f0"] = torch.from_numpy(f.astype("float32"))
            outs[name] = forward(torch, m, proc, tok, wavs, refs)
        Lt, lt, mk, gt = outs["true"]
        for name in ("shuffled", "zero", "random"):
            Lx, lx, _, gx = outs[name]
            d = (Lx - Lt).abs()
            n_diff = sum(int(not torch.equal(gt[i][gt[i] != tok.pad_token_id], gx[i][gx[i] != tok.pad_token_id])) for i in range(len(rows)))
            res[f"vs_{name}"] = dict(max_abs_logit_diff=float(d.max()), mean_abs_logit_diff_on_label_tokens=float(d[mk].mean()),
                                    loss_true=lt, loss_other=lx, loss_diff=lx - lt, n_utts_greedy_tokens_differ=n_diff)
        cap = {}
        hk = m.model.encoder.layers[0].register_forward_pre_hook(
            lambda mod, args, kwargs: cap.__setitem__("h", (args[0] if args else kwargs["hidden_states"]).detach()), with_kwargs=True)
        cur["f0"] = None
        feats = proc.feature_extractor(wavs, sampling_rate=16000, return_tensors="pt").input_features
        with torch.no_grad():
            m.model.encoder(feats)
            addv = lin(torch.from_numpy(F))
        hk.remove()
        res["scale"] = dict(hidden_in_abs_mean=float(cap["h"].abs().mean()), adapter_add_abs_mean=float(addv.abs().mean()),
                            ratio=float(addv.abs().mean() / cap["h"].abs().mean()),
                            bound_note="Adam 한 스텝의 가중치 변화는 대략 lr 이하 → 250 스텝 × lr 3e-6 ≈ 7.5e-4 가 |w| 의 대략적 상한")
        res["learned_something"] = bool(res["vs_shuffled"]["max_abs_logit_diff"] > 1e-4)
        res["practically_null"] = bool(res["vs_shuffled"]["n_utts_greedy_tokens_differ"] == 0 and abs(res["vs_shuffled"]["loss_diff"]) < 1e-3)
        res["read"] = ("F0 를 섞어도 로짓이 그대로 — 어댑터가 아무것도 배우지 않았다" if not res["learned_something"] else
                       "F0 를 섞으면 로짓이 조금 바뀌지만 탐욕 토큰·손실은 사실상 그대로 — 출력에 실질 영향 없음" if res["practically_null"] else
                       "F0 를 섞으면 출력이 바뀐다 — 어댑터가 출력에 영향을 준다")
        trained[ck] = res
        h.remove()
    dump("f0", dict(test="f0 어댑터", n_dev_utts=len(rows), dev_ids=[d["id"] for d in rows], device="cpu", threads=a.threads,
                    zero_init=zero, trained=trained))


def cmd_aux(a):
    import soundfile as sf
    import torch
    torch.set_num_threads(a.threads)
    ck = a.ckpt[0]
    st = torch.load(os.path.join(ROOT, ck), map_location="cpu", weights_only=False)
    assert "aux_head.weight" in st.get("extra", {}), "aux 체크포인트가 아니다"
    rows = dev_rows(a.n)
    wavs = [sf.read(os.path.join(ROOT, d["audio"]), dtype="float32")[0] for d in rows]
    proc, tok, m = base(torch)
    m.load_state_dict(st["model"], strict=True)
    feats = proc.feature_extractor(wavs, sampling_rate=16000, return_tensors="pt").input_features
    with torch.no_grad():
        e_plain = m.model.encoder(feats).last_hidden_state
        g_plain = m.generate(feats, language="ko", task="transcribe", num_beams=1, do_sample=False, return_timestamps=False, max_new_tokens=200)
    head = torch.nn.Linear(m.config.d_model, 4)
    head.weight.data.copy_(st["extra"]["aux_head.weight"])
    head.bias.data.copy_(st["extra"]["aux_head.bias"])
    cur = {}
    hk = m.model.encoder.register_forward_hook(lambda mod, i, o: cur.__setitem__("enc", o.last_hidden_state))   # 학습 때와 같은 읽기 전용 훅
    with torch.no_grad():
        e_hook = m.model.encoder(feats).last_hidden_state
        _ = head(cur["enc"])
        g_hook = m.generate(feats, language="ko", task="transcribe", num_beams=1, do_sample=False, return_timestamps=False, max_new_tokens=200)
    hk.remove()
    std_ref = os.path.join(ROOT, a.std_ckpt) if a.std_ckpt else None
    keys_same = None
    if std_ref and os.path.isfile(std_ref):
        s2 = torch.load(std_ref, map_location="cpu", weights_only=False)
        keys_same = sorted(s2["model"].keys()) == sorted(st["model"].keys())
    dump("aux", dict(test="aux 헤드 떼기", ckpt=ck, step=st.get("step"), run=st.get("run"), n_dev_utts=len(rows), device="cpu",
                     encoder_output_bitwise_equal=bool(torch.equal(e_plain, e_hook)), generated_tokens_equal=bool(torch.equal(g_plain, g_hook)),
                     n_params_model=sum(v.numel() for v in st["model"].values()), n_params_head=sum(v.numel() for v in st["extra"].values()),
                     model_keys_same_as_std_ckpt=keys_same, std_ckpt=a.std_ckpt or None,
                     note="떼어 낸 모델 = WhisperForConditionalGeneration + st['model'] 그대로(std 와 같은 클래스·키). 헤드 훅은 인코더 출력을 읽기만 한다"))


def frame_feats(x):
    import numpy as np
    from rq4_train import f0_feats, N_FRAMES
    f = f0_feats(x.astype("float32") / 32768.0)
    n = min(N_FRAMES, len(x) // 320)
    seg = x[: n * 320].astype("float64").reshape(n, 320) / 32768.0
    en = 10 * np.log10((seg ** 2).mean(1) + 1e-10)
    return en, f[:n, 1], f[:n, 0], n


def auc(pos, neg):
    import numpy as np
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    if not len(pos) or not len(neg):
        return None
    allv = np.concatenate([pos, neg])
    from scipy.stats import rankdata
    r = rankdata(allv)
    return float((r[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def ks(a_, b_):
    from scipy.stats import ks_2samp
    return float(ks_2samp(a_, b_).statistic) if len(a_) and len(b_) else None


def cmd_shuf(a):
    import numpy as np
    from rq4_train import load_train
    size = a.size
    ids = [l.strip() for l in open(os.path.join(ROOT, "results", "v2", "phase5_pilot", f"subset_{size}_ids.txt")) if l.strip()]
    t0 = time.time()
    data = load_train(ids)
    pj = json.load(open(os.path.join(ROOT, "results", "v2", "phase5_pilot", f"aux_labels_{size}", "aux_shuf_perm.json")))
    mp = {k.replace("zeroth_", ""): v.replace("zeroth_", "") for k, v in pj["map"].items()}
    lab = {i: np.load(os.path.join(ROOT, "data", "cache", "v2_rq4_aux", size, "labels", f"zeroth_{i}.npy")).astype("int64") for i, _, _ in data}
    acc = {k: {c: [] for c in (0, 1, 2, 3)} for k in ("true", "shuf")}
    for uid, x, _ in data:
        en, vo, z, n = frame_feats(x)
        y = lab[uid][:n]
        src = lab[mp[uid]]   # rq4_train.aux_target 와 같은 규칙: 섞은 열의 유효 부분을 이 발화 길이에 맞추고 모자라면 «해당 없음»
        ys = src[src != -100]
        yy = np.full(n, 3, dtype="int64")
        k = min(n, len(ys))
        yy[:k] = ys[:k]
        for name, lab_ in (("true", y), ("shuf", yy)):
            for c in (0, 1, 2, 3):
                sel = lab_ == c
                if sel.any():
                    acc[name][c].append(np.stack([en[sel], vo[sel], z[sel]], 1))
    cats = {0: "lenis", 1: "aspirated", 2: "fortis", 3: "none"}
    A = {k: {c: (np.concatenate(v[c]) if v[c] else np.zeros((0, 3))) for c in v} for k, v in acc.items()}

    def desc(M):
        if not len(M):
            return dict(n=0)
        vz = M[M[:, 1] > 0.5]
        return dict(n=int(len(M)), energy_db_mean=float(M[:, 0].mean()), energy_db_median=float(np.median(M[:, 0])), voiced_share=float((M[:, 1] > 0.5).mean()),
                    zlogf0_mean_voiced=float(vz[:, 2].mean()) if len(vz) else None)
    out = dict(size=size, n_utts=len(data), load_sec=round(time.time() - t0, 1), perm_map_sha256=pj["map_sha256"],
               distributions={k: {cats[c]: desc(A[k][c]) for c in cats} for k in A})
    T, S_ = A["true"], A["shuf"]
    out["auc_aspirated_vs_none"] = dict(
        energy=dict(true=auc(T[1][:, 0], T[3][:, 0]), shuf=auc(S_[1][:, 0], S_[3][:, 0])),
        voicing=dict(true=auc(T[1][:, 1], T[3][:, 1]), shuf=auc(S_[1][:, 1], S_[3][:, 1])),
        note="0.5 = 구분 못 함. 참 라벨은 0.5 에서 멀어야 하고, 섞은 라벨은 0.5 근처여야 한다(음향과의 대응이 없어졌으면)")
    out["auc_lenis_vs_none"] = dict(energy=dict(true=auc(T[0][:, 0], T[3][:, 0]), shuf=auc(S_[0][:, 0], S_[3][:, 0])),
                                    voicing=dict(true=auc(T[0][:, 1], T[3][:, 1]), shuf=auc(S_[0][:, 1], S_[3][:, 1])))
    out["auc_aspirated_vs_lenis"] = dict(energy=dict(true=auc(T[1][:, 0], T[0][:, 0]), shuf=auc(S_[1][:, 0], S_[0][:, 0])),
                                         voicing=dict(true=auc(T[1][:, 1], T[0][:, 1]), shuf=auc(S_[1][:, 1], S_[0][:, 1])),
                                         note="범주끼리(격 대 평): 섞은 라벨에서 0.5 면 범주와 음향의 대응이 없어진 것")
    # 말소리 구간 안만(에너지 > −50 dB): 무음 채움 효과를 뺀 «격 대 해당 없음»
    sp = lambda M: M[M[:, 0] > -50]  # noqa: E731
    out["auc_aspirated_vs_none_speech_only"] = dict(energy=dict(true=auc(sp(T[1])[:, 0], sp(T[3])[:, 0]), shuf=auc(sp(S_[1])[:, 0], sp(S_[3])[:, 0])),
                                                    voicing=dict(true=auc(sp(T[1])[:, 1], sp(T[3])[:, 1]), shuf=auc(sp(S_[1])[:, 1], sp(S_[3])[:, 1])),
                                                    note="프레임 에너지 > −50 dB 만")
    out["ks_energy"] = dict(shuf_asp_vs_true_asp=ks(S_[1][:, 0], T[1][:, 0]), shuf_asp_vs_true_none=ks(S_[1][:, 0], T[3][:, 0]),
                            true_asp_vs_true_none=ks(T[1][:, 0], T[3][:, 0]))
    out["ks_voicing"] = dict(shuf_asp_vs_true_asp=ks(S_[1][:, 1], T[1][:, 1]), shuf_asp_vs_true_none=ks(S_[1][:, 1], T[3][:, 1]),
                             true_asp_vs_true_none=ks(T[1][:, 1], T[3][:, 1]))
    out["note"] = ("프레임 = 20 ms(인코더 프레임). 에너지 = 프레임 RMS dB, 유성 = f0_feats 2열(10 ms 유성 여부의 20 ms 평균 > 0.5), "
                   "z-logF0 = f0_feats 1열(발화 안 z). 섞은 «해당 없음» 은 길이 맞추기로 생긴 채움을 포함한다")
    dump(f"shuf_{size}", out)


def cmd_overlap(a):
    import glob
    import pyarrow.parquet as pq
    from textnorm import normalize
    sub = {s: set(l.strip() for l in open(os.path.join(ROOT, "results", "v2", "phase5_pilot", f"subset_{s}_ids.txt")) if l.strip()) for s in ("1h", "10h", "full")}
    want = sub["full"]
    text = {}
    for pf in sorted(glob.glob(os.path.join(ROOT, "data", "raw", "kresnik__zeroth_korean", "data", "train-*.parquet"))):
        for b in pq.ParquetFile(pf).iter_batches(batch_size=2048, columns=["id", "text", "speaker_id"]):
            for r in b.to_pylist():
                if r["id"] in want:
                    text[r["id"]] = (normalize(r["text"]), str(r["speaker_id"]))
    man = [json.loads(l) for l in open(os.path.join(ROOT, "data", "manifest.jsonl"), encoding="utf-8")]
    test_ids = set(l.strip() for l in open(os.path.join(ROOT, "results", "v2", "overlap", "nonoverlap_eval_ids.txt")) if l.strip())
    ev = {"test_nonoverlap_839": [d for d in man if d["id"] in test_ids], "dev_426": [d for d in man if d["split"] == "dev"]}
    res = dict(n_train_text_found=len(text), n_full=len(want), sets={})
    for s, ids in sub.items():
        tr_text = {text[i][0] for i in ids if i in text}
        tr_spk = {text[i][1] for i in ids if i in text}
        tr_ids = {f"zeroth_{i}" for i in ids} | set(ids)
        for en, rows in ev.items():
            e_text = {normalize(d["ref"]) for d in rows}
            e_spk = {str(d["speaker"]).split(":")[-1] for d in rows if d["dataset"] == "zeroth" and d.get("speaker") is not None}
            res["sets"][f"{s}|{en}"] = dict(n_train=len(ids), n_eval=len(rows), id_overlap=len(tr_ids & {d["id"] for d in rows}),
                                           sentence_overlap=len(tr_text & e_text), zeroth_speaker_overlap=len(tr_spk & e_spk))
    res["note"] = "문장 = textnorm(M3) 정규화 정답 완전 일치. 화자 = Zeroth speaker_id. FLEURS 평가 발화는 Zeroth 학습과 원천이 달라 화자 비교에서 뺐다"
    dump("overlap", res)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("test", choices=["f0", "aux", "shuf", "overlap"])
    ap.add_argument("--ckpt", nargs="*", default=[])
    ap.add_argument("--std-ckpt", default="")
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--size", default="1h")
    a = ap.parse_args()
    {"f0": cmd_f0, "aux": cmd_aux, "shuf": cmd_shuf, "overlap": cmd_overlap}[a.test](a)


if __name__ == "__main__":
    main()
