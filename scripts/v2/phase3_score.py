#!/usr/bin/env python3
"""V4 ⑥ (turn 115 작성, 실행은 ⑦ 부터): RQ3 강제 디코딩 채점 — prereg/v2_phase3.md §5 + prereg/v2_amend_1.md.

정의(amend_1 §2)
  디코더 입력 = models.json prefix_ids (<|startoftranscript|><|ko|><|transcribe|><|notimestamps|>) + tok(" " + 전사)
  log P(전사 | 자극) = Σ 본문 토큰 log p + log p(<|endoftext|>)        (접두는 조건만, 합에 안 넣음)
  L = log P(격음판) − log P(평음판).  L_noeot = EOT 를 뺀 같은 차(기술용).
  전사 = textnorm 정규화 정답(phase1_lib.normalize, MFA .lab 과 같은 문자열). 목표 음절 = tokens.csv char_idx.
  W = 원 전사, W′ = 목표 음절의 초성만 평↔격(ㄱ↔ㅋ·ㄷ↔ㅌ·ㅂ↔ㅍ·ㅈ↔ㅊ), 중성·종성 유지.
  인코더는 자극마다 한 번 계산하고 W·W′ 두 디코더 패스가 같이 쓴다(단위 시험: 다시 계산한 값과 같아야 한다).
백엔드(amend_1 §3): 기준 cpu(fp32, 배치 1). mps 는 tools/mps_guard/mps_run.sh 안에서만(환경 변수로 확인).
  develop: results/v2/phase3/develop/scores_<model>_<backend>.csv (cpu·mps 둘 다, amend_1 §3 대조용)
           + 기준 자극(reference_manifest_rev<k>.csv: 원 음성·이동 0 재합성) → develop/ref_scores_<model>_<backend>.csv, confirm 은 ref_scores_<model>_confirm.csv
  confirm: --confirm-i-understand 와 results/v2/phase3/precision_from_develop.json 이 있어야 돈다. 모델마다 한 번
           (scores_<model>.csv 에 confirm 행이 이미 있으면 멈춤). cpu 가 기본, mps 는 amend_1 §3 조건을 만족한다는
           backend_check_<model>.json 이 있어야 허용.
제외(§4): stimuli_manifest.csv 의 excluded=1 자극은 채점하지 않는다. 채점 결과로 자극·항목을 빼는 코드는 없다.
전사 원문은 화면·로그에 쓰지 않는다(ID·수치만).
V6 미세조정(turn 125, V4 인계 3항): score-ft — results/v2/phase3/models_ft.json(scripts/v2/rq3_ft_models.py 가 만들고 채점 전에 커밋)에
  등재된 best.pt(경로·sha256 확인)를 whisper-small 위에 올려 zeroth_dev·fleurs_dev 층(§3)만 CPU 로 채점 → results/v2/phase3/ft/scores_<name>.csv
  /usr/bin/python3 ~/.claude/skills/relay/scripts/relay_lock.py heavy -- <ROOT>/.venv/bin/python <ROOT>/scripts/v2/phase3_score.py score-ft --ft std__10h__s0 --split confirm --confirm-i-understand
  시험(시간 측정): ... score-ft --split develop --ckpt ckpt/<run>/best.pt --out-dir results/v2/phase5_pilot/rq3_timing_test
usage:
  <ROOT>/.venv/bin/python <ROOT>/scripts/v2/phase3_score.py selftest
  /usr/bin/python3 ~/.claude/skills/relay/scripts/relay_lock.py heavy -- <ROOT>/.venv/bin/python <ROOT>/scripts/v2/phase3_score.py score --model whisper-small --split develop --backend cpu
  bash <ROOT>/tools/mps_guard/mps_run.sh <guard.json> -- <ROOT>/.venv/bin/python <ROOT>/scripts/v2/phase3_score.py score --model whisper-small --split develop --backend mps
"""
import argparse
import csv
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
ROOT = os.path.dirname(os.path.dirname(HERE))
P3 = os.path.join(ROOT, "results", "v2", "phase3")
SWAP = {0: 15, 15: 0, 3: 16, 16: 3, 7: 17, 17: 7, 12: 14, 14: 12}   # 초성 색인 ㄱ↔ㅋ ㄷ↔ㅌ ㅂ↔ㅍ ㅈ↔ㅊ
ASP = {15, 16, 17, 14}
LEN = {0, 3, 7, 12}


def git_head():
    return subprocess.run(["git", "-C", ROOT, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()


def swap_onset(text, ci):
    """text[ci] 음절의 초성만 평↔격. → (새 문자열, 원 범주 'lenis'|'aspirated')."""
    ch = text[ci]
    c = ord(ch) - 0xAC00
    if not 0 <= c < 11172:
        raise ValueError("목표 위치가 한글 음절이 아니다")
    cho, rest = c // 588, c % 588
    if cho not in SWAP:
        raise ValueError("목표 초성이 평·격 파열음이 아니다")
    new = chr(0xAC00 + SWAP[cho] * 588 + rest)
    return text[:ci] + new + text[ci + 1:], ("aspirated" if cho in ASP else "lenis")


def selftest_swap():
    cases = [("가방", 0, "카방", "lenis"), ("밥을 먹다", 0, "팝을 먹다", "lenis"), ("닭", 0, "탉", "lenis"),
             ("철수", 0, "절수", "aspirated"), ("국 타", 2, "국 다", "aspirated"), ("편지", 0, "변지", "aspirated"),
             ("쾌청", 0, "괘청", "aspirated"), ("오늘 좋다", 3, "오늘 촣다", "lenis")]
    for s, ci, want, cat in cases:
        got, c = swap_onset(s, ci)
        assert got == want and c == cat, (s, got, want, c)
        back, _ = swap_onset(got, ci)
        assert back == s
    for bad, ci in (("사과", 0), ("까치", 0), ("짧다", 0), ("abc", 0), ("가 나", 1)):
        try:
            swap_onset(bad, ci)
            raise AssertionError(f"{bad} 가 통과됐다")
        except ValueError:
            pass
    return len(cases)


def load_texts():
    """item_id → (정규화 전사, char_idx). 화면에 내지 않는다."""
    import phase1_lib as P1
    ref = {}
    for l in open(os.path.join(ROOT, "data", "manifest.jsonl"), encoding="utf-8"):
        d = json.loads(l)
        if d["split"] != "test":
            ref[d["id"]] = d["ref"]
    for l in open(os.path.join(ROOT, "data", "cache", "v2_phase2", "train_ref.jsonl"), encoding="utf-8"):
        d = json.loads(l)
        ref[d["id"]] = d["ref"]
    ci = {}
    for f in ("results/v2/phase2/cachefix_ext/tokens.csv", "results/v2/phase3/fleurs_dev/tokens.csv"):
        for r in csv.DictReader(open(os.path.join(ROOT, f), encoding="utf-8")):
            if r["char_idx"] not in ("", None):
                ci[r["token_id"]] = (r["utt_id"], int(r["char_idx"]))
    return ref, ci, P1.normalize


class Scorer:
    def __init__(self, model_entry, device):
        import torch
        from transformers import WhisperForConditionalGeneration, WhisperProcessor
        self.torch, self.device = torch, device
        torch.set_grad_enabled(False)
        rev = model_entry["revision"]
        self.proc = WhisperProcessor.from_pretrained(model_entry["hf_repo"], revision=rev)
        self.m = WhisperForConditionalGeneration.from_pretrained(model_entry["hf_repo"], revision=rev,
                                                                 torch_dtype=torch.float32).to(device).eval()
        tok = self.proc.tokenizer
        pre = tok.convert_tokens_to_ids(["<|startoftranscript|>", "<|ko|>", "<|transcribe|>", "<|notimestamps|>"])
        assert pre == model_entry["prefix_ids"], "models.json prefix_ids 와 토크나이저가 다르다"
        self.prefix, self.eot, self.tok = pre, tok.convert_tokens_to_ids("<|endoftext|>"), tok
        assert self.eot == model_entry["eot_id"]

    def encode(self, audio):
        f = self.proc.feature_extractor(audio, sampling_rate=16000, return_tensors="pt").input_features.to(self.device)
        return self.m.model.encoder(f).last_hidden_state

    def logp(self, enc, text):
        ids = self.tok.encode(" " + text, add_special_tokens=False)
        seq = self.prefix + ids + [self.eot]
        d = self.torch.tensor([seq[:-1]], device=self.device)
        lg = self.m(encoder_outputs=(enc,), decoder_input_ids=d).logits[0].float()
        lp = self.torch.log_softmax(lg, -1).cpu().numpy()
        n0 = len(self.prefix) - 1
        tl = [float(lp[k][seq[k + 1]]) for k in range(n0, len(seq) - 1)]
        return dict(sum_eot=sum(tl), sum_noeot=sum(tl[:-1]), n_tok=len(ids))


def selftest_encoder_reuse(sc, audio, w, w2):
    """같은 인코더 출력을 W·W′ 에 쓴 값 = 각자 인코더를 다시 계산한 값."""
    e = sc.encode(audio)
    a, b = sc.logp(e, w), sc.logp(e, w2)
    a2, b2 = sc.logp(sc.encode(audio), w), sc.logp(sc.encode(audio), w2)
    d = max(abs(a["sum_eot"] - a2["sum_eot"]), abs(b["sum_eot"] - b2["sum_eot"]))
    assert d == 0.0 or (sc.device != "cpu" and d < 1e-5), f"인코더 재사용 값이 다르다: {d}"
    return d


def cmd_selftest(a):
    n = selftest_swap()
    print("W′ 단위 시험 통과", n, "예")
    if a.with_model:
        import soundfile as sf
        models = {m["name"]: m for m in json.load(open(os.path.join(P3, "models.json"), encoding="utf-8"))["models"]}
        sc = Scorer(models[a.with_model], "cpu")
        x, sr = sf.read(os.path.join(ROOT, "data", "cache", "v2_phase3_probe", "s1.wav"), dtype="float32")
        d = selftest_encoder_reuse(sc, x, "가방을 샀다", "카방을 샀다")
        print("인코더 재사용 단위 시험 통과(무관 TTS), 최대 차", d)


def stim_rules_committed():
    """⑤ 뒤에만 채점: stim_rules.json 이 git 에 있고 작업 트리와 같아야 한다."""
    r = subprocess.run(["git", "-C", ROOT, "status", "--porcelain", "--", "results/v2/phase3/stim_rules.json"], capture_output=True, text=True)
    t = subprocess.run(["git", "-C", ROOT, "ls-files", "--", "results/v2/phase3/stim_rules.json"], capture_output=True, text=True)
    return bool(t.stdout.strip()) and not r.stdout.strip()


def cmd_score(a):
    import soundfile as sf
    if not stim_rules_committed():
        sys.exit("stim_rules.json 이 커밋되지 않았거나 바뀌었다 — ⑤ 커밋 뒤에만 채점")
    rules = json.load(open(os.path.join(P3, "stim_rules.json"), encoding="utf-8"))
    if a.backend == "mps" and os.environ.get("PYTORCH_MPS_HIGH_WATERMARK_RATIO") != "0.3":
        sys.exit("mps 는 tools/mps_guard/mps_run.sh 안에서만")
    models = {m["name"]: m for m in json.load(open(os.path.join(P3, "models.json"), encoding="utf-8"))["models"]}
    me = models[a.model]
    main_out = os.path.join(P3, f"scores_{a.model}.csv")
    if a.split == "confirm":
        if not a.confirm_i_understand:
            sys.exit("confirm 은 --confirm-i-understand 가 있어야 한다(모델마다 한 번)")
        if not os.path.exists(os.path.join(P3, "precision_from_develop.json")):
            sys.exit("precision_from_develop.json 이 없다 — confirm 채점 전에 develop 정밀도부터(§7)")
        if os.path.exists(os.path.join(P3, f"ref_scores_{a.model}_confirm.csv")) or (
                os.path.exists(main_out) and any(r["split"] == "confirm" for r in csv.DictReader(open(main_out, encoding="utf-8")))):
            sys.exit(f"{a.model} confirm 은 이미 채점됐다 — 한 번만(§9)")
        if a.backend == "mps":
            chk = os.path.join(P3, f"backend_check_{a.model}.json")
            ok = os.path.exists(chk) and json.load(open(chk)).get("mps_allowed_for_confirm") is True
            if not ok:
                sys.exit("confirm 을 mps 로 하려면 amend_1 §3 조건(backend_check_<model>.json mps_allowed_for_confirm=true)")
        out = main_out
    else:
        os.makedirs(os.path.join(P3, "develop"), exist_ok=True)
        out = os.path.join(P3, "develop", f"scores_{a.model}_{a.backend}.csv")
        if os.path.exists(out):
            sys.exit(f"{os.path.relpath(out, ROOT)} 가 이미 있다. 다시 채점하려면 먼저 .bak-<시각> 으로 옮긴다")
    selftest_swap()
    man = [r for r in csv.DictReader(open(os.path.join(P3, "stimuli_manifest.csv"), encoding="utf-8"))
           if r["split"] == a.split and r["excluded"] == "0"]
    if a.limit:
        man = man[:a.limit]
    rp = os.path.join(P3, f"reference_manifest_rev{rules['stimulus_rules_rev']}.csv")
    refs = [r for r in csv.DictReader(open(rp, encoding="utf-8")) if r["split"] == a.split]
    if a.limit:
        refs = refs[:a.limit]
    ref, ci, norm = load_texts()
    sc = Scorer(me, a.backend)
    t0 = time.time()
    first = True
    rows = []
    for r in man:
        utt, k = ci[r["item_id"]]
        w = norm(ref[utt])
        w2, cat0 = swap_onset(w, k)
        assert cat0 == r["category"], f"{r['item_id']}: 정답 초성 범주가 항목 범주와 다르다"
        asp, len_ = (w2, w) if cat0 == "lenis" else (w, w2)
        x, sr = sf.read(os.path.join(ROOT, r["wav"]), dtype="float32")
        if first:
            selftest_encoder_reuse(sc, x, w, w2)
            first = False
        e = sc.encode(x)
        pa, pl = sc.logp(e, asp), sc.logp(e, len_)
        pw, pw2 = (pl, pa) if cat0 == "lenis" else (pa, pl)
        rows.append(dict(stim_id=r["stim_id"], item_id=r["item_id"], split=r["split"], stratum=r["stratum"],
                         L=pa["sum_eot"] - pl["sum_eot"], logp_W=pw["sum_eot"], logp_Wprime=pw2["sum_eot"],
                         L_noeot=pa["sum_noeot"] - pl["sum_noeot"], ntok_W=pw["n_tok"], ntok_Wprime=pw2["n_tok"],
                         ntok_diff=pw2["n_tok"] - pw["n_tok"], backend=a.backend, model=a.model, revision=me["revision"]))
    ref_rows = []
    for r in refs:
        utt, k = ci[r["item_id"]]
        w = norm(ref[utt])
        w2, cat0 = swap_onset(w, k)
        asp, len_ = (w2, w) if cat0 == "lenis" else (w, w2)
        x, sr = sf.read(os.path.join(ROOT, r["wav"]), dtype="float32")
        e = sc.encode(x)
        pa, pl = sc.logp(e, asp), sc.logp(e, len_)
        pw, pw2 = (pl, pa) if cat0 == "lenis" else (pa, pl)
        ref_rows.append(dict(item_id=r["item_id"], kind=r["kind"], split=r["split"], stratum=r["stratum"], category=cat0,
                             excluded_item=r["excluded_item"], L=pa["sum_eot"] - pl["sum_eot"], logp_W=pw["sum_eot"],
                             logp_Wprime=pw2["sum_eot"], L_noeot=pa["sum_noeot"] - pl["sum_noeot"], ntok_diff=pw2["n_tok"] - pw["n_tok"],
                             backend=a.backend, model=a.model))
    if ref_rows:
        rout = (os.path.join(P3, "develop", f"ref_scores_{a.model}_{a.backend}.csv") if a.split == "develop"
                else os.path.join(P3, f"ref_scores_{a.model}_confirm.csv"))
        with open(rout, "w", newline="", encoding="utf-8") as f:
            wr = csv.DictWriter(f, fieldnames=list(ref_rows[0].keys()))
            wr.writeheader()
            wr.writerows(ref_rows)
    cols = list(rows[0].keys())
    exists = os.path.exists(out)
    with open(out, "a" if exists else "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=cols)
        if not exists:
            wr.writeheader()
        wr.writerows(rows)
    n_all = len(rows) + len(ref_rows)
    log = dict(n_reference=len(ref_rows), seconds_per_stimulus=round((time.time() - t0) / max(1, n_all), 4),
               stim_rules_rev=rules["stimulus_rules_rev"], command=" ".join([".venv/bin/python", "scripts/v2/phase3_score.py"] + sys.argv[1:]), git_commit=git_head(),
               model=a.model, revision=me["revision"], split=a.split, backend=a.backend, n_stimuli=len(rows),
               seconds=round(time.time() - t0, 1), out=os.path.relpath(out, ROOT), started=time.strftime("%F %T", time.localtime(t0)))
    with open(os.path.join(P3, "score_runs.jsonl"), "a", encoding="utf-8") as f:
        f.write(json.dumps(log, ensure_ascii=False) + "\n")
    print(json.dumps({k: log[k] for k in ("model", "split", "backend", "n_stimuli", "seconds")}))


# ------------------------------------------------------------------ V6: 미세조정 체크포인트 채점 (V4 인계 3항, turn 125)
FT_STRATA = ("zeroth_dev", "fleurs_dev")   # prereg/v2_phase3.md §3: 미세조정 모델은 zeroth_train 층을 쓰지 않는다
FT_DIR = os.path.join(P3, "ft")


def sha256_file(p):
    import hashlib
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


class FTScorer(Scorer):
    """whisper-small(models.json 리비전) 위에 rq4_train.py 의 best.pt 를 올린다.
    f0 조건: extra.f0_adapter(Linear(2,d))를 encoder.layers[0] 입력에 더한다(rq4_train.py 와 같은 훅·같은 f0_feats).
    aux·aux_shuf: aux_head 는 인코더 출력만 읽으므로 디코더 로그확률에 영향이 없다 — 싣지 않는다(기록만)."""

    def __init__(self, base_entry, ft_entry, device):
        super().__init__(base_entry, device)
        torch = self.torch
        st = torch.load(os.path.join(ROOT, ft_entry["ckpt"]), map_location="cpu", weights_only=False)
        self.m.load_state_dict(st["model"], strict=True)   # 키가 하나라도 다르면 오류
        self.f0 = None
        self.extra_keys = sorted(st.get("extra", {}).keys())
        self.cur = {"f0": None}
        if "f0_adapter.weight" in st.get("extra", {}):
            d = self.m.config.d_model
            self.f0 = torch.nn.Linear(2, d)
            self.f0.weight.data.copy_(st["extra"]["f0_adapter.weight"])
            self.f0.bias.data.copy_(st["extra"]["f0_adapter.bias"])
            self.f0.to(device).eval()

            def pre_hook(mod, args, kwargs):
                if self.cur["f0"] is None:
                    return None
                add = self.f0(self.cur["f0"])
                if args:
                    return (args[0] + add,) + tuple(args[1:]), kwargs
                kwargs = dict(kwargs)
                kwargs["hidden_states"] = kwargs["hidden_states"] + add
                return args, kwargs
            self.m.model.encoder.layers[0].register_forward_pre_hook(pre_hook, with_kwargs=True)
        self.ckpt_step = st.get("step")
        self.ckpt_meta = {k: st.get(k) for k in ("run", "condition", "lr", "lam", "seed", "size", "step")}

    def encode(self, audio):
        if self.f0 is not None:
            from rq4_train import f0_feats
            self.cur["f0"] = self.torch.from_numpy(f0_feats(audio)[None]).to(self.device)
        try:
            return super().encode(audio)
        finally:
            self.cur["f0"] = None


def load_models_ft(path):
    d = json.load(open(path, encoding="utf-8"))
    return d, {e["name"]: e for e in d["entries"]}


def cmd_score_ft(a):
    """미세조정 체크포인트 채점. confirm 은 results/v2/phase3/models_ft.json 에 등재된 체크포인트(경로·sha256)만, CPU 만, 모델마다 한 번.
    develop 은 시험용(시간 측정 등): --ckpt 로 등재 안 된 체크포인트도 되지만 출력은 --out-dir(필수, results/v2/phase3/ft/ 밖)에만."""
    import soundfile as sf
    if a.backend != "cpu":
        sys.exit("미세조정 RQ3 채점은 CPU 만(amend_1 §3 기준 백엔드, turn 125 — 학습과 MPS 를 겹치지 않는다)")
    if not stim_rules_committed():
        sys.exit("stim_rules.json 이 커밋되지 않았거나 바뀌었다")
    rules = json.load(open(os.path.join(P3, "stim_rules.json"), encoding="utf-8"))
    base = {m["name"]: m for m in json.load(open(os.path.join(P3, "models.json"), encoding="utf-8"))["models"]}["whisper-small"]
    if a.split == "confirm":
        if a.ckpt or a.out_dir:
            sys.exit("confirm 은 models_ft.json 등재 체크포인트만, 출력 위치 고정")
        if not a.confirm_i_understand:
            sys.exit("confirm 은 --confirm-i-understand 가 있어야 한다(모델마다 한 번)")
        mf = os.path.join(P3, "models_ft.json")
        tr = subprocess.run(["git", "-C", ROOT, "status", "--porcelain", "--", "results/v2/phase3/models_ft.json"], capture_output=True, text=True).stdout.strip()
        ls = subprocess.run(["git", "-C", ROOT, "ls-files", "--", "results/v2/phase3/models_ft.json"], capture_output=True, text=True).stdout.strip()
        if not ls or tr:
            sys.exit("models_ft.json 이 커밋되지 않았거나 바뀌었다 — 채점 전에 커밋")
        _, ents = load_models_ft(mf)
        if a.ft not in ents:
            sys.exit(f"{a.ft} 는 models_ft.json 에 없다")
        ent = ents[a.ft]
        got = sha256_file(os.path.join(ROOT, ent["ckpt"]))
        if got != ent["ckpt_sha256"]:
            sys.exit(f"체크포인트 sha256 불일치: {got} ≠ {ent['ckpt_sha256']}")
        os.makedirs(FT_DIR, exist_ok=True)
        out = os.path.join(FT_DIR, f"scores_{a.ft}.csv")
        rout = os.path.join(FT_DIR, f"ref_scores_{a.ft}_confirm.csv")
        if os.path.exists(out) or os.path.exists(rout):
            sys.exit(f"{a.ft} confirm 은 이미 채점됐다 — 한 번만(§9)")
        runlog = os.path.join(FT_DIR, "score_runs.jsonl")
    else:
        if not a.out_dir:
            sys.exit("develop 은 --out-dir 필수(시험 출력)")
        od = os.path.join(ROOT, a.out_dir) if not os.path.isabs(a.out_dir) else a.out_dir
        if os.path.abspath(od).startswith(os.path.abspath(FT_DIR)):
            sys.exit("develop 시험 출력은 results/v2/phase3/ft/ 밖에")
        if a.ckpt:
            ent = dict(name=a.ft or os.path.basename(os.path.dirname(a.ckpt)), ckpt=os.path.relpath(os.path.join(ROOT, a.ckpt), ROOT))
            ent["ckpt_sha256"] = sha256_file(os.path.join(ROOT, ent["ckpt"]))
        else:
            _, ents = load_models_ft(os.path.join(P3, "models_ft.json"))
            ent = ents[a.ft]
        os.makedirs(od, exist_ok=True)
        out = os.path.join(od, f"scores_{ent['name']}_develop.csv")
        rout = os.path.join(od, f"ref_scores_{ent['name']}_develop.csv")
        if os.path.exists(out):
            sys.exit(f"{os.path.relpath(out, ROOT)} 가 이미 있다")
        runlog = os.path.join(od, "score_runs.jsonl")
    selftest_swap()
    man = [r for r in csv.DictReader(open(os.path.join(P3, "stimuli_manifest.csv"), encoding="utf-8"))
           if r["split"] == a.split and r["excluded"] == "0" and r["stratum"] in FT_STRATA]
    rp = os.path.join(P3, f"reference_manifest_rev{rules['stimulus_rules_rev']}.csv")
    refs = [r for r in csv.DictReader(open(rp, encoding="utf-8")) if r["split"] == a.split and r["stratum"] in FT_STRATA]
    if a.limit:
        man, refs = man[:a.limit], refs[:max(1, a.limit // 10)]
    ref, ci, norm = load_texts()
    t_load = time.time()
    sc = FTScorer(base, ent, "cpu")
    load_sec = time.time() - t_load
    t0 = time.time()
    rows, ref_rows, first = [], [], True
    for kind, lst in (("stim", man), ("ref", refs)):
        for r in lst:
            utt, k = ci[r["item_id"]]
            w = norm(ref[utt])
            w2, cat0 = swap_onset(w, k)
            if kind == "stim":
                assert cat0 == r["category"], f"{r['item_id']}: 범주 불일치"
            asp, len_ = (w2, w) if cat0 == "lenis" else (w, w2)
            x, sr = sf.read(os.path.join(ROOT, r["wav"]), dtype="float32")
            if first:
                selftest_encoder_reuse(sc, x, w, w2)
                first = False
            e = sc.encode(x)
            pa, pl = sc.logp(e, asp), sc.logp(e, len_)
            pw, pw2 = (pl, pa) if cat0 == "lenis" else (pa, pl)
            if kind == "stim":
                rows.append(dict(stim_id=r["stim_id"], item_id=r["item_id"], split=r["split"], stratum=r["stratum"],
                                 L=pa["sum_eot"] - pl["sum_eot"], logp_W=pw["sum_eot"], logp_Wprime=pw2["sum_eot"],
                                 L_noeot=pa["sum_noeot"] - pl["sum_noeot"], ntok_W=pw["n_tok"], ntok_Wprime=pw2["n_tok"],
                                 ntok_diff=pw2["n_tok"] - pw["n_tok"], backend="cpu", model=ent["name"], ckpt_sha256=ent["ckpt_sha256"]))
            else:
                ref_rows.append(dict(item_id=r["item_id"], kind=r["kind"], split=r["split"], stratum=r["stratum"], category=cat0,
                                     excluded_item=r["excluded_item"], L=pa["sum_eot"] - pl["sum_eot"], logp_W=pw["sum_eot"],
                                     logp_Wprime=pw2["sum_eot"], L_noeot=pa["sum_noeot"] - pl["sum_noeot"], ntok_diff=pw2["n_tok"] - pw["n_tok"],
                                     backend="cpu", model=ent["name"]))
    for path, rr in ((out, rows), (rout, ref_rows)):
        if rr:
            with open(path, "w", newline="", encoding="utf-8") as f:
                wr = csv.DictWriter(f, fieldnames=list(rr[0].keys()))
                wr.writeheader()
                wr.writerows(rr)
    n_all = len(rows) + len(ref_rows)
    import torch
    log = dict(model=ent["name"], ckpt=ent["ckpt"], ckpt_sha256=ent["ckpt_sha256"], ckpt_step=sc.ckpt_step, extra_modules=sc.extra_keys,
               f0_adapter=sc.f0 is not None, split=a.split, strata=list(FT_STRATA), backend="cpu", torch_threads=torch.get_num_threads(),
               n_stimuli=len(rows), n_reference=len(ref_rows), load_sec=round(load_sec, 1), seconds=round(time.time() - t0, 1),
               seconds_per_stimulus=round((time.time() - t0) / max(1, n_all), 4), stim_rules_rev=rules["stimulus_rules_rev"],
               command=" ".join([".venv/bin/python", "scripts/v2/phase3_score.py"] + sys.argv[1:]), git_commit=git_head(),
               out=os.path.relpath(out, ROOT), started=time.strftime("%F %T", time.localtime(t0)), ended=time.strftime("%F %T"))
    with open(runlog, "a", encoding="utf-8") as f:
        f.write(json.dumps(log, ensure_ascii=False) + "\n")
    print(json.dumps({k: log[k] for k in ("model", "split", "n_stimuli", "n_reference", "seconds", "seconds_per_stimulus", "load_sec")}))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("score-ft", help="V6 미세조정 체크포인트 채점(zeroth_dev·fleurs_dev 층만, CPU)")
    s.add_argument("--ft", default="", help="models_ft.json 의 name")
    s.add_argument("--split", required=True, choices=["develop", "confirm"])
    s.add_argument("--backend", default="cpu", choices=["cpu", "mps"])
    s.add_argument("--ckpt", default="", help="develop 시험 전용: 등재 안 된 체크포인트 경로")
    s.add_argument("--out-dir", default="", help="develop 시험 전용 출력 폴더")
    s.add_argument("--confirm-i-understand", action="store_true")
    s.add_argument("--limit", type=int, default=0)
    s = sub.add_parser("selftest")
    s.add_argument("--with-model", default=None)
    s = sub.add_parser("score")
    s.add_argument("--model", required=True, choices=["whisper-small", "whisper-large-v3", "whisper-large-v3-turbo"])
    s.add_argument("--split", required=True, choices=["develop", "confirm"])
    s.add_argument("--backend", default="cpu", choices=["cpu", "mps"])
    s.add_argument("--confirm-i-understand", action="store_true")
    s.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    {"selftest": cmd_selftest, "score": cmd_score, "score-ft": cmd_score_ft}[a.cmd](a)


if __name__ == "__main__":
    main()
