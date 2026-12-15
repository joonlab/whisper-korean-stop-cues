#!/usr/bin/env python3
"""V6 학습 뒤 1단계 (turn 126): RQ4 test 디코딩 — prereg/v2_phase4.md §3·§4 «순서 확인», v2_amend_4.md §2.2·§2.4.

게이트(gate, test 를 쓰는 모든 명령의 첫 줄)
  1. order.json 의 계획 실행 24개 각각: runs/<run>/dev_check.json 이 git 에 커밋돼 있고 작업 트리와 같다.
     excluded=true 면 시드 +10 실행(runs/<c>__<sz>__s<seed+10>/dev_check.json)도 커밋돼 있어야 한다(+10 이 또 제외면 그대로 빠짐, §4).
     축소(reduction_check.json over=true)로 뺀 10h 시드 2 는 reduction_check.json 커밋으로 대신한다.
  2. results/v2/finetune/order.json · results/v2/phase5_pilot/pilot.json · prereg/v2_amend_4.md · prereg/v2_phase4.md 가 커밋돼 있고,
     위 모든 첫 커밋 시각 < 지금.
  3. 학습이 돌고 있지 않다: 이 연구의 rq4_train.py 프로세스 없음, progress.json driver.status 가 running 이 아님.
  4. results/v2/finetune/test/ 에 이미 있는 파일은 모두 이 게이트를 통과한 뒤 만든 것이어야 한다(gate_pass.json 보다 앞선 파일이 있으면 실패).
  하나라도 어기면 **아무 파일도 만들지 않고** rc=2 로 끝난다(gate 결과도 test/ 에 쓰지 않는다 — --report 로 준 경로에만).
디코딩(§3): 탐욕 beam 1, ko, transcribe, 타임스탬프 없음, 이전 문맥 없음, max_new_tokens 200, 30 s 패딩, 배치 8(rq4_train.py evaluate 와 같다).
  층: clean = data/manifest.jsonl test(= results/v2/overlap/nonoverlap_eval_ids.txt 839), noisy = data/noisy/manifest_noisy.jsonl 의 같은 ID.
  대상 순서: zeroshot(test/hyp/zeroshot__0h__s0__<층>.jsonl) → 확증 체크포인트(dev_check selected.file → test/hyp/<run>__<층>.jsonl)
             → 확증 크기 실행의 마지막 체크포인트(last.pt → test/hyp_last/<run>__<층>.jsonl). 제외된 실행은 디코딩하지 않는다.
  MPS 는 tools/mps_guard/mps_run.sh 안에서만(실행마다 guard 파일 results/v2/finetune/decode_guards/). 이미 있는 파일은 건너뛴다(재개).
시험(dev-dryrun): --split dev 만, 출력은 results/v2/phase5_pilot/v6_post_test/ 아래만, CPU, --limit 발화 수. test 오디오를 읽지 않는다.
usage:
  /usr/bin/python3 <ROOT>/scripts/v2/rq4_test_decode.py gate [--report <json>]
  /usr/bin/python3 <ROOT>/scripts/v2/rq4_test_decode.py run                  # 게이트 → 대상마다 mps_run.sh → decode-one
  <ROOT>/.venv/bin/python <ROOT>/scripts/v2/rq4_test_decode.py dev-dryrun --ckpt ckpt/<run>/best.pt --name <이름> --limit 8 --threads 2
"""
import argparse, glob, json, os, subprocess, sys, time

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
FT = os.path.join(ROOT, "results", "v2", "finetune")
TEST = os.path.join(FT, "test")
POST_TEST = os.path.join(ROOT, "results", "v2", "phase5_pilot", "v6_post_test")
MODEL, REVISION = "openai/whisper-small", "973afd24965f72e36ca33b3055d56a652f456b4d"
COMMITTED_BEFORE = ["results/v2/finetune/order.json", "results/v2/finetune/order_v2.json", "results/v2/phase5_pilot/pilot.json",
                    "results/v2/phase5_pilot/newlr_select.json", "prereg/v2_amend_4.md", "prereg/v2_amend_5.md", "prereg/v2_phase4.md"]   # turn 132: order_v2·amend_5·newlr_select 추가
MIN_FREE_GIB = 20.0


def git(*a):
    r = subprocess.run(["git", "-C", ROOT, *a], capture_output=True, text=True)
    return r.returncode, r.stdout.strip()


def inside(p, d):
    p, d = os.path.realpath(p), os.path.realpath(d)
    return p == d or p.startswith(d + os.sep)


def first_commit_ts(rel):
    rc, out = git("log", "--format=%ct", "--reverse", "--", rel)
    return int(out.splitlines()[0]) if out else None


def first_commit(rel):
    rc, out = git("log", "--format=%h %cI", "--reverse", "--", rel)
    return out.splitlines()[0].split() if out else [None, None]


def free_gib():
    import shutil
    return shutil.disk_usage(ROOT).free / 2**30


def clean_in_tree(rel):
    return not git("status", "--porcelain", "--", rel)[1]


# ------------------------------------------------------------------ 게이트
def gate(ft=FT):
    """→ (ok, report). 파일을 만들지 않는다."""
    now = time.time()
    fails, items = [], []
    order = json.load(open(os.path.join(ft, "order.json"), encoding="utf-8")) if os.path.isfile(os.path.join(ft, "order.json")) else None
    if order is None:
        return False, dict(ok=False, fails=["order.json 없음"])
    for rel in COMMITTED_BEFORE:
        t = first_commit_ts(rel)
        if t is None:
            fails.append(f"커밋 안 됨: {rel}")
        elif t >= now:
            fails.append(f"첫 커밋이 지금보다 앞서지 않음: {rel}")
        elif not clean_in_tree(rel):
            fails.append(f"작업 트리가 커밋과 다름: {rel}")
        h, iso = first_commit(rel)
        items.append(dict(file=rel, first_commit_ts=t, first_commit=h, first_commit_time=iso))
    red = os.path.join(ft, "reduction_check.json")
    reduced = set()
    if os.path.isfile(red):
        rj = json.load(open(red, encoding="utf-8"))
        rrel = os.path.relpath(red, ROOT)
        if first_commit_ts(rrel) is None or not clean_in_tree(rrel):
            fails.append("reduction_check.json 미커밋")
        elif rj.get("over"):
            reduced = {r["name"] for r in order["runs"] if r["size"] == rj["block"] and r["seed"] == 2}
    included = []
    for r in order["runs"]:
        if r["name"] in reduced:
            items.append(dict(run=r["name"], status="skipped_reduction"))
            continue
        chain = [r["name"], f"{r['condition']}__{r['size']}__s{r['seed'] + 10}"]
        for k, name in enumerate(chain):
            rel = os.path.relpath(os.path.join(ft, "runs", name, "dev_check.json"), ROOT)
            if not os.path.isfile(os.path.join(ROOT, rel)):
                fails.append(f"dev_check 없음: {rel}")
                break
            t = first_commit_ts(rel)
            if t is None or t >= now or not clean_in_tree(rel):
                fails.append(f"dev_check 미커밋 또는 바뀜: {rel}")
                break
            dc = json.load(open(os.path.join(ROOT, rel), encoding="utf-8"))
            h, iso = first_commit(rel)
            items.append(dict(run=name, dev_check=rel, first_commit_ts=t, first_commit=h, first_commit_time=iso, excluded=dc["excluded"]))
            if not dc["excluded"]:
                included.append(dict(name=name, condition=r["condition"], size=r["size"], seed=dc["seed"],
                                     best=dc["selected"]["file"], dev_check=rel))
                break
            if k == 1:
                items.append(dict(run=name, status="+10 도 제외 — 시드 수 감소(§4)"))
    out = subprocess.run(["ps", "-axo", "command="], capture_output=True).stdout
    keys = {p.encode() for p in (os.path.join(ROOT, "scripts", "v2", "rq4_train.py"),)}
    import unicodedata
    keys |= {unicodedata.normalize(f, k.decode()).encode() for k in list(keys) for f in ("NFC", "NFD")}
    if any(k in line for line in out.splitlines() for k in keys):
        fails.append("rq4_train.py 가 돌고 있다(학습 중)")
    for pn in ("progress.json", "progress_v2.json"):
        pr = os.path.join(ft, pn)
        if os.path.isfile(pr) and json.load(open(pr, encoding="utf-8")).get("driver", {}).get("status") == "running":
            fails.append(f"{pn} driver.status = running")
    fg = free_gib()
    if fg < MIN_FREE_GIB:
        fails.append(f"디스크 여유 {fg:.1f} GiB < {MIN_FREE_GIB} GiB(지우거나 옮기지 않는다 — 감독이 박준 결정으로)")
    gp = os.path.join(ft, "test", "gate_pass.json")
    existing = [p for p in glob.glob(os.path.join(ft, "test", "**", "*"), recursive=True) if os.path.isfile(p)]
    if existing:
        t0 = json.load(open(gp))["passed_ts"] if os.path.isfile(gp) else None
        early = [os.path.relpath(p, ROOT) for p in existing if t0 is None or os.path.getmtime(p) < t0]
        if early:
            fails.append(f"게이트 통과 전에 생긴 test 파일: {early[:3]}")
    rep = dict(ok=not fails, fails=fails, checked=items, included_runs=included, n_included=len(included), at=time.strftime("%F %T"),
               now_ts=int(now), test_dir_exists=os.path.isdir(os.path.join(ft, "test")), free_gib=round(fg, 1),
               rule="prereg/v2_phase4.md §4 순서 확인·amend_4 §2.4: pilot·order·amend_4·dev_check 커밋 < test 첫 파일")
    return not fails, rep


# ------------------------------------------------------------------ 모델·자료
def load_model(ckpt, device, threads=0):
    import torch
    from transformers import WhisperForConditionalGeneration, WhisperProcessor
    if threads:
        torch.set_num_threads(threads)
    proc = WhisperProcessor.from_pretrained(MODEL, revision=REVISION)
    tok = proc.tokenizer
    model = WhisperForConditionalGeneration.from_pretrained(MODEL, revision=REVISION)
    model.config.forced_decoder_ids = None
    model.generation_config.forced_decoder_ids = None
    meta = dict(ckpt=ckpt, step=None, extra=[])
    f0 = None
    cur = {"f0": None}
    if ckpt:
        st = torch.load(os.path.join(ROOT, ckpt), map_location="cpu", weights_only=False)
        model.load_state_dict(st["model"], strict=True)
        meta.update(step=st.get("step"), extra=sorted(st.get("extra", {}).keys()), run=st.get("run"), condition=st.get("condition"))
        if "f0_adapter.weight" in st.get("extra", {}):
            f0 = torch.nn.Linear(2, model.config.d_model)
            f0.weight.data.copy_(st["extra"]["f0_adapter.weight"])
            f0.bias.data.copy_(st["extra"]["f0_adapter.bias"])
    model.to(device).eval()
    if f0 is not None:
        f0.to(device).eval()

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
    return model, proc, tok, f0, cur, meta


def items(split, layer, limit=0):
    man = [json.loads(l) for l in open(os.path.join(ROOT, "data", "manifest.jsonl"), encoding="utf-8")]
    rows = sorted([d for d in man if d["split"] == split], key=lambda d: d["id"])
    if split == "test":
        ids = [l.strip() for l in open(os.path.join(ROOT, "results", "v2", "overlap", "nonoverlap_eval_ids.txt")) if l.strip()]
        assert sorted(ids) == [d["id"] for d in rows], "test 매니페스트와 nonoverlap_eval_ids 가 다르다"
    if layer == "noisy":
        nz = {d["id"]: d["audio"] for d in map(json.loads, open(os.path.join(ROOT, "data", "noisy", "manifest_noisy.jsonl"), encoding="utf-8"))}
        rows = [dict(d, audio=nz[d["id"]]) for d in rows]
    for d in rows:
        assert f"/{split}/" in d["audio"], d["audio"]   # 분할이 섞이지 않게
    return rows[:limit] if limit else rows


def decode(model, proc, tok, f0, cur, device, rows, bs=8):
    import numpy as np
    import soundfile as sf
    import torch
    sys.path.insert(0, os.path.join(ROOT, "scripts", "v2"))
    from rq4_train import f0_feats
    out = []
    with torch.no_grad():
        for i in range(0, len(rows), bs):
            ch = rows[i:i + bs]
            wav = [sf.read(os.path.join(ROOT, d["audio"]), dtype="float32")[0] for d in ch]
            feats = proc.feature_extractor(wav, sampling_rate=16000, return_tensors="pt").input_features.to(device)
            cur["f0"] = torch.from_numpy(np.stack([f0_feats(x) for x in wav])).to(device) if f0 is not None else None
            gen = model.generate(feats, language="ko", task="transcribe", num_beams=1, do_sample=False,
                                 return_timestamps=False, max_new_tokens=200, use_cache=True)
            cur["f0"] = None
            for d, h in zip(ch, tok.batch_decode(gen, skip_special_tokens=True)):
                out.append(dict(id=d["id"], hyp=h, status="ok"))
    return out


def write_jsonl(path, rows):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    os.replace(tmp, path)


# ------------------------------------------------------------------ 명령
def cmd_gate(a):
    ok, rep = gate()
    if a.report:
        p = os.path.join(ROOT, a.report) if not os.path.isabs(a.report) else a.report
        if inside(p, TEST):
            sys.exit("게이트 보고서를 test/ 에 쓰지 않는다")
        os.makedirs(os.path.dirname(p), exist_ok=True)
        json.dump(rep, open(p, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(json.dumps(dict(ok=ok, n_fails=len(rep["fails"]), fails=rep["fails"][:5], n_included=rep.get("n_included")), ensure_ascii=False))
    return 0 if ok else 2


def targets(rep):
    pl = json.load(open(os.path.join(ROOT, "results", "v2", "phase5_pilot", "pilot.json"), encoding="utf-8"))
    confirm = pl["plan"]["confirm_size"].split()[0]
    t = [dict(kind="hyp", name="zeroshot__0h__s0", ckpt="")]
    t += [dict(kind="hyp", name=r["name"], ckpt=r["best"]) for r in rep["included_runs"]]
    t += [dict(kind="hyp_last", name=r["name"], ckpt=r["best"].replace("/best.pt", "/last.pt")) for r in rep["included_runs"] if r["size"] == confirm]
    return t


def cmd_run(a):
    ok, rep = gate()
    if not ok:
        print(json.dumps(dict(ok=False, fails=rep["fails"][:10]), ensure_ascii=False))
        return 2
    os.makedirs(os.path.join(TEST, "hyp"), exist_ok=True)
    os.makedirs(os.path.join(TEST, "hyp_last"), exist_ok=True)
    gp = os.path.join(TEST, "gate_pass.json")
    if not os.path.isfile(gp):
        rep["passed_ts"] = time.time()
        json.dump(rep, open(gp, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    gdir = os.path.join(FT, "decode_guards")
    os.makedirs(gdir, exist_ok=True)
    for t in targets(rep):
        outs = [os.path.join(TEST, t["kind"], f"{t['name']}__{l}.jsonl") for l in ("clean", "noisy")]
        if all(os.path.isfile(o) for o in outs):
            continue
        if free_gib() < MIN_FREE_GIB:
            print(f"멈춤: 디스크 여유 {free_gib():.1f} GiB < {MIN_FREE_GIB} GiB")
            return 4
        cmd = ["bash", os.path.join(ROOT, "tools", "mps_guard", "mps_run.sh"), os.path.join(gdir, f"guard_{t['kind']}__{t['name']}.json"), "--",
               os.path.join(ROOT, ".venv", "bin", "python"), os.path.abspath(__file__), "decode-one", "--kind", t["kind"], "--name", t["name"],
               "--ckpt", t["ckpt"]]
        rc = subprocess.run(cmd).returncode
        if rc != 0:
            print(f"멈춤: {t['kind']} {t['name']} rc={rc}")
            return rc
    print("test 디코딩 끝")
    return 0


def cmd_decode_one(a):
    ok, rep = gate()
    if not ok:
        sys.exit("게이트 실패 — test 파일을 만들지 않는다: " + "; ".join(rep["fails"][:3]))
    if not os.path.isfile(os.path.join(TEST, "gate_pass.json")):
        sys.exit("gate_pass.json 없음 — run 으로만 부른다")
    if os.environ.get("PYTORCH_MPS_HIGH_WATERMARK_RATIO") != "0.3":
        sys.exit("MPS 는 mps_run.sh 안에서만")
    model, proc, tok, f0, cur, meta = load_model(a.ckpt, "mps")
    for layer in ("clean", "noisy"):
        o = os.path.join(TEST, a.kind, f"{a.name}__{layer}.jsonl")
        if os.path.isfile(o):
            continue
        t0 = time.time()
        rows = decode(model, proc, tok, f0, cur, "mps", items("test", layer))
        write_jsonl(o, rows)
        with open(os.path.join(TEST, "decode_log.jsonl"), "a", encoding="utf-8") as f:
            f.write(json.dumps(dict(kind=a.kind, name=a.name, layer=layer, n=len(rows), sec=round(time.time() - t0, 1), ckpt=a.ckpt,
                                    ckpt_step=meta["step"], extra=meta["extra"], git_commit=git("rev-parse", "HEAD")[1], at=time.strftime("%F %T")),
                               ensure_ascii=False) + "\n")
    return 0


def cmd_dev_dryrun(a):
    out = os.path.join(ROOT, a.out) if not os.path.isabs(a.out) else a.out
    if not inside(out, POST_TEST) or inside(out, TEST):
        sys.exit("dev-dryrun 출력은 results/v2/phase5_pilot/v6_post_test/ 아래만")
    os.makedirs(out, exist_ok=True)
    t0 = time.time()
    model, proc, tok, f0, cur, meta = load_model(a.ckpt, "cpu", threads=a.threads)
    res = dict(meta, split="dev", device="cpu", threads=a.threads, layers={})
    for layer in ("clean", "noisy"):
        rows = items("dev", layer, a.limit)
        t1 = time.time()
        hyp = decode(model, proc, tok, f0, cur, "cpu", rows, bs=4)
        p = os.path.join(out, f"{a.name}__{layer}.jsonl")
        write_jsonl(p, hyp)
        res["layers"][layer] = dict(n=len(hyp), sec=round(time.time() - t1, 1), file=os.path.relpath(p, ROOT))
    res.update(seconds=round(time.time() - t0, 1), command=" ".join(sys.argv).replace(ROOT + "/", ""), git_commit=git("rev-parse", "HEAD")[1])
    json.dump(res, open(os.path.join(out, f"{a.name}__decode_meta.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(json.dumps({k: res[k] for k in ("layers", "seconds")}, ensure_ascii=False))
    return 0


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("gate")
    s.add_argument("--report", default="")
    sub.add_parser("run")
    s = sub.add_parser("decode-one")
    s.add_argument("--kind", choices=["hyp", "hyp_last"], required=True)
    s.add_argument("--name", required=True)
    s.add_argument("--ckpt", default="")
    s = sub.add_parser("dev-dryrun")
    s.add_argument("--ckpt", default="")
    s.add_argument("--name", required=True)
    s.add_argument("--limit", type=int, default=8)
    s.add_argument("--threads", type=int, default=2)
    s.add_argument("--out", default=os.path.relpath(os.path.join(POST_TEST, "dev_dryrun"), ROOT))
    a = ap.parse_args()
    return {"gate": cmd_gate, "run": cmd_run, "decode-one": cmd_decode_one, "dev-dryrun": cmd_dev_dryrun}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
