#!/usr/bin/env python3
"""V6 드라이버 (turn 125): 24 실행을 사람 없이 하나씩 돌리는 재개형 백그라운드 드라이버. 표준 라이브러리만(/usr/bin/python3).

상태는 디스크 두 파일에 있다. 감독이 바뀌어도 이 둘만 보면 된다.
  results/v2/finetune/order.json     실행 순서(학습 전에 커밋, `plan` 이 만든다)
  results/v2/finetune/progress.json  실행별 상태·시작·끝·rc·waited_sec·체크포인트 경로·dev_check 커밋, 드라이버 pid·멈춘 이유
한 실행 = scripts/v2/rq4_v6_run.py(시작 규칙 D-V5-15·19·20, rc=99 → b2×8 한 번) → tools/mps_guard/mps_run.sh → rq4_train.py
          --patience 2 --run-to-max --last-no-opt --eval-every 50 --save-at "" (best.pt + last.pt, 실행당 약 2.25 GB)
실행이 끝날 때마다(학습 rc=0 또는 발산):
  runs/<run>/dev_check.json(제외 규칙 §4: NaN·inf 또는 고른 체크포인트 dev CER > 14.6337%) · config_used.json(라벨 경로·sha, 결정성 주석) ·
  train_summary.json(gpu_hours·wired·대기) · aux 계열은 aux_mechanism.json(amend_4 §2.1) 을 쓰고 그 자리에서 파일 이름으로 커밋한다.
  제외되면 시드 +10 실행을 바로 뒤에 한 번 넣는다(+10 실행이 또 제외되면 넣지 않는다).
멈춤 규칙(다음 실행으로 넘어가지 않고 드라이버 전체가 멈춘다 — progress.json halted 에 이유):
  rc=3(시작 대기 6 h 초과, blocked_*) · 가드가 두 번 죽임(4×4 와 b2×8 모두 rc=99) · 그 밖의 학습 오류(rc≠0, 발산 아님) ·
  디스크 여유 − 다음 실행 필요량 < 20 GiB(지우거나 옮기지 않는다) · dev_check 커밋 실패.
재시작: 드라이버를 다시 띄우면 done·excluded 실행은 건너뛴다. 상태가 running 인데 pid 가 없으면(재부팅·kill) interrupted 로 보고
  실행 폴더를 results/v2/finetune/runs_interrupted/, 체크포인트를 ckpt/<run>.interrupted-<시각> 으로 옮긴 뒤(지우지 않음) 처음부터 다시 돈다.
  (가드 kill 이 아니므로 «같은 설정 재시도 금지»에 걸리지 않는다 — rc=99 와 구분)
축소 규칙(pilot.json plan.reduction_rule): 마지막 크기 블록(10h) 첫 실행 직전에 V5 사용 + 지금까지 V6 MPS + 남은 학습 예상 + test 디코딩
  전부 > 72 h 면 §6.7 다음 분기(10h 시드 2 를 뺀다)를 적용하고 reduction_check.json 을 커밋한다. 계산 시간만 쓴다.
test 디코딩은 이 드라이버에 없다(다음 단계, 24 dev_check 커밋 확인 뒤).

usage:
  /usr/bin/python3 <ROOT>/scripts/v2/rq4_v6_driver.py plan                 # order.json 만들기(커밋은 사람이)
  nohup /usr/bin/python3 <ROOT>/scripts/v2/rq4_v6_driver.py run --sizes 1h > <ROOT>/results/v2/finetune/driver_stdout.log 2>&1 &
  /usr/bin/python3 <ROOT>/scripts/v2/rq4_v6_driver.py status
  시험: run --dry-run --out <시험 폴더> [--fake name=cer:15|nan …] [--wrapper-extra name='--wired-max 0.1 …'] [--max-runs N] [--min-free-gib G] [--budget-h H]
"""
import argparse, fcntl, glob, hashlib, json, math, os, shlex, shutil, signal, subprocess, sys, time

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
FT = os.path.join(ROOT, "results", "v2", "finetune")
PILOT = os.path.join(ROOT, "results", "v2", "phase5_pilot", "pilot.json")
COND = ("std", "aux", "f0", "aux_shuf")
EXCL_CER = 14.6337            # zeroshot dev CER 9.6337 + 5 pp (pilot.json plan.exclusion_threshold_dev_cer)
ZEROSHOT_DEV = "results/v2/phase5_pilot/zeroshot_dev.json"
RUN_GB = 2.26                 # best.pt 1.126 GB + last.pt(옵티마이저 없음) 1.126 GB (V5 실측 파일 크기)
DETERMINISM = ("MPS 는 같은 시드라도 비트 단위로 같은 결과를 보장하지 않는다. 그래서 시드 사이 차이 = 학습 시드 효과(초기 순서·드롭아웃) + "
               "MPS 비결정성이다. 같은 시드를 다시 돌려 둘을 가르지 않았다")
EXTRA_MPS_GUARDS = ["results/v2/phase5_pilot/rq3_timing_test/guard*.json",          # V6 에 쓴 시험 MPS 시간(축소 계산에 넣는다)
                    "results/v2/finetune/explore_oldlr/*/guard*.json",               # D-V6-17 옛 설정 aux__1h__s0
                    "results/v2/phase5_pilot/newlr/runs/*/guard*.json"]              # amend_5 파일럿 학습·f0 기제 측정
NEWLR_SELECT = os.path.join(ROOT, "results", "v2", "phase5_pilot", "newlr_select.json")
LR_GRID = (3e-5, 3e-4, 3e-3)
F0_MECH_THRESH = 4


def now():
    return time.strftime("%Y-%m-%dT%H:%M:%S")


def rel(p):
    return os.path.relpath(p, ROOT)


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def git(*a):
    r = subprocess.run(["git", "-C", ROOT, *a], capture_output=True, text=True)
    return r.returncode, (r.stdout + r.stderr).strip()


def jload(p, default=None):
    try:
        return json.load(open(p, encoding="utf-8"))
    except FileNotFoundError:
        return default


def jdump(p, d):
    os.makedirs(os.path.dirname(p), exist_ok=True)
    tmp = p + ".tmp"
    json.dump(d, open(tmp, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    os.replace(tmp, p)


# ------------------------------------------------------------------ 순서
def rotate(seq, k):
    k %= len(seq)
    return list(seq[k:]) + list(seq[:k])


def plan_order():
    """시드가 바깥, 조건이 안쪽. 조건 순서는 시드마다 한 칸씩 돌린다(라틴 회전) — 10h 블록은 2 칸 더 돌려 1h 와 같은 위치가 되지 않게.
    이유는 reports/phase4_run.md §3: 시드 2 축소(§6.7)가 오면 시드 0·1 이 네 조건 모두 끝나 있고, 조건과 시간대·다른 세션 부하가
    한 방향으로 겹치지 않는다."""
    pl = jload(PILOT)
    sizes, seeds = pl["plan"]["sizes"], pl["plan"]["seeds"]
    runs = []
    for bi, sz in enumerate(sizes):
        for s in seeds:
            for c in rotate(COND, s + 2 * bi):
                runs.append(dict(name=f"{c}__{sz}__s{s}", condition=c, size=sz, seed=s, block=sz, rerun_of=None))
    return dict(runs=runs, n_runs_planned=len(runs), sizes=sizes, seeds=seeds,
                rule="크기 블록 1h → 10h(확증 크기, 마지막). 블록 안에서 시드 0 → 1 → 2, 시드 안에서 조건은 라틴 회전(시드 k: COND 를 k + 2·블록번호 칸 돌림)",
                common_args=common_args_doc(), plan_source="results/v2/phase5_pilot/pilot.json plan", made=now(),
                command="/usr/bin/python3 scripts/v2/rq4_v6_driver.py plan", git_commit=git("rev-parse", "HEAD")[1])


def common_args_doc():
    pl = jload(PILOT)["plan"]
    return dict(lr=pl["lr"], max_steps=pl["max_steps"], patience=pl["patience"], eval_every=pl["eval_every"], lam=pl["lambda_aux"],
                micro_batch="4x4 (래퍼가 정함, rc=99 면 2x8 한 번)", run_to_max=True, last_no_opt=True, save_at="", extra_eval="")


def train_args(r, out_root, lr_new=None):
    pl = jload(PILOT)["plan"]
    rd = os.path.join(out_root, "runs", r["name"])
    a = ["--condition", r["condition"], "--size", r["size"], "--seed", str(r["seed"]), "--lr", str(pl["lr"]),
         "--max-steps", str(pl["max_steps"]), "--patience", str(pl["patience"]), "--run-to-max", "--last-no-opt",
         "--eval-every", str(pl["eval_every"]), "--extra-eval", "", "--save-at", "",
         "--run", r["name"], "--out-dir", rel(os.path.join(rd, "train")), "--curve", rel(os.path.join(rd, "curve.json"))]
    if r["condition"] in ("aux", "aux_shuf"):
        a += ["--lam", str(pl["lambda_aux"]), "--aux-labels", f"data/cache/v2_rq4_aux/{r['size']}/labels"]
    if r["condition"] == "aux_shuf":
        a += ["--aux-perm", f"results/v2/phase5_pilot/aux_labels_{r['size']}/aux_shuf_perm.json"]
    if lr_new is not None:      # prereg/v2_amend_5.md: 새 모듈 묶음 학습률(묶음별 자르기는 rq4_train.py 가 늘 한다)
        a += ["--lr-new", repr(float(lr_new))]
    # 파일럿(D-V6-27)과 확증 크기가 아닌 확증 실행(1h, D-V6-30)은 best.pt 만 — 2차(마지막 체크포인트) 분석은 확증 크기(10h)만(amend_4 §2.2)
    if r.get("kind") == "pilot" or (r.get("kind") == "confirm" and r["size"] != pl["confirm_size"].split()[0]):
        a += ["--save-ckpt", "best"]
    return a


def npy_body_sha(p):
    """npy 머리(매직·판·머리 길이·사전)를 건너뛴 배열 본문의 sha256 = rq4_aux_labels.py 의 sha256(lab.tobytes())."""
    b = open(p, "rb").read()
    assert b[:6] == b"\x93NUMPY", p
    hl = int.from_bytes(b[8:10], "little") if b[6] == 1 else int.from_bytes(b[8:12], "little")
    off = (10 if b[6] == 1 else 12) + hl
    assert b"'fortran_order': False" in b[:off], p
    return hashlib.sha256(b[off:]).hexdigest()


def label_info(r):
    """aux 라벨: 1h 는 1h 정렬, 10h 는 full 정렬(D-V5-17). 라벨 파일마다 배열 본문 sha256 을 labels_sha256.txt 와 대조한다."""
    if r["condition"] not in ("aux", "aux_shuf"):
        return None
    sz = r["size"]
    d = os.path.join(ROOT, "data", "cache", "v2_rq4_aux", sz, "labels")
    listf = os.path.join(ROOT, "results", "v2", "phase5_pilot", f"aux_labels_{sz}", "labels_sha256.txt")
    want = dict(l.split()[::-1] for l in open(listf) if l.strip())
    bad = [k for k, v in want.items() if not os.path.isfile(os.path.join(d, k + ".npy")) or npy_body_sha(os.path.join(d, k + ".npy")) != v]
    summ = jload(os.path.join(ROOT, "results", "v2", "phase5_pilot", f"aux_labels_{sz}", "labels_summary.json"), {})
    info = dict(dir=rel(d), n_files=len(want), mismatched=len(bad), labels_sha256_list=rel(listf), labels_sha256_list_sha=sha(listf),
                labels_sha256_of_list=summ.get("labels_sha256_of_list"),
                source=("1h 정렬(λ 탐색과 같은 라벨)" if sz == "1h" else "full 정렬에서 자른 라벨") + " — D-V5-17, pilot.json plan.aux_labels.note")
    if r["condition"] == "aux_shuf":
        pf = os.path.join(ROOT, "results", "v2", "phase5_pilot", f"aux_labels_{sz}", "aux_shuf_perm.json")
        pj = jload(pf)
        assert pj["size"] == sz
        info["perm"] = dict(file=rel(pf), file_sha256=sha(pf), map_sha256=pj["map_sha256"], n=pj["n"], n_fixed_points=pj["n_fixed_points"])
    return info


# ------------------------------------------------------------------ 상태
class Driver:
    def __init__(self, a):
        self.a = a
        self.out = os.path.join(ROOT, a.out) if not os.path.isabs(a.out) else a.out
        self.v2 = bool(getattr(a, "order", ""))
        self.order_p = (os.path.join(ROOT, a.order) if not os.path.isabs(a.order) else a.order) if self.v2 else os.path.join(self.out, "order.json")
        if self.v2 and a.dry_run:   # 시험: order_v2 를 시험 폴더로 복사해 쓴다
            self.order_p = os.path.join(self.out, os.path.basename(self.order_p))
        self.prog_p = os.path.join(self.out, "progress_v2.json" if self.v2 else "progress.json")   # D-V6-25: 옛 progress.json 은 그대로
        self.select_p = os.path.join(self.out, "newlr_select.json") if a.dry_run else NEWLR_SELECT
        self.log_p = os.path.join(self.out, "driver.log")
        self.fake = dict(x.split("=", 1) for x in (a.fake or []))
        self.wextra = dict(x.split("=", 1) for x in (a.wrapper_extra or []))
        self.child = None

    def log(self, msg):
        line = f"[{now()}] {msg}"
        print(line, flush=True)
        with open(self.log_p, "a", encoding="utf-8") as f:
            f.write(line + "\n")

    def root_of(self, r):
        if r.get("kind") == "pilot":
            return os.path.join(self.out, "pilot_newlr") if self.a.dry_run else os.path.join(ROOT, r["out"])
        return self.out

    def lr_new_of(self, r):
        """파일럿 = 격자 값. 확증 = newlr_select.json(커밋된 것)의 aux·f0 값. std 는 None."""
        if r["condition"] == "std":
            return None
        if r.get("kind") == "pilot":
            return r["lr_new"]
        sel = jload(self.select_p)
        if not sel:
            return "missing"
        if not self.a.dry_run:
            rs = rel(self.select_p)
            if not git("log", "--format=%H", "--", rs)[1] or git("status", "--porcelain", "--", rs)[1]:
                return "missing"
        return sel["selected"]["aux" if r["condition"] in ("aux", "aux_shuf") else "f0"]["lr_new"]

    def load(self):
        self.order = jload(self.order_p)
        if not self.order:
            sys.exit(f"{rel(self.order_p)} 없음 — plan 먼저")
        if self.v2:   # order_v2.json: pilot + confirm
            runs = [dict(r) for r in self.order["pilot"]] + [dict(r) for r in self.order["confirm"]]
            self.order = dict(self.order, runs=runs, sizes=["1h", "10h"])
        self.prog = jload(self.prog_p, None) or dict(runs={}, history=[])
        for r in self.order["runs"]:
            self.prog["runs"].setdefault(r["name"], dict(status="pending", condition=r["condition"], size=r["size"], seed=r["seed"]))
        for r in self.prog.get("added_runs", []):
            self.prog["runs"].setdefault(r["name"], dict(status="pending", condition=r["condition"], size=r["size"], seed=r["seed"]))

    def save(self):
        self.prog["updated"] = now()
        jdump(self.prog_p, self.prog)

    def all_runs(self):
        """order.json 순서 + 제외 뒤 넣은 +10 실행(원 실행 바로 뒤)."""
        out = []
        added = {r["rerun_of"]: r for r in self.prog.get("added_runs", [])}
        for r in self.order["runs"]:
            out.append(r)
            if r["name"] in added:
                out.append(added[r["name"]])
        return out

    def halt(self, why, **kw):
        self.prog["driver"]["status"] = "halted"
        self.prog["halted"] = dict(reason=why, at=now(), **kw)
        self.save()
        self.log(f"멈춤: {why} {kw}")

    # -------------------------------------------------------------- 재시작 처리
    def recover(self):
        for name, st in self.prog["runs"].items():
            if st["status"] in ("running", "waiting"):
                pid = st.get("wrapper_pid")
                alive = False
                if pid:
                    try:
                        os.kill(pid, 0)
                        alive = True
                    except OSError:
                        pass
                if alive:
                    sys.exit(f"{name} 의 래퍼 pid {pid} 가 아직 살아 있다 — 드라이버를 겹쳐 띄우지 않는다")
                ts = time.strftime("%Y%m%dT%H%M%S")
                moved = []
                rr = next((x for x in self.all_runs() if x["name"] == name), {})
                rd = os.path.join(self.root_of(rr), "runs", name)
                if os.path.isdir(rd):
                    dst = os.path.join(self.out, "runs_interrupted", f"{name}.{ts}")
                    os.makedirs(os.path.dirname(dst), exist_ok=True)
                    shutil.move(rd, dst)
                    moved.append([rel(rd), rel(dst)])
                for ck in glob.glob(os.path.join(ROOT, "ckpt", name)) + glob.glob(os.path.join(ROOT, "ckpt", name + "_retry_b2x8")):
                    if not self.a.dry_run:
                        dst = f"{ck}.interrupted-{ts}"
                        shutil.move(ck, dst)
                        moved.append([rel(ck), rel(dst)])
                hist = st.get("interrupted_history", []) + [dict(at=ts, prev_status=st["status"], started=st.get("started"), moved=moved)]
                self.prog["runs"][name] = dict(status="pending", condition=st["condition"], size=st["size"], seed=st["seed"], interrupted_history=hist)
                self.log(f"{name}: 이전 드라이버가 끝내지 못함(pid 없음) → interrupted, 옮김 {moved}, 처음부터 다시")
        self.save()

    # -------------------------------------------------------------- 디스크·예산
    def disk_ok(self):
        free = shutil.disk_usage(ROOT).free / 2**30
        need = RUN_GB * 1e9 / 2**30   # 파일럿(best 만)도 보수적으로 같은 값
        return free - need >= self.a.min_free_gib, round(free, 1), round(need, 2)

    def mps_hours_so_far(self):
        tot = 0.0
        files = glob.glob(os.path.join(self.out, "runs", "*", "guard*.json")) + glob.glob(os.path.join(self.out, "runs_interrupted", "*", "guard*.json"))
        for pat in EXTRA_MPS_GUARDS:
            files += glob.glob(os.path.join(ROOT, pat))
        for g in files:
            d = jload(g, {})
            tot += d.get("elapsed_sec", 0) / 3600
        return tot, [rel(f) for f in files]

    def reduction_check(self, block):
        pl = jload(PILOT)
        pj = pl["projection"]
        spent_v5 = pj["v5_spent_mps_h"]
        v6_so_far, files = self.mps_hours_so_far()
        done = {n: s for n, s in self.prog["runs"].items() if s["status"] in ("done", "excluded") and s.get("gpu_hours")}
        remaining = [r for r in self.all_runs() if self.prog["runs"][r["name"]]["status"] == "pending"]
        per = {}
        for r in remaining:
            meas = [s["gpu_hours"] for s in done.values() if s["condition"] == r["condition"]]
            # 측정값(같은 조건 V6 실행 평균) × 10h/1h 학습 시간 비(견적) — 없으면 견적. test 디코딩 몫은 아래에서 따로 센다
            est = pj["per_run_h"][r["size"]][r["condition"]] - pj["test_decode_sec_per_run"] * (1 + pj["margin"]) / 3600
            if meas:
                ratio = pj["per_run_h"][r["size"]][r["condition"]] / pj["per_run_h"][done_size(done, r["condition"])][r["condition"]]
                est = sum(meas) / len(meas) * ratio
            per[r["name"]] = round(est, 3)
        n_runs = len([r for r in self.all_runs() if self.prog["runs"][r["name"]]["status"] in ("done", "pending")])
        test_h = (pj["zeroshot_test_h"] + n_runs * pj["test_decode_sec_per_run"] * (1 + pj["margin"]) / 3600
                  + sum(1 for r in self.all_runs() if r["size"] == block and self.prog["runs"][r["name"]]["status"] in ("done", "pending"))
                  * pj["test_decode_sec_per_run"] * (1 + pj["margin"]) / 3600)
        total = spent_v5 + v6_so_far + sum(per.values()) + test_h
        budget = self.a.budget_h
        rc = dict(block=block, at=now(), v5_spent_h=spent_v5, v6_mps_so_far_h=round(v6_so_far, 3), v6_guard_files=files,
                  remaining_train_h=round(sum(per.values()), 2), remaining_by_run=per, test_decode_all_h=round(test_h, 2),
                  total_h=round(total, 2), budget_h=budget, over=total > budget,
                  rule=pl["plan"]["reduction_rule"], note="계산 시간만 쓴다. test 전사는 아직 없다")
        return rc

    # -------------------------------------------------------------- 한 실행
    def run_one(self, r):
        name = r["name"]
        st = self.prog["runs"][name]
        rd = os.path.join(self.root_of(r), "runs", name)
        os.makedirs(rd, exist_ok=True)
        lrn = self.lr_new_of(r) if self.v2 else None
        if lrn == "missing":
            self.halt("η_new 없음 — newlr_select.json 이 커밋되지 않았다(파일럿·선택 뒤에만 확증)", run=name)
            return False
        targs = train_args(r, self.root_of(r), lrn)
        st["lr_new"] = lrn
        lab = label_info(r) if not self.a.dry_run or r["condition"] in ("aux", "aux_shuf") else None
        if lab and lab["mismatched"]:
            self.halt("aux 라벨 sha256 불일치", run=name, mismatched=lab["mismatched"])
            return False
        cmd = ["/usr/bin/python3", os.path.join(ROOT, "scripts", "v2", "rq4_v6_run.py"), "--guard", rel(os.path.join(rd, "guard.json")),
               "--run-dir", rel(rd)]
        if self.a.dry_run:
            cmd += ["--dry-run"]
        cmd += shlex.split(self.wextra.get(name, ""))
        cmd += ["--"] + targs
        st.update(status="waiting", started=now(), cmd=" ".join(shlex.quote(c) for c in cmd).replace(ROOT + "/", ""), attempt=st.get("attempt", 0) + 1)
        st.pop("ended", None)
        t0 = time.time()
        with open(os.path.join(rd, "driver_stdout.log"), "a", encoding="utf-8") as lf:
            self.child = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, cwd=ROOT, start_new_session=False)
            st["wrapper_pid"] = self.child.pid
            self.save()
            self.log(f"{name}: 시작(래퍼 pid {self.child.pid})")
            while True:
                try:
                    rc = self.child.wait(timeout=30)
                    break
                except subprocess.TimeoutExpired:
                    cv = jload(os.path.join(rd, "curve.json"), None) or jload(os.path.join(rd, "curve_retry_b2x8.json"), None)
                    if cv:
                        st["status"] = "running"
                        ev = cv.get("evals") or []
                        st["last_eval"] = None if not ev else {k: ev[-1].get(k) for k in ("step", "dev_loss", "dev_cer_all", "wired_gb")}
                        st["curve_status"] = cv.get("status")
                        self.save()
        self.child = None
        st["wall_sec"] = round(time.time() - t0, 1)
        st["rc"] = rc
        st["ended"] = now()
        launch = jload(os.path.join(rd, "launch.json"), {}) or jload(os.path.join(rd, "launch_dryrun.json"), {})
        st["waited_sec"] = launch.get("waited_sec")
        st["start_reason"] = launch.get("start_reason")
        atts = launch.get("attempts", [])
        st["attempt_rcs"] = [x.get("rc") for x in atts]
        if str(launch.get("start_reason", "")).startswith("blocked"):
            st["status"] = "blocked"
            self.save()
            self.halt(f"rc=3 시작 막힘({launch.get('start_reason')}, 대기 {launch.get('waited_sec')} s)", run=name)
            return False
        if len(atts) >= 2 and atts[-1].get("rc") == 99:
            st["status"] = "guard_killed_twice"
            self.save()
            self.halt("가드가 4×4·b2×8 둘 다 죽임(rc=99 두 번) — 같은 설정 재시도 금지", run=name)
            return False
        retried = len(atts) >= 2
        suffix = "_retry_b2x8" if retried else ""
        curve_p = os.path.join(rd, f"curve{suffix}.json")
        if self.a.dry_run:
            self.fake_curve(r, curve_p, suffix)
        cv = jload(curve_p, {})
        diverged = cv.get("status") == "diverged"
        if rc not in (0, None) and not diverged:
            st["status"] = "failed"
            self.save()
            self.halt(f"학습 오류 rc={rc}(발산 아님) — 로그 {rel(os.path.join(rd, 'driver_stdout.log'))}", run=name)
            return False
        return self.finish(r, rd, cv, suffix, launch, lab)

    def fake_curve(self, r, curve_p, suffix):
        """dry-run: 학습 없이 dev_check 분기를 시험하는 가짜 곡선(FAKE 표시). 실제 곡선 형식과 같은 키만."""
        f = self.fake.get(r["name"], "")
        tok = dict(t.split(":", 1) for t in f.split(",") if ":" in t)
        cer = float(tok.get("cer", 9.3))
        auxce = float(tok.get("auxce", 1.0))
        ev = [dict(step=s, dev_loss=0.5 - 0.01 * s / 50, dev_cer_all=cer) for s in (50, 100, 150, 200, 250)]
        cv = dict(FAKE="dry-run", status="ok", evals=ev, intervals=[dict(n_steps=50, sec_per_step=0.0, train_loss_mean=0.4)],
                  selected=dict(step=100, dev_loss=0.48, file=f"ckpt/{r['name']}{suffix}/best.pt", patience_stop_step=200),
                  last_ckpt=f"ckpt/{r['name']}{suffix}/last.pt", final_step=250, train_hours=1.0, git_commit="dry", command="dry",
                  model="openai/whisper-small", revision="973afd24965f72e36ca33b3055d56a652f456b4d")
        if f == "nan" or tok.get("nan"):
            cv["status"] = "diverged"
            cv["diverged_at"] = dict(step=120, loss=float("nan"), grad_norm=float("nan"))
            cv["evals"] = ev[:2]
        if r["condition"] in ("aux", "aux_shuf"):
            ae = dict(target=dict(ce=auxce, prior_entropy_ce=0.49, acc=0.6, majority_acc=0.86, recall={}), true_labels={})
            cv["aux_eval_step0"] = ae
            for e in cv["evals"]:
                e["aux_eval"] = ae
        jdump(curve_p, cv)

    def finish(self, r, rd, cv, suffix, launch, lab):
        name = r["name"]
        st = self.prog["runs"][name]
        ev = cv.get("evals", [])
        nonfinite = cv.get("status") == "diverged" or any(not math.isfinite(e.get("dev_loss", 0)) for e in ev) or \
            any(not math.isfinite(i.get("train_loss_mean", 0)) for i in cv.get("intervals", []))
        sel = cv.get("selected") or {}
        sel_ev = next((e for e in ev if e["step"] == sel.get("step")), None)
        cer = None if sel_ev is None else sel_ev.get("dev_cer_all")
        zs = jload(os.path.join(ROOT, ZEROSHOT_DEV), {})
        zs_cer = (zs.get("evals") or [{}])[0].get("dev_cer_all")
        excluded = bool(nonfinite or cer is None or not math.isfinite(cer) or cer > EXCL_CER)
        reason = ("학습 손실·dev 손실 NaN·inf(발산)" if nonfinite else
                  "고른 체크포인트의 dev CER 없음" if cer is None else
                  f"dev CER {cer} > {EXCL_CER}" if cer > EXCL_CER else None)
        dc = dict(run=name, condition=r["condition"], size=r["size"], seed=r["seed"], rerun_of=r.get("rerun_of"),
                  selected=dict(step=sel.get("step"), dev_loss=sel.get("dev_loss"), file=sel.get("file"), patience_stop_step=sel.get("patience_stop_step")),
                  dev_cer_selected=cer, dev_cer_split="dev 426(v1 dev clean: Zeroth 200·FLEURS 226), CER = D1 ÷ N(rq4_train.py)",
                  zeroshot_dev_cer=zs_cer, threshold_dev_cer=EXCL_CER, nonfinite=nonfinite, excluded=excluded, reason=reason,
                  rule="prereg/v2_phase4.md §4 시드 실행 제외 규칙(NaN·inf 또는 dev CER > zeroshot + 5 pp). test 전사를 만들기 전에 판정",
                  curve=rel(os.path.join(rd, f"curve{suffix}.json")), retried_b2x8=bool(suffix), made=now(),
                  dry_run=self.a.dry_run, command="/usr/bin/python3 scripts/v2/rq4_v6_driver.py run (finish)",
                  git_commit=git("rev-parse", "HEAD")[1])
        jdump(os.path.join(rd, "dev_check.json"), dc)
        guard_files = sorted(glob.glob(os.path.join(rd, "guard*.json")))
        gd = [jload(g, {}) for g in guard_files]
        ok_guard = jload(os.path.join(rd, f"guard{suffix}.json"), {})
        tc = jload(os.path.join(rd, "train", f"{name}{suffix}", "config_used.json"), {})
        cfg = dict(condition=r["condition"], size=r["size"], seed=r["seed"], train_hours=cv.get("train_hours", tc.get("train_hours")),
                   model=cv.get("model"), revision=cv.get("revision"), git_commit=cv.get("git_commit"), command=cv.get("command"),
                   wrapper_command=st.get("cmd"), train_run_name=f"{name}{suffix}", micro_batch="2x8" if suffix else "4x4",
                   hyper=common_args_doc(), aux_labels=lab, n_train_utts=cv.get("n_train_utts"), added_params=cv.get("added_params"),
                   ckpt_selected=sel.get("file"), ckpt_last=cv.get("last_ckpt"), rq4_train_config=tc or None,
                   order_index=next((i for i, x in enumerate(self.all_runs()) if x["name"] == name), None),
                   determinism=DETERMINISM, driver_git_commit=git("rev-parse", "HEAD")[1], dry_run=self.a.dry_run,
                   lr_new=st.get("lr_new"), kind=r.get("kind", "confirm"),
                   clip_rule="묶음마다 노름 1.0(prereg/v2_amend_5.md, D-V6-23)" if self.v2 else "전체 파라미터 노름 1.0(amend_5 전)")
        jdump(os.path.join(rd, "config_used.json"), cfg)
        summ = dict(run=name, gpu_hours=round(ok_guard.get("elapsed_sec", 0) / 3600, 4),
                    gpu_hours_note="성공한 시도의 guard 벽시계(학습+dev 평가+체크포인트 저장). 시작 대기·잠금 대기는 넣지 않는다(D-V5-19)",
                    gpu_hours_killed_attempts=round(sum(g.get("elapsed_sec", 0) for g, f in zip(gd, guard_files) if f != os.path.join(rd, f"guard{suffix}.json")) / 3600, 4),
                    wired_peak_gb=ok_guard.get("wired_peak_gb"), wired_base_gb=ok_guard.get("wired_base_gb"), waited_sec=launch.get("waited_sec"),
                    wall_sec=st.get("wall_sec"), sec_per_step_mean=(round(sum(i["sec_per_step"] * i["n_steps"] for i in cv.get("intervals", [])) /
                                                                     max(1, sum(i["n_steps"] for i in cv.get("intervals", []))), 3)),
                    final_step=cv.get("final_step"), soft_trims=len(cv.get("soft_trims", [])))
        jdump(os.path.join(rd, "train_summary.json"), summ)
        files = [os.path.join(rd, x) for x in ("dev_check.json", "config_used.json", "train_summary.json")] + guard_files + \
            [p for p in (os.path.join(rd, "launch.json"), os.path.join(rd, f"curve{suffix}.json")) if os.path.isfile(p)]
        if r["condition"] in ("aux", "aux_shuf"):
            sel_ae = None if sel_ev is None else sel_ev.get("aux_eval")
            last = next((e for e in reversed(ev) if e["step"] == cv.get("final_step")), None)
            mech = dict(run=name, rule="prereg/v2_amend_4.md §2.1 — 고정 64 학습 발화(학습 자료 안), 학습 시작·확증 체크포인트·마지막(250)",
                        step0=cv.get("aux_eval_step0"), selected=dict(step=sel.get("step"), aux_eval=sel_ae),
                        last=dict(step=cv.get("final_step"), aux_eval=None if last is None else last.get("aux_eval")),
                        selected_ce_minus_prior=None if not sel_ae else round(sel_ae["target"]["ce"] - sel_ae["target"]["prior_entropy_ce"], 5))
            jdump(os.path.join(rd, "aux_mechanism.json"), mech)
            files.append(os.path.join(rd, "aux_mechanism.json"))
        st.update(status="excluded" if excluded else "done", dev_cer_selected=cer, excluded=excluded, reason=reason,
                  selected_step=sel.get("step"), ckpt_best=sel.get("file"), ckpt_last=cv.get("last_ckpt"),
                  gpu_hours=summ["gpu_hours"], wired_peak_gb=summ["wired_peak_gb"], retried_b2x8=bool(suffix))
        ok = self.commit(name, files, f"V6 {name}: dev_check(excluded={excluded}, dev CER {cer}) · config_used · guard · curve")
        if not ok:
            return False
        if excluded and r["seed"] < 10 and r.get("kind") != "pilot":
            nr = dict(name=f"{r['condition']}__{r['size']}__s{r['seed'] + 10}", condition=r["condition"], size=r["size"], seed=r["seed"] + 10,
                      block=r["block"], rerun_of=name)
            self.prog.setdefault("added_runs", []).append(nr)
            self.prog["runs"].setdefault(nr["name"], dict(status="pending", condition=nr["condition"], size=nr["size"], seed=nr["seed"]))
            self.log(f"{name}: 제외({reason}) → {nr['name']} 를 바로 뒤에 넣음(한 번)")
        self.save()
        self.log(f"{name}: 끝 status={st['status']} dev CER {cer} gpu_h {summ['gpu_hours']} 커밋 {st.get('dev_check_commit')}")
        if r.get("kind") == "pilot" and r["condition"] == "f0" and not excluded:
            return self.f0_mech(r, rd, sel.get("file"))
        return True

    def f0_mech(self, r, rd, ckpt):
        """amend_5 §1.2 f0 기제 측정: 학습 바로 뒤, 같은 연구의 다른 MPS 가 없을 때(드라이버가 순서대로 돌리므로 없다), mps_run.sh 안에서."""
        name = r["name"]
        st = self.prog["runs"][name]
        outp = os.path.join(rd, "f0_mech.json")
        guard = os.path.join(rd, "guard_f0mech.json")
        if self.a.dry_run:
            f = self.fake.get(name + ":mech", "flips:0")
            n = int(f.split(":")[1])
            jdump(outp, dict(FAKE="dry-run", n_changed=n, threshold=F0_MECH_THRESH, passed=n >= F0_MECH_THRESH, adapter_to_hidden_ratio=None))
            rc = 0
        else:
            cmd = ["bash", os.path.join(ROOT, "tools", "mps_guard", "mps_run.sh"), rel(guard), "--", os.path.join(ROOT, ".venv", "bin", "python"),
                   os.path.join(ROOT, "scripts", "v2", "rq4_f0_mech.py"), "--ckpt", ckpt, "--out", rel(outp)]
            self.log(f"{name}: f0 기제 측정 시작")
            with open(os.path.join(rd, "driver_stdout.log"), "a", encoding="utf-8") as lf:
                rc = subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT, cwd=ROOT).returncode
        st["f0_mech_rc"] = rc
        m = jload(outp, {})
        st["f0_mech"] = dict(n_changed=m.get("n_changed"), passed=m.get("passed"), ratio=m.get("adapter_to_hidden_ratio"))
        self.save()
        if rc != 0:
            self.halt(f"f0 기제 측정 실패 rc={rc}", run=name)
            return False
        files = [p for p in (outp, guard) if os.path.isfile(p)]
        return self.commit(name, files, f"V6 amend_5 파일럿 {name}: f0 기제 측정 n_changed={m.get('n_changed')}/64 passed={m.get('passed')}")

    def select_newlr(self):
        """amend_5 §1.2 선택 순서: (4) 제외·발산 값 빼기 → (1) 기제 통과만 → (2) dev CER 최저, 0.05 pp 동점이면 작은 값 → (3) 통과 없음이면 가장 큰 값."""
        res = dict(rule="prereg/v2_amend_5.md §1.2", grid=list(LR_GRID), tie_pp=0.05, made=now(), candidates={}, selected={},
                   command="rq4_v6_driver.py run --order … --phase pilot (선택)", git_commit=git("rev-parse", "HEAD")[1], dry_run=self.a.dry_run)
        for c in ("aux", "f0"):
            cand = []
            for r in self.order["pilot"]:
                if r["condition"] != c:
                    continue
                rd = os.path.join(self.root_of(r), "runs", r["name"])
                dc = jload(os.path.join(rd, "dev_check.json"), {})
                if c == "aux":
                    mj = jload(os.path.join(rd, "aux_mechanism.json"), {})
                    v = mj.get("selected_ce_minus_prior")
                    mech = dict(selected_ce_minus_prior=v, passed=(v is not None and v < 0))
                else:
                    mj = jload(os.path.join(rd, "f0_mech.json"), {})
                    mech = dict(n_changed=mj.get("n_changed"), adapter_to_hidden_ratio=mj.get("adapter_to_hidden_ratio"), passed=bool(mj.get("passed")))
                cand.append(dict(name=r["name"], lr_new=r["lr_new"], excluded=dc.get("excluded", True), dev_cer=dc.get("dev_cer_selected"),
                                 selected_step=(dc.get("selected") or {}).get("step"), mechanism=mech))
            pool = [x for x in cand if not x["excluded"] and x["dev_cer"] is not None]
            passed = [x for x in pool if x["mechanism"]["passed"]]
            if passed:
                best = min(x["dev_cer"] for x in passed)
                pick = min((x for x in passed if x["dev_cer"] <= best + 0.05), key=lambda x: x["lr_new"])
                how = "기제 통과 값 중 dev CER 최저(0.05 pp 동점이면 작은 값)"
            elif pool:
                pick = max(pool, key=lambda x: x["lr_new"])
                how = "기제 조건을 만족한 값이 격자에 없었다 → 남은 값 중 가장 큰 값(격자는 넓히지 않음)"
            else:
                pick, how = None, "모든 값이 제외됨"
            res["candidates"][c] = cand
            res["selected"][c] = dict(lr_new=None if pick is None else pick["lr_new"], from_run=None if pick is None else pick["name"], how=how,
                                      mechanism_passed_any=bool(passed))
        res["selected"]["aux_shuf"] = dict(res["selected"]["aux"], how="aux 값을 그대로(amend_5 §1.1)")
        return res

    def commit(self, name, files, msg):
        st = self.prog["runs"][name]
        if self.a.dry_run:
            st["dev_check_commit"] = "dry-run(커밋 안 함)"
            st["would_commit"] = [rel(f) for f in files]
            return True
        rels = [rel(f) for f in files]
        for k in range(12):
            rc1, o1 = git("add", "--", *rels)
            rc2, o2 = git("commit", "-q", "-m", msg + "\n\nCo-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>", "--", *rels) if rc1 == 0 else (rc1, o1)
            if rc1 == 0 and rc2 == 0:
                st["dev_check_commit"] = git("log", "-1", "--format=%H", "--", rels[0])[1]
                return True
            if "index.lock" not in (o1 + o2):
                break
            time.sleep(5)
        self.halt("dev_check 커밋 실패", run=name, git=(o1 + " " + o2)[-400:])
        return False

    # -------------------------------------------------------------- 루프
    def run(self):
        os.makedirs(self.out, exist_ok=True)
        lk = open(os.path.join(self.out, "driver.lock"), "w")
        try:
            fcntl.flock(lk, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            sys.exit("다른 드라이버가 돌고 있다(driver.lock)")
        self.load()
        self.prog["driver"] = dict(pid=os.getpid(), started=now(), host=os.uname().nodename, status="running", sizes=self.a.sizes,
                                   phase=getattr(self.a, "phase", "") or None, order=rel(self.order_p),
                                   dry_run=self.a.dry_run, log=rel(self.log_p), command=" ".join(sys.argv).replace(ROOT + "/", ""))
        self.prog.pop("halted", None)
        self.recover()
        signal.signal(signal.SIGTERM, self.on_term)
        sizes = self.a.sizes.split(",")
        n_started = 0
        last_block = self.order["sizes"][-1]
        phase = getattr(self.a, "phase", "") if self.v2 else ""
        for r in self.all_runs():
            st = self.prog["runs"][r["name"]]
            if phase == "pilot" and r.get("kind") != "pilot":
                continue
            if phase == "confirm" and r.get("kind") == "pilot":
                continue
            if r["size"] not in sizes or st["status"] in ("done", "excluded", "skipped_reduction"):
                continue
            if st["status"] in ("blocked", "guard_killed_twice", "failed"):
                self.halt(f"{r['name']} 가 {st['status']} 상태 — 감독 판단 전에는 넘어가지 않는다", run=r["name"])
                return 2
            if r["size"] == last_block and r.get("kind") != "pilot" and "reduction_check" not in self.prog:
                rc = self.reduction_check(last_block)
                self.prog["reduction_check"] = rc
                if rc["over"]:
                    for x in self.all_runs():
                        if x["size"] == last_block and x["seed"] in (2, 12):
                            self.prog["runs"][x["name"]]["status"] = "skipped_reduction"
                    self.log(f"축소: 합계 {rc['total_h']} h > {rc['budget_h']} → §6.7 시드 2 분기({last_block} 시드 2 제외)")
                p = os.path.join(self.out, "reduction_check.json")
                jdump(p, rc)
                if not self.a.dry_run:
                    if not self.commit_plain([p], f"V6 축소 점검({last_block} 블록 직전): 합계 {rc['total_h']} h, over={rc['over']}"):
                        return 2
                self.save()
                if self.prog["runs"][r["name"]]["status"] == "skipped_reduction":
                    continue
            ok, free, need = self.disk_ok()
            if not ok:
                self.halt(f"디스크 여유 {free} GiB − 다음 실행 {need} GiB < {self.a.min_free_gib} GiB(지우거나 옮기지 않는다)", run=r["name"], free_gib=free)
                return 2
            if self.a.max_runs and n_started >= self.a.max_runs:
                self.prog["driver"]["status"] = "stopped_max_runs"
                self.save()
                self.log(f"--max-runs {self.a.max_runs} 도달")
                return 0
            n_started += 1
            if not self.run_one(r):
                return 2
        if phase == "pilot":   # D-V6-26: 파일럿 6 + f0 기제 3 뒤 선택을 계산·커밋하고 멈춘다
            sel = self.select_newlr()
            jdump(self.select_p, sel)
            if not self.a.dry_run and not self.commit_plain([self.select_p], f"V6 amend_5 η_new 선택: aux {sel['selected']['aux']['lr_new']} · f0 {sel['selected']['f0']['lr_new']}"):
                return 2
            self.prog["driver"]["status"] = "pilot_done"
            self.prog["driver"]["ended"] = now()
            self.prog["newlr_select"] = {k: v["lr_new"] for k, v in sel["selected"].items()}
            self.save()
            self.log(f"파일럿 끝 — 선택 {self.prog['newlr_select']}, 멈춤(확증은 감독이 띄운다, D-V6-26)")
            return 0
        self.prog["driver"]["status"] = "block_done"
        self.prog["driver"]["ended"] = now()
        self.save()
        self.log(f"끝: {sizes} 블록 완료")
        return 0

    def commit_plain(self, files, msg):
        rels = [rel(f) for f in files]
        for k in range(12):
            rc1, o1 = git("add", "--", *rels)
            rc2, o2 = git("commit", "-q", "-m", msg + "\n\nCo-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>", "--", *rels) if rc1 == 0 else (rc1, o1)
            if rc1 == 0 and rc2 == 0:
                return True
            if "index.lock" not in (o1 + o2):
                break
            time.sleep(5)
        self.halt("커밋 실패", files=rels, git=(o1 + " " + o2)[-400:])
        return False

    def on_term(self, *_):
        self.log("SIGTERM — 자식(래퍼)은 그대로 두고 드라이버만 멈춘다. 다시 띄우면 그 실행은 interrupted 처리된다")
        self.prog["driver"]["status"] = "terminated"
        self.save()
        sys.exit(143)


def done_size(done, cond):
    for s in done.values():
        if s["condition"] == cond:
            return s["size"]
    return "1h"


def cmd_plan(a):
    out = os.path.join(ROOT, a.out) if not os.path.isabs(a.out) else a.out
    p = os.path.join(out, "order.json")
    if os.path.exists(p) and not a.force:
        sys.exit(f"{rel(p)} 가 이미 있다")
    jdump(p, plan_order())
    print(rel(p))


def cmd_status(a):
    out = os.path.join(ROOT, a.out) if not os.path.isabs(a.out) else a.out
    pr = jload(os.path.join(out, "progress_v2.json" if getattr(a, "v2", False) else "progress.json"), {})
    print(json.dumps(pr.get("driver"), ensure_ascii=False))
    if pr.get("halted"):
        print("halted:", json.dumps(pr["halted"], ensure_ascii=False))
    for n, s in pr.get("runs", {}).items():
        print(f"{n:22s} {s['status']:18s} rc={s.get('rc')} cer={s.get('dev_cer_selected')} gpu_h={s.get('gpu_hours')} last={s.get('last_eval')}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for n in ("plan", "run", "status"):
        s = sub.add_parser(n)
        s.add_argument("--out", default=rel(FT))
        if n == "status":
            s.add_argument("--v2", action="store_true", help="progress_v2.json 을 본다")
        if n == "plan":
            s.add_argument("--force", action="store_true")
        if n == "run":
            s.add_argument("--sizes", default="1h")
            s.add_argument("--dry-run", action="store_true")
            s.add_argument("--fake", nargs="*", help="dry-run: name=cer:<값> | name=nan")
            s.add_argument("--wrapper-extra", nargs="*", help="dry-run: name='<래퍼 인자>'")
            s.add_argument("--max-runs", type=int, default=0)
            s.add_argument("--min-free-gib", type=float, default=20.0)
            s.add_argument("--budget-h", type=float, default=72.0)
            s.add_argument("--order", default="", help="D-V6-25: results/v2/finetune/order_v2.json(파일럿+확증). 주면 progress_v2.json 을 쓴다")
            s.add_argument("--phase", default="", choices=["", "pilot", "confirm"], help="order_v2: pilot(끝나면 선택·커밋·멈춤) | confirm")
    a = ap.parse_args()
    if a.cmd == "run" and not a.dry_run and os.path.abspath(os.path.join(ROOT, a.out)) != os.path.abspath(FT):
        sys.exit("실제 실행은 results/v2/finetune 에만")
    if a.cmd == "run" and a.dry_run and os.path.abspath(os.path.join(ROOT, a.out)) == os.path.abspath(FT):
        sys.exit("dry-run 은 시험 폴더에(--out)")
    if a.cmd == "plan":
        return cmd_plan(a)
    if a.cmd == "status":
        return cmd_status(a)
    return Driver(a).run()


if __name__ == "__main__":
    sys.exit(main())
