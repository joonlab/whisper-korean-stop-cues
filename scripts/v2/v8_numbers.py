#!/usr/bin/env python3
"""v8_numbers.py — 원고 수치 매크로 생성기 (V8, turn 145).

spec(scripts/v2/v8_numbers_spec.tsv) → 원자료 JSON 을 key 로 따라가 값을 꺼내
  paper/numbers_v2.tex   (\\newcommand{\\X}{값})
  paper/claims_v2.csv    (macro,value,source,key,scale,status,unit,definition)
를 같은 실행에서 쓴다. 그 전에 results/v2/stats/v8_paper_alias.json(reexpression)을 만든다:
원 키에 '.' 이 들어 있거나(모델 버전) 여러 키의 합(4층 합)이라 판정기가 직접 못 따라가는 값만 담고,
모든 별칭 값은 원 JSON·git 에서 다시 계산해 assert 로 묶는다(손으로 쓴 값 0).

usage:
  .venv/bin/python scripts/v2/v8_numbers.py          # 생성 + 자체 대조
  .venv/bin/python scripts/v2/v8_numbers.py --check  # 생성하지 않고 대조만
규칙(판정기 check_v2.py paper_checks 와 같다):
  - 매크로 이름은 영문자만. 값에 중괄호 없음. 값에는 수만(단위는 본문에서).
  - 음수는 '$-$', 부호 칸 sign 이면 양수에 '+'. 천 단위 쉼표(정수만).
  - 대조: 값에서 [^0-9.\\-eE] 를 지운 수 a, JSON×scale 을 b 라 하면 |a-b| ≤ 0.5·10^-자릿수.
"""
import csv, hashlib, json, os, re, subprocess, sys
from decimal import Decimal, ROUND_HALF_UP

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
SPEC = os.path.join(ROOT, "scripts/v2/v8_numbers_spec.tsv")
NUMS = os.path.join(ROOT, "paper/numbers_v2.tex")
CLAIMS = os.path.join(ROOT, "paper/claims_v2.csv")
ALIAS = os.path.join(ROOT, "results/v2/stats/v8_paper_alias.json")
FORBIDDEN_SOURCES = ("results/v2/decode_baseline/dev/selection.json",)  # 인계 9 (D-V7-22·23)
STATUSES = {"confirmatory", "prespecified_secondary", "post_hoc", "reexpression", "desc"}


def P(rel):
    return os.path.join(ROOT, rel)


def git(*a):
    return subprocess.run(["git", "-C", ROOT] + list(a), capture_output=True, text=True).stdout.strip()


def follow(d, key):
    cur = d
    for part in [x for x in re.split(r"\.", key) if x]:
        cur = cur[int(part)] if isinstance(cur, list) else cur[part]
    return cur


def sha(rel):
    return hashlib.sha256(open(P(rel), "rb").read()).hexdigest()


# ------------------------------------------------------------------ 별칭
def build_alias():
    src_rq = "results/v2/stats/rq1_rq2_cluster_ci.json"
    src_k = "results/v2/stats/old_jkl_reexpress.json"
    rq = json.load(open(P(src_rq), encoding="utf-8"))
    jk = json.load(open(P(src_k), encoding="utf-8"))
    layers = ["wl3|clean", "wl3|noisy", "wl3t|clean", "wl3t|noisy"]
    keys_fix = [f"rq2_series.{l}|C2|g38f.fixed" for l in layers]
    keys_tot = [f"rq2_series.{l}|C2|g38f.series_C0" for l in layers]
    fixed = sum(rq["rq2_series"][f"{l}|C2|g38f"]["fixed"] for l in layers)
    total = sum(rq["rq2_series"][f"{l}|C2|g38f"]["series_C0"] for l in layers)
    # 다른 경로(rq1 층별 num)로 분모를 다시 센다: RQ1 의 test 계열 혼동 수 합과 같아야 한다.
    total_rq1 = sum(rq["rq1"][f"{l}|test"]["share_of_char_errors"]["num"] for l in layers)
    assert total == total_rq1, (total, total_rq1)
    mv = jk["k_model_versions"]
    def model(prefix, contains):
        ks = [k for k in mv if k.startswith(prefix) and contains in k]
        assert len(ks) == 1, ks
        return ks[0]
    k_strong, k_cheap, k_judge = model("gemini|", "3.8-flash"), model("gemini|", "flash-lite"), model("openrouter|", "jev")
    dates = sorted({d for k in (k_strong, k_cheap, k_judge) for d in mv[k]["dates"]})
    assert len(dates) == 1, dates
    pf = "prereg/v2_phase3.md"
    h_full = git("log", "--format=%H", "--reverse", "--", pf).splitlines()[0]
    h4 = git("log", "--format=%H", "--reverse", "--", "prereg/v2_phase4.md").splitlines()[0]
    assert h_full == h4, (h_full, h4)
    cdate = git("show", "-s", "--format=%ci", h_full).split()[0]
    hashes_md = open(P("reports/prereg_v2_hashes.md"), encoding="utf-8").read()
    assert h_full in hashes_md
    hp = git("log", "--format=%H", "--reverse", "--", "reports/phase5_plan.md").splitlines()[0]
    assert hp in hashes_md, hp
    hpdate = git("show", "-s", "--format=%ci", hp).split()[0]
    plans = {}
    for key, pf2 in (("plan_acoustic", "prereg/v2_phase2_test.md"), ("amend_one", "prereg/v2_amend_1.md"), ("amend_two", "prereg/v2_amend_2.md"),
                     ("amend_three", "prereg/v2_amend_3.md"), ("amend_four", "prereg/v2_amend_4.md"), ("amend_five", "prereg/v2_amend_5.md")):
        hh = git("log", "--format=%H", "--reverse", "--", pf2).splitlines()[0]
        plans[key + "_commit"] = {"value": hh[:7], "op": f"first commit of {pf2}", "orig_source": "git", "orig_keys": [hh]}
        plans[key + "_date"] = {"value": git("show", "-s", "--format=%ci", hh).split()[0], "op": f"commit date of {pf2}", "orig_source": "git", "orig_keys": [hh]}
    out = {
        "command": " ".join([".venv/bin/python", "scripts/v2/v8_numbers.py"] + sys.argv[1:]),
        "git_commit": git("rev-parse", "HEAD"),
        "analysis_status": "reexpression",
        "created_by": "scripts/v2/v8_numbers.py build_alias",
        "note": "판정기가 '.' 으로 키를 나누기 때문에 원 키에 '.' 이 든 값과 여러 키의 합만 옮긴다. 모든 값은 이 스크립트가 원자료에서 다시 계산하고 assert 한다. 새 추정은 없다.",
        "inputs_sha256": {src_rq: sha(src_rq), src_k: sha(src_k), "reports/prereg_v2_hashes.md": sha("reports/prereg_v2_hashes.md")},
        "rq2_series_fixed_full_strong": {"value": fixed, "op": "sum", "orig_source": src_rq, "orig_keys": keys_fix},
        "rq2_series_total": {"value": total, "op": "sum (= sum of rq1.<layer>|test.share_of_char_errors.num, asserted)", "orig_source": src_rq, "orig_keys": keys_tot},
        "model_strong": {"value": k_strong.split("|", 1)[1], "op": "key name after provider", "orig_source": src_k, "orig_keys": [f"k_model_versions[{k_strong!r}]"]},
        "model_cheap": {"value": k_cheap.split("|", 1)[1], "op": "key name after provider", "orig_source": src_k, "orig_keys": [f"k_model_versions[{k_cheap!r}]"]},
        "model_judge": {"value": k_judge.split("|", 1)[1], "op": "key name after provider", "orig_source": src_k, "orig_keys": [f"k_model_versions[{k_judge!r}]"]},
        "call_date": {"value": dates[0], "op": "single date of all calls", "orig_source": src_k, "orig_keys": [f"k_model_versions[*].dates"]},
        "plan_commit_short": {"value": h_full[:7], "op": "first commit of prereg/v2_phase3.md and v2_phase4.md (equal, asserted; listed in reports/prereg_v2_hashes.md)", "orig_source": "git", "orig_keys": [h_full]},
        "posthoc_plan_commit_short": {"value": hp[:7], "op": "first commit of reports/phase5_plan.md (post hoc analysis plan; listed in reports/prereg_v2_hashes.md)", "orig_source": "git", "orig_keys": [hp]},
        "posthoc_plan_commit_date": {"value": hpdate, "op": "commit date (+09:00)", "orig_source": "git", "orig_keys": [hp]},
        **plans,
        "plan_commit_date": {"value": cdate, "op": "commit date (+09:00)", "orig_source": "git", "orig_keys": [h_full]},
    }
    return out


# ------------------------------------------------------------------ 형식
def fmt(v, scale, dec, sign):
    if isinstance(v, str) and scale == "":
        return v
    x = Decimal(str(float(v))) * (Decimal(scale) if scale else 1)
    q = Decimal(1).scaleb(-dec) if dec > 0 else Decimal(1)
    x = x.quantize(q, rounding=ROUND_HALF_UP)
    neg = x < 0
    s = f"{abs(x):,.{dec}f}" if dec == 0 else f"{abs(x):.{dec}f}"
    if neg and Decimal(s.replace(",", "")) != 0:
        return "$-$" + s
    if sign == "sign":
        return "+" + s
    return s


def status_of(d, spec_status):
    if spec_status:
        return spec_status
    return d.get("analysis_status", "") if isinstance(d, dict) else ""


def generate():
    alias = build_alias()
    os.makedirs(os.path.dirname(ALIAS), exist_ok=True)
    json.dump(alias, open(ALIAS, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    rows = list(csv.DictReader(open(SPEC, encoding="utf-8"), delimiter="\t"))
    spec_t = os.path.join(ROOT, "scripts/v2/v8_numbers_spec_tables.tsv")  # 표 칸 매크로(v8_tables.py 가 씀)
    if os.path.isfile(spec_t):
        rows += list(csv.DictReader(open(spec_t, encoding="utf-8"), delimiter="\t"))
    cache, out_tex, out_csv = {}, [], []
    for r in rows:
        src = r["source"]
        if src not in cache:
            cache[src] = json.load(open(P(src), encoding="utf-8"))
        d = cache[src]
        v = follow(d, r["key"])
        dec = int(r["decimals"]) if r["decimals"] else 0
        val = fmt(v, r["scale"], dec, r["sign"])
        out_tex.append(f"\\newcommand{{\\{r['macro']}}}{{{val}}}")
        out_csv.append({"macro": r["macro"], "value": val, "source": src, "key": r["key"],
                        "scale": "100" if r["scale"] == "100" else "", "status": status_of(d, r["status"]),
                        "unit": r["unit"], "definition": r["definition"]})
    hdr = ("% numbers_v2.tex: generated number macros. Do not edit by hand.\n")
    open(NUMS, "w", encoding="utf-8").write(hdr + "\n".join(out_tex) + "\n")
    with open(CLAIMS, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["macro", "value", "source", "key", "scale", "status", "unit", "definition"])
        w.writeheader()
        w.writerows(out_csv)
    print(f"wrote {len(out_tex)} macros → paper/numbers_v2.tex, paper/claims_v2.csv; alias → results/v2/stats/v8_paper_alias.json")


# ------------------------------------------------------------------ 대조 (판정기 규칙을 다시 구현)
def fnum(x):
    try:
        return float(x)
    except Exception:  # noqa
        return None


def check():
    errs = []
    defs_txt = open(NUMS, encoding="utf-8").read()
    defs = dict(re.findall(r"\\newcommand\{\\([A-Za-z]+)\}\{([^}]*)\}", defs_txt))
    n_lines = len(re.findall(r"\\newcommand", defs_txt))
    if n_lines != len(defs):
        errs.append(f"newcommand {n_lines}줄 중 정규식으로 읽힌 것 {len(defs)} (이름에 숫자·값에 중괄호?)")
    claims = list(csv.DictReader(open(CLAIMS, encoding="utf-8", newline="")))
    names = [r["macro"] for r in claims]
    if len(set(names)) != len(names):
        errs.append("claims 매크로 이름 중복")
    cm = {r["macro"].lstrip("\\"): r for r in claims}
    for k, v in defs.items():
        if k not in cm:
            errs.append(f"\\{k}: claims 에 없음")
        elif cm[k]["value"].strip() != v.strip():
            errs.append(f"\\{k}: tex '{v}' ≠ claims '{cm[k]['value']}'")
    for r in claims:
        if r["source"] in FORBIDDEN_SOURCES:
            errs.append(f"{r['macro']}: 쓰지 않기로 한 출처 {r['source']}")
        if not r.get("definition", "").strip():
            errs.append(f"{r['macro']}: definition 빈칸")
        if r.get("status", "") not in STATUSES:
            errs.append(f"{r['macro']}: status '{r.get('status')}' 가 목록 밖")
        if "−" in r["value"]:
            errs.append(f"{r['macro']}: 유니코드 마이너스")
        try:
            d = json.load(open(P(r["source"]), encoding="utf-8"))
            for kk in ("command", "git_commit"):
                if isinstance(d, dict) and not d.get(kk):
                    errs.append(f"{r['macro']}: 출처 {r['source']} 에 '{kk}' 없음")
            cur = follow(d, r["key"])
        except Exception as e:  # noqa
            errs.append(f"{r['macro']}: {r['source']}:{r['key']} 못 읽음 ({e})")
            continue
        sv = re.sub(r"[^0-9.\-eE]", "", r["value"])
        a, b = fnum(sv), fnum(cur)
        if a is None or b is None:
            if str(cur).strip() != r["value"].strip():
                errs.append(f"{r['macro']}: '{r['value']}' ≠ 원자료 '{cur}'")
            continue
        dec = len(sv.split(".")[1]) if "." in sv else 0
        scale = 100.0 if (r.get("scale") or "").strip() == "100" else 1.0
        if abs(a - b * scale) > 0.5 * 10 ** (-dec) + 1e-9:
            errs.append(f"{r['macro']}: 원고 {r['value']} ≠ 원자료 {b * scale:.{dec + 2}f}")
    # 별칭 값이 원자료에서 다시 계산한 값과 같은지
    try:
        fresh = build_alias()
        cur = json.load(open(ALIAS, encoding="utf-8"))
        for k, v in fresh.items():
            if isinstance(v, dict) and "value" in v and cur.get(k, {}).get("value") != v["value"]:
                errs.append(f"별칭 {k}: 파일 {cur.get(k, {}).get('value')} ≠ 재계산 {v['value']}")
    except AssertionError as e:
        errs.append(f"별칭 assert 실패: {e}")
    if errs:
        print(f"CHECK FAIL {len(errs)}건")
        for e in errs:
            print("  - " + e)
        return 1
    print(f"CHECK PASS: 매크로 {len(defs)}개, claims {len(claims)}행")
    return 0


if __name__ == "__main__":
    if "--check" not in sys.argv:
        generate()
    sys.exit(check())
