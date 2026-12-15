"""V3 turn 110: voicing_track 캐시 충돌 수정 전후(V2 커밋본 대 results/v2/phase2/cachefix_*) 의 V2 결론 비교.
재현: <ROOT>/.venv/bin/python <ROOT>/scripts/v2/cachefix_impact.py → results/v2/phase2/cachefix_impact.json"""
import sys, os, json, subprocess
R = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, R + "/scripts/v2")
import phase2_analyze as A, phase2_robust as RB
out = {}
for name, d in (("ext_old", R + "/results/v2/phase2/ext_phoneset"), ("ext_fix", R + "/results/v2/phase2/cachefix_ext"),
                ("main_old", R + "/results/v2/phase2"), ("main_fix", R + "/results/v2/phase2/cachefix_main")):
    A.OUT = d
    rows = A.load()
    rep = A.replication(rows)
    fin = rep.get("final")
    m = rep.get("main") or {}
    et, _ = RB.err_tokens(rows)
    cm = RB.ceiling_model(rows)
    out[name] = dict(final=fin, keys=list(rep.keys())[:12],
                     q4=et["matched_position_category"]["stratified_auc"], q4p=et["matched_position_category"]["perm_p_one_sided"],
                     n_err=et["n_error"], rec=et["recovery"]["classifier_both"],
                     coef={g: (v["n"], v["coef"], v["intercept"]) for g, v in cm["groups"].items()})
    for k in ("auc_vot", "auc_f0", "auc_f0_minus_vot"):
        if k in rep: out[name][k] = rep[k]
out["command"] = ".venv/bin/python scripts/v2/cachefix_impact.py"
out["git_commit"] = subprocess.run(["git", "-C", R, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
json.dump(out, open(R + "/results/v2/phase2/cachefix_impact.json", "w"), ensure_ascii=False, indent=1, default=float)
