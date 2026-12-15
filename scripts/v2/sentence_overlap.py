#!/usr/bin/env python3
"""V0 문장 겹침·학습 풀 산출 (turn 097, 계획서 reports/phase0_plan.md §5).

입력(읽기만): data/raw/kresnik__zeroth_korean/data/*.parquet, data/manifest.jsonl,
             data/babble_src/*.wav(파일명), data/noisy/manifest_noisy.jsonl(noise_src),
             data/raw/openslr_slr40/AUDIO_INFO(1·3·5열만 — 실명 열은 읽지 않는다)
출력: results/v2/overlap/{sentence_overlap.json, zeroth_inventory.json, canary_check.json,
                          nonoverlap_eval_ids.txt, train_exclusion_ids.txt, train_pool_ids.txt}
코퍼스 원문은 어떤 출력에도 쓰지 않는다(ID·통계만).

정규화: src/textnorm.normalize(PREREG M3) 뒤 공백 전부 제거 = N(s).
판정 1차: N 정확 일치. 2차: 공백 제거 문자 8-gram 포함률, 쌍마다 max(|A∩B|/|A|, |A∩B|/|B|) ≥ 임계(기본 0.5),
상대는 «train 고유 문장 하나»(합집합 아님).
깨뜨리기(다른 방법): 문자 편집거리 CER = Lev(N(test), N(train)) / len(N(test)) ≤ 0.15, 부분 문자열(양방향).
usage: .venv/bin/python scripts/v2/sentence_overlap.py
"""
import collections
import glob
import hashlib
import io
import json
import os
import random
import re
import subprocess
import sys

import pyarrow.parquet as pq
import soundfile as sf
from rapidfuzz.distance import Levenshtein
from rapidfuzz.process import cdist

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))
from textnorm import normalize  # noqa: E402

OUT = os.path.join(ROOT, "results", "v2", "overlap")
NG = 8
THR = 0.5
THRS = (0.3, 0.5, 0.7)
CER_THR = 0.15


def N(s):
    return normalize(s).replace(" ", "")


def grams(s, n=NG):
    if len(s) < n:
        return {s} if s else set()
    return {s[i:i + n] for i in range(len(s) - n + 1)}


def git_commit():
    r = subprocess.run(["git", "-C", ROOT, "rev-parse", "HEAD"], capture_output=True, text=True)
    d = subprocess.run(["git", "-C", ROOT, "status", "--porcelain", "--", "scripts/v2/sentence_overlap.py"],
                       capture_output=True, text=True)
    return r.stdout.strip() + ("-dirty" if d.stdout.strip() else "")


class Index:
    """train 고유 문장(N 정규화) 위의 8-gram 역색인."""

    def __init__(self, sents):
        self.sents = list(sents)
        self.g = [grams(s) for s in self.sents]
        self.inv = collections.defaultdict(list)
        for j, gs in enumerate(self.g):
            for x in gs:
                self.inv[x].append(j)
        self.exact = {s: j for j, s in enumerate(self.sents)}

    def best(self, q):
        """q 와 포함률이 가장 높은 train 문장 (score, j). 쌍 포함률 = max(양방향)."""
        gq = grams(q)
        cnt = collections.Counter()
        for x in gq:
            for j in self.inv.get(x, ()):
                cnt[j] += 1
        best = (0.0, None)
        for j, c in cnt.items():
            sc = max(c / max(len(gq), 1), c / max(len(self.g[j]), 1))
            if sc > best[0]:
                best = (sc, j)
        return best


def load_train():
    rows = []
    for f in sorted(glob.glob(os.path.join(ROOT, "data/raw/kresnik__zeroth_korean/data/train-*.parquet"))):
        t = pq.read_table(f, columns=["id", "speaker_id", "text", "audio"])
        for r in t.to_pylist():
            info = sf.info(io.BytesIO(r["audio"]["bytes"]))
            rows.append(dict(id=r["id"], spk=int(r["speaker_id"]), n=N(r["text"]),
                             sec=info.frames / info.samplerate, sr=info.samplerate, ch=info.channels))
    return rows


def load_test_parquet_hours():
    t = pq.read_table(os.path.join(ROOT, "data/raw/kresnik__zeroth_korean/data/test-00000-of-00001.parquet"),
                      columns=["speaker_id", "audio"])
    sec, spk = 0.0, set()
    for r in t.to_pylist():
        i = sf.info(io.BytesIO(r["audio"]["bytes"]))
        sec += i.frames / i.samplerate
        spk.add(int(r["speaker_id"]))
    return dict(n_utt=t.num_rows, n_spk=len(spk), hours=round(sec / 3600, 3))


def speaker_sex():
    sex, split = {}, {}
    with open(os.path.join(ROOT, "data/raw/openslr_slr40/AUDIO_INFO"), encoding="utf-8") as f:
        next(f)
        for line in f:
            p = line.rstrip("\n").split("|")
            if len(p) >= 5 and p[0].strip().isdigit():
                sex[int(p[0])] = p[2].strip()
                split[int(p[0])] = p[4].strip()
    return sex, split


def summarize(rows, sex):
    spk = {r["spk"] for r in rows}
    sents = collections.Counter(r["n"] for r in rows)
    sx = collections.Counter(sex.get(s, "?") for s in spk)
    return dict(n_utt=len(rows), n_spk=len(spk), hours=round(sum(r["sec"] for r in rows) / 3600, 3),
                n_unique_sentences=len(sents),
                mean_readings_per_sentence=round(len(rows) / max(len(sents), 1), 2),
                max_readings_per_sentence=max(sents.values()) if sents else 0,
                speakers_by_sex=dict(sx))


def flag_train_sentences(train_sents, evals, thr):
    """eval 문장들과 정확 일치하거나 8-gram 포함률 ≥ thr 인 train 고유 문장 집합."""
    idx = Index(train_sents)
    exact, near = set(), set()
    eval_hits = {}
    for eid, q in evals:
        hit = []
        if q in idx.exact:
            exact.add(idx.sents[idx.exact[q]])
            hit.append("exact")
        gq = grams(q)
        cnt = collections.Counter()
        for x in gq:
            for j in idx.inv.get(x, ()):
                cnt[j] += 1
        for j, c in cnt.items():
            sc = max(c / max(len(gq), 1), c / max(len(idx.g[j]), 1))
            if sc >= thr:
                near.add(idx.sents[j])
                if "ngram" not in hit:
                    hit.append("ngram")
        eval_hits[eid] = hit
    return exact, near - exact, eval_hits


def break_check(pool_sents, evals, thr=THR, cer_thr=CER_THR):
    """학습 풀 ↔ eval 을 처음부터 다시: exact / 8-gram / CER / 부분 문자열. eval 별 걸린 방법."""
    pool = sorted(set(pool_sents))
    idx = Index(pool)
    qs = [q for _, q in evals]
    D = cdist(qs, pool, scorer=Levenshtein.distance, workers=4)
    res = {}
    min_cer = []
    for k, (eid, q) in enumerate(evals):
        m = []
        if q in idx.exact:
            m.append("exact")
        sc, _ = idx.best(q)
        if sc >= thr:
            m.append("ngram")
        cer = float(D[k].min()) / max(len(q), 1)
        min_cer.append(cer)
        if cer <= cer_thr:
            m.append("cer")
        if len(q) >= NG and any((q in s) or (s in q and len(s) >= NG) for s in pool):
            m.append("substring")
        res[eid] = dict(methods=m, max_ngram=round(sc, 3), min_cer=round(cer, 3))
    return res, min_cer


# ---------- 카나리 변형(원문은 메모리에서만 쓰고 출력하지 않는다)
PARTICLES = [("에서", "에게"), ("은", "는"), ("는", "은"), ("이", "가"), ("가", "이"), ("을", "를"), ("를", "을"),
             ("와", "과"), ("과", "와"), ("에", "의"), ("도", "만"), ("로", "에")]
DIG = "영일이삼사오육칠팔구"


def sino(n):
    if n == 0:
        return "영"
    out, units = "", [(10 ** 8, "억"), (10 ** 4, "만")]
    for u, name in units:
        if n >= u:
            q, n = divmod(n, u)
            out += ("" if q == 1 and name == "만" else sino(q)) + name
    for u, name in [(1000, "천"), (100, "백"), (10, "십")]:
        if n >= u:
            q, n = divmod(n, u)
            out += ("" if q == 1 else DIG[q]) + name
    if n:
        out += DIG[n]
    return out


def v_space(raw):
    return raw.replace(" ", "") if " " in raw else " ".join(raw)


def v_particle(raw):
    toks = raw.split(" ")
    for i, t in enumerate(toks):
        for a, b in PARTICLES:
            if len(t) > len(a) and t.endswith(a):
                toks[i] = t[: -len(a)] + b
                return " ".join(toks), i
    return None, None


def v_number(raw):
    if not re.search(r"\d", raw):
        return None
    return re.sub(r"\d+", lambda m: sino(int(m.group())), raw.replace(",", ""))


def main():
    os.makedirs(OUT, exist_ok=True)
    cmd = ".venv/bin/python scripts/v2/sentence_overlap.py"
    gc = git_commit()
    norm_path = os.path.join(ROOT, "src", "textnorm.py")
    norm_sha = hashlib.sha256(open(norm_path, "rb").read()).hexdigest()

    train = load_train()
    sex, ai_split = speaker_sex()
    man = [json.loads(l) for l in open(os.path.join(ROOT, "data", "manifest.jsonl"), encoding="utf-8")]
    raw_ref = {d["id"]: d["ref"] for d in man}
    ev = {k: [(d["id"], N(d["ref"])) for d in man if (d["dataset"], d["split"]) == k]
          for k in [("zeroth", "test"), ("fleurs", "test"), ("zeroth", "dev"), ("fleurs", "dev")]}
    tests = ev[("zeroth", "test")] + ev[("fleurs", "test")]
    devs = ev[("zeroth", "dev")] + ev[("fleurs", "dev")]

    dev_spk = {int(d["speaker"].split(":")[1]) for d in man if d["dataset"] == "zeroth" and d["split"] == "dev"}
    dev_utt = {d["id"].replace("zeroth_", "", 1) for d in man if d["dataset"] == "zeroth" and d["split"] == "dev"}
    bab_files = {os.path.basename(p)[:-4] for p in glob.glob(os.path.join(ROOT, "data", "babble_src", "*.wav"))}
    bab_noise = set()
    for l in open(os.path.join(ROOT, "data", "noisy", "manifest_noisy.jsonl"), encoding="utf-8"):
        bab_noise.update(json.loads(l).get("noise_src", "").split("+"))
    bab_noise.discard("")
    bab = bab_files | bab_noise

    train_ids = {r["id"] for r in train}
    test_spk_in_train = sorted({int(i.split("_")[1]) for i, _ in ev[("zeroth", "test")]} & {r["spk"] for r in train})

    # ---- 임계 민감도 (train ↔ test)
    tsents = sorted({r["n"] for r in train})
    sens = {}
    for thr in THRS:
        ex, nr, hits = flag_train_sentences(tsents, tests, thr)
        drop = sum(1 for r in train if r["n"] in ex or r["n"] in nr)
        sens[str(thr)] = dict(
            zeroth_test_hit_utts=sum(1 for i, _ in ev[("zeroth", "test")] if hits[i]),
            fleurs_test_hit_utts=sum(1 for i, _ in ev[("fleurs", "test")] if hits[i]),
            fleurs_test_ngram_only_utts=sum(1 for i, _ in ev[("fleurs", "test")] if hits[i] == ["ngram"]),
            train_sentences_flagged_exact=len(ex), train_sentences_flagged_ngram_only=len(nr),
            train_utts_excluded=drop)
    ex_t, nr_t, hits_t = flag_train_sentences(tsents, tests, THR)
    ex_d, nr_d, hits_d = flag_train_sentences(tsents, devs, THR)

    # ---- 단계적 학습 풀
    steps, excl = [], collections.OrderedDict()
    cur = list(train)
    steps.append(dict(step="0_original", **summarize(cur, sex)))

    def apply(name, pred):
        nonlocal cur
        out = [r for r in cur if pred(r)]
        for r in cur:
            if pred(r):
                excl.setdefault(r["id"], name)
        cur = [r for r in cur if not pred(r)]
        steps.append(dict(step=name, removed_utts=len(out), **summarize(cur, sex)))

    apply("1_exact_test_sentence", lambda r: r["n"] in ex_t)
    apply("2_ngram_near_test_sentence", lambda r: r["n"] in nr_t)
    apply("3_v1_dev_speaker", lambda r: r["spk"] in dev_spk)
    apply("4_v1_babble_source_utt", lambda r: r["id"] in bab)
    # dev 문장 겹침: 풀(단계 4) 안에 dev 문장이 얼마나 남았나 — 제외 전 계수
    dev_overlap_before = dict(
        zeroth_dev_utts_with_sentence_in_pool=sum(1 for i, _ in ev[("zeroth", "dev")]
                                                  if hits_d[i] and any(r["n"] in (ex_d | nr_d) for r in cur)),
        pool_utts_with_dev_sentence=sum(1 for r in cur if r["n"] in ex_d or r["n"] in nr_d),
        pool_utts_with_dev_sentence_exact=sum(1 for r in cur if r["n"] in ex_d),
        pool_unique_sentences_shared_with_dev=len({r["n"] for r in cur} & (ex_d | nr_d)))
    # zeroth dev 문장별로 풀 안에 다른 화자 낭독이 있는지
    pool_n = {r["n"] for r in cur}
    pidx = Index(sorted(pool_n))
    zd = []
    for i, q in ev[("zeroth", "dev")]:
        sc, _ = pidx.best(q)
        zd.append(q in pool_n or sc >= THR)
    fd = []
    for i, q in ev[("fleurs", "dev")]:
        sc, _ = pidx.best(q)
        fd.append(q in pool_n or sc >= THR)
    dev_overlap_before["zeroth_dev_utts_with_sentence_in_pool"] = sum(zd)
    dev_overlap_before["fleurs_dev_utts_with_sentence_in_pool"] = sum(fd)
    apply("5_v1_dev_sentence", lambda r: r["n"] in ex_d or r["n"] in nr_d)

    pool = cur
    pool_ids = sorted(r["id"] for r in pool)

    # ---- 확정 풀 ↔ test·dev 처음부터 다시 (다른 방법 포함)
    br_test, cer_test = break_check([r["n"] for r in pool], tests)
    br_dev, _ = break_check([r["n"] for r in pool], devs)
    # 양성 대조: 같은 재비교 함수를 «제외 전 train 전체»에 돌리면 Zeroth test 가 걸려야 한다
    br_pos, _ = break_check([r["n"] for r in train], tests)
    positive_control = dict(
        zeroth_test_hit_utts=sum(1 for i, _ in ev[("zeroth", "test")] if br_pos[i]["methods"]),
        fleurs_test_hit_utts=sum(1 for i, _ in ev[("fleurs", "test")] if br_pos[i]["methods"]),
        by_method=dict(collections.Counter(m for v in br_pos.values() for m in v["methods"])))
    # 숫자→한글 수사 정규화 뒤 재비교(카나리 ③ 대응): 양쪽 원문에 v_number 를 적용한 뒤 N
    def NN(raw):
        return N(v_number(raw) or raw)
    pool_raw_nn = []
    want = {r["id"] for r in pool}
    for f in sorted(glob.glob(os.path.join(ROOT, "data/raw/kresnik__zeroth_korean/data/train-*.parquet"))):
        t = pq.read_table(f, columns=["id", "text"])
        pool_raw_nn += [NN(x["text"]) for x in t.to_pylist() if x["id"] in want]
    tests_nn = [(i, NN(raw_ref[i])) for i, _ in tests]
    br_nn, cer_nn = break_check(pool_raw_nn, tests_nn)
    numnorm = dict(test_hits_by_method=dict(collections.Counter(m for v in br_nn.values() for m in v["methods"])),
                   test_hit_ids=sorted(i for i, v in br_nn.items() if v["methods"]),
                   test_min_cer_min=round(min(cer_nn), 3),
                   test_max_ngram_max=round(max(v["max_ngram"] for v in br_nn.values()), 3))
    nonoverlap = [i for i, _ in tests if not br_test[i]["methods"] and not br_nn[i]["methods"]]
    hit_by = collections.Counter(m for v in br_test.values() for m in v["methods"])
    dev_hit_by = collections.Counter(m for v in br_dev.values() for m in v["methods"])

    # ---- 카나리
    rnd = random.Random(20261126)
    zt_ids = [i for i, _ in ev[("zeroth", "test")]]
    rnd.shuffle(zt_ids)
    num_ids = [i for i, _ in tests if re.search(r"\d", raw_ref[i])]
    rnd.shuffle(num_ids)
    # 가장 어려운 경우: 숫자 문자 수가 가장 많은 문장(변환 뒤 길이 변화가 가장 큼)
    num_ids.sort(key=lambda i: -len(re.findall(r"\d", raw_ref[i])))
    canaries = []
    c1 = zt_ids[0]
    canaries.append(("space", c1, v_space(raw_ref[c1])))
    for cid in zt_ids[1:]:
        v, _ = v_particle(raw_ref[cid])
        if v:
            canaries.append(("particle", cid, v))
            break
    if num_ids:
        canaries.append(("number_to_hangul", num_ids[0], v_number(raw_ref[num_ids[0]])))
    fake_pool = [r["n"] for r in pool] + [N(v) for _, _, v in canaries]
    can_res = []
    for kind, cid, v in canaries:
        q = N(raw_ref[cid])
        solo = break_check([N(v)], [(cid, q)])[0][cid]
        mixed = break_check(fake_pool, [(cid, q)])[0][cid]
        solo_nn = break_check([NN(v)], [(cid, NN(raw_ref[cid]))])[0][cid]
        base = br_test[cid]["methods"]
        can_res.append(dict(kind=kind, test_id=cid, variant_len_chars=len(N(v)),
                            orig_len_chars=len(q),
                            methods_on_variant_alone=solo["methods"], max_ngram=solo["max_ngram"],
                            cer=solo["min_cer"], methods_in_mixed_pool=mixed["methods"],
                            methods_without_canary=base,
                            caught_by_exact="exact" in solo["methods"],
                            caught_by_ngram="ngram" in solo["methods"],
                            caught_by_cer="cer" in solo["methods"],
                            methods_after_number_to_hangul_norm=solo_nn["methods"],
                            max_ngram_after_number_norm=solo_nn["max_ngram"], cer_after_number_norm=solo_nn["min_cer"]))

    # ---- 쓰기
    with open(os.path.join(OUT, "nonoverlap_eval_ids.txt"), "w") as f:
        f.write("\n".join(nonoverlap) + "\n")
    with open(os.path.join(OUT, "train_pool_ids.txt"), "w") as f:
        f.write("\n".join(pool_ids) + "\n")
    with open(os.path.join(OUT, "train_exclusion_ids.txt"), "w") as f:
        f.write("id\treason\n" + "".join(f"{k}\t{v}\n" for k, v in sorted(excl.items())))

    sr = collections.Counter(r["sr"] for r in train)
    ch = collections.Counter(r["ch"] for r in train)
    inv = dict(
        source="data/raw/kresnik__zeroth_korean (HF revision 1fe937899f828af822293d05e086200946088bdf, data/SOURCES.json)",
        duration_method="soundfile.info(BytesIO(audio.bytes)) frames/samplerate, 디코드 없이 헤더",
        train=dict(n_utt=len(train), n_spk=len({r["spk"] for r in train}),
                   train_hours=round(sum(r["sec"] for r in train) / 3600, 3),
                   samplerate=dict(sr), channels=dict(ch),
                   speakers_by_sex=summarize(train, sex)["speakers_by_sex"],
                   n_unique_sentences=summarize(train, sex)["n_unique_sentences"],
                   mean_readings_per_sentence=summarize(train, sex)["mean_readings_per_sentence"]),
        test=load_test_parquet_hours(),
        audio_info=dict(n_speakers=len(sex), sex_by_dataset={k: dict(collections.Counter(
            sex[s] for s in sex if ai_split[s] == k)) for k in sorted(set(ai_split.values()))},
            age_available=False, columns_read=["SPEAKERID", "SEX", "DATASET"]),
        v1_usage=dict(dev_speakers=sorted(dev_spk), n_dev_utts=len(dev_utt),
                      babble_utts_from_babble_src_dir=len(bab_files), babble_utts_from_noise_src=len(bab_noise),
                      babble_union=len(bab), babble_not_in_train=len(bab - train_ids),
                      babble_speakers=len({int(b.split("_")[0]) for b in bab})),
        train_pool=dict(rule="안 1 잠정(D-V0-1): 단계 1~5 순서대로 제외. 8-gram 임계 0.5", steps=steps,
                        final_hours=steps[-1]["hours"],
                        final_name="겹침 제거 후 전체(%.1fh)" % steps[-1]["hours"]),
        command=cmd, git_commit=gc)
    json.dump(inv, open(os.path.join(OUT, "zeroth_inventory.json"), "w"), ensure_ascii=False, indent=1)

    hist = collections.Counter()
    for k in ("zeroth", "fleurs"):
        for i, q in ev[(k, "test")]:
            hist[(k, round(min(br_test[i]["max_ngram"], 1.0) // 0.1 / 10, 1))] += 1
    ov = dict(
        normalization=dict(function="src/textnorm.py:normalize (PREREG M3)", sha256=norm_sha,
                           sha256_matches_prereg_values=norm_sha == json.load(open(os.path.join(
                               ROOT, "results", "prereg_values.json"))).get("textnorm_sha256"),
                           remove_all_spaces=True, number_to_hangul=False),
        zeroth_test_exact=dict(n_utt=len(ev[("zeroth", "test")]),
                               hit_utts=sum(1 for i, _ in ev[("zeroth", "test")] if "exact" in hits_t[i]),
                               hit_unique_sentences=len({q for i, q in ev[("zeroth", "test")] if "exact" in hits_t[i]})),
        fleurs_test_exact=dict(n_utt=len(ev[("fleurs", "test")]),
                               hit_utts=sum(1 for i, _ in ev[("fleurs", "test")] if "exact" in hits_t[i])),
        ngram_n=NG, ngram_threshold=THR, ngram_pair_score="max(|A∩B|/|A|, |A∩B|/|B|), 상대는 train 고유 문장 하나",
        ngram_hits=dict(zeroth_test=sum(1 for i, _ in ev[("zeroth", "test")] if hits_t[i]),
                        fleurs_test=sum(1 for i, _ in ev[("fleurs", "test")] if hits_t[i]),
                        zeroth_dev=sum(1 for i, _ in ev[("zeroth", "dev")] if hits_d[i]),
                        fleurs_dev=sum(1 for i, _ in ev[("fleurs", "dev")] if hits_d[i])),
        threshold_sensitivity=sens,
        speaker_overlap=dict(zeroth_train_test=test_spk_in_train,
                             fleurs="화자 ID 없음 — 로컬 데이터로 확인 불가(FLEURS 논문: test 화자는 train/dev 와 분리)"),
        train_exclusion=dict(path="results/v2/overlap/train_exclusion_ids.txt", n=len(excl),
                             by_reason=dict(collections.Counter(excl.values()))),
        train_pool=dict(path="results/v2/overlap/train_pool_ids.txt", n_utt=len(pool), hours=steps[-1]["hours"]),
        dev_overlap_before_step5=dev_overlap_before,
        pool_recheck=dict(note="확정 풀 ↔ test·dev 를 처음부터 다시 비교(D-V0-2). 방법: exact·8-gram≥0.5·CER≤0.15·부분 문자열",
                          cer_threshold=CER_THR, test_hits_by_method=dict(hit_by),
                          test_hit_ids=sorted(i for i, v in br_test.items() if v["methods"]),
                          dev_hits_by_method=dict(dev_hit_by),
                          dev_hit_ids=sorted(i for i, v in br_dev.items() if v["methods"]),
                          positive_control_full_train=positive_control,
                          number_to_hangul_recheck=numnorm,
                          test_min_cer_min=round(min(cer_test), 3),
                          test_max_ngram_max=round(max(v["max_ngram"] for v in br_test.values()), 3),
                          max_ngram_hist={f"{k}:{b}": c for (k, b), c in sorted(hist.items())}),
        nonoverlap_eval_ids="results/v2/overlap/nonoverlap_eval_ids.txt",
        nonoverlap_basis="확정 학습 풀과 4가지 방법 모두에서 걸리지 않음을 재계산으로 확인한 test ID만(D-V0-2)",
        nonoverlap_counts=dict(zeroth_test=sum(1 for i in nonoverlap if i.startswith("zeroth_")),
                               fleurs_test=sum(1 for i in nonoverlap if i.startswith("fleurs_"))),
        command=cmd, git_commit=gc)
    json.dump(ov, open(os.path.join(OUT, "sentence_overlap.json"), "w"), ensure_ascii=False, indent=1)
    json.dump(dict(note="test 문장 3개의 변형을 가짜 train 문장으로 넣어 판정 방법별 검출 여부. 원문·변형 문장은 싣지 않는다",
                   seed=20261126, canaries=can_res, command=cmd, git_commit=gc),
              open(os.path.join(OUT, "canary_check.json"), "w"), ensure_ascii=False, indent=1)
    print(json.dumps(dict(steps=[(s["step"], s["n_utt"], s["n_spk"], s["hours"], s["n_unique_sentences"]) for s in steps],
                          nonoverlap=ov["nonoverlap_counts"], recheck=dict(hit_by), dev_recheck=dict(dev_hit_by),
                          sens=sens, canary=[(c["kind"], c["methods_on_variant_alone"], c["max_ngram"], c["cer"]) for c in can_res],
                          dev_before=dev_overlap_before), ensure_ascii=False, indent=0))


if __name__ == "__main__":
    main()
