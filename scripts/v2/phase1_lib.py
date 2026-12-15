"""V1 진단 라이브러리 초안(turn 101) — 음절 정렬 · 자모 분해 · 계열 혼동 분류 · 표면 발음 라벨.

입력 문자열은 모두 src/textnorm.normalize(PREREG M3) 를 거친 것이다. 정렬은 공백을 뺀 음절 열에서 하고,
각 음절에 «어절 첫 음절» 여부를 붙여 둔다(공백 편집은 분모 D1 에만 들어가고 대치 짝을 빼앗지 않는다).

정렬 방법(phase1_plan.md §2(a)):
  A  syl_lev   : 음절 Levenshtein(rapidfuzz editops, 기본 동점 규칙). CER 과 같은 연산.
  B  jamo_lev  : 자모 Levenshtein → 정답 음절의 중성(모음)이 맺힌 가설 음절을 그 음절의 짝으로.
  C  syl_w     : 음절 가중 DP. 대치 비용 = 2·(다른 성분 수)/3 (초성·중성·종성), 비한글은 같으면 0 아니면 2.
                 성분이 모두 다르면 비용 2 = 삭제+삽입과 같고, 동점이면 삭제·삽입을 고른다(엉뚱한 짝 방지).
  D  eoj_syl_w : errtype 어절 가중 DP 로 구역을 나눈 뒤 구역 안에서 C.
"""
import os
import sys
from collections import Counter

from rapidfuzz.distance import Levenshtein

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))
from textnorm import normalize  # noqa: E402

# ---------------------------------------------------------------- 자모
ONSETS = "ㄱㄲㄴㄷㄸㄹㅁㅂㅃㅅㅆㅇㅈㅉㅊㅋㅌㅍㅎ"
VOWELS = "ㅏㅐㅑㅒㅓㅔㅕㅖㅗㅘㅙㅚㅛㅜㅝㅞㅟㅠㅡㅢㅣ"
CODAS = [""] + list("ㄱㄲㄳㄴㄵㄶㄷㄹㄺㄻㄼㄽㄾㄿㅀㅁㅂㅄㅅㅆㅇㅈㅊㅋㅌㅍㅎ")

# 계열·범주(브리프 3.2): {ㄱ,ㅋ,ㄲ} {ㄷ,ㅌ,ㄸ} {ㅂ,ㅍ,ㅃ} {ㅈ,ㅊ,ㅉ} {ㅅ,ㅆ}
SERIES = {"ㄱ": ("K", "lenis"), "ㅋ": ("K", "aspirated"), "ㄲ": ("K", "fortis"),
          "ㄷ": ("T", "lenis"), "ㅌ": ("T", "aspirated"), "ㄸ": ("T", "fortis"),
          "ㅂ": ("P", "lenis"), "ㅍ": ("P", "aspirated"), "ㅃ": ("P", "fortis"),
          "ㅈ": ("C", "lenis"), "ㅊ": ("C", "aspirated"), "ㅉ": ("C", "fortis"),
          "ㅅ": ("S", "lenis"), "ㅆ": ("S", "fortis")}
# 종성 대표음(7종성). 겹받침은 표준 발음법 제10·11항의 일반 쪽으로 둔다(ㄼ→ㄹ, ㄺ→ㄱ).
CODA_REP = {"": "", "ㄱ": "ㄱ", "ㄲ": "ㄱ", "ㅋ": "ㄱ", "ㄳ": "ㄱ", "ㄺ": "ㄱ",
            "ㄴ": "ㄴ", "ㄵ": "ㄴ", "ㄶ": "ㄴ",
            "ㄷ": "ㄷ", "ㅅ": "ㄷ", "ㅆ": "ㄷ", "ㅈ": "ㄷ", "ㅊ": "ㄷ", "ㅌ": "ㄷ", "ㅎ": "ㄷ",
            "ㄹ": "ㄹ", "ㄼ": "ㄹ", "ㄽ": "ㄹ", "ㄾ": "ㄹ", "ㅀ": "ㄹ",
            "ㅁ": "ㅁ", "ㄻ": "ㅁ", "ㅂ": "ㅂ", "ㅍ": "ㅂ", "ㅄ": "ㅂ", "ㄿ": "ㅂ", "ㅇ": "ㅇ"}
SONORANT_CODA = {"", "ㄴ", "ㄹ", "ㅁ", "ㅇ"}


def is_hangul(ch):
    return "가" <= ch <= "힣"


def decompose(ch):
    """음절 → (초성, 중성, 종성). 한글 음절이 아니면 None."""
    if not is_hangul(ch):
        return None
    k = ord(ch) - 0xAC00
    return ONSETS[k // 588], VOWELS[(k % 588) // 28], CODAS[k % 28]


def jamo_str(ch):
    d = decompose(ch)
    if d is None:
        return ch
    return d[0] + d[1] + d[2]


# ---------------------------------------------------------------- 음절 열
def units(norm_text):
    """정규화된 문자열 → [(글자, 어절 번호, 어절 첫 음절?, 어절 안 위치)] (공백 제외)."""
    out = []
    for e, w in enumerate(norm_text.split()):
        for p, ch in enumerate(w):
            out.append((ch, e, p == 0, p))
    return out


# ---------------------------------------------------------------- 정렬
def sub_cost(a, b):
    if a == b:
        return 0.0
    da, db = decompose(a), decompose(b)
    if da is None or db is None:
        return 2.0
    return 2.0 * sum(x != y for x, y in zip(da, db)) / 3.0


def align_weighted(r, h):
    """음절 가중 DP. r·h 는 글자 열. → [(op, i, j)] op ∈ eq·sub·del·ins."""
    n, m = len(r), len(h)
    INF = float("inf")
    D = [[INF] * (m + 1) for _ in range(n + 1)]
    D[0][0] = 0.0
    for i in range(n + 1):
        for j in range(m + 1):
            if i == 0 and j == 0:
                continue
            best = INF
            if i > 0 and j > 0:
                best = D[i - 1][j - 1] + sub_cost(r[i - 1], h[j - 1])
            if i > 0:
                best = min(best, D[i - 1][j] + 1)
            if j > 0:
                best = min(best, D[i][j - 1] + 1)
            D[i][j] = best
    ops, i, j = [], n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0:
            c = sub_cost(r[i - 1], h[j - 1])
            # 성분이 모두 다른 대치(c=2)는 삭제+삽입과 동점 → 삭제·삽입을 고른다
            if c < 2.0 and abs(D[i][j] - (D[i - 1][j - 1] + c)) < 1e-9:
                ops.append(("eq" if c == 0 else "sub", i - 1, j - 1))
                i, j = i - 1, j - 1
                continue
        if i > 0 and abs(D[i][j] - (D[i - 1][j] + 1)) < 1e-9:
            ops.append(("del", i - 1, j))
            i -= 1
            continue
        if j > 0 and abs(D[i][j] - (D[i][j - 1] + 1)) < 1e-9:
            ops.append(("ins", i, j - 1))
            j -= 1
            continue
        # c=2 대치만 남은 경우(수치상 동점이 깨지지 않음)
        ops.append(("sub", i - 1, j - 1))
        i, j = i - 1, j - 1
    return ops[::-1]


def align_lev(r, h):
    ops, used_r, used_h = [], set(), set()
    for op in Levenshtein.editops(r, h):
        if op.tag == "replace":
            ops.append(("sub", op.src_pos, op.dest_pos))
            used_r.add(op.src_pos)
            used_h.add(op.dest_pos)
        elif op.tag == "delete":
            ops.append(("del", op.src_pos, op.dest_pos))
            used_r.add(op.src_pos)
        else:
            ops.append(("ins", op.src_pos, op.dest_pos))
            used_h.add(op.dest_pos)
    return ops


def align_jamo(r, h):
    """자모 Levenshtein. 정답 음절 i 의 짝 = 그 음절 중성이 equal/replace 로 맺힌 가설 자모가 속한 음절."""
    def flat(s):
        js, own, isv = [], [], []
        for k, ch in enumerate(s):
            d = decompose(ch)
            parts = [ch] if d is None else [p for p in d if p]
            for q, p in enumerate(parts):
                js.append(p)
                own.append(k)
                isv.append(d is None or q == 1)
        return js, own, isv
    rj, ro, rv = flat(r)
    hj, ho, _ = flat(h)
    # rapidfuzz 는 hashable 열을 받는다
    m = {}
    for blk in Levenshtein.opcodes(rj, hj):
        if blk.tag in ("equal", "replace"):
            for q in range(blk.src_end - blk.src_start):
                if blk.dest_start + q < blk.dest_end:
                    m[blk.src_start + q] = blk.dest_start + q
    pair = {}
    for a in range(len(rj)):
        if rv[a] and a in m:
            pair[ro[a]] = ho[m[a]]
    ops, used_h = [], set()
    for i in range(len(r)):
        if i in pair and pair[i] not in used_h:
            j = pair[i]
            used_h.add(j)
            ops.append(("eq" if r[i] == h[j] else "sub", i, j))
        else:
            ops.append(("del", i, None))
    for j in range(len(h)):
        if j not in used_h:
            ops.append(("ins", None, j))
    return ops


def align_eoj_then_syl(ref_n, hyp_n, typer):
    """errtype 어절 구역 → 구역 안 음절 가중 DP. 반환 좌표는 무공백 음절 색인."""
    rw, hw = ref_n.split(), hyp_n.split()
    roff, hoff = [0], [0]
    for w in rw:
        roff.append(roff[-1] + len(w))
    for w in hw:
        hoff.append(hoff[-1] + len(w))
    regs = typer.regions(ref_n, hyp_n)
    ops = []
    covered_r, covered_h = set(), set()
    for g in regs:
        i1, i2 = g["ref_span"]
        j1, j2 = g["hyp_span"]
        rs, hs = "".join(rw[i1:i2]), "".join(hw[j1:j2])
        for op, a, b in align_weighted(rs, hs):
            ops.append((op, None if op == "ins" else roff[i1] + a, None if op == "del" else hoff[j1] + b))
        covered_r.update(range(roff[i1], roff[i2]))
        covered_h.update(range(hoff[j1], hoff[j2]))
    # 구역 밖은 어절이 같다 → 순서대로 eq
    rest_r = [i for i in range(roff[-1]) if i not in covered_r]
    rest_h = [j for j in range(hoff[-1]) if j not in covered_h]
    for i, j in zip(rest_r, rest_h):
        ops.append(("eq", i, j))
    return ops


def pairs_from_ops(ops):
    """→ {ref 색인: hyp 색인 또는 None}, 삽입 수."""
    pm, ins = {}, 0
    for op, i, j in ops:
        if op in ("eq", "sub"):
            pm[i] = j
        elif op == "del":
            pm[i] = None
        else:
            ins += 1
    return pm, ins


# ---------------------------------------------------------------- 분류
def classify_pair(rc, hc):
    """정답·가설 음절 한 쌍(같지 않음) → dict. hc=None 이면 삭제."""
    if hc is None:
        return {"error_class": "deletion"}
    dr, dh = decompose(rc), decompose(hc)
    if dr is None or dh is None:
        return {"error_class": "nonhangul"}
    on = dr[0] != dh[0]
    vo = dr[1] != dh[1]
    co = dr[2] != dh[2]
    sr, sh = SERIES.get(dr[0]), SERIES.get(dh[0])
    in_series = on and sr is not None and sh is not None and sr[0] == sh[0]
    d = {"onset_diff": on, "vowel_diff": vo, "coda_diff": co,
         "ref_onset": dr[0], "hyp_onset": dh[0], "ref_coda": dr[2], "hyp_coda": dh[2],
         "series": sr[0] if in_series else "", "ref_cat": sr[1] if sr else "", "hyp_cat": sh[1] if sh else ""}
    if in_series and not vo:
        d["error_class"] = "series_onset" if not co else "series_onset+coda"
        d["pure"] = not co
    elif in_series:
        d["error_class"] = "series_onset+vowel"
    elif on and not vo and not co:
        d["error_class"] = "onset_other"
    elif co and not on and not vo:
        d["error_class"] = "coda_neutral" if CODA_REP[dr[2]] == CODA_REP[dh[2]] else "coda_diff"
    elif vo and not on and not co:
        d["error_class"] = "vowel"
    else:
        d["error_class"] = "multi"
    return d


# ---------------------------------------------------------------- 표면 발음(g2pk2)
_G2P = None


def g2p():
    global _G2P
    if _G2P is None:
        import io
        import contextlib
        with contextlib.redirect_stdout(io.StringIO()):
            from g2pk2 import G2p
            _G2P = G2p()
    return _G2P


def surface_syllables(norm_text):
    """정규화 문자열 → 무공백 음절 색인마다 표면 음절(못 맞추면 None).
    어절에 한글 아닌 글자가 있거나, g2pk2 출력의 어절 수·음절 수가 원문과 다르면 그 어절은 None."""
    words = norm_text.split()
    try:
        out = g2p()(norm_text).split()
    except Exception:
        out = []
    res = []
    ok_words = len(out) == len(words)
    for k, w in enumerate(words):
        if ok_words and all(is_hangul(c) for c in w) and len(out[k]) == len(w) and all(is_hangul(c) for c in out[k]) \
                and all(_vowel_ok(x, y) for x, y in zip(w, out[k])):
            res.extend(out[k])
        else:
            res.extend([None] * len(w))
    return res


# g2pk2 가 바꿀 수 있는 모음(표준 발음법 제5항: ㅢ→ㅣ/ㅔ, ㅖ→ㅔ, 그리고 ㅚ·ㅟ 이중모음 실현은 철자를 안 바꿈)
_V_ALT = {"ㅢ": {"ㅣ", "ㅔ"}, "ㅖ": {"ㅔ"}}


def _vowel_ok(a, b):
    """원문 음절과 표면 음절의 모음이 같은가(허용 교체 포함). 다르면 g2pk2 출력이 어절 단위로 어긋난 것으로 본다."""
    va, vb = decompose(a)[1], decompose(b)[1]
    return va == vb or vb in _V_ALT.get(va, set())


def voiced_context(units_list, surf, i):
    """정답 음절 i 의 평음 초성이 유성 환경(어절 안, 앞 음절 표면 종성이 없거나 공명음)인가.
    어절 첫 음절은 앞 휴지 여부를 텍스트로 알 수 없어 'boundary' 로 둔다."""
    if units_list[i][2]:
        return "boundary"
    prev = surf[i - 1] if i > 0 else None
    if prev is None:
        return "unknown"
    return "voiced" if decompose(prev)[2] in SONORANT_CODA else "voiceless"


# ---------------------------------------------------------------- MFA 사전 대조
MFA_CAT = {}
for _p in ("k", "ɡ", "c", "ɟ", "t", "d", "p", "b", "tɕ", "dʑ", "sʰ", "ɕʰ", "s", "ɕ", "β", "ɣ"):
    MFA_CAT[_p] = "lenis"
for _p in ("kʰ", "cʰ", "tʰ", "pʰ", "tɕʰ"):
    MFA_CAT[_p] = "aspirated"
for _p in ("k͈", "c͈", "t͈", "p͈", "tɕ͈", "s͈", "ɕ͈"):
    MFA_CAT[_p] = "fortis"


MFA_DICT_PATH = os.path.expanduser("~/Documents/MFA/pretrained_models/dictionary/korean_mfa.dict")


def load_mfa_dict(path=MFA_DICT_PATH):
    d = {}
    if not os.path.isfile(path):
        return d
    for line in open(path, encoding="utf-8"):
        f = line.rstrip("\n").split("\t")
        if len(f) >= 6 and f[0] not in d:
            d[f[0]] = f[5].split()
    return d


def mfa_onset_cats(phones):
    """MFA 음소 열 → 계열 초성 범주 열(종성 불파음 ̚ 제외, ʲ·ʷ 제거). 'ː'(장음) 표기는 'long' 으로."""
    out = []
    for p in phones:
        if "̚" in p:
            continue
        long_ = "ː" in p
        b = p.replace("ʲ", "").replace("ʷ", "").replace("ː", "")
        if b in MFA_CAT:
            out.append(MFA_CAT[b] + ("_long" if long_ else ""))
    return out


MFA_VOICED = {"ɡ", "ɟ", "d", "b", "dʑ", "β", "ɣ"}


def mfa_lenis_voicing(phones):
    """MFA 음소 열 → 계열 평음 초성마다 유성 기호인가(True/False). 첫 음소는 제외(어절 첫 음절은 경계라 규칙 대상 아님)."""
    out = []
    for q, p in enumerate(phones):
        if q == 0 or "̚" in p:
            continue
        b = p.replace("ʲ", "").replace("ʷ", "").replace("ː", "")
        if MFA_CAT.get(b) == "lenis" and b not in ("sʰ", "ɕʰ", "s", "ɕ"):
            out.append(b in MFA_VOICED)
    return out


def g2p_onset_cats(surf_word):
    return [SERIES[decompose(c)[0]][1] for c in surf_word if decompose(c) and decompose(c)[0] in SERIES]


__all__ = ["normalize", "units", "align_weighted", "align_lev", "align_jamo", "align_eoj_then_syl",
           "pairs_from_ops", "classify_pair", "surface_syllables", "voiced_context", "decompose",
           "SERIES", "Counter", "load_mfa_dict", "mfa_onset_cats", "g2p_onset_cats"]


# ================================================================ turn 102 추가
# E 정렬: 공백 포함 문자열에서 (Levenshtein 편집 수, 자모 유사도 가중) 사전식 최소.
#   1순위가 Levenshtein 이므로 연산 수 = M1 CER 분자(D1) 와 정확히 같다 → 유형 합 = D1.
#   2순위(동점 해소)는 C 와 같은 가중: 대치 2·(다른 성분 수)/3, 공백·비한글이 낀 대치 2, 삭제·삽입 1.
def _w_sub(a, b):
    if a == b:
        return 0.0
    if a == " " or b == " ":
        return 2.0
    return sub_cost(a, b)


def align_lex(r, h):
    n, m = len(r), len(h)
    INF = (10 ** 9, 0.0)
    D = [[INF] * (m + 1) for _ in range(n + 1)]
    D[0][0] = (0, 0.0)
    for j in range(1, m + 1):
        D[0][j] = (j, float(j))
    for i in range(1, n + 1):
        D[i][0] = (i, float(i))
        ri = r[i - 1]
        Di, Dp = D[i], D[i - 1]
        for j in range(1, m + 1):
            hj = h[j - 1]
            if ri == hj:
                d = Dp[j - 1]
            else:
                x = Dp[j - 1]
                d = (x[0] + 1, x[1] + _w_sub(ri, hj))
            x = Dp[j]
            e = (x[0] + 1, x[1] + 1.0)
            if e < d:
                d = e
            x = Di[j - 1]
            e = (x[0] + 1, x[1] + 1.0)
            if e < d:
                d = e
            Di[j] = d
    ops, i, j = [], n, m
    while i > 0 or j > 0:
        cur = D[i][j]
        if i > 0 and j > 0:
            a, b = r[i - 1], h[j - 1]
            x = D[i - 1][j - 1]
            cand = x if a == b else (x[0] + 1, x[1] + _w_sub(a, b))
            if cand[0] == cur[0] and abs(cand[1] - cur[1]) < 1e-9:
                ops.append(("eq" if a == b else "sub", i - 1, j - 1))
                i, j = i - 1, j - 1
                continue
        if i > 0:
            x = D[i - 1][j]
            if x[0] + 1 == cur[0] and abs(x[1] + 1.0 - cur[1]) < 1e-9:
                ops.append(("del", i - 1, j))
                i -= 1
                continue
        ops.append(("ins", i, j - 1))
        j -= 1
    return ops[::-1]


def char_positions(norm_text):
    """공백 포함 문자열의 색인마다 (어절 번호, 어절 첫 글자?, 무공백 색인). 공백은 (앞 어절, False, None)."""
    out, e, first, k = [], 0, True, 0
    for ch in norm_text:
        if ch == " ":
            out.append((e, False, None))
            e += 1
            first = True
        else:
            out.append((e, first, k))
            first = False
            k += 1
    return out


def classify_op(op, rc, hc):
    """E 정렬 연산 하나 → error_class. 유형 합 = D1 이 되도록 공백이 낀 연산도 이름을 준다."""
    if op == "sub":
        if rc == " " or hc == " ":
            return {"error_class": "space_sub"}
        return classify_pair(rc, hc)
    if op == "del":
        return {"error_class": "space_del" if rc == " " else "deletion"}
    return {"error_class": "space_ins" if hc == " " else "insertion"}


def surface_map(norm_text):
    """정규화 문자열 → 공백 포함 색인마다 표면 음절(없으면 None).
    한글 구간(어절 안 연속 한글)마다 따로 g2pk2 에 넣는다. 숫자·라틴이 섞인 어절도 한글 구간에는 라벨이 붙는다."""
    runs = []   # (시작 색인, 문자열)
    i = 0
    while i < len(norm_text):
        if is_hangul(norm_text[i]):
            j = i
            while j < len(norm_text) and is_hangul(norm_text[j]):
                j += 1
            runs.append((i, norm_text[i:j]))
            i = j
        else:
            i += 1
    res = [None] * len(norm_text)
    if not runs:
        return res
    try:
        out = g2p()(" ".join(x for _, x in runs)).split()
    except Exception:
        return res
    if len(out) != len(runs):
        return res
    for (st, w), o in zip(runs, out):
        if len(o) == len(w) and all(is_hangul(c) for c in o) and all(_vowel_ok(x, y) for x, y in zip(w, o)):
            for q, c in enumerate(o):
                res[st + q] = c
    return res


def onset_cat(ch):
    d = decompose(ch) if ch else None
    if d and d[0] in SERIES:
        return SERIES[d[0]]
    return None
