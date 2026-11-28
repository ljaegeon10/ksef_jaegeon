#!/usr/bin/env python3
"""놓친 이름(정답에 있는데 정확히 못 찾음)과 헛잡음(찾았는데 정답이 아님)을 종류별로 센다. 숫자만 돌려준다 (이름·글은 내보내지 않음).

종류 (한 이름이 여러 종류에 들어갈 수 있음, '길이' 와 '결과' 는 하나씩만)
  결과   완전히 놓침(겹치는 예측 없음) / 경계 틀림(겹치는 예측은 있으나 시작·끝이 다름)
  길이   1글자 / 2글자 / 3글자 / 4글자 이상 (공백 뺀 글자 수)
  꼴     띄어 쓴 이름 / 한글 아닌 글자 포함(영문·숫자) / 자음·모음만(ㅈㅎ 등) / 흔한 성으로 시작하는 3글자(성+이름)
         / 한국식 아닌 한글 이름(외국 이름·예명: 성+흔한 이름 음절 2개나 흔한 이름 음절 2개가 아닌 것)
  뒤     뒤에 '아·야'(부르는 말) / 뒤에 '이'+조사(지훈이가, 지훈이랑) / 뒤에 호칭(씨·님·쌤·형·누나·언니·오빠) / 뒤에 바로 다른 조사
  자리   줄 맨 앞 / 줄에 이름만 있음
헛잡음 쪽은 '결과' 대신: 경계 틀림(정답과 겹침) / 정답과 안 겹침(그 줄에 정답 이름 없음) / 정답과 안 겹침(그 줄에 다른 정답 이름 있음)
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from pipeline.pii import KOREAN_SURNAMES, NATURAL_SYLLABLES  # noqa: E402

NS = set(NATURAL_SYLLABLES)

HONOR = ("씨", "님", "쌤", "형", "누나", "언니", "오빠", "선배", "선생")
JOSA = ("가", "는", "은", "를", "을", "랑", "한테", "에게", "도", "만", "와", "과", "의", "께", "이랑", "하고")


def _hangul(c):
    return "가" <= c <= "힣"


def _jamo(c):
    return "ㄱ" <= c <= "ㅣ"


def kinds(t, s, e):
    """줄 t 의 구간 [s, e) -> 종류 이름 목록 (결과 제외)."""
    w = t[s:e]
    core = "".join(w.split())
    out = []
    n = len(core)
    out.append("길이 1글자" if n <= 1 else "길이 2글자" if n == 2 else "길이 3글자" if n == 3 else "길이 4글자 이상")
    if " " in w.strip():
        out.append("꼴 띄어 쓴 이름")
    if any(not _hangul(c) and not _jamo(c) for c in core):
        out.append("꼴 한글 아닌 글자 포함")
    if core and all(_jamo(c) for c in core):
        out.append("꼴 자음·모음만")
    if n == 3 and core[0] in KOREAN_SURNAMES and all(_hangul(c) for c in core):
        out.append("꼴 성+이름 3글자")
    if core and all(_hangul(c) for c in core) and not ((n == 3 and core[0] in KOREAN_SURNAMES and all(c in NS for c in core[1:]))
                                                       or (n == 2 and all(c in NS for c in core))):
        out.append("꼴 한국식 아닌 한글 이름")  # 외국 이름·예명 등 (make_name_pool.py 의 '외국·예명'·'띄어쓴' 과 같은 기준)
    after = t[e:e + 3]
    if after[:1] in ("아", "야"):
        out.append("뒤 아·야")
    elif after[:1] == "이" and (after[1:2] == "" or after[1:2] in "가는랑한도만와의나야" or after[1:2] == " "):
        out.append("뒤 이+조사")
    elif after.lstrip().startswith(HONOR):
        out.append("뒤 호칭")
    elif after.startswith(JOSA):
        out.append("뒤 조사")
    if not t[:s].strip():
        out.append("자리 줄 맨 앞")
    if not (t[:s] + t[e:]).strip():
        out.append("자리 이름만 있는 줄")
    return out


def count(lines, gold, pred):
    """-> (놓친 이름 종류별 수, 헛잡음 종류별 수, 정답 이름 종류별 전체 수). 모두 dict."""
    fn, fp, allg = {}, {}, {}

    def add(d, k):
        d[k] = d.get(k, 0) + 1

    for t, g, p in zip(lines, gold, pred):
        g, p = set(map(tuple, g)), set(map(tuple, p))
        for s, e in g:
            ks = kinds(t, s, e)
            for k in ks:
                add(allg, k)
            add(allg, "전체")
            if (s, e) in p:
                continue
            add(fn, "전체")
            add(fn, "결과 경계 틀림" if any(x < e and s < y for x, y in p) else "결과 완전히 놓침")
            for k in ks:
                add(fn, k)
        for s, e in p:
            if (s, e) in g:
                continue
            add(fp, "전체")
            if any(x < e and s < y for x, y in g):
                add(fp, "결과 경계 틀림")
            else:
                add(fp, "결과 정답과 안 겹침 (정답 이름 없는 줄)" if not g else "결과 정답과 안 겹침 (다른 정답 이름 있는 줄)")
            for k in kinds(t, s, e):
                add(fp, k)
    return fn, fp, allg


ORDER = ["전체", "결과 완전히 놓침", "결과 경계 틀림", "결과 정답과 안 겹침 (정답 이름 없는 줄)", "결과 정답과 안 겹침 (다른 정답 이름 있는 줄)",
         "길이 1글자", "길이 2글자", "길이 3글자", "길이 4글자 이상",
         "꼴 띄어 쓴 이름", "꼴 한글 아닌 글자 포함", "꼴 자음·모음만", "꼴 성+이름 3글자", "꼴 한국식 아닌 한글 이름",
         "뒤 아·야", "뒤 이+조사", "뒤 호칭", "뒤 조사", "자리 줄 맨 앞", "자리 이름만 있는 줄"]


def bootstrap(gold, preds, n_boot=2000, seed=0):
    """preds: {이름: 예측}. -> {이름: (P구간, R구간, F1구간)}, 첫 이름과의 F1 차이 {이름: (차이, 하한, 상한, 더 높을 확률)}.
    같은 줄 뽑기를 모든 조합에 똑같이 쓴다 (짝지은 비교)."""
    import random
    keys = list(preds)
    per = {k: [(len(set(map(tuple, g)) & set(map(tuple, p))), len(g), len(p)) for g, p in zip(gold, preds[k])] for k in keys}

    def prf(rows, idx):
        tp = sum(rows[i][0] for i in idx)
        ng = sum(rows[i][1] for i in idx)
        npd = sum(rows[i][2] for i in idx)
        P, R = tp / max(1, npd), tp / max(1, ng)
        return P, R, (2 * P * R / (P + R) if P + R else 0.0)

    rng = random.Random(seed)
    n = len(gold)
    samples = [[rng.randrange(n) for _ in range(n)] for _ in range(n_boot)]

    def q(v):
        v = sorted(v)
        return v[int(0.025 * len(v))], v[int(0.975 * len(v)) - 1]

    vals = {k: [prf(per[k], idx) for idx in samples] for k in keys}
    ci = {k: tuple(q([x[j] for x in vals[k]]) for j in range(3)) for k in keys}
    ref = keys[0]
    diff = {}
    for k in keys[1:]:
        d = [a[2] - b[2] for a, b in zip(vals[k], vals[ref])]
        lo, hi = q(d)
        diff[k] = (prf(per[k], range(n))[2] - prf(per[ref], range(n))[2], lo, hi, sum(x > 0 for x in d) / len(d))
    return ci, diff
