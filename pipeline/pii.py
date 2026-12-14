"""PII 탐지(정규식 + NER) 와 비식별화(마스킹 / HMAC-SHA256 결정적 가명화)."""
import hashlib
import hmac
import json
import os
import random
import re
import secrets

from .name_filter import is_not_name
from .synth import _NAME_SYLLABLES, PSEUDO_SYLLABLES, R1, R2, SURNAMES

# v2(실제 데이터용) 가명 음절: 실제 한국 이름에 흔한 음절을 모두 쓴다. 실명과의 우연한 일치는 forbidden 으로 막는다.
NATURAL_SYLLABLES = list(dict.fromkeys(R1 + R2 + list(_NAME_SYLLABLES)))
# 실명에서 성을 떼어 낼 때 쓰는 흔한 한 글자 성
KOREAN_SURNAMES = set(SURNAMES) | set("전고문양손배백허유남심노하곽성차주우구민진나지엄채원천방공현함변염여추도소석선설마길연위표명기반왕금옥육인맹제모탁국어은편용예봉경")


def has_final(ch):
    """한글 음절에 받침이 있는지. 받침 유무가 같아야 '민수야/재건아', '민수가/재건이가' 같은 조사가 그대로 맞는다."""
    o = ord(ch) - 0xAC00
    return 0 <= o < 11172 and o % 28 != 0


def final_class(ch):
    """끝 음절의 받침 종류: 0 = 받침 없음, 1 = ㄹ 받침, 2 = 그 밖의 받침.

    대부분의 조사(이/가, 을/를, 은/는, 아/야)는 받침 유무만 보면 되지만, 부사격 조사 '(으)로'는
    ㄹ 받침 뒤에서 받침이 없을 때처럼 '로'가 붙는다('하늘로', '민수로' / '지연으로').
    그래서 ㄹ 받침을 따로 나누어야 '하늘로'가 '지연로'처럼 어색해지지 않는다.
    """
    o = ord(ch) - 0xAC00
    if not (0 <= o < 11172) or o % 28 == 0:
        return 0
    return 1 if o % 28 == 8 else 2


# v3 에서 같은 받침 종류의 가명이 모자랄 때 넘어갈 순서. 가장 많은 조사가 그대로 맞는 쪽부터.
# ㄹ -> 그 밖의 받침(이/가·을/를 등 유지) -> 받침 없음(로 유지) / 그 밖의 받침 -> ㄹ -> 받침 없음 / 받침 없음 -> ㄹ(로 유지) -> 그 밖의 받침
FINAL_FALLBACK = {0: (0, 1, 2), 1: (1, 2, 0), 2: (2, 1, 0)}

EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
RRN_RE = re.compile(r"(?<!\d)\d{6}-?[1-4]\d{6}(?!\d)")
# 전화번호. 휴대전화(01X)는 구분자가 없어도 잡고, 유선·인터넷 전화(02, 031~064, 070, 050X, 080)는 구분자(-, ., 공백)가 있을 때만 잡는다
# (구분자 없는 9~10자리 숫자는 전화번호가 아닌 경우가 많다). PHONE_RE_V1 은 휴대전화만 잡던 처음 규칙: 언어 모델 검증 실험의 데이터는 이 규칙으로 만들었다.
PHONE_RE_V1 = re.compile(r"(?<!\d)01[016789][-. ]?\d{3,4}[-. ]?\d{4}(?!\d)")
PHONE_RE = re.compile(r"(?<!\d)(?:01[016789][-. ]?\d{3,4}[-. ]?\d{4}|(?:02|0[3-6][1-5]|070|050\d|080)[-. ]\d{3,4}[-. ]\d{4})(?!\d)")
MASK = "[MASK]"


def regex_spans(text, phone_re=None):
    """형식이 정해진 개인정보(이메일 주소·주민등록번호·전화번호) 구간. phone_re 를 주면 그 전화번호 규칙을 쓴다 (비교용)."""
    spans = []
    for label, rx in (("EMAIL", EMAIL_RE), ("RRN", RRN_RE), ("PHONE", phone_re or PHONE_RE)):
        for m in rx.finditer(text):
            if not any(m.start() < e and s < m.end() for s, e, _ in spans):  # RRN 이 전화번호로 중복 탐지되는 것 방지
                spans.append((m.start(), m.end(), label))
    return sorted(spans)


def load_names(path):
    """tools/name_candidates.py 검수 결과(names.json) -> {"names", "ambiguous", "not_names"} 집합."""
    d = json.load(open(path, encoding="utf-8"))
    return {k: set(d.get(k, [])) for k in ("names", "ambiguous", "not_names")}


def promote_ambiguous(names, cands_path, thresh):
    """사전의 '이름' 중, 전체 데이터에서 NER 이 이름이라고 본 비율(ner_hits / 등장 횟수)이 thresh 미만인 것을 '애매'로 옮긴다.
    NER 이 대부분의 자리에서 이름이 아니라고 보는 문자열은 일반 단어로도 쓰일 가능성이 크다 -> NER 이 확인한 자리만 지운다.
    cands_path: tools/name_candidates.py 의 candidates.json (정답 없이 데이터 전체에서 센 값이라 평가셋을 보지 않는다)."""
    c = {x["text"]: x for x in json.load(open(cands_path, encoding="utf-8"))["candidates"]}
    moved = {n for n in names["names"] if n in c and c[n]["total"] and c[n]["ner_hits"] / c[n]["total"] < thresh}
    return {"names": names["names"] - moved, "ambiguous": names["ambiguous"] | moved,
            "not_names": names["not_names"]}, len(moved)


class Detector:
    """정규식(구조화 PII) + 이름. 겹치면 정규식 > 이름 사전 > NER 순서로 우선.

    names(검수한 이름 사전)가 있으면:
      names      2글자 이상은 문장 어디에 나오든 사전 매칭으로 잡는다 (NER 이 그 줄에서 놓쳐도 잡힘)
      ambiguous  이름이기도 하고 일반 단어이기도 한 것: NER 이 그 자리를 이름이라고 할 때만 잡는다 (1글자 이름도 여기)
      not_names  NER 이 이름이라고 해도 버린다
      사전에 없는(검수 안 된) NER 결과는 unreviewed 설정에 따른다:
        keep   채팅체 필터만 거쳐 그대로 쓴다 (기본, 재현율 우선)
        drop   버린다 (strict=True 와 같음, 정밀도 우선)
        agree  두 NER(ner, ner2)이 모두 이름이라고 한 것만 쓴다 (둘의 절충)
    ambiguous_by: '애매' 단어를 지우는 조건 (either / both / first / second, ner2 가 있을 때만 의미 있음)
    ner2(두 번째 NER)를 주면 '애매' 단어는 둘 중 하나만 이름이라고 해도 잡는다. keep 에서는 두 모델의 합집합이 된다.
    """

    def __init__(self, ner=None, name_miss_rate=0.0, seed=0, name_filter=True, names=None, strict=False,
                 ner2=None, unreviewed=None, ambiguous_by="either"):
        """name_miss_rate: 탐지된 인명을 확률적으로 놓치게 하는 '시뮬레이션' 변수(기본 0).
        NER 성능이 낮을 때의 유출 위험을 민감도 분석하기 위한 것이며, 실제 NER 성능 측정과는 별개다."""
        self.ner = ner
        self.ner2 = ner2
        self.unrev = unreviewed or ("drop" if strict else "keep")
        assert self.unrev in ("keep", "drop", "agree") and (self.unrev != "agree" or ner2 is not None)
        # '애매' 단어를 누가 이름이라고 해야 지우나: either 둘 중 하나 / both 둘 다 / first 첫 모델 / second 두 번째 모델
        self.amb_by = ambiguous_by if ner2 is not None else "first"
        assert self.amb_by in ("either", "both", "first", "second")
        self.miss = name_miss_rate
        self.rng = random.Random(seed)
        self.name_filter = name_filter  # 채팅체 오탐(ㅇㅃㄴ, 야야야, 헐 ...) 제거 규칙 (pipeline/name_filter.py)
        self.filtered = 0
        self.stats = {k: 0 for k in ("dict_spans", "dict_spans_found_by_ner", "ner_spans", "ner_kept_ambiguous",
                                     "ner_kept_unreviewed", "ner_dropped_not_name", "ner_dropped_filter")}
        self.names = names
        self.unreviewed = {}  # 사전에 없어 NER 판단대로 지운 문자열 -> 횟수 (개수만 통계에 남김)
        self.name_rx = None
        if names:
            exact = sorted((n for n in names["names"] if len(n) >= 2), key=len, reverse=True)
            self.ambiguous = names["ambiguous"] | {n for n in names["names"] if len(n) < 2}
            if exact:  # 긴 이름부터: '김민수'가 있으면 '민수'보다 먼저 잡힌다
                self.name_rx = re.compile("|".join(re.escape(n) for n in exact))

    def _ner_spans(self, texts, ner=None):
        ner = ner or self.ner
        names = [[] for _ in texts]
        if ner is None:
            return names
        lines, owners = [], []
        for i, t in enumerate(texts):
            off = 0
            for ln in t.split("\n"):
                lines.append(ln), owners.append((i, off))
                off += len(ln) + 1
        for (i, off), spans in zip(owners, ner.predict(lines)):
            names[i] += [(s + off, e + off) for s, e in spans]
        return names

    def detect_many(self, texts):
        out = []
        st = self.stats
        second = self._ner_spans(texts, self.ner2) if self.ner2 is not None else [[] for _ in texts]
        for t, ner, ner_b in zip(texts, self._ner_spans(texts), second):
            rs = regex_spans(t)
            hit = lambda s, e, spans: any(s < y and x < e for x, y, *_ in spans)
            first_only = ner
            ner = ner + [sp for sp in ner_b if not hit(sp[0], sp[1], first_only)]  # 두 번째 모델만 찾은 것도 후보에 넣는다
            dic = []
            if self.name_rx:
                dic = [(m.start(), m.end(), "PER") for m in self.name_rx.finditer(t) if not hit(m.start(), m.end(), rs)]
            st["dict_spans"] += len(dic)
            st["dict_spans_found_by_ner"] += sum(hit(s, e, ner) for s, e, _ in dic)
            keep = []
            for s, e in ner:
                st["ner_spans"] += 1
                x = t[s:e].strip()
                s += t[s:e].find(x) if x else 0
                e = s + len(x)
                if not x:
                    continue
                if hit(s, e, rs) or hit(s, e, dic):
                    continue
                if self.names and x in self.names["not_names"]:
                    st["ner_dropped_not_name"] += 1
                    continue
                if self.names and x in self.ambiguous:
                    by1, by2 = hit(s, e, first_only), hit(s, e, ner_b)
                    if not {"either": by1 or by2, "both": by1 and by2, "first": by1, "second": by2}[self.amb_by]:
                        st["ner_dropped_ambiguous"] = st.get("ner_dropped_ambiguous", 0) + 1
                        continue
                    st["ner_kept_ambiguous"] += 1
                elif self.name_filter and is_not_name(x):
                    self.filtered += 1
                    st["ner_dropped_filter"] += 1
                    continue
                elif self.names:
                    if self.unrev == "drop" or (self.unrev == "agree" and not (hit(s, e, first_only) and hit(s, e, ner_b))):
                        st["ner_dropped_unreviewed"] = st.get("ner_dropped_unreviewed", 0) + 1
                        continue
                    st["ner_kept_unreviewed"] += 1
                    self.unreviewed[x] = self.unreviewed.get(x, 0) + 1
                if self.miss and self.rng.random() < self.miss:
                    continue
                keep.append((s, e, "PER"))
            out.append(sorted(rs + dic + keep))
        return out


class Pseudonymizer:
    """원본 값 -> HMAC-SHA256(secret, type||value) -> 가상 값. 같은 입력은 항상 같은 가명.

    인명은 '가상 인명 사전'(Hash -> Value) 에 먼저 배정된 순서대로 충돌 없이 할당한다.
    """

    def __init__(self, secret, forbidden_names=(), style="v1"):
        """style
          v1: 합성 실험용. 합성 실명 음절(R1, R2)을 뺀 음절로 가명을 만들고, 이름 전체를 통째로 매핑.
          v2: 실제 데이터용. ① 흔한 이름 음절로 자연스러운 가명 ② 끝 글자 받침 유무를 원본과 맞춰 조사(아/야, 이/가)
              유지 ③ '김민수'는 성+이름으로 나눠 매핑해 '민수'와 같은 이름 가명을 공유(같은 사람의 호칭 일관성).
              논문의 언어 모델 검증 데이터와 가명 4,000개 시험은 이 방식으로 만들었다.
          v3: v2 + 받침 유무 대신 받침 종류(없음 / ㄹ / 그 밖)를 맞춘다. ㄹ 받침 뒤에 '(으)로'가 '로'로 붙는
              것까지 지켜 '하늘로' 같은 문장도 자연스럽게 남는다. 라이브러리(deid_api)의 기본값.
        """
        self.secret = secret
        self.style = style
        self.forbidden = set(forbidden_names)
        self.used = set()
        self.table = {}  # hash -> pseudonym (원본 값은 저장하지 않는다)
        rng = random.Random(0)  # 사전 순서는 공개되어도 무방 (인덱스를 정하는 것은 HMAC 키)
        if style == "v1":
            given = [a + b for a in PSEUDO_SYLLABLES for b in PSEUDO_SYLLABLES if a != b]
            self.dict1 = list(PSEUDO_SYLLABLES)
            self.dict2 = given[:]
            self.dict3 = [s + g for s in SURNAMES for g in given]
            rng.shuffle(self.dict2), rng.shuffle(self.dict3)
            return
        # v2: 실명의 이름 부분(성 제외)도 가명으로 쓰지 않는다
        self.forbidden |= {n[1:] for n in forbidden_names if len(n) == 3 and n[0] in KOREAN_SURNAMES}
        syl = NATURAL_SYLLABLES
        pools = {1: list(syl), 2: [a + b for a in syl for b in syl if a != b]}
        pools[3] = [s + g for s in SURNAMES for g in pools[2][:4000]]
        self.pools = {}
        for n, words in pools.items():
            rng.shuffle(words)
            if style == "v3":
                for c in (0, 1, 2):
                    self.pools[(n, c)] = [w for w in words if final_class(w[-1]) == c]
            else:
                for fin in (False, True):
                    self.pools[(n, fin)] = [w for w in words if has_final(w[-1]) == fin]

    def _final(self, ch):
        """가명 사전을 나누는 기준: v3 은 받침 종류, v2 는 받침 유무."""
        return final_class(ch) if self.style == "v3" else has_final(ch)

    def key(self, etype, value):
        return hmac.new(self.secret, f"{etype}||{value}".encode(), hashlib.sha256).hexdigest()

    def _pick(self, k, dicts):
        for d in dicts:
            i = start = int(k[:16], 16) % len(d)
            while d[i] in self.used or d[i] in self.forbidden:
                i = (i + 1) % len(d)
                if i == start:
                    break
            else:
                self.used.add(d[i])
                return d[i]
        raise RuntimeError("가명 사전이 모자랍니다. pipeline/synth.py 의 PSEUDO_SYLLABLES 를 늘리세요.")

    def _name(self, value):
        k = self.key("PER", value)
        if k in self.table:
            return self.table[k]
        if self.style == "v1":
            # 원본과 같은 글자 수의 가명을 우선 배정 (1글자→1글자, 2글자→2글자, 3글자 이상→3글자).
            # 그 길이의 사전이 꽉 차면 한 단계 긴 사전으로 넘어가고, 전부 차면 무한 루프 대신 즉시 에러.
            out = self._pick(k, [self.dict1, self.dict2, self.dict3][min(len(value), 3) - 1:])
        elif len(value) == 3 and value[0] in KOREAN_SURNAMES:
            given = self._given(value[1:])
            ks = self.key("SUR", value[0])
            for j in range(len(SURNAMES)):  # 성은 해시로 고르고, 다른 사람과 전체 가명이 겹치면 다음 성
                out = SURNAMES[(int(ks[:8], 16) + j) % len(SURNAMES)] + given
                if out not in self.used and out not in self.forbidden:
                    break
            else:
                out = self._pick(k, [self.pools[(3, self._final(value[-1]))]])
            self.used.add(out)
        else:
            out = self._given(value)
        self.table[k] = out
        return out

    def _given(self, value):
        """성을 뺀 이름(또는 성 없이 부르는 이름) -> 같은 길이·같은 받침 유무의 가명. '민수'와 '김민수'의 '민수'는 같은 가명."""
        k = self.key("PERG", value)
        if k in self.table:
            return self.table[k]
        n = min(max(len(value), 1), 3)
        if self.style == "v3":
            order = [(m, c) for c in FINAL_FALLBACK[final_class(value[-1])] for m in range(n, 4)]
        else:
            fin = has_final(value[-1])
            order = [(m, fin) for m in range(n, 4)] + [(m, not fin) for m in range(n, 4)]
        out = self._pick(k, [self.pools[o] for o in order])
        self.table[k] = out
        return out

    def _digits(self, k, n):
        return str(int(k[16:32], 16) % (10 ** n)).zfill(n)

    def replace(self, etype, value):
        if etype == "PER":
            return self._name(value)
        if etype == "RRN":
            return "[RRN]"
        norm = re.sub(r"\D", "", value) if etype == "PHONE" else value.lower()
        k = self.key(etype, norm)
        if k in self.table:
            return self.table[k]
        if etype == "PHONE":
            d = self._digits(k, 8)
            out = f"010-{d[:4]}-{d[4:]}"
        else:
            doms = ["naver.com", "gmail.com", "daum.net"]
            out = f"user{self._digits(k, 5)}@{doms[int(k[:4], 16) % 3]}"
        self.table[k] = out
        return out

    def save(self, path):
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.table, f, ensure_ascii=False, indent=0)


def load_or_create_secret(path):
    env = os.environ.get("KSEF_SECRET")
    if env:
        return env.encode()
    if os.path.exists(path):
        return open(path, "rb").read()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    key = secrets.token_bytes(32)
    open(path, "wb").write(key)
    return key


def apply(text, spans, mode, pseudo=None):
    """spans 를 치환. mode: 'mask' | 'pseudo'. 반환: (새 텍스트, [(원본시작, 원본끝, 새시작, 새끝)])."""
    out, reps, last, delta = [], [], 0, 0
    for s, e, label in spans:
        new = MASK if mode == "mask" else pseudo.replace(label, text[s:e])
        out.append(text[last:s]), out.append(new)
        reps.append((s, e, s + delta, s + delta + len(new)))
        delta += len(new) - (e - s)
        last = e
    out.append(text[last:])
    return "".join(out), reps


def shift(pos, reps):
    """원본 위치 pos 가 치환 후 어디가 되는지. pos 를 감싸는 치환이 있으면 그 치환의 시작."""
    d = 0
    for s, e, ns, ne in reps:
        if e <= pos:
            d = ne - e
        elif s < pos < e or s == pos:
            return ns
    return pos + d
