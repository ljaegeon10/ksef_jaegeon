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

EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
RRN_RE = re.compile(r"(?<!\d)\d{6}-?[1-4]\d{6}(?!\d)")
PHONE_RE = re.compile(r"(?<!\d)01[016789][-. ]?\d{3,4}[-. ]?\d{4}(?!\d)")
MASK = "[MASK]"


def regex_spans(text):
    spans = []
    for label, rx in (("EMAIL", EMAIL_RE), ("RRN", RRN_RE), ("PHONE", PHONE_RE)):
        for m in rx.finditer(text):
            if not any(m.start() < e and s < m.end() for s, e, _ in spans):  # RRN 이 전화번호로 중복 탐지되는 것 방지
                spans.append((m.start(), m.end(), label))
    return sorted(spans)


class Detector:
    """정규식(구조화 PII) + NER(인명). 겹치면 정규식 우선."""

    def __init__(self, ner=None, name_miss_rate=0.0, seed=0, name_filter=True):
        """name_miss_rate: 탐지된 인명을 확률적으로 놓치게 하는 '시뮬레이션' 변수(기본 0).
        NER 성능이 낮을 때의 유출 위험을 민감도 분석하기 위한 것이며, 실제 NER 성능 측정과는 별개다."""
        self.ner = ner
        self.miss = name_miss_rate
        self.rng = random.Random(seed)
        self.name_filter = name_filter  # 채팅체 오탐(ㅇㅃㄴ, 야야야, 헐 ...) 제거 규칙 (pipeline/name_filter.py)
        self.filtered = 0

    def detect_many(self, texts):
        names = [[] for _ in texts]
        if self.ner is not None:
            lines, owners = [], []
            for i, t in enumerate(texts):
                off = 0
                for ln in t.split("\n"):
                    lines.append(ln), owners.append((i, off))
                    off += len(ln) + 1
            for (i, off), spans in zip(owners, self.ner.predict(lines)):
                for s, e in spans:
                    if self.name_filter and is_not_name(texts[i][s + off:e + off]):
                        self.filtered += 1
                        continue
                    names[i].append((s + off, e + off, "PER"))
        out = []
        for t, nm in zip(texts, names):
            rs = regex_spans(t)
            keep = [x for x in nm if not any(x[0] < e and s < x[1] for s, e, _ in rs)
                    and not (self.miss and self.rng.random() < self.miss)]
            out.append(sorted(rs + keep))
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
            for fin in (False, True):
                self.pools[(n, fin)] = [w for w in words if has_final(w[-1]) == fin]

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
                out = self._pick(k, [self.pools[(3, has_final(value[-1]))]])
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
