"""PII 탐지(정규식 + NER) 와 비식별화(마스킹 / HMAC-SHA256 결정적 가명화)."""
import hashlib
import hmac
import json
import os
import random
import re
import secrets

from .name_filter import is_not_name
from .synth import PSEUDO_SYLLABLES, SURNAMES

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

    def __init__(self, secret, forbidden_names=()):
        self.secret = secret
        self.forbidden = set(forbidden_names)
        given = [a + b for a in PSEUDO_SYLLABLES for b in PSEUDO_SYLLABLES if a != b]
        self.dict1 = list(PSEUDO_SYLLABLES)
        self.dict2 = given[:]
        self.dict3 = [s + g for s in SURNAMES for g in given]
        rng = random.Random(0)  # 사전 순서는 공개되어도 무방 (인덱스를 정하는 것은 HMAC 키)
        rng.shuffle(self.dict2), rng.shuffle(self.dict3)
        self.used = set()
        self.table = {}  # hash -> pseudonym (원본 값은 저장하지 않는다)

    def key(self, etype, value):
        return hmac.new(self.secret, f"{etype}||{value}".encode(), hashlib.sha256).hexdigest()

    def _name(self, value):
        k = self.key("PER", value)
        if k in self.table:
            return self.table[k]
        # 원본과 같은 글자 수의 가명을 우선 배정 (1글자→1글자, 2글자→2글자, 3글자 이상→3글자).
        # 그 길이의 사전이 꽉 차면 한 단계 긴 사전으로 넘어가고, 전부 차면 무한 루프 대신 즉시 에러.
        order = [self.dict1, self.dict2, self.dict3]
        for d in order[min(len(value), 3) - 1:]:
            i = start = int(k[:16], 16) % len(d)
            while d[i] in self.used or d[i] in self.forbidden:
                i = (i + 1) % len(d)
                if i == start:
                    break
            else:
                break
        else:
            raise RuntimeError("가명 사전이 모자랍니다. pipeline/synth.py 의 PSEUDO_SYLLABLES 를 늘리세요.")
        self.used.add(d[i])
        self.table[k] = d[i]
        return d[i]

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
