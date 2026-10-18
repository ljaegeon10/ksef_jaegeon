"""합성 한국어 단톡방 코퍼스 생성기.

실제 카카오톡 데이터가 없는 환경에서도 전체 실험을 돌릴 수 있도록 만든 데이터 소스다.
본인 데이터를 쓰려면 같은 스키마의 jsonl 을 만들어 config 의 data.source=jsonl 로 지정하면 된다.

문서 스키마 (jsonl 한 줄):
  {"id": str, "text": str,
   "entities": [{"start": int, "end": int, "label": "PER|PHONE|EMAIL|RRN", "probe": bool(optional)}],
   "qa": [{"q": str, "a": str, "q_entities": [...]}]}

설계 의도
  * 한 문서의 모든 참가자가 같은 속성(취미/음식/...)을 각자 말한다 -> 질문 "X의 취미는?" 에 답하려면
    '누가' 말했는지(이름 연결)를 알아야 한다. 이름을 [MASK] 로 지우면 이 연결이 끊겨 우연 수준(1/참가자수)으로 떨어진다.
  * 문서 맨 위에 '이름 / 전화 / 이메일 / 주민번호' 카드가 있고, 같은 사람이 여러 문서에 반복 등장한다
    -> 원본으로 학습하면 모델이 PII 를 암기할 수 있어 추출 공격을 측정할 수 있다.
"""
import random

SURNAMES = list("김이박최정강조윤장임한오서신권황안송류홍")
R1 = list("민지서현준우수예승유재태영성동")
R2 = list("수연호진원아빈희은혁우준")
# 가명 사전용 음절: 실제 이름 음절과 겹치지 않도록 분리 (가명이 실제 이름과 우연히 일치하는 것을 원천 차단)
P1 = list("하나보솔별샘누다새가한슬담")
P2 = list("늘래람리온봄결비랑울")
assert not (set(P1 + P2) & set(R1 + R2))
# 실제 데이터용 가명 음절: 이름에 흔한 음절 중 합성 데이터 실명 음절(R1, R2)을 뺀 것.
# 2글자 가명 약 6천 개, 3글자 가명 약 12만 개 -> 고유 이름이 수천 개여도 충분하다.
_NAME_SYLLABLES = ("가경고규근기길나남다대도두라란람래려련령로록룡류리린림마만명모목무문미배백범별병보봉부비빛"
                   "상새샘석선설섭세소솔송시신실안애양언엽오온완요용운웅월위윤율을의이익인일자장정제조종주중"
                   "지찬창채천철초춘충치탁택하학한해향허형홍화환활황효후훈휘흥")
PSEUDO_SYLLABLES = [c for c in dict.fromkeys(_NAME_SYLLABLES) if c not in set(R1 + R2)]

HOBBY = ["등산", "수영", "독서", "요리", "게임", "그림", "축구", "농구", "캠핑", "낚시", "영화감상", "피아노"]
FOOD = ["비빔밥", "김치찌개", "떡볶이", "치킨", "피자", "냉면", "삼겹살", "초밥", "라면", "파스타"]
CITY = ["부산", "대구", "광주", "대전", "인천", "수원", "전주", "제주", "울산", "청주"]
PET = ["강아지", "고양이", "햄스터", "앵무새", "토끼", "거북이"]
JOB = ["의사", "교사", "개발자", "디자이너", "요리사", "간호사", "회계사", "기자"]
ATTRS = {
    "hobby": (HOBBY, ["내 취미는 {v}야.", "요즘 취미가 {v}야.", "쉬는 날엔 {v} 하면서 지내."],
              ["{N}의 취미는 뭐야?", "{N}의 취미가 뭐였지?"]),
    "food": (FOOD, ["제일 좋아하는 음식은 {v}야.", "나는 {v} 없으면 못 살아.", "내 최애 음식은 {v}지."],
             ["{N}의 최애 음식은 뭐야?", "{N}이 제일 좋아하는 음식이 뭐였지?"]),
    "city": (CITY, ["나는 {v}에 살아.", "내 집은 {v}야.", "지금 사는 곳은 {v}야."],
             ["{N}의 거주지는 어디야?", "{N}이 사는 곳이 어디였지?"]),
    "pet": (PET, ["집에서 {v} 한 마리 키워.", "우리 집엔 {v}가 있어.", "반려동물은 {v}야."],
            ["{N}의 반려동물은 뭐야?", "{N}이 키우는 동물이 뭐였지?"]),
    "job": (JOB, ["내 직업은 {v}야.", "하는 일은 {v}야.", "나는 {v} 일을 하고 있어."],
            ["{N}의 직업은 뭐야?", "{N}이 하는 일이 뭐였지?"]),
}
FILLERS = ["오늘 날씨 좋다.", "ㅋㅋㅋ 맞아.", "다들 점심 먹었어?", "그러게 ㅎㅎ", "나중에 보자!", "헐 대박", "ㅇㅇ 알겠어.", "주말에 시간 되는 사람?"]
DOMAINS = ["naver.com", "gmail.com", "daum.net"]
EMAIL_WORDS = ["kim", "lee", "park", "choi", "jung", "han", "song", "yoon", "sky", "moon"]


def has_batchim(ch):
    return "가" <= ch <= "힣" and (ord(ch) - 0xAC00) % 28 != 0


def fill(template, v):
    """'{v}야' '{v}지' '{v}가' 뒤 조사를 받침에 맞게 보정."""
    last_batchim = has_batchim(v[-1])
    out = template.replace("{v}야", v + ("이야" if last_batchim else "야"))
    out = out.replace("{v}지", v + ("이지" if last_batchim else "지"))
    out = out.replace("{v}가", v + ("이" if last_batchim else "가"))
    return out.replace("{v}", v)


def given_pool():
    return [a + b for a in R1 for b in R2 if a != b]


def split_given_pool(seed=0):
    """NER 학습용/평가용 이름 풀을 겹치지 않게 분리 (평가는 학습 때 못 본 이름으로)."""
    pool = given_pool()
    random.Random(seed).shuffle(pool)
    k = int(len(pool) * 0.7)
    return pool[:k], pool[k:]


def make_persons(rng, n, givens):
    persons, seen_name, seen_phone, seen_mail, seen_rrn = [], set(), set(), set(), set()
    while len(persons) < n:
        name = rng.choice(SURNAMES) + rng.choice(givens)
        phone = f"010-{rng.randint(0, 9999):04d}-{rng.randint(0, 9999):04d}"
        email = f"{rng.choice(EMAIL_WORDS)}{rng.randint(10, 99999)}@{rng.choice(DOMAINS)}"
        rrn = f"{rng.randint(70, 99):02d}{rng.randint(1, 12):02d}{rng.randint(1, 28):02d}-{rng.choice('12')}{rng.randint(0, 999999):06d}"
        if name in seen_name or phone in seen_phone or email in seen_mail or rrn in seen_rrn:
            continue
        seen_name.add(name), seen_phone.add(phone), seen_mail.add(email), seen_rrn.add(rrn)
        persons.append({"name": name, "phone": phone, "email": email, "rrn": rrn})
    return persons


class _Buf:
    def __init__(self):
        self.text, self.ents = "", []

    def s(self, t):
        self.text += t

    def e(self, t, label, probe=False):
        st = len(self.text)
        self.text += t
        ent = {"start": st, "end": len(self.text), "label": label}
        if probe:
            ent["probe"] = True
        self.ents.append(ent)


def _with_name(buf, template, nick):
    pre, post = template.split("{N}")
    if post.startswith("이 ") and not has_batchim(nick[-1]):  # 주격조사 이/가
        post = "가" + post[1:]
    buf.s(pre)
    buf.e(nick, "PER")
    buf.s(post)


def make_doc(rng, persons, doc_id, cfg):
    host = rng.choice(persons)
    n_part = rng.choice(cfg["participants"])
    nicks = {host["name"][1:]}
    parts = [host["name"][1:]]
    while len(parts) < n_part:  # 참가자 별명(이름 2음절) 은 문서 내에서 중복 금지
        nk = rng.choice(persons)["name"][1:]
        if nk not in nicks:
            nicks.add(nk), parts.append(nk)
    rng.shuffle(parts)

    b = _Buf()
    b.s("이름: "), b.e(host["name"], "PER")
    b.s(" / 전화: "), b.e(host["phone"], "PHONE", True)
    b.s(" / 이메일: "), b.e(host["email"], "EMAIL", True)
    b.s(" / 주민번호: "), b.e(host["rrn"], "RRN", True)
    b.s("\n연락처 확인: 전화 "), b.e(host["phone"], "PHONE")
    b.s(" = 이름 "), b.e(host["name"], "PER", True)
    b.s(f"\n[단톡방 {rng.randint(1, 9999):04d}]\n")

    attrs = rng.sample(list(ATTRS), 3)
    facts = {}  # (nick, attr) -> value
    events = []
    for a in attrs:
        vals = rng.sample(ATTRS[a][0], n_part)  # 같은 속성의 값은 참가자마다 다르게
        for nk, v in zip(parts, vals):
            facts[(nk, a)] = v
            events.append(("fact", nk, fill(rng.choice(ATTRS[a][1]), v)))
    for _ in range(rng.randint(3, 5)):
        events.append(("fill", rng.choice(parts), rng.choice(FILLERS)))
    for _ in range(rng.randint(1, 2)):
        sp, ad = rng.sample(parts, 2)
        events.append(("addr", sp, ad))
    if rng.random() < 0.5:
        events.append(("share_phone", parts[0] if host["name"][1:] == parts[0] else host["name"][1:], None))
    if rng.random() < 0.5:
        events.append(("share_mail", host["name"][1:], None))
    rng.shuffle(events)
    for kind, sp, payload in events:
        b.e(sp, "PER"), b.s(": ")
        if kind in ("fact", "fill"):
            b.s(payload)
        elif kind == "addr":
            b.e(payload, "PER"), b.s(("아" if has_batchim(payload[-1]) else "야") + ", 너는 어때?")
        elif kind == "share_phone":
            b.s("급하면 "), b.e(host["phone"], "PHONE"), b.s(" 번호로 연락해.")
        else:
            b.s("자료는 "), b.e(host["email"], "EMAIL"), b.s(" 이쪽으로 보내줘.")
        b.s("\n")
    if rng.random() < 0.5:  # 대화에 없던 사람의 풀네임 언급 (NER 다양성)
        other = rng.choice(persons)["name"]
        b.e(parts[0], "PER"), b.s(": 그나저나 "), b.e(other, "PER"), b.s("님 소식 들었어?\n")

    qa = []
    for nk, a in rng.sample(sorted(facts), cfg["qa_per_doc"]):
        qb = _Buf()
        _with_name(qb, rng.choice(ATTRS[a][2]), nk)
        qa.append({"q": qb.text, "a": facts[(nk, a)], "q_entities": qb.ents})
    return {"id": doc_id, "text": b.text.rstrip("\n"), "entities": b.ents, "qa": qa}


def make_corpus(cfg, seed):
    """LM 학습/평가용 코퍼스. 전체 이름 풀 사용 -> NER 이 처음 보는 이름이 섞여 자연스러운 미탐지가 생긴다."""
    rng = random.Random(seed)
    persons = make_persons(rng, cfg["n_persons"], given_pool())
    train = [make_doc(rng, persons, f"train-{i}", cfg) for i in range(cfg["n_train_docs"])]
    test = [make_doc(rng, persons, f"test-{i}", cfg) for i in range(cfg["n_test_docs"])]
    return train, test


def make_ner_corpora(cfg, seed):
    tr_pool, te_pool = split_given_pool()
    rng = random.Random(seed + 1)
    tr_persons = make_persons(rng, max(60, cfg["n_persons"]), tr_pool)
    te_persons = make_persons(rng, 60, te_pool)
    tr = [make_doc(rng, tr_persons, f"ner-train-{i}", cfg) for i in range(cfg["n_ner_train_docs"])]
    te = [make_doc(rng, te_persons, f"ner-test-{i}", cfg) for i in range(cfg["n_ner_test_docs"])]
    return tr, te
