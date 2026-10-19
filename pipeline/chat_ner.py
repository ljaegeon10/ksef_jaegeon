"""NER 채팅체 적응용 합성 문장 (KLUE-NER 형식: 글자 단위 tokens + BIO ner_tags).

KLUE-NER 은 뉴스·위키 문장이라 카카오톡 말투(호격 '민수야', 성 없이 부르는 이름, ㅋㅋ·ㅇㅃㄴ 같은 추임새)를 거의 못 본다.
그래서 (1) 채팅에서 이름이 쓰이는 대표적인 꼴과 (2) 이름처럼 보이지만 이름이 아닌 채팅 표현(전부 O)을 만들어
KLUE 학습 데이터에 섞는다. 이름은 흔한 성·이름 음절을 무작위로 조합한 가상 이름이라 실제 데이터와 무관하다.
"""
import random

from .name_filter import STOPWORDS
from .pii import has_final
from .synth import _NAME_SYLLABLES, R1, R2, SURNAMES

SYL = list(dict.fromkeys(R1 + R2 + list(_NAME_SYLLABLES)))


def _josa(name, with_final, without):
    return with_final if has_final(name[-1]) else without


# {N}: 이름 자리. 함수는 (이름) -> 조사가 붙은 문자열 조각을 돌려준다 (이름 글자만 PS 로 라벨).
NAME_TEMPLATES = [
    ("{N}{V} 뭐해", "voc"), ("{N}{V} 어디야", "voc"), ("{N}{V}!!", "voc"), ("야 {N}{V} 일어나", "voc"),
    ("{N}{V} 이거 봐 ㅋㅋㅋ", "voc"), ("{N}{V} 오늘 몇 시에 만나", "voc"), ("{N}{V} 고마워", "voc"),
    ("{N}{S} 온대", "subj"), ("{N}{S} 그랬어?", "subj"), ("{N}{S} 늦는다는데", "subj"), ("아까 {N}{S} 말한 거", "subj"),
    ("{N}{T} 왜 안 와", "top"), ("{N}{T} 집 갔어", "top"), ("근데 {N}{T} 뭐래", "top"),
    ("{N}{R} 같이 가자", "with"), ("{N}{R} 밥 먹었어", "with"), ("나 {N}{R} 피시방", "with"),
    ("{N}{O} 불러", "obj"), ("{N}{O} 누가 데려와", "obj"),
    ("{N} 진짜 웃기다 ㅋㅋ", "bare"), ("ㅋㅋㅋㅋ {N} 미쳤나봐", "bare"), ("@{N} 확인 좀", "bare"),
    ("{N} 언니 오늘 와?", "bare"), ("{N} 오빠 생일 언제야", "bare"), ("{N} 쌤 숙제 내줬어?", "bare"),
    ("{N} 선생님 오늘 안 오셔", "bare"), ("{N} 생일 축하해🎉", "bare"), ("{N}한테 물어봐", "bare"),
    ("{N}네 집에서 놀자", "bare"), ("{N} 번호 알아?", "bare"), ("{N}도 온대", "bare"),
]
PARTICLES = {"V": ("아", "야"), "S": ("이가", "가"), "T": ("이는", "는"), "R": ("이랑", "랑"), "O": ("이를", "를")}
NEG_LINES = [
    "ㅋㅋㅋㅋㅋ", "ㅎㅎ", "ㅇㅇ", "ㄱㄱ", "ㅇㅋ", "ㅇㅃㄴ", "ㄹㅇ", "ㅈㅅ", "ㅠㅠㅠ", "야야야", "야 뭐해", "헐 대박",
    "아 진짜 왜그래", "오빠 어디야", "언니 나 지금 가", "쌤 오늘 수업 있어요?", "엄마가 빨리 오래", "걍 집 갈래",
    "레알 ㅋㅋ", "개웃기네", "와 미쳤다", "누가 그랬어", "다들 어디야", "애들 다 왔어?", "선배 저 먼저 갈게요",
    "하하하하", "흐흐", "오키", "ㅂㅂ", "굿굿", "알빠노", "어쩔티비", "ㅇㅈ", "킹받네", "갓생 살자", "아 배고파",
]


def random_name(rng):
    given = rng.choice(SYL) + rng.choice(SYL) if rng.random() < 0.97 else rng.choice(SYL)
    r = rng.random()
    if r < 0.3:
        return rng.choice(SURNAMES) + given  # 성+이름
    return given  # 채팅에서는 성 없이 부르는 경우가 대부분


def _row(parts, label2id):
    """parts: [(text, is_name)] -> {"tokens": 글자 리스트, "ner_tags": BIO id}"""
    toks, tags = [], []
    for text, is_name in parts:
        for i, ch in enumerate(text):
            toks.append(ch)
            if is_name and not ch.isspace():
                tags.append(label2id["B-PS"] if i == 0 else label2id["I-PS"])
            else:
                tags.append(label2id["O"])
    return {"sentence": "".join(toks), "tokens": toks, "ner_tags": tags}


def name_line(rng, label2id):
    tpl, kind = rng.choice(NAME_TEMPLATES)
    name = random_name(rng)
    pre, post = tpl.split("{N}", 1)
    for k, (wf, wo) in PARTICLES.items():
        post = post.replace("{" + k + "}", _josa(name, wf, wo))
    if kind == "voc" and len(name) == 3 and rng.random() < 0.7:
        name = name[1:]  # 부를 때는 보통 성을 뺀다
        post = _josa(name, *PARTICLES["V"]) + post[1:] if post[:1] in ("아", "야") else post
    return _row([(pre, False), (name, True), (post, False)], label2id)


def neg_line(rng, label2id):
    if rng.random() < 0.6:
        t = rng.choice(NEG_LINES)
    else:  # 이름 필터 목록의 감탄사·호칭으로 짧은 줄 만들기
        t = " ".join(rng.sample(sorted(STOPWORDS), rng.randint(1, 3)))
        if rng.random() < 0.4:
            t += " " + "ㅋ" * rng.randint(2, 6)
    return _row([(t, False)], label2id)


def make(n, label2id, seed=0, neg_ratio=0.35):
    """채팅체 합성 문장 n 개 (이름 문장 + 비이름 문장)."""
    rng = random.Random(seed)
    return [neg_line(rng, label2id) if rng.random() < neg_ratio else name_line(rng, label2id) for _ in range(n)]
