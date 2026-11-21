"""'이름이 아닌 말'을 많이 배우게 하는 대조 합성 문장 (KLUE-NER 형식: 글자 단위 tokens + BIO ner_tags).

처음 보는 대화에서 NER 의 약점은 정밀도다: 이름은 거의 놓치지 않지만 이름처럼 생긴 일반 말도 잡는다.
그래서 세 종류의 문장을 만든다.
  1. 이름 겸용 단어의 대조 쌍: '하늘·보람·사랑·지연' 같은 말을 일반 단어로 쓴 문장(전부 O)과 같은 말을 이름으로 쓴 문장(PS).
     글자가 아니라 문맥으로 구분하도록 같은 단어를 양쪽에 다 보여 준다.
  2. 지명(LC): '강남에서 만나자', '홍대 가는 중' 처럼 채팅에 자주 나오는 장소.
  3. 브랜드·가게·서비스(OG): '스타벅스에서 기다릴게' 처럼 채팅에 자주 나오는 상호.
지명·브랜드는 KLUE 표지(LC, OG)를 그대로 붙여 KLUE 학습 데이터와 어긋나지 않게 한다.
사람 이름만 PS 이므로, 2·3 은 모델에게 '이름의 여집합'을 보여 주는 예시가 된다.
우리 카톡이나 공개 대화에서 나온 말은 쓰지 않는다 (그 데이터를 '처음 보는 대화' 평가에 쓰기 때문).
"""
import random

from .chat_ner import NAME_TEMPLATES, PARTICLES, _josa
from .pii import has_final

# 이름으로도 쓰이는 일반 단어 -> 그 단어를 일반 말로 쓴 채팅 문장들 ({W} 자리에 단어, {S}/{T}/{O}/{R} 는 조사)
HOMOGRAPH_LINES = {
    "하늘": ["오늘 {W} 진짜 맑다", "{W} 사진 찍었어", "창밖에 {W} 봐 봐", "{W}{S} 너무 예쁘다"],
    "바다": ["주말에 {W} 보러 갈래?", "{W} 가고 싶다 ㅠㅠ", "{W}{S} 엄청 파랗더라"],
    "노을": ["퇴근길에 {W} 미쳤다", "{W} 사진 보내 줄게", "{W}{S} 너무 예뻐서 찍음"],
    "이슬": ["아침에 {W} 맺힌 거 봤어", "풀에 {W}{S} 잔뜩"],
    "단비": ["오늘 비 진짜 {W}였다", "가뭄에 {W}네"],
    "사랑": ["나 너 {W}해", "{W}{S} 뭔지 모르겠다", "{W} 노래 추천 좀", "첫{W} 얘기 해 줘"],
    "보람": ["오늘 진짜 {W} 있었다", "봉사하니까 {W}{S} 느껴짐", "공부한 {W}{S} 있네"],
    "지혜": ["{W}롭게 해결하자", "할머니 {W}는 못 이겨", "생활의 {W} 영상 봤어"],
    "슬기": ["{W}로운 생활 숙제 했어?", "{W}롭게 넘겨"],
    "기쁨": ["합격 소식에 {W} 두 배", "{W}{O} 나누자"],
    "소망": ["새해 {W} 적어 내래", "내 {W}{T} 방학"],
    "희망": ["아직 {W} 있어", "{W} 사항 적어 내"],
    "은혜": ["이 {W} 잊지 않을게 ㅋㅋ", "스승의 {W}"],
    "행복": ["오늘 너무 {W}하다", "{W}{S} 별거냐"],
    "미래": ["{W}에 뭐 하고 싶어?", "{W}{S} 걱정된다"],
    "마음": ["{W}{S} 편해졌어", "내 {W} 알지?"],
    "한결": ["기분이 {W} 나아졌어", "약 먹으니까 {W} 낫다"],
    "지연": ["버스 {W}돼서 늦음", "열차 {W} 때문에 망함", "배송 {W}된대"],
    "수정": ["보고서 {W} 좀 해 줘", "파일 {W}했어", "{W} 테이프 있어?"],
    "미소": ["{W} 짓는 거 귀엽다", "{W}{S} 예쁘네"],
    "소라": ["{W}빵 먹고 싶다", "바닷가에서 {W} 껍데기 주움"],
    "하나": ["{W}만 더 먹자", "{W}도 모르겠어", "{W} 둘 셋"],
    "우주": ["{W} 다큐 봤어", "{W}{S} 넓긴 넓다"],
    "정의": ["{W} 구현 ㅋㅋ", "단어 {W} 찾아봐"],
    "다정": ["좀 {W}하게 말해 줘", "{W}한 척 하지 마"],
    "영원": ["{W}히 친구하자", "{W}한 건 없어"],
    "나비": ["{W} 날아다님", "{W} 효과 몰라?"],
    "진주": ["{W} 귀걸이 샀어", "{W} 목걸이 예쁘다"],
    "구슬": ["{W} 아이스크림 먹자", "{W}{S} 굴러감"],
    "유리": ["{W}{S} 깨졌어", "{W}창 닦았다"],
    "장미": ["{W} 한 송이 샀어", "{W}꽃 예쁘다"],
    "사과": ["{W}할게 미안해", "{W} 깎아 먹자", "{W}{S} 달다"],
    "가을": ["{W} 날씨 최고", "벌써 {W}이네"],
    "겨울": ["{W} 방학 언제야", "{W}{S} 너무 춥다"],
    "새벽": ["{W}까지 게임함", "{W}에 깼어"],
    "용기": ["{W} 내서 말했어", "{W}{S} 없다"],
    "믿음": ["{W}{S} 안 가", "{W}직하네"],
    "아름": ["{W}다운 밤이에요", "{W}답다"],
    "빛나": ["별이 {W}는 밤", "눈이 {W}네"],
    "온유": ["{W}한 성격이래"],
    "나래": ["꿈의 {W}를 펼쳐라"],
}
PLACES = ["강남", "홍대", "신촌", "잠실", "판교", "성수", "연남동", "을지로", "명동", "해운대", "광안리", "서면", "동성로",
          "수원", "인천", "부산", "대구", "제주", "일산", "분당", "노원", "건대", "이태원", "망원", "합정", "여의도", "종로",
          "용산", "청량리", "전주", "강릉", "속초", "대전", "광주", "춘천", "경주", "목동", "구로", "신림", "사당", "왕십리"]
PLACE_LINES = ["{P}에서 만나자", "나 지금 {P} 가는 중", "{P}역 몇 번 출구야?", "주말에 {P} 갈래?", "{P} 맛집 추천 좀",
               "{P} 도착함", "{P} 사람 너무 많다", "우리 집 {P}이랑 가까워", "내일 {P}에서 보자 ㅋㅋ", "{P} 쪽으로 와"]
BRANDS = ["스타벅스", "이디야", "메가커피", "투썸", "다이소", "올리브영", "맥도날드", "롯데리아", "버거킹", "배민", "쿠팡",
          "무신사", "유튜브", "넷플릭스", "카카오", "네이버", "삼성", "애플", "나이키", "아디다스", "이마트", "홈플러스",
          "교보문고", "CGV", "메가박스", "GS25", "세븐일레븐", "당근마켓", "인스타", "디스코드", "닌텐도", "스팀"]
BRAND_LINES = ["{B}에서 기다릴게", "{B} 갈래?", "{B} 쿠폰 있어", "{B}에서 주문했어", "{B} 새로 나온 거 봤어?",
               "{B} 앱 깔았어", "{B} 알바 구한대", "{B} 할인한대 ㅋㅋ", "{B}에 있어", "{B} 들렀다 갈게"]


def _row(parts, label2id):
    """parts: [(text, 개체 종류 또는 None)] -> {"tokens": 글자 리스트, "ner_tags": BIO id}"""
    toks, tags = [], []
    for text, kind in parts:
        first = True
        for ch in text:
            toks.append(ch)
            if kind and not ch.isspace():
                tags.append(label2id[("B-" if first else "I-") + kind])
                first = False
            else:
                tags.append(label2id["O"])
    return {"sentence": "".join(toks), "tokens": toks, "ner_tags": tags}


# 일반 명사용 조사. 이름용(PARTICLES: 민준이가, 민준이는)을 쓰면 '보람이가'처럼 이름 꼴이 되어 '이름 아님' 예시가 망가진다.
NOUN_PARTICLES = {"S": ("이", "가"), "T": ("은", "는"), "O": ("을", "를"), "R": ("이랑", "랑")}


def _fill(tpl, word):
    out = tpl.replace("{W}", word)
    for k, (wf, wo) in NOUN_PARTICLES.items():
        out = out.replace("{" + k + "}", _josa(word, wf, wo))
    return out


def homograph_neg(rng, label2id):
    w = rng.choice(sorted(HOMOGRAPH_LINES))
    return _row([(_fill(rng.choice(HOMOGRAPH_LINES[w]), w), None)], label2id)


def homograph_pos(rng, label2id):
    """같은 단어를 사람 이름으로 쓴 문장 (대조 쌍의 반대쪽)."""
    w = rng.choice(sorted(HOMOGRAPH_LINES))
    tpl, _ = rng.choice(NAME_TEMPLATES)
    pre, post = tpl.split("{N}", 1)
    for k, (wf, wo) in PARTICLES.items():
        post = post.replace("{" + k + "}", _josa(w, wf, wo))
    return _row([(pre, None), (w, "PS"), (post, None)], label2id)


def _entity_line(rng, label2id, words, lines, slot, kind):
    w, tpl = rng.choice(words), rng.choice(lines)
    pre, post = tpl.split(slot, 1)
    if post.startswith("이랑") and not has_final(w[-1]):
        post = "랑" + post[2:]
    return _row([(pre, None), (w, kind), (post, None)], label2id)


def make_contrast(n, label2id, seed=0, mix=(0.4, 0.2, 0.2, 0.2)):
    """대조 합성 문장 n 개. mix = (이름 겸용 단어를 일반 말로, 같은 단어를 이름으로, 지명, 브랜드) 비율."""
    rng = random.Random(seed)
    makers = [homograph_neg, homograph_pos,
              lambda r, l: _entity_line(r, l, PLACES, PLACE_LINES, "{P}", "LC"),
              lambda r, l: _entity_line(r, l, BRANDS, BRAND_LINES, "{B}", "OG")]
    return [rng.choices(makers, weights=mix)[0](rng, label2id) for _ in range(n)]
