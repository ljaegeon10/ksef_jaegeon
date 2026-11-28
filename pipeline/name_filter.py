"""NER 이 채팅체에서 사람 이름으로 잘못 잡는 것을 걸러내는 규칙.

KLUE(뉴스 문장)로 학습한 NER 은 'ㅇㅃㄴ', '야야야', '헐' 같은 채팅 표현을 이름으로 오탐한다.
사람 이름이 될 수 없는 경우만 보수적으로 버린다 (놓치는 이름이 늘지 않도록).
"""
import re

JAMO = re.compile(r"[ㄱ-ㆎᄀ-ᇿ]")  # ㄱ-ㅎ, ㅏ-ㅣ (자음·모음 단독)
NON_NAME_CHARS = re.compile(r"[^가-힣A-Za-z]")  # 이름에 들어갈 수 없는 문자(숫자·기호·이모티콘 등)

# 단독으로 잡혔을 때 이름이 아닌 감탄사·추임새·호칭·대명사 (필요하면 추가)
STOPWORDS = set("""
야 아 어 오 우 에 예 네 응 엉 웅 음 흠 헐 헉 엥 잉 앙 옹 와 왜 뭐 뭔 머 걍 그냥 진짜 대박 레알 존나 졸라 개 핵 킹 갓
하 허 호 히 후 흐 크 키 캬 쿄 푸 프 히히 헤헤 호호 하하 크크 키키 흐흐 후후 푸하 깔깔 낄낄 ㅋ ㅎ
형 오빠 언니 누나 동생 쌤 선생 선생님 선배 후배 님 씨 군 양 애 얘 걔 쟤 너 나 저 우리 너희 니 내 제
엄마 아빠 할머니 할아버지 이모 삼촌 고모 친구 애들 사람 누구 아무 다들 여러분 자기 당신
아니 아냐 맞아 그래 그럼 그치 ㅇㅋ 오키 오케이 굿 굳 감사 고마워 미안 사랑 안녕 하이 바이 ㅂㅂ
""".split())


def is_not_name(span_text):
    t = span_text.strip()
    if not t:
        return True
    # 이름 안의 공백은 기호로 치지 않는다 ('도널드 트럼프', 'Maria Garcia'). 공백 없는 이름(채팅)은 결과가 달라지지 않는다.
    t = "".join(t.split())
    if JAMO.search(t):                     # ㅇㅃㄴ, ㅋㅋ, 민수ㅋ
        return True
    if NON_NAME_CHARS.search(t):           # 숫자·기호·이모티콘이 섞임
        return True
    if len(set(t)) == 1 and len(t) >= 2:   # 야야야, 하하, ㅋㅋㅋ
        return True
    if t in STOPWORDS:                     # 헐, 대박, 언니, 걍 ...
        return True
    if len(t) >= 4 and re.fullmatch(r"(.{1,2})\1+", t):  # 하하하하, 야야야야 같은 반복 패턴
        return True
    return False
