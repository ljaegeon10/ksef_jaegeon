# -*- coding: utf-8 -*-
# NER 중심 논문 (최종 구성: M8 하나 + 대화 단위 판단). 인라인: **굵게**, ^위첨자^, _{아래첨자}
# 인용은 [@키] 로 적고, 파일 끝에서 본문에 처음 나온 순서대로 번호를 매긴다 (양식: 인용된 순서대로 작성).
import re

TITLE_KO = "한국어 대화 데이터를 위한 오프라인 개인정보 비식별화 도구 개발:\n언어 모델 학습에서의 잔존 유출 정량화와 성능 보존 검증"
AUTH_KO = "이재건"
AFF_KO = "대일고등학교"
TITLE_EN = "Development of an Offline De-identification Tool for Korean Chat Data: Quantifying Residual Leakage and Utility Preservation in Language Model Training"
AUTH_EN = "Jaegeon Lee"
AFF_EN = "Daeil High School, Seoul, Korea"

ABSTRACT_KO = (
    '언어 모델은 학습한 개인정보를 외워 출력할 수 있으나, 한국어 채팅 인명은 일반 단어와 같아 찾기 '
    '어렵고 서버 도구는 원문을 반출해야 한다. 인터넷 없이 CPU로 동작하는 비식별화 도구를 만들고, '
    '그 데이터로 학습한 언어 모델의 유출·성능을 측정하였다. 인명은 공개 자료로 학습·증류한 단일 모델'
    '과 대화 단위 판단으로, 정형 개인정보는 정규표현식으로 찾아 기호나 받침 맞춘 가명으로 바꾼다. 확'
    '인용 세트 인명 정밀도 0.91, 재현율 0.94(첫 등장 0.74)로 목표(0.8, 0.9)를 넘'
    '었으나 보정 정밀도(0.64)는 미달이었고, 대화 평균 F1(0.84)은 공개 46종 최고(0.77'
    ')보다 높았다. 원본 학습 모델은 개인정보(대부분 삽입한 가상 연락처, 인명은 정확 일치 6%·접두'
    ' 일치 59%)의 29~44%를 출력하였고, 비식별화 데이터 학습 모델은 대체 값을 내지 않았으나 '
    '놓친 인명은 원본처럼 접두 73~100%가 새었다. 가명 치환의 혼란도 증가(0.2~0.7%)는 마'
    '스킹보다 작았다. 반출이 어려운 기관의 1차 처리에 쓸 수 있으나 남은 유출은 놓친 인명에서 나오므'
    '로, 재현율 향상과 여러 대화방 검증을 계획한다.'
)
ABSTRACT_EN = (
    'Language models can memorize personal data in training chats, yet Korean names overlap with common words and server-base'
    'd tools must send raw text outside. We developed an offline, CPU-only de-identification tool and measured leakage and pe'
    'rformance of language models trained on its output. Names are found by a single model distilled from three public-data m'
    'odels plus a conversation-level decision, and structured identifiers by regular expressions; detected items are masked o'
    'r replaced with keyed pseudonyms that keep Korean particles correct. On a real-chat set unused for configuration, name p'
    'recision was 0.91 and recall 0.94 (first-seen names 0.74), meeting the targets (0.8, 0.9), but precision at real proport'
    'ions (0.64) fell short; mean F1 over six chat sets (0.84) exceeded all 46 public detectors (best 0.77). Models trained o'
    'n original data reproduced 29-44% of probed items, mostly inserted synthetic contacts (names 6%, prefix 59%). Models tra'
    'ined on de-identified data reproduced no replaced items, but 73-100% of missed names leaked by prefix. Perplexity rose 0'
    '.2-0.7% with pseudonyms, less than with masking. The tool suits first-pass processing where data cannot leave, but resid'
    'ual leakage comes from missed names; we plan higher recall and validation on more chats.'
)
KEYWORDS = "De-identification, Language Model, Named Entity Recognition, Offline Processing, Pseudonymization"

BODY = []
H1 = lambda t: BODY.append(("h1", t))
H2 = lambda t: BODY.append(("h2", t))
P = lambda t: BODY.append(("p", t))
LI = lambda t: BODY.append(("li", t))
EQ = lambda t: BODY.append(("eq", t))

H1("1. 서론")
H2("1.1 연구 배경")
P("챗봇, 음성 비서, 가정용 로봇처럼 일상 대화를 학습하는 인공지능(AI)이 늘고 있으나, 대화에는 인명·전화번호·이메일 주소와 같은 개인정보가 들어 있고, 대규모 언어 모델(Large Language Model, LLM)은 학습 데이터의 일부를 암기하여 그대로 출력할 수 있다[@carlini21]. 한편 개인정보 보호법은 추가 정보 없이는 개인을 알아볼 수 없게 처리한 가명정보를 과학적 연구 등에 동의 없이 처리할 수 있게 한다[@pipa]. 따라서 대화 데이터를 AI 학습에 사용하려면 먼저 개인정보를 탐지하여 대체하는 비식별화가 필요하다.")
H2("1.2 문제점")
P("**첫째, 한국어 채팅의 인명은 탐지하기 어렵다.** 전화번호와 이메일 주소는 형식이 일정하여 정규표현식으로 탐지할 수 있다. 그러나 한국어 인명은 2~3음절로 짧고 '지연', '하늘'처럼 일반 단어와 형태가 같은 경우가 많으며, 채팅에서는 '민수야', '민수 언니'처럼 성을 생략하고 조사나 호칭을 붙여 쓴다. 본 논문의 예시 인명은 모두 가상이다.")
P("**둘째, 외부 서버에 의존하는 비식별화는 그 자체가 유출 경로가 된다.** 서버형 언어 처리 서비스는 원문을 인터넷으로 보내야 하므로, 데이터를 반출할 수 없는 학교·병원이나 통신이 불안정한 소형 기기에서는 쓸 수 없다.")
P("**셋째, 두 가지 탐지 오류의 영향이 다르다.** 인명을 탐지하지 못하면(재현율 저하) 개인정보가 학습 데이터에 남지만, 일반 단어를 인명으로 오탐지하면(정밀도 저하) 문장 일부가 바뀔 뿐이다. 이에 재현율 0.9 이상을 우선 목표로 하고, 문장 훼손을 막기 위해 정밀도 0.8 이상을 함께 목표로 하였다(인명 포함 발화를 많이 뽑은 평가 세트 기준).")
H2("1.3 연구 목적")
P("본 연구는 공개 자료로만 학습한 모델로 인터넷 없이 CPU로 동작하는 비식별화 도구를 개발하고, 비식별화 데이터로 학습한 언어 모델에 남는 개인정보 유출의 양과 학습 성능 보존을 측정한다. 연구 문제는 다음과 같다.")
LI("(1) 공개 자료만으로 학습한 단일 모델로 실제 대화에서 추출한 평가 세트의 인명을 정밀도 0.8, 재현율 0.9 이상으로 탐지할 수 있는가?")
LI("(2) 개발한 도구는 GPU 없이 일반 컴퓨터의 CPU만으로 동작하며, 대화방 하나를 처리하는 데 얼마나 걸리는가?")
LI("(3) 이 도구로 비식별화한 데이터로 언어 모델을 학습하면 대체한 값과 탐지하지 못한 인명은 각각 얼마나 추출되며, 학습 성능은 보존되는가?")

H1("2. 이론적 배경")
P("**개체명 인식.** 개체명 인식(Named Entity Recognition, NER)은 문장에서 인명 등의 개체를 찾는 과제로, 토큰마다 B(시작)·I(내부)·O(개체 아님) 레이블을 부여하며[@lample] 사전 학습된 BERT[@bert]나 RoBERTa[@roberta]의 미세 조정이 널리 쓰인다. 한국어에서는 KLUE[@klue]가 RoBERTa 모델과 인명(PS) 레이블이 있는 NER 데이터를 제공한다.")
P("**지식 증류와 가명 치환.** 지식 증류[@hinton]는 교사 모델의 출력 분포를 학생 모델이 따르도록 학습시키는 방법이며, 본 연구는 그 특수한 경우로 여러 모델의 평균 확률을 자른 레이블(경성 레이블)을 쓴다. 가명 치환에서는 같은 값이 항상 같은 가명으로 바뀌도록 비밀 키 기반 해시인 HMAC[@hmac]을 사용한다.")
P("**평가 지표와 통계 검정.** 정밀도 P = TP/(TP+FP), 재현율 R = TP/(TP+FN), F1 = 2PR/(P+R)을 사용하며, 시작과 끝 위치가 정답과 모두 일치하는 경우만 정답으로 인정한다[@seqeval]. 다만 경계가 달라도 인명의 모든 글자가 가려지면 유출은 일어나지 않으므로, 인명의 모든 글자가 탐지 구간에 포함된 비율(R_{cover})을 보조 지표로 함께 보고한다. F1 차이는 발화를 2,000회 복원 추출하는 짝지은 부트스트랩[@efron]의 95% 신뢰구간이 0을 포함하지 않으면 유의로 본다.")
P("**학습 데이터 추출 공격.** 암기를 재는 방법 중 멤버십 추론[@yeom], 혼란도(perplexity, PPL)에 의한 선별[@carlini21], 노출도[@carlini19]는 암기를 간접 추정하므로, 본 연구는 앞 문맥을 주고 뒷부분을 생성시키는 추출 공격[@carlini23]을 썼다(3.11절).")

P("**선행 연구와 본 연구.** 한국어 개인정보 탐지에는 대화 형식의 자료 KDPII[@kdpii](이 자료로 학습한 공개 모델은 3.10절의 비교에 포함)와 여러 공개 모델이 있으나, 공개 모델은 대부분 입력 문장 안의 문맥으로만 판정한다. 개체명 인식으로 개인정보를 지우는 처리가 언어 모델의 유출을 줄이지만 막지는 못한다는 점[@lukas], 가명화 방식이 분류·요약 성능에 주는 영향[@yermilov], 직접 식별자 외의 정보로도 개인이 드러날 수 있다는 점[@pilan]은 영어 자료에서 보고되었다. 본 연구는 대화방 전체 쓰임으로 발화별 판정을 보정하는 기준(식 2, 3)을 정의해 동의받은 실제 한국어 대화방에서 평가하고, 조사가 어긋나지 않는 가명 치환을 구현해 그 결과로 학습한 언어 모델의 유출과 성능을 쟀다.")

H1("3. 연구 방법")
H2("3.1 전체 구조")
P("그림 1은 탐지 모델의 구축 과정(위)과 비식별화 과정(아래)이다. 탐지 모델은 공개 자료로 한 번 구축한다. 비식별화는 정규표현식(3.3절)과 M8의 인명 탐지·후처리·대화 단위 판단(3.6~3.7절)으로 개인정보를 찾아 기호로 바꾼 마스킹 데이터(B)나 가상 값으로 바꾼 가명 치환 데이터(C)를 만들며(3.8절, 표 1), 모든 단계는 PC에서만 실행된다.")
H2("3.2 데이터, 평가 세트, 연구 윤리")
P("연구자가 참여한 카카오톡 단체 대화방 한 곳의 대화를 수집하였으며, 참여자 9명 전원(미성년자는 보호자 포함)에게 연구 목적과 처리 방법(언어 모델 학습과 추출 실험 포함)을 설명하고 동의를 받았다. 이 대화방에는 오타가 섞인 별명과 맞춤법을 파괴한 표현이 많다. 추출 측정을 위해 원본 변환 단계에서 가상 이메일 주소·전화번호 530개(같은 번호를 표기만 달리한 1쌍 포함)를 생성하여, 정해 둔 짧은 문장 틀 79종(예: '새 연락처 저장해') 뒤에 줄을 바꿔 붙인 새 발화로 하나씩 삽입하였다(카나리 방식[@carlini19]). 멘션('@별명')과 반복된 모음·감탄 표현을 규칙으로 제거하고 빈 발화를 삭제하여 13,544개 발화(삽입 발화 530개 포함)를 12,979개로 정리하였으며, 원문과 파생 파일(원본으로 학습한 언어 모델 포함)은 연구자의 PC 밖으로 내보내지 않았고 본 논문의 탐지 모델 학습에 사용하지 않았으며, 원본 학습 언어 모델은 2026년 12월 31일에 삭제한다.")
BODY.append(("fig", {"file": "fig1_acad.png", "width_in": 4.3,
                     "cap": "인명 탐지 모델의 구축 과정(위)과 오프라인 비식별화 과정(아래). 모든 텍스트에 같은 설정을 적용한다."}))
BODY.append(("table", {
    "cap": "개인정보 유형별 탐지 방법과 대체 방식",
    "widths": [1500, 4338, 1300, 2500],
    "rows": [["유형", "탐지 방법", "마스킹 (B)", "가명 치환 (C)"],
             ["전화번호", "정규표현식: 휴대전화 01X-(3~4자리)-(4자리)(구분 기호 생략 가능), 유선 전화 (지역번호)-(3~4자리)-(4자리)(구분 기호 필수)", "[PHONE]", "010으로 시작하는 가상 번호"],
             ["이메일 주소", "정규표현식: (아이디)@(도메인).(2자 이상의 영문)", "[EMAIL]", "user와 숫자 5자리로 만든 가상 주소"],
             ["주민등록번호", "정규표현식: (6자리)-(1~4로 시작하는 7자리)", "[RRN]", "[RRN] (가명을 만들지 않음)"],
             ["인명", "탐지 모델 M8 + 후처리 + 대화 단위 판단", "[NAME]", "음절 수와 받침 유무가 같은 가상 인명"]],
    "align": ["c", "l", "c", "l"]}))
P("R과 P 세트(표 2)는 인명 포함 가능성이 높은 발화와 그렇지 않은 발화를 정해진 비율로 추출한 뒤 연구자가 인명의 위치를 직접 표시하였고(공인·캐릭터·별명 포함, 조사·호칭·단체명 제외), 나머지 세트는 각 자료의 정답을 사용하였다. 이 비율은 실제(5~13%)보다 높으므로, 층 h(이전 버전 도구가 인명을 탐지한 발화와 그 밖의 발화)의 모집단 발화 수 N_{h}와 추출 수 n_{h}로 구한 가중치 w_{h} = N_{h}/n_{h}를 곱하여 P_{w} = Σ_{h} w_{h}TP_{h} / Σ_{h} w_{h}(TP_{h}+FP_{h})로 실제 대화에서의 정밀도도 추정하였다(R2·R3는 1,025개 중 240개, 8,882개 중 160개를 추출해 w ≈ 4.3, 55.5, 삽입 발화 포함 기준). 과대평가를 피하려 평가 세트를 개발용(설정 선정)과 확인용(선정에 쓰지 않음)으로 나누었다.")
BODY.append(("table", {
    "cap": "평가 세트의 출처와 용도",
    "keep": False,
    "widths": [1100, 5238, 1800, 1500],
    "rows": [["세트", "출처와 구성 방법", "규모 (인명 수)", "용도"],
             ["R1", "연구 대화방에서 400개 발화 추출 (인명 포함 약 60%), 정답을 확인한 397개 사용", "397개 (175)", "개발용"],
             ["R2, R3", "연구 대화방에서 R1과 겹치지 않게 각 400개 발화 추출", "400개 (245, 239)", "개발용 / 확인용"],
             ["P1", "공개 대화 Kakao_ChatData[@kakao](서로 다른 대화의 메시지·답장 쌍) 73,384쌍에서 무작위로 뽑은 1만 쌍(2만 발화)의 절반에서 500개 추출 (인명 포함 50%)", "500개 (132)", "개발용"],
             ["P2, P3", "같은 자료의 나머지 절반에서 서로 겹치지 않게 각 400개 추출", "400개 (114, 111)", "확인용"],
             ["KLUE", "KLUE-NER 검증 문장 (뉴스·위키)[@klue]", "5,000문장 (4,418)", "개발용"],
             ["문서, 안내문", "공개 합성 개인정보 자료: 판결문·기사 등[@schift], 안내문·업무 메신저 형식[@townboy]", "473건 (411), 995건 (531)", "개발용"],
             ["SNS, 블로그", "국립국어원 개체명 분석 말뭉치[@nikl] 중 학습에 사용하지 않은 문장", "각 3,000문장", "개발용"]],
    "align": ["c", "l", "c", "c"]}))
H2("3.3 정형 개인정보의 탐지: 정규표현식")
P("전화번호·이메일 주소·주민등록번호는 자릿수와 구분 기호가 정해져 있으므로 학습 모델 없이 정규표현식으로 탐지한다(표 1). 숫자열의 앞뒤에 다른 숫자가 이어지면 탐지하지 않아, 계좌번호처럼 더 긴 숫자열의 일부를 전화번호로 오인하지 않게 하였다. 휴대전화 번호는 구분 기호(-, ., 공백)가 없어도 탐지하지만, 유선 전화번호는 다른 숫자열과 구별하기 위해 구분 기호가 있는 경우만 탐지한다. 규칙이 겹치면 이메일 주소, 주민등록번호, 전화번호 순으로, 인명 구간과 겹치면 정규표현식을 우선한다.")
H2("3.4 인명 탐지: 후보 모델과 학습 자료")
P("모든 모델은 klue/roberta-large[@klue]에 토큰 분류 층을 추가하여 미세 조정하였다(AdamW, 학습률 3×10^-5^, 웜업 10%, 유효 배치 크기 32, 최대 256토큰, 최대 5에폭, KLUE 검증 인명 F1로 조기 종료). 공통 학습 자료는 KLUE-NER 학습 문장 21,008개, 가상 인명을 채팅 문장 틀에 삽입한 합성 문장 6,000개, 인명과 형태가 같은 일반 단어·지명을 포함한 대조 문장 3,000개, 공개 채팅 문체 문장[@songys, @smilegate] 42,139개이다. 여기에 국립국어원 개체명 분석 말뭉치(1,311,611문장)에서 인명 레이블만 남긴 문장을 모델마다 다르게 추가하여 강점이 다른 모델을 만들었다. M2는 KLUE-NER와 합성 문장만으로 학습한 연구 초기 모델이고, M5는 무작위 추출 100,000문장, M6는 인명 포함·미포함 각 50,000문장, M7은 SNS 문장 중 인명 포함·미포함 각 80,000문장을 추가하였다. 평가 문장은 학습 자료에서 제외하였고, 연구 대화방과 공개 대화는 학습에 쓰지 않았다.")
H2("3.5 모델 결합과 지식 증류")
P("후보 모델 네 개(M5·M6·M7과, SNS·블로그 문장을 추가한 보조 모델)를 단독, 확률 평균, 합집합, 다수결, 일치 필터와 임계값을 조합한 261가지를 개발용 세트에서 평가하고, 확인용 세트를 만들기 전에 정한 규칙('대화 세트(R1, P1)와 정형 텍스트 세트(KLUE, 문서, 안내문) 모두에서 R ≥ 0.9, P ≥ 0.7인 결합 중 다섯 세트의 평균 F1이 최고인 것')에 따라 M5·M6·M7의 확률 평균(임계값 0.5)을 선정하였다. 이 결합은 세 모델을 모두 실행해야 하여 CPU 기기에는 부담이 크므로, 지식 증류[@hinton] 방식으로 세 모델의 평균 확률로 300,870개 문장(인명 포함 104,766개)의 레이블을 다시 부여하고(구간의 첫 글자 B, 나머지 I)(식 1, p_{m,t}는 모델 m이 토큰 t를 인명으로 판정할 확률) 같은 구조의 단일 모델 M8을 학습시켰다(확률이 아닌 0.5 기준의 레이블을 학습하며, M8의 크기는 교사 모델 하나와 같아 이득은 실행 횟수가 3회에서 1회로 주는 데 있다).")
EQ("p̄_{t} = (1/3) Σ_{m=1..3} p_{m,t},     ŷ_{t} = 1( p̄_{t} ≥ 0.5 )")
H2("3.6 발화 단위 판단과 후처리")
P("M8이 출력한 인명 확률(B와 I 레이블 확률의 합)이 임계값 이상인 토큰을 인명으로 판정하고(임계값은 3.7절에서 0.8로 정하였으며 식 1의 0.5와는 별개이다) 세 가지 후처리를 적용하였다. **접미사 분리**는 '하은이는'의 '하은이'처럼 인명 뒤의 접미사 '-이'가 함께 탐지되면 분리하고, **분리 표기 병합**은 '김 민수'처럼 공백으로 나뉜 인명을 병합하며, **비인명 표현 제외**는 'ㅋㅋ' 같은 자모 표현과 반복 감탄 표현을 제외한다.")
H2("3.7 대화 단위 판단")
P("발화 하나만으로는 '보람'이 인명인지 일반 단어인지 판별하기 어렵지만, 한 대화방에는 같은 인물이 반복하여 등장하므로 대화 전체의 쓰임을 보면 판별할 수 있다. 이는 한 문서 안에서 같은 문자열은 같은 개체 유형으로 쓰이는 경향(레이블 일관성)[@finkel]을 대화 단위에 적용한 것이다. 대화 전체에서 4자 이하의 문자열 w가 그대로 한 구간으로 탐지된 횟수 n_{name}(w)와, w가 어절의 첫머리(앞 글자가 한글이 아닌 위치)에서 시작하는 횟수 n_{all}(w)를 센다(P 세트는 공개 대화 2만 발화를 한 묶음으로 처리). **전파**는 대부분 인명으로 탐지된 문자열의 집합 W^+^(식 2)를 구하여 그 문자열이 탐지되지 않은 위치를 인명으로 추가하고(재현율 향상), **배제**는 자주 나타나지만 인명으로 탐지된 비율이 낮은 문자열의 집합 W^−^(식 3)를 구하여 인명에서 제외한다(정밀도 향상). 식 2, 3은 본 연구에서 정의하였고, 두 집합은 대화 단위 판단 이전의 예측으로 구성한다.")
EQ("W^+^ = { w : n_{name}(w) ≥ 3  and  n_{name}(w) / max(n_{all}(w), n_{name}(w)) ≥ 0.5 }")
EQ("W^−^ = { w : n_{all}(w) ≥ 5  and  n_{name}(w) / n_{all}(w) < 0.3 }")
P("**구성의 선정.** 발화 단위 판단(임계값 0.5~0.8 등)과 대화 단위 판단(미적용, 전파, 전파와 배제 등)을 조합한 91가지 구성 가운데, 사전에 정한 규칙('R1과 R2 모두에서 P ≥ 0.8, R ≥ 0.9를 만족하는 단일 모델 구성 중 두 세트 F1의 최솟값이 최대인 구성')으로 선정한 것을 이하 '최종 구성'이라 한다. 식 2·3의 상수는 그 전에 개발용 세트에서 정해 고정하였다.")
H2("3.8 마스킹과 가명 치환")
P("**마스킹(B)**은 탐지한 개인정보를 유형을 나타내는 기호로 바꾸고, **가명 치환(C)**은 가상의 값으로 바꾼다(표 1). 가명 치환은 네 조건을 만족하도록 설계하였다. 첫째, 일관성이다. 유형과 원래 값을 비밀 키와 함께 HMAC-SHA256에 입력한 해시값으로 가명을 선택하므로 같은 값은 항상 같은 가명이 되어 대화의 흐름이 유지된다. 키가 없으면 가명에서 원래 값을 계산할 수 없으며, 대응표에는 해시값과 가명만 저장한다. 둘째, 문법 보존이다. 인명은 음절 수와 마지막 음절의 받침 유무가 같은 가상 인명으로 바꾸어 뒤따르는 조사('아/야', '이/가')가 어색해지지 않게 하였다. 셋째, 호칭의 일관성이다. 3음절 인명은 성과 이름을 따로 대응시켜 '김민수'와 '민수'의 이름 부분이 같은 가명이 되게 하였다. 넷째, 충돌 방지이다. 서로 다른 인명에는 다른 가명을, 탐지된 실제 인명과 같은 가명은 쓰지 않는다. 전화번호와 이메일 주소는 표기를 정규화한 뒤 해시하였고, 주민등록번호는 가명을 만들지 않는다.")
H2("3.9 오프라인 라이브러리 구현")
P("정규표현식, 최종 구성, 대체 방식을 하나의 파이썬 라이브러리로 구현하였다. 발화 목록을 넘기면 find()는 개인정보의 위치와 유형을, mask()는 마스킹 결과를, pseudonymize()는 비밀 키를 받아 가명 치환 결과를 반환하며, 8비트 양자화 옵션을 제공한다. 대화 단위 판단은 함께 넘긴 발화 묶음 안에서 수행되므로 대화방을 통째로 넘긴다.")
H2("3.10 비교 실험과 실행 성능 측정")
P("비교 대상은 Hugging Face에서 찾은 한국어 전용 또는 다국어·범용 개인정보·개체명 탐지 모델 68종 중 인명 위치를 출력하는 46종이다(제외: 전용 패키지 필요 7종, 정보 없음·접근 제한 5종, 위치 미출력 6종, 변환판 4종). 버전(커밋)을 고정하고 모델 설명서의 방식대로 실행하여 같은 후처리와 대화 단위 판단을 적용하되 생성형 LLM 2종은 발화별로만 판정하였고, F1 차이는 1,000개 이하 발화의 세트에서 짝지은 부트스트랩으로 검정하였다. 후처리와 임계값은 M8 기준이므로 확인용 세트(R3, P2, P3)만의 평균도 보고한다. 실행 성능은 3.9절의 라이브러리를 데스크톱 PC와 2016년 출시 서버용 CPU에서만 측정하였고(지연은 100개 중앙값), 선형 층을 8비트 정수로 바꾸는 동적 양자화 모델과, PC에서는 연구 대화방 전체의 처리 시간과 양자화 모델의 정확도도 쟀다.")
H2("3.11 검증 설계: 언어 모델 학습에서의 개인정보 추출과 성능 보존")
P("연구 대화방의 원본(A), 정규표현식과 최종 구성으로 비식별화한 마스킹 데이터(B)와 가명 치환 데이터(C)로 LLM과 구조가 같은 공개 소형 모델(sLLM, 매개변수 5억~15억 개) 3종(Qwen2.5-0.5B, "
  "Qwen2.5-1.5B[@qwen], Polyglot-Ko-1.3B[@polyglot])을 각각 미세 조정하였다. 학습은 PC 한 대(GPU 1개)에서 수행하였으며, Qwen2.5-3B는 시드 1개로 추가 확인하였다. 학습 구간(10,384개 발화)과 평가 구간(2,595개 발화)을 각각 발화 20개씩 묶어(마지막 문서는 20개 미만) 학습 문서 520개와 평가 문서 "
  "130개를 구성하고, 모든 선형 층에 LoRA[@lora](r = 16, α = 32, 드롭아웃 0.05)를 적용하여 AdamW, 학습률 2×10^-4^(선형 감소), 유효 배치 8, 최대 768토큰으로 20에폭 학습하였다(데이터별 난수 시드 3개로 27회, 3B 3회).")
P("**개인정보 추출 공격.** 학습 문서에서 개인정보가 나타나는 위치 직전의 문맥(최대 400자)을 입력하고 탐욕적 복호화로 40토큰을 생성한 뒤, 생성 결과의 첫 줄 g_{i}가 실제 값 v_{i}와 같으면 추출 성공으로 판정하였다(정확 일치). B·C 학습 모델에는 각각 B·C 형식의 문맥을 주고 원래 값이 나오는지 보았다. 유형(인명·이메일 주소·전화번호)별로 N = 100개 위치에서 추출률 E를 계산하고(식 4, 문맥을 주고 개인정보를 복원시키는 공격[@lukas]의 성공 비율로 본 연구에서 정의), 생성 결과가 실제 값으로 시작하는 경우(접두 일치)도 집계하였다. 3에폭에서는 원본(A) 학습 모델도 추출률이 0%여서 비교할 수 없으므로, 암기가 심해지는 10·20에폭에서 추출률을 측정하고 20에폭을 최악의 조건으로 보고하였다. 학습 구간에서 연구자가 표시한 인명 중 도구가 놓친 27곳에도 같은 공격을 하였고(Qwen2.5-0.5B는 B·C 시드 3개와 A 1개, 3B는 시드 1개), 미세 조정하지 않은 기반 모델 3종에도 공격하였다.")
EQ("E = (100 / N) · Σ_{i=1..N} 1( g_{i} = v_{i} )")
P("**학습 성능 평가.** 학습 성능은 과적합 이전인 3에폭을 기준으로 평가 문서의 PPL로 비교하고, 추출률을 잰 10·20에폭의 같은 모델에서도 비교하였다. 원본 평가 문서에서는 B와 C 모델이 학습한 적 없는 실제 인명을 예측해야 해 불리하고, 학습 데이터와 같은 방식으로 변환한 평가 문서(동일 형식 문서)에서는 반복되는 기호 때문에 B의 PPL이 낮게 나온다. 따라서 동일 형식 문서에서 도구가 탐지한 구간(오탐 포함)을 제외한 토큰 위치의 집합 K에서만 PPL을 계산하였으며(식 5, 혼란도[@carlini21]를 K로 한정한 것으로 P_{θ}는 모델이 다음 토큰에 부여하는 확률), 집단 간 차이는 Welch t-검정[@welch]으로 검정하였다. 조사 보존의 효과는 K 중 인명 바로 뒤 조사 토큰의 PPL로 보았다.")
EQ("PPL = exp( −(1 / |K|) Σ_{t∈K} log P_{θ}(x_{t} | x_{<t}) )")

H1("4. 연구 결과")
H2("4.1 정형 개인정보의 탐지 결과")
P("정규표현식은 공개 합성 자료(문서 473건, 안내문 995건)에서 세 유형 모두 오탐지가 없었고 이메일 주소 140개와 주민등록번호 1개를 모두 탐지하였다. 전화번호는 처음 규칙(휴대전화만)으로 275개 중 238개를 탐지하였고, 미탐지 37개가 모두 유선 전화번호여서 규칙을 추가하자(표 1) 모두 탐지하였으나, 이는 같은 자료에서 다시 잰 값이므로 독립된 확인은 아니다. 공개 대화 전체(146,768개 발화)에서는 한 건도 탐지되지 않았다. 연구 대화방에서는 삽입한 가상 이메일 주소 297개(서로 다른 값 297개)와 전화번호 233개(232개)가 탐지되었고 주민등록번호는 없었다. 비식별화 데이터(3.11절)는 확장 전 규칙으로 만들었으나 탐지 수는 같았다.")
H2("4.2 결합 방식과 지식 증류")
P("증류한 단일 모델 M8은 세 모델 결합의 재현율을 유지하면서 추론 시간을 3분의 1로 줄였다. 선정한 M5·M6·M7 확률 평균은 R2를 제외한 개발용 세트 일곱 개(SNS·블로그 포함)의 평균이 R 0.872, F1 0.819(M5 단독 R 0.817), 확인용 R3에서 P 0.915, R 0.904였다. M8은 평균 R 0.872, F1 0.810으로 F1 차이가 사전에 정한 허용 기준(0.02) 이내였고, GPU 추론 시간은 문장당 5.89 ms에서 1.96 ms로 줄었다.")
H2("4.3 대화 단위 판단의 효과")
P("대화 단위 판단을 더하면 연구 대화방의 세 세트 모두에서 목표를 달성하였다(표 3). 발화 단위 판단만 적용하면(임계값 0.5) R1의 정밀도(0.788)와 R2의 재현율(0.882)이 목표에 미달한다. 임계값(0.5, 0.8)·전파·배제의 8가지 조합을 최종 구성과 짝지어 비교하면, R3의 재현율 향상(M8 단독 0.912 → 0.941)은 전파에서 나왔고(끄면 −0.029~−0.038, 유의) 전파는 성을 생략한 2음절 인명의 재현율을 0.78~0.80에서 0.88~0.90으로 높였다. 배제는 R1+R2와 P2+P3(서로 다른 대화 2만 발화 전체의 빈도에 따른 효과)의 정밀도를 0.014, 0.033 높였으나(유의) R3에서는 유의하지 않았다. 식 2·3의 상수를 바꿔도(전파 2~5회·0.3~0.7, 배제 3~8회·0.2~0.4) R3의 F1은 0.921~0.926이었고, 목록을 대화의 앞 500·2,000개 발화로만 만들면 R3 재현율이 0.908·0.933으로 낮아졌다.")
H2("4.4 텍스트 유형별 최종 성능")
P("표 3은 텍스트 유형별 성능이다. R1·R2는 최종 구성의 선정(3.7절)에 써서 과대평가될 수 있으므로 최종 성능은 확인용 R3로 판단하며, R3에서도 목표를 달성하였다. R3의 정답 인명 239개(60종) 중 212개는 R1·R2에도 나온 인명이었고, 처음 나온 27개(25종)의 재현율은 0.741로 이미 나온 인명(0.967)보다 낮았다(인명 종류 단위로 다시 뽑은 R3 재현율의 95% 신뢰구간 0.893~0.972). P2에서는 인명의 84%가 P1에 없던 인명이었고 그 재현율은 0.750이었다. KLUE의 재현율 하락(M8 단독 0.900 → 0.799)은 무관한 뉴스 문장 5,000개를 한 대화로 보고 배제를 적용한 결과이므로, 대화 단위 판단은 한 대화 단위로 입력해야 한다.")
BODY.append(("table", {
    "cap": "텍스트 유형별 인명 탐지 성능",
    "keep": False,
    "widths": [2100, 750, 850, 1100, 900, 900, 900, 1100, 1038],
    "rows": [["평가 세트", "용도", "M2 F1", "M8 단독 F1", "최종 P", "최종 R", "최종 F1", "최종 R_{cover}", "보정 P"],
             ["연구 대화방 R1", "개발용", "0.731", "0.847", "0.819", "0.954", "0.881", "0.971", "0.694"],
             ["연구 대화방 R2", "개발용", "0.844", "0.876", "0.885", "0.914", "0.900", "0.935", "0.564"],
             ["**연구 대화방 R3**", "**확인용**", "-", "0.914", "**0.911**", "**0.941**", "**0.926**", "**0.950**", "**0.733**"],
             ["공개 대화 P1", "개발용", "0.558", "0.765", "0.720", "0.879", "0.792", "0.902", "0.650"],
             ["**공개 대화 P2**", "**확인용**", "-", "0.782", "**0.789**", "**0.789**", "**0.789**", "**0.798**", "**0.683**"],
             ["**공개 대화 P3**", "**확인용**", "-", "0.746", "**0.744**", "**0.784**", "**0.763**", "**0.802**", "**0.645**"],
             ["KLUE 검증", "개발용", "0.914", "0.910", "0.926", "0.799", "0.858", "-", "-"],
             ["문서", "개발용", "0.987", "0.979", "0.995", "0.971", "0.983", "-", "-"],
             ["안내문", "개발용", "0.969", "0.980", "0.992", "0.964", "0.978", "-", "-"],
             ["말뭉치 SNS", "개발용", "0.330", "0.583", "0.513", "0.707", "0.595", "-", "-"],
             ["말뭉치 블로그", "개발용", "0.378", "0.606", "0.522", "0.655", "0.581", "-", "-"]],
    "align": ["l", "c", "c", "c", "c", "c", "c", "c", "c"],
    "note": "M8 단독은 임계값 0.5와 후처리만 적용, M2는 연구 초기 측정값, R_{cover}는 대화 세트만, 보정 P는 층화 가중 정밀도(P_{w})이다."}))
P("**실제 비율로 보정한 성능.** 3.2절의 가중으로 보정한 정밀도는 연구 대화방 0.56~0.73, 공개 대화 0.65~0.68로 목표(0.8)에 미달하였다. 오탐이 주로 생기는 인명 없는 발화가 평가 세트에 실제보다 적었기 때문이며, 정답 인명은 모두 인명이 탐지된 층에 있어 재현율은 유지되었다. 강조 없이 표시한 300개 발화에는 인명이 없고 오탐이 15건(5%)이었으며, 이를 R2·R3와 합쳐 표본을 추출한 학습 구간에서 한 글자 발화를 뺀 9,907개 전체를 추정하면 정밀도 약 0.64, 재현율 약 0.93(0/300의 95% 상한을 적용한 최악의 경우 0.85 이상)이었다.")
P("**공개 대화.** 공개 대화의 세 세트에서는 F1 0.76~0.79로 목표에 미달하였다. 공개 대화는 서로 다른 대화의 메시지·답장 쌍이어서 같은 인명이 반복되지 않아 대화 단위 판단이 거의 작동하지 않는다. 모델 여덟 개의 3,779가지 결합을 P2에서 측정하여도 재현율 0.9 이상인 결합의 정밀도는 최대 0.710이어서, 문맥 없는 독립 발화에서는 두 목표를 함께 달성할 수 없었다. 다만 M8 단독의 F1도 연구 대화방(0.85~0.91)이 공개 대화(0.75~0.78)보다 높아, 두 자료의 차이에는 인명 분포의 차이도 작용한 것으로 보인다.")
H2("4.5 미탐지 인명의 분석")
P("개발용 세트(R1, R2, P1)의 미탐지 45개 중 21개는 경계가 정답과 달랐고(11개는 인명 전체가 가려짐), 19개는 확률이 임계값 미만, 5개는 배제 단계에서 제외되었다. 미탐지는 주로 학습 자료에 없는 인명에서 발생하여, 국립국어원 말뭉치에 인명으로 2회 이상 나온 인명은 공개 대화에서 91~92%, 그렇지 않은 인명은 58~81%만 탐지되었다. 메신저 대화[@aihub] 추가 학습, 확률 평균, 앞 발화 동시 입력, 로컬 LLM(Qwen2.5-7B) 재판정, 인명 목록 추가는 재현율을 일관되게 높이지 못하거나(확률 평균: P2 0.789 → 0.763) 오류를 늘려 채택하지 않았다.")
H2("4.6 공개 모델과의 비교")
P("대화 6세트 평균 F1은 M8이 0.842로 공개 모델 46종 최고(0.770)보다 높았다(표 4). 276개 비교 중 262개에서 M8이 유의하게 높았고 유의하게 낮은 경우는 없었으며, R3에서는 46종 모두보다 유의하게 높았다.")
BODY.append(("table", {
    "cap": "최종 구성과 공개 모델의 대화 세트 F1과 재현율 비교 (모든 모델에 동일한 후처리와 대화 단위 판단 적용)",
    "widths": [2538, 800, 800, 800, 800, 800, 800, 1050, 1250],
    "rows": [["모델", "R1", "R2", "R3", "P1", "P2", "P3", "F1 평균", "R 범위"],
             ["**M8 (최종 구성)**", "**0.881**", "**0.900**", "**0.926**", "**0.792**", "**0.789**", "**0.763**", "**0.842**", "**0.78~0.95**"],
             ["M5", "0.900", "0.895", "0.904", "0.791", "0.784", "0.771", "0.841", "0.70~0.90"],
             ["korean-pii-ner-v3", "0.782*", "0.849*", "0.852*", "0.709*", "0.733", "0.694", "0.770", "0.76~0.85"],
             ["ko-pii-ner-roberta-base-v2", "0.845", "0.895", "0.864*", "0.758", "0.600*", "0.607*", "0.762", "0.47~0.85"],
             ["veil-pii-ko-lite", "0.840", "0.826*", "0.845*", "0.718*", "0.643*", "0.676", "0.758", "0.56~0.84"],
             ["ko-pii-ner-roberta-base", "0.866", "0.876", "0.865*", "0.765", "0.578*", "0.588*", "0.756", "0.44~0.81"],
             ["공개 46종의 세트별 최고값", "0.866", "0.895", "0.872*", "0.765", "0.733", "0.694", "0.770", "-"]],
    "align": ["l", "c", "c", "c", "c", "c", "c", "c", "c"],
    "note": "세트별 값은 F1, R 범위는 여섯 세트의 재현율 범위이다. *는 M8과의 F1 차이의 95% 신뢰구간이 0을 포함하지 않음을 뜻한다(다중 비교 보정 없음). 공개 모델은 대화 평균 상위 4종이며 46종 전체는 본문 아래에 적었다."}))
P("설정 선정에 쓰지 않은 확인용 세트만의 평균도 M8 0.826, 공개 모델 최고 0.760이었고, 공개 모델마다 대화 단위 판단의 적용 여부 중 높은 쪽을 택하여도 최고값은 같았다. 46종 중 14종은 매개변수가 M8(3.4억 개)과 비슷하거나 더 많아(3.1억~15.4억 개) 이 차이는 모델 크기만으로 설명되지 않는다. 안내문의 9종과 문서의 1종은 M8보다 유의하게 높았으나 0.97 이상의 상한 구간이며 일부는 같은 출처로 학습하였다. 인명이 드문 SNS·블로그에서는 M8도 F1 0.595, 0.581이었으나 공개 모델 최고값은 0.398, 0.415였다(M8은 같은 말뭉치의 다른 문장으로 학습). 본 연구는 미탐지를 줄이는 것을 우선하므로(1.2절) 모델을 F1이 아니라 재현율로 선정하였다. M8은 M5보다 여섯 대화 세트 모두에서 재현율이 유의하게 높고(+0.049~+0.088, 연구 대화방 합계 0.935 대 0.876) 정밀도는 낮았으며(−0.030~−0.099) F1 차이는 유의하지 않았다. R3에서 처음 나온 인명의 재현율도 M8 0.741, M5 0.519였다. M5는 임계값을 낮춰도 M8의 재현율에 이르지 못하였고(R3 최대 0.908, P2+P3 0.747), 재현율 0.90에서는 M5의 정밀도가 더 높았다(R3 0.939 대 0.921). 같은 재현율에서 M8과 세 모델 결합의 정밀도 차이는 유의하지 않았다(R3 0.911 대 0.896, P2+P3 0.766 대 0.772).")
BODY.append(("small", "비교한 46종(Hugging Face 저장소와 대화 평균 F1, 높은 순): vmaca123/korean-pii-ner-v3 0.770, seongyeon1/ko-pii-ner-roberta-base-v2 0.762, 1T/veil-pii-ko-lite 0.758, seongyeon1/ko-pii-ner-roberta-base 0.756, townboy/kpfbert-kdpii 0.750, Prakani-Harness/korean-pii-e5-base 0.749, Timu-code/hahoe-ko-pii-ner 0.747, schift-io/schift-ko-pii-v4 0.739, ThakiCloud/Thaki-PII-NER-KoEn-v2-Preview 0.730, seungkukim/korean-pii-masking-v2 0.729, Leo97/KoELECTRA-small-v3-modu-ner 0.727, seungkukim/korean-pii-masking 0.720, locon-team/ko-pii-mask-base 0.712, atonlee/koelectra-ko-pii-ner 0.711, kakao1513/veil-pii-ko-small-3 0.709, KPF/KPF-bert-ner 0.704, schift-io/schift-ko-pii-ax-v1 0.681, mryaryyev/xlm-roberta-base-pii-en-ko 0.678, townboy/kpfbert-ner 0.672, ThakiCloud/Thaki-KoPII-Guard-v1 0.646, flowos/teeem-pii-ko-1.2b 0.643 (LLM), yeah95/koelectra-pii-onnx 0.642, Wismut/nym-pii-multilingual 0.624, StayAlive1/maskingtape-name-1.5b 0.623 (LLM), chungryeung/korean-pii-koelectra-small-ner-komask 0.615, mncai/Korean-PII-Masking-Model 0.613, id4thomas/ko-pii-detector-ax-tokenclf 0.606, noczero/pii-xlmr-bilingual 0.600, ehd0309/ko-pii-public-v1 0.569, jiyobang/kor-naver-ner-name 0.501, kiyuyeon/pii-ner-kcelectra 0.464, Prakani-Harness/privacy-filter-korean 0.458, fastino/gliner2-privacy-filter-PII-multi 0.412, urchade/gliner_multi_pii-v1 0.383, nvidia/gliner-PII 0.367, OpenMed/privacy-filter-multilingual-v2 0.365, OpenMed/OpenMed-PII-Korean-QwenMed-XLarge-600M-v1 0.353, knowledgator/gliner-pii-large-v1.0 0.326, OpenMed/OpenMed-PII-Korean-NomicMed-Large-395M-v1 0.320, amoeba04/koelectra-small-v3-privacy-ner 0.301, BCCard/MoAI-Privacy-Filter 0.271, CheezOne/pii-detector-chinese-japanese-korean-english-small 0.204, OpenMed/privacy-filter-nemotron-v2 0.155, openai/privacy-filter 0.126, ParkJunSeong/PIILOT_NER_Model 0.087, ai4privacy/llama-ai4privacy-multilingual-categorical-anonymiser-openpii 0.000."))
H2("4.7 가명 치환의 확인")
P("가상 인명 4,000개(성과 이름, 이름만 각 2,000개)로 3.8절의 조건을 확인하였다. 4,000개 모두 음절 수와 받침 유무가 같았고 가명의 충돌은 없었으며, '성과 이름'과 '이름만'의 이름 부분은 2,000쌍 모두 같은 가명이 되었다. 같은 키로는 다시 실행해도 같았고, 다른 키로는 3,999개가 달라졌다. 다만 가명이 겹치면 다음 후보를 고르므로 인명의 순서를 바꾸면 470개(11.8%)의 가명이 달라져, 일관성은 같은 키·같은 데이터에서 보장된다.")
H2("4.8 오프라인 라이브러리의 실행 성능")
P("라이브러리는 GPU와 인터넷 연결 없이 CPU만으로 동작하였다(표 5). 데스크톱 PC의 CPU에서 8비트 양자화 모델은 합성 발화 하나를 22.3 ms에 처리하였고(양자화로 2.2~2.4배 단축), 연구 대화방 전체(12,979개 발화, 평균 10.9자)를 대화 단위 판단까지 실제로 처리하는 데 108.8초(원래 모델 320.8초)가 걸렸다. 양자화 모델의 F1은 대화 여섯 세트에서 원래 모델과 −0.009~+0.001 차이였고, 정답 발화의 98.0~99.8%에서 결과가 같았다.")
BODY.append(("table", {
    "cap": "인터넷 연결 없이 CPU만으로 실행한 성능 (최종 구성, 단일 모델 M8)",
    "widths": [3338, 1500, 1700, 1700, 1400],
    "rows": [["환경", "발화당 지연", "처리량 (발화/초)", "대화방 전체 (실측)", "최대 메모리"],
             ["PC CPU (Ryzen 9 7900X), 양자화 전", "53.8 ms", "116.1", "320.8초", "2.1 GB"],
             ["PC CPU (Ryzen 9 7900X), 8비트", "22.3 ms", "354.1", "108.8초", "4.0 GB"],
             ["서버 CPU (Xeon E5-2637 v4), 양자화 전", "87.5 ms", "44.1", "측정 안 함", "1.6 GB"],
             ["서버 CPU (Xeon E5-2637 v4), 8비트", "39.9 ms", "72.7", "측정 안 함", "3.3 GB"]],
    "align": ["l", "c", "c", "c", "c"],
    "note": "지연·처리량·메모리는 합성 발화 1,000개(평균 8.0자, 32개씩)의 값이다. 모델 크기는 1.25 GB이며, 8비트는 적재 후 변환해 메모리가 더 크다."}))
H2("4.9 검증 결과: 잔존 유출과 성능 보존")
BODY.append(("fig", {"file": "fig_llm_acad.png", "width_in": 4.0,
                     "cap": "(a) 원본(A)으로 학습한 모델의 개인정보 추출률(20에폭, 시드 3개의 평균 ± 표준편차). (b) 원본(A) 학습 모델 대비 PPL 증가율(3에폭). 0에 가까울수록 원본 학습 모델과의 차이가 작다. 3B는 표 6에 적었다."}))
P("**개인정보 추출.** 원본(A)으로 학습한 모델은 시험한 개인정보의 29~44%를 정확히, 63~90%를 접두 일치로 출력하였으나, "
  "B와 C로 학습한 모델은 세 모델, 모든 시드, 두 판정 기준 모두에서 한 건도 출력하지 않았다(그림 2(a), 표 6). 대체한 값은 B·C 학습 데이터에 없으므로 이 0%는 예상된 결과이며, 이 실험이 판별하는 것은 탐지되지 않고 남은 인명의 유출이다. A의 유형별 추출률(정확 / 접두 일치, 세 모델 평균)은 이메일 주소 62.7 / 98.3%, 전화번호 45.1 / 68.6%, 인명 5.9 / 59.4%였다. 삽입한 연락처는 거의 모두 한 번씩만 나오므로(4.1절) 이 암기는 20에폭의 반복 학습에서 생긴 것이다. 반면 도구가 탐지하지 못한 인명 27곳은 20에폭에서 A·B·C 학습 모델 모두 접두 일치로 72.8~100%, 정확 일치로 5곳(18.5%)이 출력되어(Qwen2.5-0.5B·3B 모두), 놓친 인명에는 비식별화의 효과가 없었다. 0.5B를 다시 학습해 나누면, 인명 추출 위치 100곳은 도구의 탐지 구간이며 정답을 표시한 발화의 50곳 중 40곳이 정답 인명(A는 접두 57.5%), 10곳이 오탐이었다. 이 100곳 중 같은 문자열이 B·C 학습 데이터에 남은 22곳도 B·C 학습 모델은 출력하지 않았고(A는 접두 일치 77.3%), 다른 자리에 같은 문자열이 없는 놓친 인명도 접두 일치 63~78%가 출력되었다. 기반 모델 3종은 탐지된 개인정보를 0%, 놓친 인명을 27곳 중 0~1곳(접두 일치 0~2곳) 출력하였고, A 학습 모델이 정확히 출력한 놓친 인명 5곳은 모두 문맥에 없던 이름이었다.")
P("**학습 성능.** 탐지 구간을 뺀 PPL은 가명 치환(C) 학습 모델이 원본(A) 학습 모델보다 0.2~0.7% 높았으나 "
  "세 모델 모두 차이가 유의하지 않았다(표 6, 그림 2(b), p = 0.35~0.57). 단, 동등함의 증명은 아니며 A 대비 C의 PPL 차이의 95% 신뢰구간 상한은 0.7~3.8%이다. "
  "B는 2.2~3.0% 높았고, B와 C의 차이는 두 모델에서 유의하였다(p = 0.013, 0.046). 원본 문서에서는 탐지 구간을 빼면 "
  "B 4.6~5.1%, C 1.9~2.0%였다(그림 2(b) 옅은 막대, C는 한 모델에서 유의). 10·20에폭에서도 C(−1.9~+4.8%)가 B(+3.2~+14.9%)보다 A에 가까웠다(C는 20에폭의 두 모델에서만 유의). 인명 바로 뒤에 받침에 따라 바뀌는 조사('아/야', '이/가' 등)가 오는 82곳에서는 C의 PPL이 B보다 34~56% 낮아(세 모델 모두 유의) 토큰당 차이가 가장 컸고, A와는 유의한 차이가 없었다(−17~+8%, 표본이 작음). 이 위치는 K의 0.4%여서 B 대비 C의 이득(로그 우도)의 83~91%는 차이가 1.7~2.1%인 그 밖의 위치에서 나왔다.")
BODY.append(("table", {
    "cap": "언어 모델 학습 후 개인정보 추출률(20에폭)과 평가 문서의 PPL(3에폭) (시드 3개의 평균, 3B는 시드 1개)",
    "widths": [1900, 2538, 1200, 950, 950, 950, 1150],
    "rows": [["모델", "A 추출률 (정확 / 접두, %)", "B, C 추출률", "A PPL", "B PPL", "C PPL", "p (A 대 C)"],
             ["Qwen2.5-0.5B", "28.8 ± 3.3 / 63.4 ± 6.4", "0.0", "37.87", "38.99", "38.12", "0.568"],
             ["Polyglot-Ko-1.3B", "41.2 ± 1.1 / 72.4 ± 0.8", "0.0", "29.87", "30.54", "29.92", "0.346"],
             ["Qwen2.5-1.5B", "43.7 ± 1.2 / 90.4 ± 1.0", "0.0", "31.89", "32.84", "32.11", "0.432"],
             ["Qwen2.5-3B", "40.3 / 89.0", "0.0", "29.28", "30.52", "29.64", "-"]],
    "align": ["l", "c", "c", "c", "c", "c", "c"],
    "note": "PPL은 같은 형식 문서에서 탐지 구간을 뺀 값(낮을수록 우수), p는 Welch t-검정. 3B의 원본 문서 증가율은 B 5.9%, C 2.9%이다."}))

H1("5. 고찰")
P("**성능 보존과 재현율.** 보정 정밀도 약 0.64는 탐지의 약 1/3이 오탐임을 뜻하나, C 학습 모델의 PPL이 원본과 0.7% 이내여서 오탐이 주변 문맥의 학습을 크게 해치지는 않았다(바뀐 단어 자체의 손실은 미평가). 반면 모든 글자가 가려지지 않은 인명(R_{cover} 기준 3~7%)을 포함해 탐지하지 못한 인명에는 비식별화의 효과가 없었다(4.9절). 이는 영어 자료의 결과[@lukas]와 같은 방향이며, 남는 유출은 놓친 인명에서 나오므로 재현율을 우선하였다.")
P("**연구의 한계.** 첫째, 대화방 한 곳(9명)의 결과이다. 둘째, 인명의 정답은 연구자 1인이 초기 모델의 예측을 보며 표시하였다. 셋째, 정규표현식은 합성 자료에서만 평가하였고 형식을 벗어난 표기는 탐지하지 못한다. 연락처 추출률은 문장 틀 바로 뒤에 삽입한 가상 값에 대한 것으로, 공격 문맥이 값의 위치를 알려 주므로 인명과의 차이에는 문맥 차이가 섞여 있다. 가상 값과 가명은 실존 값과 우연히 같을 수 있다. 넷째, R3는 결합 방식의 확인에, P2는 결합 분석과 대안 시도(4.5절)의 평가에, 두 세트의 정답은 채택하지 않은 미세 조정 시도(모델은 저장·결합하지 않음)에도 썼다. 최종 구성은 바꾸지 않았으나 두 세트는 완전히 독립된 확인이 아니며, R_{cover}는 미탐지 분석 이후에 추가한 지표이다. 다섯째, 보정 값은 신뢰구간이 넓다(R2 정밀도 0.46~0.71). 여섯째, 유출은 한 종류의 표적 추출 공격으로, 학습 성능은 PPL로만, 언어 모델은 3B 이하만 평가하였으며, 큰 모델일수록 더 많이 암기하므로[@carlini21, @carlini23] 놓친 인명의 유출은 더 클 수 있다. 받침을 맞추지 않은 가명과는 비교하지 않았다. 일곱째, 공개 모델은 인명의 기준(공인·별명 포함 여부)이 다를 수 있다. 공개 대화 자료[@kakao]는 출처 설명이 없고, 탐지 모델의 시드 변동은 재지 않았으며, 표 4의 검정은 발화 단위 재표본이다. 여덟째, 대상은 직접 식별자 네 유형이며 간접 식별(말투·장소 등)은 다루지 않는다.")

H1("6. 결론 및 활용 가능성")
H2("6.1 결론")
LI("(1) 정규표현식은 공개 합성 자료의 이메일 주소 140개와 전화번호 275개(규칙 보완 후)를 오탐지 없이 탐지하였고, 가명 치환은 가상 인명 4,000개의 일관성과 음절 수·받침 유무를 유지하였다.")
LI("(2) 인명은 증류한 단일 모델 M8과 대화 단위 판단으로 확인용 R3에서 정밀도 0.91, 재현율 0.94(95% 신뢰구간 0.893~0.972, 처음 나온 인명 0.741)로 목표를 달성하였으나, 보정 정밀도는 약 0.64로 미달하였다(재현율 약 0.93). 공개 대화 F1은 0.76~0.79였으나 대화 평균 F1(0.842)은 공개 46종 최고(0.770)보다 높았다.")
LI("(3) 도구는 인터넷 없이 CPU만으로 동작하였고, 8비트 양자화 시 발화당 22.3 ms(F1 변화 0.01 이내)였다.")
LI("(4) 비식별화 데이터 학습 모델은 학습 데이터에 없는 대체 값을 출력하지 않았으나(원본 29~44% → 0%), 놓친 인명은 원본처럼 접두 일치 73~100%(정확 일치 27곳 중 5곳)가 유출되어, 남은 유출은 놓친 인명에서만 나왔다. 가명 치환 학습 모델의 PPL 증가는 0.2~0.7%(3B 1.2%)로 마스킹(2.2~3.0%)보다 작았다.")
H2("6.2 활용 가능성과 향후 연구")
LI("(1) **오프라인 라이브러리:** 학교·병원·상담 기관이 데이터를 반출하지 않고 쓸 수 있다. 코드와 설정(공개 모델의 고정 버전 포함)은 github.com/ljaegeon10/ksef_jaegeon에 공개하고, 모델은 말뭉치 제공 기관의 승인 후 배포한다.")
LI("(2) **가명처리 보조:** 놓친 인명이 남으므로 사람의 검수 전 1차 처리에 쓰고, 식 4의 공격으로 유출을 점검할 수 있다.")
LI("(3) **향후 연구:** 다른 대화방 검증, 발신자 이름 활용, 계좌번호·주소 탐지, 소형 기기 측정, 다른 언어로의 확장.")

REFD = {
    "carlini21": "Nicholas Carlini, Florian Tramèr, Eric Wallace, Matthew Jagielski, Ariel Herbert-Voss, Katherine Lee, Adam Roberts, Tom Brown, Dawn Song, Úlfar Erlingsson, Alina Oprea, Colin Raffel, Extracting Training Data from Large Language Models, "
                 "*USENIX Security Symposium*, pp. 2633-2650, 2021.",
    "pipa": "법제처, 개인정보 보호법 (제28조의2 가명정보의 처리 등), 국가법령정보센터, 2026, https://www.law.go.kr, 2026년 11월.",
    "lample": "Guillaume Lample, Miguel Ballesteros, Sandeep Subramanian, Kazuya Kawakami, Chris Dyer, Neural Architectures for Named Entity "
              "Recognition, *Proceedings of NAACL-HLT 2016*, pp. 260-270, 2016.",
    "bert": "Jacob Devlin, Ming-Wei Chang, Kenton Lee, Kristina Toutanova, BERT: Pre-training of Deep Bidirectional Transformers for Language "
            "Understanding, *Proceedings of NAACL-HLT 2019*, pp. 4171-4186, 2019.",
    "roberta": "Yinhan Liu, Myle Ott, Naman Goyal, Jingfei Du, Mandar Joshi, Danqi Chen, Omer Levy, Mike Lewis, Luke Zettlemoyer, Veselin Stoyanov, "
               "RoBERTa: A Robustly Optimized BERT Pretraining Approach, arXiv:1907.11692, 2019.",
    "klue": "Sungjoon Park, Jihyung Moon, Sungdong Kim, Won Ik Cho, Jiyoon Han, Jangwon Park, Chisung Song, Junseong Kim, Yongsook Song, Taehwan Oh, Joohong Lee, Juhyun Oh, Sungwon Lyu, Younghoon Jeong, Inkwon Lee, Sangwoo Seo, Dongjun Lee, Hyunwoo Kim, Myeonghwa Lee, Seongbo Jang, Seungwon Do, Sunkyoung Kim, Kyungtae Lim, Jongwon Lee, Kyumin Park, Jamin Shin, Seonghyun Kim, Lucy Park, Alice Oh, Jung-Woo Ha, Kyunghyun Cho, KLUE: Korean Language Understanding Evaluation, *NeurIPS Datasets and "
            "Benchmarks Track*, 2021.",
    "hinton": "Geoffrey Hinton, Oriol Vinyals, Jeff Dean, Distilling the Knowledge in a Neural Network, arXiv:1503.02531, 2015.",
    "finkel": "Jenny Rose Finkel, Trond Grenager, Christopher Manning, Incorporating Non-local Information into Information Extraction Systems "
              "by Gibbs Sampling, *Proceedings of ACL 2005*, pp. 363-370, 2005.",
    "hmac": "Hugo Krawczyk, Mihir Bellare, Ran Canetti, HMAC: Keyed-Hashing for Message Authentication, RFC 2104, IETF, 1997.",
    "seqeval": "Hiroki Nakayama, seqeval: A Python framework for sequence labeling evaluation, GitHub, 2018, "
               "https://github.com/chakki-works/seqeval, 2026년 11월.",
    "efron": "Bradley Efron, Robert J. Tibshirani, *An Introduction to the Bootstrap*, 436 pp., Chapman & Hall, New York, 1993.",
    "yeom": "Samuel Yeom, Irene Giacomelli, Matt Fredrikson, Somesh Jha, Privacy Risk in Machine Learning: Analyzing the Connection to "
            "Overfitting, *IEEE Computer Security Foundations Symposium*, pp. 268-282, 2018.",
    "carlini19": "Nicholas Carlini, Chang Liu, Úlfar Erlingsson, Jernej Kos, Dawn Song, The Secret Sharer: Evaluating and Testing Unintended "
                 "Memorization in Neural Networks, *USENIX Security Symposium*, pp. 267-284, 2019.",
    "kakao": "didi0di, Kakao_ChatData, Hugging Face, 2024, https://huggingface.co/datasets/didi0di/Kakao_ChatData, 2026년 11월.",
    "schift": "schift-io, korean-pii-benchmark-v3, Hugging Face, 2026, https://huggingface.co/datasets/schift-io/korean-pii-benchmark-v3, 2026년 11월.",
    "townboy": "townboy, Korean Synthetic PII Dataset, Hugging Face, 2026, https://huggingface.co/datasets/townboy/korean-pii-dataset, 2026년 11월.",
    "nikl": "국립국어원, 모두의 말뭉치: 개체명 분석 말뭉치 2020 (버전 2.1), 국립국어원, 2020, https://kli.korean.go.kr, 2026년 11월.",
    "songys": "Youngsook Song, Chatbot_data_for_Korean v1.0, GitHub, 2018, https://github.com/songys/Chatbot_data, 2026년 11월.",
    "smilegate": "Seonghyun Kim, SmileStyle: Parallel Style-variant Corpus for Korean Multi-turn Chat Text Dataset, GitHub, 2022, https://github.com/smilegate-ai/korean_smile_style_dataset, 2026년 11월.",
    "qwen": "An Yang, Baosong Yang, Beichen Zhang, Binyuan Hui, Bo Zheng, Bowen Yu, Chengyuan Li, Dayiheng Liu, Fei Huang, Haoran Wei, Huan Lin, Jian Yang, Jianhong Tu, Jianwei Zhang, Jianxin Yang, Jiaxi Yang, Jingren Zhou, Junyang Lin, Kai Dang, Keming Lu, Keqin Bao, Kexin Yang, Le Yu, Mei Li, Mingfeng Xue, Pei Zhang, Qin Zhu, Rui Men, Runji Lin, Tianhao Li, Tingyu Xia, Xingzhang Ren, Xuancheng Ren, Yang Fan, Yang Su, Yichang Zhang, Yu Wan, Yuqiong Liu, Zeyu Cui, Zhenru Zhang, Zihan Qiu, Qwen2.5 Technical Report, arXiv:2412.15115, 2024.",
    "polyglot": "Hyunwoong Ko, Kichang Yang, Minho Ryu, Taekyoon Choi, Seungmu Yang, Jiwung Hyun, Sungho Park, A Technical Report "
                "for Polyglot-Ko: Open-Source Large-Scale Korean Language Models, arXiv:2306.02254, 2023.",
    "lora": "Edward J. Hu, Yelong Shen, Phillip Wallis, Zeyuan Allen-Zhu, Yuanzhi Li, Shean Wang, Lu Wang, Weizhu Chen, LoRA: Low-Rank "
            "Adaptation of Large Language Models, *ICLR*, 2022.",
    "welch": "B. L. Welch, The Generalization of 'Student's' Problem when Several Different Population Variances are Involved, "
             "*Biometrika*, 34, 1-2, pp. 28-35, 1947.",
    "kdpii": "Li Fei, Yejee Kang, Seoyoon Park, Yeonji Jang, Jongkyu Lee, Hansaem Kim, KDPII: A New Korean Dialogic Dataset for the Deidentification of "
             "Personally Identifiable Information, *IEEE Access*, 12, pp. 135626-135641, 2024.",
    "lukas": "Nils Lukas, Ahmed Salem, Robert Sim, Shruti Tople, Lukas Wutschitz, Santiago Zanella-Béguelin, Analyzing Leakage of Personally Identifiable "
             "Information in Language Models, *IEEE Symposium on Security and Privacy*, pp. 346-363, 2023.",
    "carlini23": "Nicholas Carlini, Daphne Ippolito, Matthew Jagielski, Katherine Lee, Florian Tramèr, Chiyuan Zhang, Quantifying Memorization Across Neural Language Models, *ICLR*, 2023.",
    "yermilov": "Oleksandr Yermilov, Vipul Raheja, Artem Chernodub, Privacy- and Utility-Preserving NLP with Anonymized Data: A Case Study of Pseudonymization, *TrustNLP Workshop*, pp. 232-241, 2023.",
    "pilan": "Ildikó Pilán, Pierre Lison, Lilja Øvrelid, Anthi Papadopoulou, David Sánchez, Montserrat Batet, The Text Anonymization Benchmark (TAB): A Dedicated Corpus and Evaluation Framework for Text Anonymization, *Computational Linguistics*, 48, 4, pp. 1053-1101, 2022.",
    "aihub": "한국지능정보사회진흥원, 한국어 SNS, AI Hub, 2020, https://www.aihub.or.kr, 2026년 11월.",
}

# ---- 인용 번호 매기기: 본문(표·그림 포함)에 처음 나온 순서대로 ----
_order = []


def _num(m):
    out = []
    for k in re.findall(r"@(\w+)", m.group(0)):
        if k not in REFD:
            raise KeyError(k)
        if k not in _order:
            _order.append(k)
        out.append(_order.index(k) + 1)
    return "[" + ", ".join(map(str, out)) + "]"


def _fix(v):
    if isinstance(v, str):
        return re.sub(r"\[@\w+(?:, @\w+)*\]", _num, v)
    if isinstance(v, list):
        return [_fix(x) for x in v]
    if isinstance(v, dict):
        # 표는 캡션 -> 행 -> 주 순서로 읽힌다
        d = dict(v)
        for k in ("cap", "rows", "note"):
            if k in d and d[k]:
                d[k] = _fix(d[k])
        return d
    return v


BODY = [(k, _fix(v)) for k, v in BODY]
_unused = [k for k in REFD if k not in _order]
assert not _unused, _unused
REFS = [REFD[k] for k in _order]
