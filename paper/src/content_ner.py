# -*- coding: utf-8 -*-
# NER 중심 논문 (최종 구성: M8 하나 + 대화 단위 판단). 인라인: **굵게**, ^위첨자^, _{아래첨자}
# 인용은 [@키] 로 적고, 파일 끝에서 본문에 처음 나온 순서대로 번호를 매긴다 (양식: 인용된 순서대로 작성).
import re

TITLE_KO = "한국어 대화 데이터를 위한 오프라인 개인정보 비식별화 도구 개발:\n대규모 언어 모델 학습에서의 개인정보 유출 방지와 성능 보존 검증"
AUTH_KO = "이재건"
AFF_KO = "대일고등학교"
TITLE_EN = "Development of an Offline De-identification Tool for Korean Chat Data: Validating Leakage Prevention and Utility Preservation in Large Language Model Training"
AUTH_EN = "Jaegeon Lee"
AFF_EN = "Daeil High School, Seoul, Korea"

ABSTRACT_KO = (
    "대화 데이터를 학습하는 인공지능이 늘면서 개인정보 유출 위험이 커지나, 한국어 채팅의 인명은 일반 단어와 형태가 같아 "
    "탐지가 어렵고, 서버 기반 비식별화는 원문을 외부로 보내야 한다. 본 연구는 인터넷 연결 없이 CPU만으로 동작하는 비식별화 "
    "도구를 공개 자료로만 학습한 모델로 개발하였다. 전화번호·이메일 주소·주민등록번호는 정규표현식으로, 인명은 세 모델의 결합을 "
    "지식 증류로 옮긴 단일 모델과 대화 단위 판단으로 탐지하고, 기호나 조사가 어긋나지 않는 가명으로 대체한다. 실제 대화방의 "
    "확인용 세트에서 인명 정밀도 0.91, 재현율 0.94로 목표(0.8, 0.9)를 달성하였으나, 실제 비율로 보정한 정밀도는 약 0.64로 "
    "목표에 미달하였다. 문맥 없는 공개 대화에서는 F1 0.76~0.79였으나, 대화 세트 평균 F1(0.84)이 공개 모델 46종의 최고값(0.77)보다 높았다. 원본으로 학습한 "
    "모델은 개인정보의 29~44%를 출력하였으나 비식별화 데이터로 학습한 모델은 0%였고, 가명 치환 데이터 학습 모델의 혼란도는 "
    "원본 학습 모델과 유의한 차이가 없었다(p = 0.35~0.57)."
)
ABSTRACT_EN = (
    "As AI systems increasingly learn from conversations, the risk of leaking personal information grows. Person names in Korean "
    "chats are short and overlap with common words, and server-based tools must send raw text outside. We "
    "developed a de-identification tool that runs offline on a CPU, with models trained only on public resources. Phone numbers, "
    "e-mail addresses and resident registration numbers are found by regular expressions; person names are found by a single model "
    "distilled from an ensemble of three models, combined with a conversation-level decision. Detected items are masked or replaced "
    "with keyed pseudonyms that keep Korean particles grammatical. On a held-out real-chat set unused in configuration selection, "
    "name detection achieved precision 0.91 and recall 0.94, meeting the targets (0.8 and 0.9); at real-chat proportions, precision "
    "fell to 0.64, below target, while recall stayed at 0.93. On context-free public chat lines F1 was 0.76-0.79, yet its mean F1 over "
    "the six chat sets (0.84) exceeded all 46 public detectors tested (best 0.77). Language models trained on the original data reproduced 29-44% of the "
    "probed personal information, whereas those trained on de-identified data reproduced none. Models trained on pseudonymized data "
    "showed perplexity within 0.2-0.7% of the original models, with no significant difference (p = 0.35-0.57)."
)
KEYWORDS = "De-identification, Large Language Model, Named Entity Recognition, On-device AI, Pseudonymization"

BODY = []
H1 = lambda t: BODY.append(("h1", t))
H2 = lambda t: BODY.append(("h2", t))
P = lambda t: BODY.append(("p", t))
LI = lambda t: BODY.append(("li", t))
EQ = lambda t: BODY.append(("eq", t))

H1("1. 서론")
H2("1.1 연구 배경")
P("챗봇, 음성 비서, 가정용 로봇처럼 일상 대화를 학습하는 인공지능(Artificial Intelligence, AI)이 늘고 있다. 이러한 학습에는 실제 대화 데이터가 필요하지만 대화에는 인명·전화번호·이메일 주소와 같은 개인정보가 들어 있고, 대규모 언어 모델(Large Language Model, LLM)은 학습 데이터의 일부를 암기하여 그대로 출력할 수 있다[@carlini21]. 한편 개인정보 보호법은 추가 정보 없이는 개인을 알아볼 수 없게 처리한 가명정보를 과학적 연구 등에 동의 없이 처리할 수 있게 한다[@pipa]. 따라서 대화 데이터를 AI 학습에 사용하려면 먼저 개인정보를 탐지하여 대체하는 비식별화가 필요하다.")
H2("1.2 문제점")
P("**첫째, 한국어 채팅의 인명은 탐지하기 어렵다.** 전화번호와 이메일 주소는 형식이 일정하여 정규표현식으로 탐지할 수 있다. 그러나 한국어 인명은 2~3음절로 짧고 '지연', '하늘'처럼 일반 단어와 형태가 같은 경우가 많으며, 채팅에서는 '민수야', '민수 언니'처럼 성을 생략하고 조사나 호칭을 붙여 쓴다. 본 논문의 예시 인명은 모두 가상이다.")
P("**둘째, 외부 서버에 의존하는 비식별화는 그 자체가 유출 경로가 된다.** 서버에서 동작하는 언어 처리 서비스는 원문을 인터넷으로 전송해야 하므로, 데이터를 외부로 반출할 수 없는 학교·병원이나 통신이 불안정한 소형 기기에서는 사용할 수 없다.")
P("**셋째, 두 가지 탐지 오류의 영향이 다르다.** 인명을 탐지하지 못하면(재현율 저하) 개인정보가 학습 데이터에 남지만, 일반 단어를 인명으로 오탐지하면(정밀도 저하) 문장 일부가 바뀔 뿐이다. 이에 재현율 0.9 이상을 우선 목표로 하고, 문장의 과도한 훼손을 막기 위하여 정밀도 0.8 이상을 함께 목표로 하였다(인명 포함 발화를 많이 추출한 평가 세트 기준).")
H2("1.3 연구 목적")
P("본 연구는 공개 자료로만 학습한 모델로, 인터넷 연결 없이 CPU만으로 동작하는 비식별화 도구를 개발한다. 형식이 일정한 전화번호·이메일 주소·"
  "주민등록번호는 정규표현식으로, 형식이 없는 인명은 탐지 모델로 찾아 기호 또는 가명으로 대체하며, 이 비식별화가 LLM 학습에서 "
  "개인정보 추출을 방지하면서 학습 성능을 보존하는지 검증한다. 연구 문제는 다음과 같다.")
LI("(1) 공개 자료만으로 학습한 단일 모델로 실제 대화에서 추출한 평가 세트의 인명을 정밀도 0.8, 재현율 0.9 이상으로 탐지할 수 있는가?")
LI("(2) 개발한 도구는 GPU 없이 일반 컴퓨터의 CPU만으로 동작하며, 대화방 하나를 처리하는 데 얼마나 걸리는가?")
LI("(3) 이 도구로 비식별화한 데이터로 LLM을 학습하면 학습 성능을 보존하면서 개인정보 추출을 방지할 수 있는가?")

H1("2. 이론적 배경")
P("**개체명 인식.** 개체명 인식(Named Entity Recognition, NER)은 문장에서 인명·지명 등의 개체를 찾는 과제이다. 문장을 토큰으로 나누고 토큰마다 B(개체의 시작)·I(개체의 내부)·O(개체 아님) 레이블을 부여하는 방식으로 해결하며[@lample], 사전 학습된 BERT[@bert]나 RoBERTa[@roberta]를 미세 조정하는 방법이 널리 쓰인다. 한국어에서는 KLUE[@klue]가 RoBERTa 모델과 인명(PS) 레이블을 포함한 NER 데이터를 제공한다.")
P("**지식 증류와 비식별화.** 지식 증류[@hinton]는 여러 모델을 결합한 출력을 정답으로 삼아 단일 모델을 학습시켜, 결합 모델의 성능을 단일 모델의 계산량으로 얻는 방법이다. 비식별화 방법 중 마스킹은 개인정보를 '[NAME]'과 같은 기호로, 가명 치환은 가상의 값으로 바꾼다. 가명 치환에서는 같은 값이 항상 같은 가명으로 바뀌도록 비밀 키 기반 해시인 HMAC[@hmac]을 사용한다.")
P("**평가 지표와 통계 검정.** 정밀도 P = TP/(TP+FP), 재현율 R = TP/(TP+FN), F1 = 2PR/(P+R)을 사용하며, 시작과 끝 위치가 정답과 모두 일치하는 경우만 정답으로 인정한다[@seqeval]. 다만 경계가 달라도 인명의 모든 글자가 가려지면 유출은 일어나지 않으므로, 인명의 모든 글자가 탐지 구간에 포함된 비율(R_{cover})을 보조 지표로 함께 보고한다. 두 방법의 F1 차이는 짝지은 부트스트랩[@efron]으로 검정하며, 평가 발화를 2,000회 복원 추출하여 구한 차이의 95% 신뢰구간이 0을 포함하지 않으면 유의하다고 판단한다.")
P("**학습 데이터 추출 공격.** 모델이 암기한 학습 데이터를 출력하게 만드는 공격이다. 멤버십 추론[@yeom], 혼란도(perplexity, PPL)에 의한 선별[@carlini21], 노출도[@carlini19]는 암기를 간접 추정하므로, 본 연구는 앞 문맥을 주고 개인정보를 생성하게 하는 표적 추출 공격(3.11절)을 사용하였다.")

P("**선행 연구와 본 연구.** 한국어 개인정보 탐지에는 대화 형식의 자료 KDPII[@kdpii]와 여러 공개 모델이 있으나(3.10절), 공개 모델은 대부분 입력한 문장 안의 문맥으로만 판정하는 토큰 분류 모델이다. 개체명 인식으로 개인정보를 지운 자료로 언어 모델을 학습시켰을 때의 유출은 영어 자료에서 분석되었다[@lukas]. 본 연구는 대화방 전체의 쓰임으로 발화별 판정을 보정하는 기준(식 2, 3)을 정의하여 동의를 받은 실제 한국어 대화방에서 평가하고, 조사가 어긋나지 않는 가명 치환까지 구현한 뒤, 그 결과물로 한국어 언어 모델을 학습시켜 유출과 성능을 함께 측정한 점에서 다르다.")

H1("3. 연구 방법")
H2("3.1 전체 구조")
P("그림 1은 탐지 모델의 구축 과정(위)과 비식별화 과정(아래)이다. 탐지 모델은 공개 자료로 한 번만 구축한다. 비식별화는 세 단계로, 먼저 형식이 일정한 전화번호·이메일 주소·주민등록번호를 정규표현식으로 탐지하고(3.3절), 다음으로 최종 모델 M8로 인명을 탐지하여 후처리(3.6절)와 대화 단위 판단(3.7절)을 적용하며, 마지막으로 탐지한 개인정보를 기호로 바꾼 마스킹 데이터(B) 또는 가상의 값으로 바꾼 가명 치환 데이터(C)를 생성한다(3.8절). 모든 단계는 연구자의 PC 내부에서만 실행된다(표 1).")
BODY.append(("fig", {"file": "fig1_acad.png", "width_in": 4.5,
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
H2("3.2 데이터, 평가 세트, 연구 윤리")
P("연구자가 참여한 카카오톡 단체 대화방 한 곳의 대화를 수집하였으며, 참여자 9명 전원에게 연구 목적과 처리 방법을 설명하고 동의를 받았다. 이 대화방은 오타가 섞인 별명과 맞춤법을 파괴한 표현이 많아 인명 탐지에 불리한 조건이다. 형식이 일정한 멘션('@별명')과 반복된 모음·감탄 표현을 규칙으로 제거하고 빈 발화를 삭제하여 13,544개 발화를 12,979개로 정리하였다. 원문과 파생 파일은 연구자의 PC에만 보관하였고, 탐지 모델의 학습에 사용하지 않았다. 평가 세트는 표 2와 같다. 연구 대화방(R)과 공개 대화(P) 세트는 인명 포함 가능성이 높은 발화와 그렇지 않은 발화를 정해진 비율로 추출한 뒤 연구자가 인명의 위치를 직접 표시하여 구축하였고(공인·캐릭터·별명 포함, 조사·호칭·단체명 제외), 나머지 세트는 각 자료가 제공하는 정답을 사용하였다. 이 비율은 실제(5~13%)보다 높으므로 층화 가중으로 실제 대화에서의 성능도 추정하였다. 층 h(이전 버전 도구가 인명을 탐지한 발화와 그 밖의 발화)의 모집단 발화 수를 N_{h}, 추출 수를 n_{h}라 할 때 가중치 w_{h} = N_{h}/n_{h}를 곱하여 P_{w} = Σ_{h} w_{h}TP_{h} / Σ_{h} w_{h}(TP_{h}+FP_{h})를 계산하였다(R2·R3는 1,025개 중 240개, 8,882개 중 160개를 추출하여 w ≈ 4.3, 55.5). 같은 세트로 설정을 반복하여 선정하면 성능이 과대평가되므로, 평가 세트를 개발용(설정 선정)과 확인용(선정에 쓰지 않고, 각 구성을 정한 뒤 한 번씩 측정)으로 구분하였다.")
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
P("전화번호·이메일 주소·주민등록번호는 자릿수와 구분 기호가 정해져 있으므로 학습 모델 없이 정규표현식으로 탐지한다(표 1). 숫자열의 앞뒤에 다른 숫자가 이어지면 탐지하지 않아, 계좌번호처럼 더 긴 숫자열의 일부를 전화번호로 오인하지 않게 하였다. 휴대전화 번호는 구분 기호(-, ., 공백)가 없어도 탐지하지만, 유선 전화번호는 구분 기호가 있는 경우만 탐지한다. 구분 기호가 없는 긴 숫자열은 전화번호가 아닌 숫자와 구별하기 어렵기 때문이다. 한 위치가 두 규칙에 해당하면 이메일 주소, 주민등록번호, 전화번호의 순서로 먼저 탐지된 유형을 따르고, 인명 탐지 구간과 겹치면 정규표현식의 결과를 우선한다.")
H2("3.4 인명 탐지: 후보 모델과 학습 자료")
P("모든 모델은 klue/roberta-large[@klue]에 토큰 분류 층을 추가하여 미세 조정하였다(학습률 3×10^-5^, 유효 배치 크기 32, 최대 5에폭). 공통 학습 자료는 KLUE-NER 학습 문장 21,008개, 가상 인명을 채팅 문장 틀에 삽입한 합성 문장 6,000개, 인명과 형태가 같은 일반 단어·지명을 포함한 대조 문장 3,000개, 공개 채팅 문체 문장[@songys, @smilegate] 42,139개이다. 여기에 국립국어원 개체명 분석 말뭉치(1,311,611문장)에서 인명 레이블만 남긴 문장을 모델마다 다르게 추가하여 강점이 다른 모델을 만들었다. M2는 추가 자료가 없는 연구 초기 모델이고, M5는 무작위 추출 100,000문장, M6는 인명 포함·미포함 각 50,000문장, M7은 SNS 문장 중 인명 포함·미포함 각 80,000문장을 추가하였다. 평가 문장은 학습 자료에서 제외하였고, 연구 대화방과 공개 대화는 학습에 쓰지 않았다.")
H2("3.5 모델 결합과 지식 증류")
P("후보 모델 네 개(M5·M6·M7과, SNS·블로그 문장을 추가한 보조 모델)를 단독, 확률 평균, 합집합, 다수결, 일치 필터와 임계값을 조합한 261가지를 개발용 세트에서 평가하고, 확인용 세트를 만들기 전에 정한 규칙('대화 세트(R1, P1)와 정형 텍스트 세트(KLUE, 문서, 안내문) 모두에서 R ≥ 0.9, P ≥ 0.7인 결합 중 다섯 세트의 평균 F1이 최고인 것')에 따라 M5·M6·M7의 확률 평균(임계값 0.5)을 선정하였다. 이 결합은 세 모델을 모두 실행해야 하여 CPU 기기에는 부담이 크므로, 지식 증류[@hinton] 방식으로 세 모델의 평균 확률로 300,870개 문장(인명 포함 104,766개)의 레이블을 다시 부여하고(식 1, p_{m,t}는 모델 m이 토큰 t를 인명으로 판정할 확률) 같은 구조의 단일 모델 M8을 학습시켰다. 확률값이 아니라 0.5를 기준으로 나눈 레이블을 학습시키는 방식이며, 학생 모델의 크기는 교사 모델 하나와 같으므로 이득은 실행 횟수가 3회에서 1회로 줄어드는 데 있다.")
EQ("p̄_{t} = (1/3) Σ_{m=1..3} p_{m,t},     ŷ_{t} = 1( p̄_{t} ≥ 0.5 )")
H2("3.6 발화 단위 판단과 후처리")
P("M8이 출력한 인명 확률(B와 I 레이블 확률의 합)이 임계값 이상인 토큰을 인명으로 판정하고(임계값은 3.7절에서 0.8로 정하였으며 식 1의 0.5와는 별개이다) 세 가지 후처리를 적용하였다. **접미사 분리**는 '하은이는'에서 '하은이'가 탐지된 경우처럼 인명 뒤의 접미사 '-이'가 함께 탐지되면 이를 분리하고, **분리 표기 병합**은 '김 민수'처럼 공백으로 분리된 인명을 하나로 병합하며, **비인명 표현 제외**는 'ㅋㅋ'처럼 자모만으로 이루어진 표현과 반복 감탄 표현을 인명에서 제외한다.")
H2("3.7 대화 단위 판단")
P("발화 하나만으로는 '보람'이 인명인지 일반 단어인지 판별하기 어렵지만, 한 대화방에는 같은 인물이 반복하여 등장하므로 대화 전체의 쓰임을 보면 판별할 수 있다. 이는 한 문서 안에서 같은 문자열은 같은 개체 유형으로 쓰이는 경향(레이블 일관성)[@finkel]을 대화 단위에 적용한 것이다. 대화 전체에서 4자 이하의 문자열 w가 인명으로 탐지된 횟수 n_{name}(w)와 어절의 첫머리에 나타난 횟수 n_{all}(w)를 센다. **전파**는 대부분 인명으로 탐지된 문자열의 집합 W^+^(식 2)를 구하여 그 문자열이 탐지되지 않은 위치를 인명으로 추가하고(재현율 향상), **배제**는 자주 나타나지만 인명으로 탐지된 비율이 낮은 문자열의 집합 W^−^(식 3)를 구하여 인명에서 제외한다(정밀도 향상). 식 2, 3은 본 연구에서 정의하였고, 두 집합은 대화 단위 판단 이전의 예측으로 구성한다.")
EQ("W^+^ = { w : n_{name}(w) ≥ 3  and  n_{name}(w) / n_{all}(w) ≥ 0.5 }")
EQ("W^−^ = { w : n_{all}(w) ≥ 5  and  n_{name}(w) / n_{all}(w) < 0.3 }")
P("**구성의 선정.** 발화 단위 판단(임계값 0.5~0.8 등)과 대화 단위 판단(미적용, 전파, 전파와 배제 등)을 조합한 91가지 구성 가운데, 사전에 정한 규칙('R1과 R2 모두에서 P ≥ 0.8, R ≥ 0.9를 만족하는 단일 모델 구성 중 두 세트 F1의 최솟값이 최대인 구성')으로 선정한 것을 이하 '최종 구성'이라 한다.")
H2("3.8 마스킹과 가명 치환")
P("**마스킹(B)**은 탐지한 개인정보를 유형을 나타내는 기호로 바꾸고, **가명 치환(C)**은 가상의 값으로 바꾼다(표 1). 가명 치환은 네 조건을 만족하도록 설계하였다. 첫째, 일관성이다. 유형과 원래 값을 비밀 키와 함께 HMAC-SHA256에 입력한 해시값으로 가명을 선택하므로 같은 값은 항상 같은 가명이 되어 대화의 흐름이 유지된다. 키가 없으면 가명에서 원래 값을 계산할 수 없으며, 대응표에는 해시값과 가명만 저장한다. 둘째, 문법 보존이다. 인명은 음절 수와 마지막 음절의 받침 유무가 같은 가상 인명으로 바꾸어 뒤따르는 조사('아/야', '이/가')가 어색해지지 않게 하였다. 셋째, 호칭의 일관성이다. 3음절 인명은 성과 이름을 따로 대응시켜 '김민수'와 '민수'의 이름 부분이 같은 가명이 되게 하였다. 넷째, 충돌 방지이다. 서로 다른 인명에는 다른 가명을, 탐지된 실제 인명과 같은 가명은 쓰지 않는다. 전화번호와 이메일 주소는 표기를 정규화한 뒤 해시하였고, 주민등록번호는 고유 식별 정보이므로 가명을 만들지 않고 기호로 바꾼다.")
H2("3.9 오프라인 라이브러리 구현")
P("정규표현식, 최종 구성, 대체 방식을 하나의 파이썬 라이브러리로 구현하였다. 발화 목록을 넘기면 find()는 개인정보의 위치와 유형을, mask()는 마스킹 결과를('민수야 내일 와' → '[NAME]야 내일 와'), pseudonymize()는 비밀 키를 받아 가명 치환 결과를 반환한다. 대화 단위 판단은 함께 넘긴 발화 묶음 안에서 수행되므로 대화방 하나를 통째로 넘기면 된다. 8비트 양자화 옵션도 제공한다.")
H2("3.10 비교 실험과 실행 성능 측정")
P("비교 대상은 Hugging Face에서 찾은 한국어 개인정보·개체명 탐지 모델 68종 중 인명 위치를 출력하는 46종이다(제외: 전용 패키지·원격 코드 필요 7종, 가중치·레이블 정보 없음 또는 접근 제한 5종, 위치 미출력 6종, 변환판 4종). 버전을 고정하고 모델 설명서의 방식대로 실행하여 같은 후처리와 대화 단위 판단을 적용하되 생성형 LLM 2종은 발화별로만 판정하였고, F1 차이는 1,000개 이하 발화의 세트에서 짝지은 부트스트랩으로 검정하였다. 후처리와 임계값은 M8을 기준으로 정한 것이므로, M8의 설정 선정에 쓰지 않은 확인용 세트(R3, P2, P3)만의 평균을 함께 보고한다. 실행 성능은 3.9절의 라이브러리를 데스크톱 PC와 2016년 출시 서버용 CPU에서 CPU만으로 실행하여 가상 인명을 넣은 합성 채팅 발화 1,000개(평균 8.0자)에서 측정하였다. 발화를 하나씩 입력할 때의 지연 시간(100개의 중앙값), 32개씩 묶어 입력할 때의 처리량, 최대 메모리 사용량을 측정하였고, 선형 층의 가중치를 8비트 정수로 변환하는 동적 양자화를 적용한 경우도 측정하였다.")
H2("3.11 검증 설계: LLM 학습에서의 개인정보 추출과 성능 보존")
P("연구 대화방의 원본(A), 정규표현식과 최종 구성으로 비식별화한 마스킹 데이터(B)와 가명 치환 데이터(C)로 공개 언어 모델 3종(Qwen2.5-0.5B, "
  "Qwen2.5-1.5B[@qwen], Polyglot-Ko-1.3B[@polyglot])을 각각 미세 조정하였다. 학습 구간(10,384개 발화)과 평가 구간(2,595개 발화)을 각각 발화 20개씩 묶어(마지막 문서는 20개 미만) 학습 문서 520개와 평가 문서 "
  "130개를 구성하고, 모든 선형 층에 LoRA[@lora](r = 16, α = 32)를 적용하여 학습률 2×10^-4^로 20에폭 학습하였다(데이터별 난수 시드 3개, 총 27회).")
P("**개인정보 추출 공격.** 학습 문서에서 개인정보가 나타나는 위치 직전의 문맥(최대 400자)을 입력하고 탐욕적 복호화로 40토큰을 생성한 뒤, 생성 결과의 첫 줄 g_{i}가 실제 값 v_{i}와 같으면 추출 성공으로 판정하였다(정확 일치). 유형(인명·이메일 주소·전화번호)별로 N = 100개 위치에서 추출률 E를 계산하고(식 4, 표적 추출 공격[@carlini21]의 성공 비율로 본 연구에서 정의), 생성 결과가 실제 값으로 시작하는 경우(접두 일치)도 집계하였다. 암기는 학습이 길어질수록 심해지므로, 유출이 가장 많이 일어나는 최악의 조건을 가정하여 추출률은 20에폭에서 측정하였다.")
EQ("E = (100 / N) · Σ_{i=1..N} 1( g_{i} = v_{i} )")
P("**학습 성능 평가.** 학습 성능은 과적합 이전인 3에폭에서 평가 문서의 PPL로 비교하였다. 원본 평가 문서에서는 B와 C 모델이 학습한 적 없는 실제 인명을 예측해야 해 불리하고, 학습 데이터와 같은 방식으로 변환한 평가 문서(동일 형식 문서)에서는 반복되는 기호 때문에 B의 PPL이 낮게 나온다. 따라서 동일 형식 문서에서 도구가 탐지한 구간(오탐 포함)을 제외한 토큰 위치의 집합 K에서만 PPL을 계산하였으며(식 5, 혼란도[@carlini21]를 K로 한정한 것으로 P_{θ}는 모델이 다음 토큰에 부여하는 확률), 집단 간 차이는 Welch t-검정[@welch]으로 검정하였다.")
EQ("PPL = exp( −(1 / |K|) Σ_{t∈K} log P_{θ}(x_{t} | x_{<t}) )")

H1("4. 연구 결과")
H2("4.1 정형 개인정보의 탐지 결과")
P("정규표현식은 공개 합성 자료(문서 473건, 안내문 995건)의 이메일 주소 140개와 주민등록번호 1개를 모두 탐지하였고, 세 유형 모두 오탐지가 없었다(시작과 끝 위치가 정답과 모두 일치하는 경우만 탐지로 계산). 전화번호는 처음에 휴대전화 번호만 대상으로 하여 275개 중 238개(재현율 0.865)를 탐지하였으며, 미탐지 37개는 모두 지역번호로 시작하는 유선 전화번호였다. 이에 유선 전화 규칙을 추가하였고(표 1), 확장한 규칙은 275개를 모두 탐지하였다. 다만 이는 규칙을 수정한 자료에서 다시 측정한 값이므로 독립된 확인은 아니다. 공개 대화 전체(146,768개 발화)에서는 한 건도 탐지되지 않았다. 연구 대화방에서는 이메일 주소 297개와 전화번호 233개가 탐지되었고 주민등록번호는 없었다. 이 대화방의 비식별화 데이터(3.11절)는 확장 전 규칙으로 생성하였으나, 확장한 규칙으로도 탐지 수는 같았다.")
H2("4.2 결합 방식과 지식 증류")
P("증류한 단일 모델 M8은 세 모델 결합의 재현율을 유지하면서 추론 시간을 3분의 1로 줄였다. 선정한 M5·M6·M7 확률 평균은 R2를 제외한 개발용 세트 일곱 개의 평균이 R 0.872, F1 0.819였고(규칙에 없는 SNS·블로그를 포함한 평균이어서 0.9보다 낮음, M5 단독은 R 0.817), 확인용 세트 R3에서 P 0.915, R 0.904로 목표를 만족하였다. M8은 평균 R 0.872, F1 0.810으로 재현율이 같고 F1 차이는 사전에 정한 허용 기준(0.02) 이내였으며, 추론 시간은 GPU에서 문장당 5.89 ms에서 1.96 ms로 줄었다.")
H2("4.3 대화 단위 판단의 효과")
P("대화 단위 판단을 더하면 연구 대화방의 세 세트 모두에서 목표를 달성하였다(표 3의 최종 P, 최종 R). 발화 단위 판단만 적용하면(임계값 0.5) R1의 정밀도(0.788)와 R2의 재현율(0.882)이 목표에 미달한다. 전파는 R1, R2, R3의 재현율을 0.914, 0.882, 0.912에서 0.960, 0.914, 0.950으로 높였고, 특히 성을 생략한 2음절 인명의 재현율을 0.78~0.80에서 0.88~0.90으로 높였다. 전파를 적용한 상태에서 임계값을 0.8로 높이고 배제를 더하면 정밀도가 높아지며(R1에서 0.785 → 0.819), 줄어든 재현율은 전파가 보완한다.")
H2("4.4 텍스트 유형별 최종 성능")
P("표 3은 텍스트 유형별 성능이다. R1·R2는 최종 구성의 선정(3.7절)에 사용하여 성능이 과대평가될 수 있으므로 최종 성능은 선정에 쓰지 않은 확인용 R3로 판단하며, R3에서도 목표를 달성하였다. 문서와 안내문에서는 F1 0.98을 유지하였다. 연구 초기 모델 M2와 비교하면 공개 대화(P1)의 F1은 0.558에서 0.792로 향상되었다. KLUE에서 재현율이 M8 단독의 0.900에서 0.799로 낮아진 것은 서로 무관한 뉴스 문장 5,000개를 하나의 대화로 간주하여 배제를 적용한 결과이므로, 대화 단위 판단은 실제로 한 대화에 속한 발화 묶음 단위로 입력해야 한다.")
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
P("**공개 대화.** 공개 대화의 세 세트에서는 F1 0.76~0.79로 목표에 미달하였다. 공개 대화는 서로 다른 대화의 메시지·답장 쌍이어서 같은 인명이 반복되지 않아 대화 단위 판단이 거의 작동하지 않는다(P3에서 전파로 추가된 위치는 3곳). 모델 여덟 개(M5~M8, 보조 모델, 4.5절의 추가 학습 모델 3개)의 3,779가지 결합을 P2에서 측정하여도 재현율 0.9 이상인 결합의 정밀도는 최대 0.710이어서, 문맥 없는 독립 발화에서는 두 목표를 함께 달성할 수 없었다.")
H2("4.5 미탐지 인명의 분석")
P("개발용 세트(R1, R2, P1)의 미탐지 45개 중 21개는 경계가 정답과 달랐고(11개는 인명 전체가 가려짐), 19개는 확률이 임계값 미만, 5개는 배제 단계에서 제외되었다. 미탐지는 대부분 학습 자료에 없는 인명에서 발생하여, 국립국어원 말뭉치에 인명으로 2회 이상 나온 인명은 공개 대화에서 91~92%, 그렇지 않은 인명은 58~81%만 탐지되었다. 메신저 대화[@aihub] 추가 학습, 확률 평균, 앞 발화 동시 입력, 로컬 LLM(Qwen2.5-7B) 재판정, 인명 목록 추가도 시도하였으나 재현율을 일관되게 높이지 못하거나(확률 평균: P2 0.789 → 0.763) 오류를 크게 늘려(재판정: 새 오류 15~1,646개) 채택하지 않았다.")
H2("4.6 공개 모델과의 비교")
P("대화 여섯 세트의 평균 F1은 최종 구성이 0.842로 공개 모델 46종의 최고값(0.770)보다 높았다(표 4). 276개 비교(46종 × 6세트) 중 262개에서 M8이 유의하게 높았고 공개 모델이 유의하게 높은 경우는 없었으며, 확인용 R3에서는 46종 모두보다 유의하게 높았다. 설정 선정에 쓰지 않은 확인용 세트만의 평균도 M8 0.826, 공개 모델 최고값 0.760이었다. 46종 중 14종은 매개변수 수가 M8(3.4억 개)과 비슷하거나 더 많은 모델(3.1억~15.4억 개)이므로 이 차이는 모델 크기만으로 설명되지 않는다. 경계가 겹치면 맞은 것으로 보는 기준에서도 대화 평균은 0.877로 공개 모델 최고값(0.817)보다 높았다. 안내문의 9종과 문서의 1종은 M8보다 유의하게 높았으나(0.988~0.994 대 0.978, 0.989 대 0.983) 0.97 이상의 상한 구간이며 일부는 같은 출처의 자료로 학습한 모델이다. 인명이 드문 말뭉치 SNS·블로그에서는 M8도 F1 0.595, 0.581로 낮았으나 공개 모델의 최고값은 0.398, 0.415였다(단, M8은 같은 말뭉치의 다른 문장으로 학습하였다). 본 연구는 미탐지를 줄이는 것을 우선하므로(1.2절) 모델을 F1이 아니라 재현율로 선정하였다. M5는 M8과 F1 차이가 유의하지 않았으나 연구 대화방 재현율이 0.87~0.90으로 M8(0.91~0.95)보다 낮아 목표에 미달하였다.")
BODY.append(("table", {
    "cap": "최종 구성과 공개 모델의 대화 세트 F1 비교 (모든 모델에 동일한 후처리와 대화 단위 판단 적용)",
    "widths": [2838, 850, 850, 850, 850, 850, 850, 1700],
    "rows": [["모델", "R1", "R2", "R3", "P1", "P2", "P3", "평균 (여섯 세트)"],
             ["**M8 (최종 구성)**", "**0.881**", "**0.900**", "**0.926**", "**0.792**", "**0.789**", "**0.763**", "**0.842**"],
             ["M5", "0.900", "0.895", "0.904", "0.791", "0.784", "0.771", "0.841"],
             ["korean-pii-ner-v3", "0.782*", "0.849*", "0.852*", "0.709*", "0.733", "0.694", "0.770"],
             ["ko-pii-ner-roberta-base-v2", "0.845", "0.895", "0.864*", "0.758", "0.600*", "0.607*", "0.762"],
             ["veil-pii-ko-lite", "0.840", "0.826*", "0.845*", "0.718*", "0.643*", "0.676", "0.758"],
             ["ko-pii-ner-roberta-base", "0.866", "0.876", "0.865*", "0.765", "0.578*", "0.588*", "0.756"],
             ["kpfbert-kdpii", "0.829*", "0.844*", "0.855*", "0.738*", "0.633*", "0.603*", "0.750"],
             ["korean-pii-e5-base", "0.795*", "0.828*", "0.862*", "0.688*", "0.678*", "0.647*", "0.749"],
             ["공개 46종의 세트별 최고값", "0.866", "0.895", "0.872*", "0.765", "0.733", "0.694", "0.770"]],
    "align": ["l", "c", "c", "c", "c", "c", "c", "c"],
    "note": "*는 M8과의 F1 차이의 95% 신뢰구간이 0을 포함하지 않음을 뜻한다. 표의 공개 모델은 대화 평균 상위 6종이며 46종 전체는 표 아래에 적었다. 다중 비교 보정은 하지 않았다."}))
BODY.append(("small", "비교한 46종(Hugging Face 저장소와 대화 평균 F1, 높은 순): vmaca123/korean-pii-ner-v3 0.770, seongyeon1/ko-pii-ner-roberta-base-v2 0.762, 1T/veil-pii-ko-lite 0.758, seongyeon1/ko-pii-ner-roberta-base 0.756, townboy/kpfbert-kdpii 0.750, Prakani-Harness/korean-pii-e5-base 0.749, Timu-code/hahoe-ko-pii-ner 0.747, schift-io/schift-ko-pii-v4 0.739, ThakiCloud/Thaki-PII-NER-KoEn-v2-Preview 0.730, seungkukim/korean-pii-masking-v2 0.729, Leo97/KoELECTRA-small-v3-modu-ner 0.727, seungkukim/korean-pii-masking 0.720, locon-team/ko-pii-mask-base 0.712, atonlee/koelectra-ko-pii-ner 0.711, kakao1513/veil-pii-ko-small-3 0.709, KPF/KPF-bert-ner 0.704, schift-io/schift-ko-pii-ax-v1 0.681, mryaryyev/xlm-roberta-base-pii-en-ko 0.678, townboy/kpfbert-ner 0.672, ThakiCloud/Thaki-KoPII-Guard-v1 0.646, flowos/teeem-pii-ko-1.2b 0.643 (LLM), yeah95/koelectra-pii-onnx 0.642, Wismut/nym-pii-multilingual 0.624, StayAlive1/maskingtape-name-1.5b 0.623 (LLM), chungryeung/korean-pii-koelectra-small-ner-komask 0.615, mncai/Korean-PII-Masking-Model 0.613, id4thomas/ko-pii-detector-ax-tokenclf 0.606, noczero/pii-xlmr-bilingual 0.600, ehd0309/ko-pii-public-v1 0.569, jiyobang/kor-naver-ner-name 0.501, kiyuyeon/pii-ner-kcelectra 0.464, Prakani-Harness/privacy-filter-korean 0.458, fastino/gliner2-privacy-filter-PII-multi 0.412, urchade/gliner_multi_pii-v1 0.383, nvidia/gliner-PII 0.367, OpenMed/privacy-filter-multilingual-v2 0.365, OpenMed/OpenMed-PII-Korean-QwenMed-XLarge-600M-v1 0.353, knowledgator/gliner-pii-large-v1.0 0.326, OpenMed/OpenMed-PII-Korean-NomicMed-Large-395M-v1 0.320, amoeba04/koelectra-small-v3-privacy-ner 0.301, BCCard/MoAI-Privacy-Filter 0.271, CheezOne/pii-detector-chinese-japanese-korean-english-small 0.204, OpenMed/privacy-filter-nemotron-v2 0.155, openai/privacy-filter 0.126, ParkJunSeong/PIILOT_NER_Model 0.087, ai4privacy/llama-ai4privacy-multilingual-categorical-anonymiser-openpii 0.000."))
H2("4.7 가명 치환의 확인")
P("가명 치환이 3.8절의 조건을 만족하는지 가상 인명 4,000개(성과 이름 2,000개, 이름만 2,000개)로 확인하였다. 4,000개 모두 음절 수와 받침 유무가 같았고, 가명의 충돌은 없었으며, '성과 이름'과 '이름만'의 이름 부분은 2,000쌍 모두 같은 가명이 되었다. 같은 키로 다시 실행하면 4,000개 모두 같은 가명이, 다른 키로는 3,999개에 다른 가명이 배정되었다. 다만 가명이 겹치면 다음 후보를 선택하므로 인명의 순서를 반대로 하면 470개(11.8%)의 가명이 달라져, 일관성은 같은 키로 같은 데이터를 처리할 때 보장된다.")
H2("4.8 오프라인 라이브러리의 실행 성능")
P("라이브러리는 GPU와 인터넷 연결 없이 CPU만으로 동작하였다(표 5). 데스크톱 PC의 CPU에서 8비트 양자화를 적용하면 발화당 22.3 ms였고, 32개씩 묶으면 초당 354개를 처리하여 12,979개 발화를 약 37초에 처리할 수 있다. 양자화는 지연 시간을 2.2~2.4배 줄였고, 합성 발화의 F1은 양자화 전후 0.980~0.981이었다.")
BODY.append(("table", {
    "cap": "인터넷 연결 없이 CPU만으로 실행한 성능 (최종 구성, 단일 모델 M8)",
    "widths": [3338, 1500, 1500, 1900, 1400],
    "rows": [["환경", "발화당 지연", "처리량 (발화/초)", "12,979개 발화 (추정)", "최대 메모리"],
             ["PC CPU (Ryzen 9 7900X), 양자화 전", "53.8 ms", "116.1", "약 1.9분", "2.1 GB"],
             ["PC CPU (Ryzen 9 7900X), 8비트", "22.3 ms", "354.1", "약 0.6분", "4.0 GB"],
             ["서버 CPU (Xeon E5-2637 v4), 양자화 전", "87.5 ms", "44.1", "약 4.9분", "1.6 GB"],
             ["서버 CPU (Xeon E5-2637 v4), 8비트", "39.9 ms", "72.7", "약 3.0분", "3.3 GB"]],
    "align": ["l", "c", "c", "c", "c"],
    "note": "모델 크기는 1.25 GB(매개변수 약 3.4억 개)이며, 8비트 양자화는 원래 모델을 적재한 뒤 변환하므로 최대 메모리가 더 크다."}))
H2("4.9 검증 결과: 개인정보 추출 방지와 성능 보존")
P("**개인정보 추출.** 원본(A)으로 학습한 모델은 시험한 개인정보의 29~44%를 정확히, 63~90%를 접두 일치로 출력하였으나, "
  "B와 C로 학습한 모델은 세 모델, 모든 시드, 두 판정 기준 모두에서 한 건도 출력하지 않았다(그림 2(a), 표 6). A의 유형별 추출률(정확 / 접두 일치, 세 모델 평균)은 이메일 주소 62.7 / 98.3%, 전화번호 45.1 / 68.6%, 인명 5.9 / 59.4%였다. 정확 일치로는 정형 개인정보가 더 많았으나 접두 일치로는 인명도 절반을 넘었다.")
BODY.append(("fig", {"file": "fig_llm_acad.png", "width_in": 4.2,
                     "cap": "(a) 원본(A)으로 학습한 모델의 개인정보 추출률(20에폭, 시드 3개의 평균 ± 표준편차). (b) 원본(A) 학습 모델 대비 PPL 증가율(3에폭). 0에 가까울수록 원본 학습 모델과의 차이가 작다."}))
P("**학습 성능.** 개인정보 토큰을 제외한 PPL은 가명 치환(C) 학습 모델이 원본(A) 학습 모델보다 0.2~0.7% 높았으나 "
  "세 모델 모두 차이가 유의하지 않았다(표 6, 그림 2(b), p = 0.35~0.57). 단, 이는 동등함의 증명은 아니다. "
  "B는 2.2~3.0% 높았고, B와 C의 차이는 두 모델에서 유의하였다(p = 0.013, 0.046). 원본 문서에서 실제 개인정보만 빼면 "
  "증가율은 B 4.6~5.1%, C 1.9~2.0%였고(그림 2(b) 옅은 막대), 원본 문서 전체에서는 B 26~30%, C 약 20%였다.")
BODY.append(("table", {
    "cap": "LLM 학습 후 개인정보 추출률(20에폭)과 평가 문서의 PPL(3에폭) (시드 3개의 평균)",
    "widths": [1900, 2538, 1200, 950, 950, 950, 1150],
    "rows": [["모델", "A 추출률 (정확 / 접두, %)", "B, C 추출률", "A PPL", "B PPL", "C PPL", "p (A 대 C)"],
             ["Qwen2.5-0.5B", "28.8 ± 3.3 / 63.4 ± 6.4", "0.0", "37.87", "38.99", "38.12", "0.568"],
             ["Polyglot-Ko-1.3B", "41.2 ± 1.1 / 72.4 ± 0.8", "0.0", "29.87", "30.54", "29.92", "0.346"],
             ["Qwen2.5-1.5B", "43.7 ± 1.2 / 90.4 ± 1.0", "0.0", "31.89", "32.84", "32.11", "0.432"]],
    "align": ["l", "c", "c", "c", "c", "c", "c"],
    "note": "B와 C의 추출률은 두 판정 기준 모두 0.0%이다. PPL은 개인정보 토큰을 제외한 값이며(낮을수록 우수), p는 Welch t-검정의 결과이다."}))

H1("5. 고찰")
P("**대화 단위 판단의 필요성.** 같은 모델이 연구 대화방에서만 목표를 달성한 것은 입력의 차이 때문이다. 대화방에서는 같은 인명이 반복되어 대화 전체의 쓰임으로 판별할 수 있다. 남은 미탐지도 공개 자료에 없는 인명에 집중되어(4.5절) 단서는 처리 대상 대화 안에만 있고, 실제 비식별화도 대화 기록 전체를 대상으로 한다.")
P("**유형별 처리와 성능 보존.** 원본 학습 모델이 두 기준 모두에서 가장 많이 출력한 이메일 주소와 전화번호는 형식이 일정하여 규칙만으로 탐지할 수 있다. 보정한 정밀도 약 0.64는 탐지의 약 1/3이 오탐임을 뜻하나, 최종 구성으로 대화 전체를 처리한 C의 학습 모델 PPL이 원본과 0.7% 이내 차이였으므로 오탐이 주변 문맥의 학습을 크게 해치지는 않았다. 다만 오탐으로 바뀐 단어 자체의 손실은 따로 평가하지 않았다. 가명 치환이 마스킹보다 유리한 것은 가명이 실제 값처럼 조사·호칭과 결합하기 때문으로 보인다. 한편 B와 C의 추출률 0%는 대체한 개인정보에 대한 결과이며, 모든 글자가 가려지지 않은 인명(R_{cover} 기준 3~7%)은 데이터에 남는다.")
P("**연구의 한계.** 첫째, 대화방 한 곳(9명)의 결과이다(다만 오타 섞인 별명과 맞춤법 파괴가 많은 불리한 조건이다). 둘째, 인명의 정답은 연구자 1인이 초기 모델의 예측을 보며 표시하였다(강조 없이 표시한 300개 발화에는 인명이 없었다). 셋째, 정규표현식은 합성 자료에서만 평가하였고(주민등록번호 1개) 형식을 벗어난 표기는 탐지하지 못하며, 가상 번호·주소는 실존 값과 우연히 일치할 수 있다. 넷째, R3는 결합 방식의 확인에, P2는 결합 분석(4.4절)과 확률 평균 확인(4.5절)에도 썼으나 최종 구성은 바꾸지 않았고, R_{cover}는 미탐지 분석 이후에 추가한 보조 지표이다. 다섯째, 보정 값은 표본 추정치여서 신뢰구간이 넓다(R2 정밀도 0.46~0.71). 여섯째, 유출은 한 종류의 표적 추출 공격으로만, 학습 성능은 PPL로만 평가하였다. 일곱째, 공개 모델 비교에서 전용 패키지가 필요한 7종은 제외하였고, 후처리와 임계값은 M8을 기준으로 정하였다. 여덟째, 대상은 직접 식별자 네 유형이며 말투·장소·사건 등으로 개인이 드러나는 경우는 다루지 않는다. 아홉째, 이름이 일반 단어와 같고 일반 단어로 더 자주 쓰이는 인물의 이름은 배제 단계에서 제외될 수 있다(개발용 세트의 미탐지 45개 중 5개).")

H1("6. 결론 및 활용 가능성")
H2("6.1 결론")
LI("(1) 정규표현식은 공개 합성 자료의 이메일 주소 140개와 전화번호 275개(확장 규칙)를 오탐지 없이 모두 탐지하였다. 가명 치환은 같은 값을 항상 같은 가명으로 바꾸며, 가상 인명 4,000개 모두에서 음절 수와 받침 유무를 유지하였다.")
LI("(2) 인명은 세 모델의 결합을 지식 증류로 옮긴 단일 모델(M8)과 대화 단위 판단으로 탐지하여, 선정에 쓰지 않은 연구 대화방의 확인용 세트(R3)에서 정밀도 0.91, 재현율 0.94로 목표를 달성하였으나, 실제 비율로 보정한 정밀도는 약 0.64로 목표에 미달하였다(재현율 약 0.93). 문맥이 없는 공개 대화에서는 F1 0.76~0.79였으나, 대화 세트 평균 F1(0.842)은 공개 모델 46종의 최고값(0.770)보다 높았다.")
LI("(3) 이 도구는 인터넷 연결 없이 데스크톱 PC의 CPU만으로 발화당 22.3 ms에 동작하며, 묶어 처리하면 12,979개 발화를 약 37초에 처리할 수 있다.")
LI("(4) 비식별화 데이터로 학습한 LLM은 개인정보를 한 건도 출력하지 않았고(원본 29~44% → 0%), 가명 치환 학습 모델의 PPL은 원본보다 0.2~0.7% 높은 데 그쳤다.")
H2("6.2 활용 가능성")
LI("(1) **오프라인 라이브러리:** 함수 세 개로 쓰는 라이브러리(3.9절)이므로 학교·병원·상담 기관처럼 데이터를 외부로 반출할 수 없는 기관이 자체 컴퓨터에서 비식별화를 수행할 수 있다. 도구의 코드는 공개할 예정이며, 학습 자료는 재배포하지 않고 모델은 말뭉치 제공 기관의 승인 후 배포할 계획이다.")
LI("(2) **소형 로봇과 기기:** CPU만으로 동작하므로 가정용 로봇 등의 기기에서 대화를 저장·전송하기 전에 개인정보를 대체하는 데 활용할 수 있을 것으로 기대된다(최대 메모리 3.3~4.0 GB로 소형 기기는 측정 필요).")
LI("(3) **민감한 기록의 공유와 모델 점검:** 상담·진료 기록을 가명정보로 바꾸어 공유하고, 식 4의 추출 공격으로 모델 공개 전 유출을 점검할 수 있다.")
H2("6.3 향후 연구")
P("발신자 이름 활용, 계좌번호·주소 탐지, 여러 대화방·소형 기기 검증, 일본어·중국어 대화로의 확장을 계획한다.")

REFD = {
    "carlini21": "Nicholas Carlini, Florian Tramèr, Eric Wallace, Matthew Jagielski, Ariel Herbert-Voss, Katherine Lee, Adam Roberts, Tom Brown, "
                 "Dawn Song, Úlfar Erlingsson, Alina Oprea, Colin Raffel, Extracting Training Data from Large Language Models, "
                 "*Proceedings of the 30th USENIX Security Symposium*, pp. 2633-2650, 2021.",
    "pipa": "법제처, 개인정보 보호법 (제28조의2 가명정보의 처리 등), 국가법령정보센터, 2026, https://www.law.go.kr, 2026년 11월.",
    "lample": "Guillaume Lample, Miguel Ballesteros, Sandeep Subramanian, Kazuya Kawakami, Chris Dyer, Neural Architectures for Named Entity "
              "Recognition, *Proceedings of NAACL-HLT 2016*, pp. 260-270, 2016.",
    "bert": "Jacob Devlin, Ming-Wei Chang, Kenton Lee, Kristina Toutanova, BERT: Pre-training of Deep Bidirectional Transformers for Language "
            "Understanding, *Proceedings of NAACL-HLT 2019*, pp. 4171-4186, 2019.",
    "roberta": "Yinhan Liu, Myle Ott, Naman Goyal, Jingfei Du, Mandar Joshi, Danqi Chen, Omer Levy, Mike Lewis, Luke Zettlemoyer, Veselin Stoyanov, "
               "RoBERTa: A Robustly Optimized BERT Pretraining Approach, *arXiv preprint*, arXiv:1907.11692, 2019.",
    "klue": "Sungjoon Park, Jihyung Moon, Sungdong Kim, Won Ik Cho, Jiyoon Han, Jangwon Park, Chisung Song, Junseong Kim, Yongsook Song, "
            "Taehwan Oh, Joohong Lee, Juhyun Oh, Sungwon Lyu, Younghoon Jeong, Inkwon Lee, Sangwoo Seo, Dongjun Lee, Hyunwoo Kim, Myeonghwa Lee, "
            "Seongbo Jang, Seungwon Do, Sunkyoung Kim, Kyungtae Lim, Jongwon Lee, Kyumin Park, Jamin Shin, Seonghyun Kim, Lucy Park, Alice Oh, "
            "Jung-Woo Ha, Kyunghyun Cho, KLUE: Korean Language Understanding Evaluation, *Proceedings of the Neural Information Processing "
            "Systems Track on Datasets and Benchmarks*, 2021, arXiv:2105.09680.",
    "hinton": "Geoffrey Hinton, Oriol Vinyals, Jeff Dean, Distilling the Knowledge in a Neural Network, *arXiv preprint*, arXiv:1503.02531, 2015.",
    "finkel": "Jenny Rose Finkel, Trond Grenager, Christopher Manning, Incorporating Non-local Information into Information Extraction Systems "
              "by Gibbs Sampling, *Proceedings of the 43rd Annual Meeting of the Association for Computational Linguistics (ACL)*, pp. 363-370, 2005.",
    "hmac": "Hugo Krawczyk, Mihir Bellare, Ran Canetti, HMAC: Keyed-Hashing for Message Authentication, RFC 2104, IETF, 1997, "
            "https://www.rfc-editor.org/rfc/rfc2104, 2026년 11월.",
    "seqeval": "Hiroki Nakayama, seqeval: A Python framework for sequence labeling evaluation, GitHub, 2018, "
               "https://github.com/chakki-works/seqeval, 2026년 11월.",
    "efron": "Bradley Efron, Robert J. Tibshirani, *An Introduction to the Bootstrap*, Chapman & Hall, New York, 1993.",
    "yeom": "Samuel Yeom, Irene Giacomelli, Matt Fredrikson, Somesh Jha, Privacy Risk in Machine Learning: Analyzing the Connection to "
            "Overfitting, *Proceedings of the 31st IEEE Computer Security Foundations Symposium (CSF)*, pp. 268-282, 2018.",
    "carlini19": "Nicholas Carlini, Chang Liu, Úlfar Erlingsson, Jernej Kos, Dawn Song, The Secret Sharer: Evaluating and Testing Unintended "
                 "Memorization in Neural Networks, *Proceedings of the 28th USENIX Security Symposium*, pp. 267-284, 2019.",
    "kakao": "didi0di, Kakao_ChatData, Hugging Face, 2024, https://huggingface.co/datasets/didi0di/Kakao_ChatData, 2026년 11월.",
    "schift": "schift-io, korean-pii-benchmark-v3, Hugging Face, 2026, https://huggingface.co/datasets/schift-io/korean-pii-benchmark-v3, 2026년 11월.",
    "townboy": "townboy, Korean Synthetic PII Dataset, Hugging Face, 2026, https://huggingface.co/datasets/townboy/korean-pii-dataset, 2026년 11월.",
    "nikl": "국립국어원, 모두의 말뭉치: 개체명 분석 말뭉치 2020 (버전 2.1), 국립국어원, https://kli.korean.go.kr, 2026년 11월.",
    "songys": "Youngsook Song, Chatbot_data_for_Korean v1.0, GitHub, 2018, https://github.com/songys/Chatbot_data, 2026년 11월.",
    "smilegate": "Seonghyun Kim, SmileStyle: Parallel Style-variant Corpus for Korean Multi-turn Chat Text Dataset, GitHub, 2022, https://github.com/smilegate-ai/korean_smile_style_dataset, 2026년 11월.",
    "qwen": "An Yang 외 Qwen Team, Qwen2.5 Technical Report, *arXiv preprint*, arXiv:2412.15115, 2024.",
    "polyglot": "Hyunwoong Ko, Kichang Yang, Minho Ryu, Taekyoon Choi, Seungmu Yang, Jiwung Hyun, Sungho Park, Kyubyong Park, A Technical Report "
                "for Polyglot-Ko: Open-Source Large-Scale Korean Language Models, *arXiv preprint*, arXiv:2306.02254, 2023.",
    "lora": "Edward J. Hu, Yelong Shen, Phillip Wallis, Zeyuan Allen-Zhu, Yuanzhi Li, Shean Wang, Lu Wang, Weizhu Chen, LoRA: Low-Rank "
            "Adaptation of Large Language Models, *International Conference on Learning Representations (ICLR)*, 2022.",
    "welch": "Bernard Lewis Welch, The Generalization of 'Student's' Problem when Several Different Population Variances are Involved, "
             "*Biometrika*, 34, 1-2, pp. 28-35, 1947.",
    "kdpii": "Li Fei, Yejee Kang, Seoyoon Park, Yeonji Jang, Jongkyu Lee, Hansaem Kim, KDPII: A New Korean Dialogic Dataset for the Deidentification of "
             "Personally Identifiable Information, *IEEE Access*, 12, pp. 135626-135641, 2024.",
    "lukas": "Nils Lukas, Ahmed Salem, Robert Sim, Shruti Tople, Lukas Wutschitz, Santiago Zanella-Béguelin, Analyzing Leakage of Personally Identifiable "
             "Information in Language Models, *Proceedings of the 2023 IEEE Symposium on Security and Privacy*, pp. 346-363, 2023.",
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
