"""2단계 인명 탐지의 두 번째 단계: NER 이 뽑은 후보를 로컬 지시형 LLM 이 '사람 이름인가'로 다시 판단한다.

왜: 처음 보는 대화에서 NER 은 이름을 거의 놓치지 않지만(재현율 ~0.95) 이름이 아닌 말도 많이 잡는다(정밀도 ~0.4).
지시형 LLM 은 '대박', 브랜드, 지명 등이 사람 이름이 아니라는 일반 지식을 이미 갖고 있어, 특정 대화방을 학습하지 않고도
오탐을 걸러 낼 수 있다. 모델은 PC 에 내려받아 쓰므로 원문이 밖으로 나가지 않는다.

방식: "이 문장에서 '○○'는 사람을 가리키는 이름인가?" 를 묻고, 글을 생성하지 않고 답 자리의 '예'/'아니오' 첫 토큰 확률만 읽어
점수 = P(예) / (P(예) + P(아니오)) 를 낸다 (빠르고 결정적이며 기준값을 조절할 수 있다).
A/B 기호로 고르게 하면 작은 모델이 규칙과 기호를 잇지 못해 구분하지 못했다 (가상 예시 24개, Qwen2.5-1.5B-Instruct:
A/B 방식 정확도 0.46 -> 예/아니오 방식 0.92). 그래서 자연스러운 질문 + 예/아니오 를 쓴다.
판단 규칙은 정답 세트를 달 때 쓴 규칙(tools/gold_label_template.html)과 같다. 예시 이름은 모두 가상이거나 널리 알려진 예명이다.
"""
import torch

SYSTEM = "너는 한국어 채팅 문장에서 사람 이름을 가려내는 검수자다. 질문에 '예' 또는 '아니오'로만 답한다."
# (문장, 후보, 답): 대화형 예시로 넣는다 (사용자 질문 -> 모델 답)
SHOTS = [
    ("민수야 내일 몇 시에 만나", "민수", "예"),
    ("헐 대박 진짜야?", "대박", "아니오"),
    ("하늘이 생일 선물 뭐 사지", "하늘", "예"),
    ("오늘 하늘 진짜 맑다", "하늘", "아니오"),
    ("언니 나 먼저 간다", "언니", "아니오"),
    ("어제 아이유 콘서트 갔다 옴", "아이유", "예"),
    ("스타벅스에서 기다릴게", "스타벅스", "아니오"),
    ("나 강남 도착함", "강남", "아니오"),
]


def question(text, word, context=()):
    """검증 질문 하나. context: 바로 앞의 대화 줄들 (있으면 문맥으로 보여 준다)."""
    ctx = ""
    if context and any(c.strip() for c in context):
        ctx = "앞의 대화:\n" + "\n".join(c for c in context if c.strip()) + "\n"
    return (f"{ctx}문장: \"{text}\"\n이 문장에서 '{word}'는 사람을 가리키는 이름(별명·연예인·외국인 이름 포함)인가? "
            f"일반 단어, 호칭, 가게·브랜드·제품·지명이면 아니오.")


class LLMVerifier:
    def __init__(self, model_id, device=None, four_bit=False, batch_size=8, max_len=1024, n_shots=len(SHOTS)):
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.batch_size, self.max_len = batch_size, max_len
        self.shots = SHOTS[:n_shots]
        self.tok = AutoTokenizer.from_pretrained(model_id)
        self.tok.padding_side = "left"
        self.tok.truncation_side = "left"  # 너무 길면 앞(예시)을 자른다: 끝의 질문은 반드시 남긴다
        if self.tok.pad_token_id is None:
            self.tok.pad_token = self.tok.eos_token
        kw = {}
        if four_bit:
            try:
                from transformers import BitsAndBytesConfig
                kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                                               bnb_4bit_compute_dtype=torch.bfloat16)
                kw["device_map"] = {"": 0}
            except Exception as ex:  # bitsandbytes 가 없을 때
                raise SystemExit(f"4비트 로드에 실패했습니다 ({ex}). `pip install bitsandbytes accelerate` 후 다시 실행하거나, "
                                 f"--verify-4bit 없이 더 작은 모델(예: Qwen/Qwen2.5-3B-Instruct)을 쓰세요.")
        else:
            kw["dtype"] = torch.bfloat16 if self.device.startswith("cuda") else torch.float32
        self.model = AutoModelForCausalLM.from_pretrained(model_id, **kw)
        if not four_bit:
            self.model.to(self.device)
        self.model.eval()
        # 답의 첫 토큰: '예' / '아니오' ('아니' 로 시작하는 변형도 함께 본다)
        first = lambda w: self.tok.encode(w, add_special_tokens=False)[0]
        self.yes = sorted({first("예"), first("네")})
        self.no = sorted({first("아니오"), first("아니")})
        if set(self.yes) & set(self.no):
            raise SystemExit("이 모델의 토크나이저는 '예'와 '아니오'의 첫 토큰이 같습니다. 다른 모델을 쓰세요.")
        if self.tok.chat_template is None:
            raise SystemExit("채팅 틀이 없는 모델입니다. 지시형(Instruct/Chat) 모델을 쓰세요.")

    def _chat(self, text, word, context):
        msgs = [{"role": "system", "content": SYSTEM}]
        for t, w, a in self.shots:
            msgs += [{"role": "user", "content": question(t, w)}, {"role": "assistant", "content": a}]
        msgs.append({"role": "user", "content": question(text, word, context)})
        return self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

    @torch.no_grad()
    def score(self, items):
        """items: [(문장, 시작, 끝, 앞 문맥 줄 리스트)] -> 각 후보가 '사람 이름'일 점수 (0~1)."""
        prompts = [self._chat(t, t[s:e].strip(), ctx) for t, s, e, ctx in items]
        order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
        out = [0.0] * len(prompts)
        dev = next(self.model.parameters()).device
        for i in range(0, len(order), self.batch_size):
            idx = order[i:i + self.batch_size]
            enc = self.tok([prompts[j] for j in idx], return_tensors="pt", padding=True, truncation=True,
                           max_length=self.max_len, add_special_tokens=False)
            logits = self.model(**{k: v.to(dev) for k, v in enc.items()}).logits[:, -1].float()
            ly = torch.logsumexp(logits[:, self.yes], -1)
            ln = torch.logsumexp(logits[:, self.no], -1)
            for j, v in zip(idx, torch.sigmoid(ly - ln).cpu().tolist()):
                out[j] = float(v)
        return out
