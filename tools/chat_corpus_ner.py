#!/usr/bin/env python3
"""공개된 채팅 말투 문장으로 NER 학습 데이터를 만든다: 이름 없는 문장(전부 O) + 같은 문장에 이름을 넣은 문장(PS).

  python tools/chat_corpus_ner.py --chatbot C:\\ksef_data\\chat_corpora\\ChatbotData.csv \\
      --smile C:\\ksef_data\\chat_corpora\\smilestyle_dataset.tsv --ner ./ner_v2_chat --out C:\\ksef_data\\extra_ner\\chat_real.jsonl

왜: 처음 보는 대화에서 NER 의 약점은 정밀도(이름 아닌 말을 이름으로 잡음)다. 합성 문장만으로 '이름 아님'을 늘리면 정밀도는
조금 오르지만 재현율이 떨어졌다. 그래서 (1) 실제 채팅 말투 문장을 '이름 없는 예시'로 쓰고, (2) 같은 문장에 실제 이름을
넣은 '이름 있는 예시'를 함께 만들어 균형을 맞춘다. 우리 카톡과 공개 대화(평가용)는 쓰지 않는다.

자료 (GitHub)
  Chatbot_data  github.com/songys/Chatbot_data  ChatbotData.csv   MIT 라이선스. 인공으로 만든 일상·위로 문답 11,823쌍.
                사람 이름이 사실상 없다 (키워드·패턴으로 확인).
  SmileStyle    github.com/smilegate-ai/korean_smile_style_dataset  smilestyle_dataset.tsv   CC-BY-NC 4.0 (비상업, 출처 표시).
                같은 문장을 17가지 말투(반말·채팅체·초딩체 등)로 옮긴 3,470행. 드물게 유명인·등장인물 이름이 있어
                (무작위 70문장 중 1개꼴) 이름이 든 행은 뺀다: '이름', '라고 부' 가 든 행 + (--ner 를 주면) 격식체 문장에서
                NER 이 이름을 찾은 행. 격식체는 정제된 문장이라 NER 판단을 믿을 수 있다.
  이 데이터로 학습한 모델은 비상업 연구용으로만 쓰고 배포하지 말 것.

이름 넣는 방법 (--pos-ratio 만큼의 문장에)
  바꾸기  '친구가', '동생이랑', '남친한테' 같은 말을 이름으로: '지훈이가', '서연이랑', '민재한테' (받침에 맞춘 조사)
  넣기    문장 앞이나 뒤에 여러 꼴로: 부르는 말('지훈아'), 조사 없이('지훈 뭐해'), 주어('지훈이가 그러는데'),
          대상('지훈이한테 들었는데', '지훈이랑 얘기했는데'), 문장 끝(' 지훈이도 그래?') / 높임말은 '지훈 씨,', '서연님,' 등.
          한 가지 꼴만 넣으면 그 꼴만 배워 다른 자리의 이름을 놓치므로(재현율 하락) 고루 섞는다.
이름 사전: KLUE-NER 학습 문장의 사람 이름 중 '성 + 이름 음절 2개'인 실제 이름(약 1,000개, 성을 뺀 꼴과 붙인 꼴) + 한글로 쓴 외국 이름.
이름 글자만 PS 로 표시하고 조사·호칭은 뺀다 (정답 세트의 규칙과 같음).
출력: 줄마다 {"tokens": 글자 리스트, "ner_tags": 표지 문자열 리스트} -> train_ner.py --extra-ner 로 넘긴다.
"""
import argparse
import csv
import json
import os
import random
import re
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from pipeline.pii import KOREAN_SURNAMES, NATURAL_SYLLABLES, has_final  # noqa: E402

FOREIGN = ("마이클 제니 리사 사라 크리스 엠마 다니엘 케빈 소피아 올리비아 제임스 유키 하루토 사쿠라 안나 루카스 미아 노아 에밀리 "
           "앨리스 조지 헨리 줄리아 마리아 피터 데이비드 앤디 제이슨 브라이언 에릭 스티븐 알렉스 니콜 제시카 티파니 미나 모모 "
           "사나 리오 유이 켄지 나오미 레오 벤 톰 샘 폴 루시 클로이 조이 한나 로라 마크 토니 빅토리아 올리버 이안 라이언").split()
PERSON = "남자친구|여자친구|남친|여친|친구|동생|선배|후배|짝꿍|룸메|애인"
JOSA = "한테서|한테|에게|이랑|까지|부터|가|는|를|랑|도|의|와|과|이|은|을|만"
PERSON_RX = re.compile(rf"(?<![가-힣])({PERSON})({JOSA})?(?![가-힣])")
# 받침 있는 이름 / 없는 이름 뒤에 붙는 꼴
JOSA_MAP = {"가": ("이가", "가"), "이": ("이가", "가"), "는": ("이는", "는"), "은": ("이는", "는"), "를": ("이를", "를"),
            "을": ("이를", "를"), "랑": ("이랑", "랑"), "이랑": ("이랑", "랑"), "와": ("이와", "와"), "과": ("이와", "와")}
POLITE = re.compile(r"(요|니다|세요|죠|까요|나요|가요)[\s.!?~…ㅠㅜㅎㅋ]*$")
SMILE_INFORMAL = {"informal", "chat", "choding", "joongding", "emoticon", "enfp", "sosim"}


# 이름 음절로만 되어 있어도 이름이 아닌 직함·호칭 (KLUE 에서 '성 + 직함'이 사람으로 표시된 경우를 거른다)
NOT_GIVEN = set("목수 감독 공주 형사 교황 박사 선생 기자 의원 대표 회장 사장 교수 장관 총리 판사 검사 소장 원장 부장 과장 "
                "차장 실장 국장 대리 주임 반장 단장 총장 시장 도지 군수 구청 병장 상병 일병 이병 중사 상사 하사 대위 소위 중위 "
                "선수 코치 작가 화백 도사 선배 후배 형님 누님 여사 영감 부인 양반 상궁 대감 마님".split())


def klue_names():
    """KLUE-NER 학습 문장의 사람 이름 -> (성을 뺀 이름들, 성+이름들)."""
    from datasets import load_dataset
    ds = load_dataset("klue/klue", "ner", split="train")
    names = ds.features["ner_tags"].feature.names
    b, i = names.index("B-PS"), names.index("I-PS")
    full = set()
    for r in ds:
        cur = ""
        for t, g in zip(r["tokens"], r["ner_tags"]):
            if g == b:
                if cur:
                    full.add(cur)
                cur = t
            elif g == i and cur:
                cur += t
            else:
                if cur:
                    full.add(cur)
                cur = ""
        if cur:
            full.add(cur)
    # 성+2글자이고, 이름 부분이 실제 이름에 쓰이는 음절로만 된 것만 쓴다 ('감독', '공주', '형사' 같은 잘못 표시된 말을 거름)
    ns = set(NATURAL_SYLLABLES)
    full = sorted(n for n in full if re.fullmatch(r"[가-힣]{3}", n) and n[0] in KOREAN_SURNAMES and all(c in ns for c in n[1:])
                  and n[1:] not in NOT_GIVEN)
    return sorted({n[1:] for n in full}), full


def tagged(parts):
    """parts: [(text, is_name)] -> (글자들, 표지들)"""
    toks, tags = [], []
    for text, is_name in parts:
        first = True
        for ch in text:
            toks.append(ch)
            if is_name and not ch.isspace():
                tags.append("B-PS" if first else "I-PS")
                first = False
            else:
                tags.append("O")
    return toks, tags


# 이름을 넣는 자리와 꼴 (가중치). {N} 이름, {V} 부르는 말(아/야), {S} 이가/가, {T} 이는/는, {R} 이랑/랑, {D} 이도/도, {H} 이한테/한테
# 부르는 말로 문장 맨 앞에만 넣으면 그 꼴만 배워 다른 자리의 이름을 놓친다 -> 주어·대상·조사 없는 꼴·문장 끝 등을 고루 섞는다.
INFORMAL_PRE = [("{N}{V} ", 12), ("{N}{V}, ", 5), ("{N} ", 7), ("{N}{S} 그러는데 ", 5), ("{N}{H} 들었는데 ", 4),
                ("{N}{R} 얘기했는데 ", 4), ("아까 {N}{S} 그랬는데 ", 6), ("근데 {N}{T} ", 6), ("{N}{D} 알지? ", 3),
                ("야 {N} ", 6), ("{N}{S} 물어보래 ", 3), ("{N}네 집에서 ", 2), ("아 맞다 {N}{S} ", 6), ("오늘 {N}{R} ", 6),
                ("나 {N}{H} ", 5), ("그거 {N}{S} ", 5), ("ㅋㅋㅋ {N}{V} ", 5), ("헐 {N} ", 4), ("어제 {N}{T} ", 5),
                ("우리 {N}{D} ", 4)]
INFORMAL_POST = [(" {N}{V}", 8), (" {N}{D} 그래?", 5), (" {N}{H}도 말해 줘", 4), (" {N}{T} 뭐래?", 5), (" - {N}", 2),
                 (" {N}{R} 같이", 4), (" {N} 생각남", 3), (" 이거 {N}{S} 한 말임", 3), (" {N}{H} 물어봐", 4)]
POLITE_PRE = [("{N} 씨, ", 8), ("{N}님, ", 8), ("{N} 씨 ", 5), ("{N}님 ", 5), ("{N} 씨가 그러는데 ", 5),
              ("{N}님한테 들었는데 ", 4), ("{N} 선배가 그러는데 ", 3), ("{N} 씨도 아시겠지만 ", 3), ("아까 {N} 씨가 ", 5),
              ("저는 {N}님과 ", 4), ("그건 {N} 씨한테 ", 4)]
POLITE_POST = [(" {N} 씨.", 3), (" {N}님도요.", 3), (" {N} 씨한테도 전해 주세요.", 4), (" {N}님께 여쭤보세요.", 3)]
NAME_JOSA = {"S": ("이가", "가"), "T": ("이는", "는"), "R": ("이랑", "랑"), "D": ("이도", "도"), "H": ("이한테", "한테")}


def _pick(rng, options):
    return rng.choices([o for o, _ in options], weights=[w for _, w in options])[0]


def _render(tpl, name, korean_given):
    """틀의 조사 자리를 이름 받침에 맞게 채운다 -> (이름 앞 글, 이름 뒤 글)."""
    fin = has_final(name[-1])
    out = tpl.replace("{V}", ("아" if fin else "야") if korean_given else "")
    for k, (wf, wo) in NAME_JOSA.items():
        out = out.replace("{" + k + "}", wf if fin else wo)
    pre, post = out.split("{N}", 1)
    return pre, post


def random_given(rng2):
    """실제 이름 목록에 없는 2글자 이름 (이름에 흔한 음절 두 개). 모델이 '아는 이름인가'가 아니라 문맥으로 판단하게 한다."""
    return rng2.choice(NATURAL_SYLLABLES) + rng2.choice(NATURAL_SYLLABLES)


def inject(sent, rng, given, full, informal, legacy=False, rng2=None, random_frac=0.0):
    """문장에 이름 하나를 넣는다 -> parts. 사람을 가리키는 말이 있으면 바꾸고, 없으면 여러 자리·꼴 중 하나로 넣는다.
    legacy: 처음 버전(ner_v7_chatreal 의 학습 데이터)과 같은 방식 (문장 앞이나 뒤에 부르는 말만).
    random_frac: 한국 이름(성 없이)을 이 비율만큼 무작위 음절 이름으로 바꾼다. 따로 된 rng2 를 써서 나머지 문장은 그대로 둔다."""
    r = rng.random()
    name = rng.choice(given) if r < 0.7 else rng.choice(FOREIGN) if r < 0.85 else rng.choice(full)
    korean_given = r < 0.7
    if korean_given and rng2 is not None and rng2.random() < random_frac:
        name = random_given(rng2)
    fin = has_final(name[-1])
    m = PERSON_RX.search(sent)
    if m and rng.random() < 0.75:
        j = m.group(2) or ""
        wf, wo = JOSA_MAP.get(j, ("이" + j if j else "", j))
        return [(sent[:m.start()], False), (name, True), ((wf if fin else wo) + sent[m.end():], False)]
    if legacy:
        if informal:
            voc = ("아" if fin else "야") if len(name) <= 3 and name not in full else ""
            if rng.random() < 0.75:
                return [(name, True), (voc + rng.choice([" ", ", ", "~ ", "! "]) + sent, False)]
            return [(sent.rstrip() + " ", False), (name, True), (voc, False)]
        return [(name, True), (rng.choice([" 씨, ", "님, ", " 씨 ", "님 "]) + sent, False)]
    if informal:
        front = rng.random() < 0.62
        pre, post = _render(_pick(rng, INFORMAL_PRE if front else INFORMAL_POST), name, korean_given)
    else:
        front = rng.random() < 0.72
        pre, post = _render(_pick(rng, POLITE_PRE if front else POLITE_POST), name, korean_given)
    if front:
        return [(pre, False), (name, True), (post + sent, False)]
    return [(sent.rstrip() + pre, False), (name, True), (post, False)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--chatbot", default=None, help="ChatbotData.csv (songys/Chatbot_data)")
    ap.add_argument("--smile", default=None, help="smilestyle_dataset.tsv (smilegate-ai/korean_smile_style_dataset)")
    ap.add_argument("--styles", default="formal,informal,chat,choding,joongding,emoticon,enfp,sosim,gentle",
                    help="SmileStyle 에서 쓸 말투 열")
    ap.add_argument("--ner", default=None, help="SmileStyle 의 이름 든 행을 거를 NER 모델 (격식체 열에만 적용, 권장)")
    ap.add_argument("--pos-ratio", type=float, default=0.45, help="이름을 넣을 문장의 비율 (0 이면 이름 없는 문장만)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-klue-names", action="store_true", help="KLUE 이름 사전 대신 외국 이름 목록만 쓴다 (KLUE 를 받을 수 없을 때)")
    ap.add_argument("--inject", default="varied", choices=["varied", "legacy"],
                    help="이름 넣는 방식: varied = 여러 자리·꼴 / legacy = 처음 버전(ner_v7_chatreal 의 데이터)과 같음")
    ap.add_argument("--random-names", type=float, default=0.0,
                    help="한국 이름(성 없이)을 이 비율만큼 실제 목록에 없는 무작위 2글자 이름으로 바꾼다 (예: 0.5). "
                         "다른 문장은 0 일 때와 똑같이 만들어진다")
    ap.add_argument("--device", default=None)
    a = ap.parse_args()
    if not (a.chatbot or a.smile):
        ap.error("--chatbot 과 --smile 중 하나는 필요합니다")
    rng = random.Random(a.seed)
    given, full = (FOREIGN, FOREIGN) if a.no_klue_names else klue_names()
    print(f"이름 사전: 이름 {len(given)}개, 성+이름 {len(full)}개, 외국 이름 {len(FOREIGN)}개")
    given_set, full_set = set(given), set(full)

    sents = []  # (문장, 반말 여부)
    if a.chatbot:
        rows = list(csv.DictReader(open(a.chatbot, encoding="utf-8")))
        uniq = sorted({s.strip() for r in rows for s in (r["Q"], r["A"]) if s and s.strip()})
        uniq = [s for s in uniq if "이름" not in s]
        sents += [(s, not POLITE.search(s)) for s in uniq]
        print(f"Chatbot_data: 고유 문장 {len(uniq)}개")
    if a.smile:
        lines = open(a.smile, encoding="utf-8").read().split("\n")
        head = lines[0].split("\t")
        data = [l.split("\t") for l in lines[1:] if l.strip()]
        fi = head.index("formal")
        keep = [r for r in data if not any(k in r[fi] for k in ("이름", "라고 부", "라고 해", "라고 합니다"))]
        n_kw = len(data) - len(keep)
        n_ner = 0
        if a.ner:
            import torch
            from pipeline.ner import HFTagger
            dev = a.device or ("cuda" if torch.cuda.is_available() else "cpu")
            t = HFTagger({"person_labels": ["PS", "PER"], "max_len": 256}, dev)
            t.load(a.ner)
            flags = t.predict([r[fi] for r in keep])
            n_ner = sum(1 for f in flags if f)
            keep = [r for r, f in zip(keep, flags) if not f]
        cols = [c.strip() for c in a.styles.split(",") if c.strip() in head]
        n0 = len(sents)
        for r in keep:
            for c in cols:
                i = head.index(c)
                if len(r) > i and r[i].strip():
                    sents.append((r[i].strip(), c in SMILE_INFORMAL))
        print(f"SmileStyle: {len(data)}행 중 이름 관련 말로 {n_kw}행, NER 로 {n_ner}행 제외 -> {len(keep)}행 × 말투 {len(cols)}종 = {len(sents) - n0}문장"
              + ("" if a.ner else "  (--ner 없이 만들었음: 유명인 이름이 든 행이 조금 남을 수 있음)"))

    rng.shuffle(sents)
    rng2 = random.Random(a.seed + 7)  # 무작위 이름 전용: 나머지 문장 만들기에 영향을 주지 않는다
    n_pos = n_rand = 0
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as f:
        for s, informal in sents:
            if rng.random() < a.pos_ratio:
                parts = inject(s, rng, given, full, informal, legacy=a.inject == "legacy", rng2=rng2, random_frac=a.random_names)
                n_pos += 1
                n_rand += any(is_name and t not in given_set and t not in full_set and t not in FOREIGN for t, is_name in parts)
            else:
                parts = [(s, False)]
            toks, tags = tagged(parts)
            f.write(json.dumps({"tokens": toks, "ner_tags": tags}, ensure_ascii=False) + "\n")
    print(f"저장: {a.out}  문장 {len(sents)}개 (이름 넣은 문장 {n_pos} 중 무작위 이름 {n_rand}, 이름 없는 문장 {len(sents) - n_pos})"
          f"  이름 넣는 방식 {a.inject}")


if __name__ == "__main__":
    main()
