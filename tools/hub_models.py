#!/usr/bin/env python3
"""Hugging Face에 공개된 한국어 개인정보(인명) 탐지 모델을 모두 같은 방식으로 불러 '사람 이름 구간'만 뽑는다 (비교용).

  python tools/hub_models.py --list                 # 등록된 모델과 제외한 모델(이유) 목록
  python tools/hub_models.py --smoke sk,vm          # 짧은 합성 문장으로 불러지는지만 확인 (이름·대화 출력 없음)

- 모든 모델은 커밋(revision)을 고정해 받는다. 같은 명령이면 어느 컴퓨터에서든 같은 가중치를 쓴다.
- 각 모델 설명서가 권하는 읽는 방법을 따른다: BIOES 모델 중 설명서가 제약 Viterbi 를 쓰는 것은 Viterbi 로,
  점수 기준을 정해 둔 것은 그 기준으로 (REGISTRY 의 decode, min_score).
- 표지 꼴이 달라도 된다: B-/I-/E-/S-(BIOES), L-/U-(BILOU), 접미사형(PER-B), 접두사 없는 꼴.
- 성(SURNAME·LASTNAME)과 이름(GIVENNAME·FIRSTNAME)을 따로 내는 모델은 붙어 있는 두 구간을 한 이름으로 합친다
  (정답이 '김민수' 하나이므로). 별명 표지가 따로 있으면 이름에 포함한다 (정답 기준이 별명을 이름으로 셈).
- 입력은 최대 256토큰에서 자른다 (우리 모델 평가와 같은 조건).
- 별도 패키지 설치나 원격 코드 실행이 필요한 모델은 넣지 않았다 (EXCLUDED 에 이유). 생성형(LLM) 모델은 transformers 만으로
  돌리며, 느리므로 정답이 있는 줄만 판단한다 (대화 단위 판단 행은 만들지 않음).
"""
import argparse
import json
import re
import sys

# 키 -> 설정. group: paper(논문 표 5의 4종) / ko-pii(한국어 개인정보 전용) / multi-pii(다국어 개인정보) / ko-ner(일반 한국어 개체명)
#   / llm(생성형). kind: tc(토큰 분류) / onnx / schiftax / gliner / gliner2 / llm
REGISTRY = {
    # --- 논문 표 5 의 4종 (eval_gold.HubTagger 와 같은 결과가 나옴을 확인함) ---
    "sk": dict(repo="seungkukim/korean-pii-masking", rev="4986cd9e9201cf16723e2a541b33b5d33bfd68f1", kind="tc",
               person=["PS_NAME"], group="paper"),
    "vm": dict(repo="vmaca123/korean-pii-ner-v3", rev="ebee0847b166f16041bffc9e1521d895d360d02e", kind="tc",
               person=["NAME"], group="paper"),
    "leo": dict(repo="Leo97/KoELECTRA-small-v3-modu-ner", rev="bb9d562674e260712d9779f140ff5564a9e44d36", kind="tc",
                person=["PS"], group="paper"),
    "e5": dict(repo="Prakani-Harness/korean-pii-e5-base", rev="a308c54b4407819624a5661e31e162a269f39818", kind="tc",
               person=["private_person"], group="paper"),
    # --- 한국어 개인정보 전용 ---
    "sk2": dict(repo="seungkukim/korean-pii-masking-v2", rev="34f24094c01dd06fb17c62575a92bee58522b9ab", kind="tc",
                person=["PS_NAME"], group="ko-pii"),
    "veil": dict(repo="1T/veil-pii-ko-lite", rev="a8343030ef774ad78d6f0481a6877a971cef759d", kind="tc",
                 person=["PERSON"], decode="viterbi", group="ko-pii"),
    "veil3": dict(repo="kakao1513/veil-pii-ko-small-3", rev="262f0b3bdc1d5d2fed0e171ec26a6e985a034870", kind="tc",
                  person=["PERSON"], decode="viterbi", group="ko-pii"),
    "omed": dict(repo="OpenMed/OpenMed-PII-Korean-NomicMed-Large-395M-v1", rev="3fc3670a8d8a3cbd6690f1e8b38d601040bab113",
                 kind="tc", person=["FIRSTNAME", "LASTNAME", "MIDDLENAME"], merge=True, join_same=True, group="ko-pii"),
    "omedq": dict(repo="OpenMed/OpenMed-PII-Korean-QwenMed-XLarge-600M-v1", rev="7195b82fbf766f417e21d61db6157ad61385f9de",
                  kind="tc", person=["FIRSTNAME", "LASTNAME", "MIDDLENAME"], merge=True, join_same=True, group="ko-pii"),
    "pfk": dict(repo="Prakani-Harness/privacy-filter-korean", rev="e3706081aa61d8e49db75cd3f733bfa1ea074eb3", kind="tc",
                person=["private_person"], group="ko-pii"),
    "thaki": dict(repo="ThakiCloud/Thaki-KoPII-Guard-v1", rev="bbcb56c2919efc91c67cd89bfcff389beaa12f08", kind="tc",
                  person=["PERSON"], group="ko-pii"),
    "thaki2": dict(repo="ThakiCloud/Thaki-PII-NER-KoEn-v2-Preview", rev="9b4162364498a1f49bd94b3d442fc61c4dcd4f07", kind="tc",
                   person=["PERSON"], group="ko-pii",
                   # 저장소에 토크나이저가 없음: 설명서대로 mmBERT-base 고정 커밋에서 받고, 설명서 규칙(eager, 점수 0.5,
                   # 공백만 사이에 둔 같은 종류는 하나로)을 따른다
                   tok=("jhu-clsp/mmBERT-base", "c5955035435e2bf121cde7f3c8863ef52ff35d82"), attn="eager",
                   min_score=0.5, join_ws=True),
    "amoeba": dict(repo="amoeba04/koelectra-small-v3-privacy-ner", rev="9f4e2fd9e35b12bcdb5fc334ac31be4399cb4281", kind="tc",
                   person=["PER"], group="ko-pii"),
    "aton": dict(repo="atonlee/koelectra-ko-pii-ner", rev="1e75c01e707232401883cf364151bbe2e560c708", kind="tc",
                 person=["NAME"], group="ko-pii"),
    "hahoe": dict(repo="Timu-code/hahoe-ko-pii-ner", rev="18d02a9e847a5b67256c61f3deb3901e3a792f40", kind="tc",
                  person=["NAME"], group="ko-pii"),
    "komask": dict(repo="chungryeung/korean-pii-koelectra-small-ner-komask", rev="710c14544f44c5dfefbd056289f690c014c03c1a",
                   kind="tc", person=["PERSON"], group="ko-pii"),
    "ehd": dict(repo="ehd0309/ko-pii-public-v1", rev="2b975fbafafc3d6936a5ac62f6ae57137681e4c8", kind="tc",
                person=["person_name"], min_score=0.93, group="ko-pii"),
    "id4t": dict(repo="id4thomas/ko-pii-detector-ax-tokenclf", rev="dbadb1726c9bf99e80c8eff042b69c06e81c2142", kind="tc",
                 person=["PERSON"], group="ko-pii"),
    "kiyu": dict(repo="kiyuyeon/pii-ner-kcelectra", rev="cf4b4d54fe0c4168c2796a186ea4cb238b6557ca", kind="tc",
                 person=["NAME"], group="ko-pii"),
    "mrya": dict(repo="mryaryyev/xlm-roberta-base-pii-en-ko", rev="cd953f56fc291cd2fb6273721b31c8a729f5bfd6", kind="tc",
                 person=["PERSON"], group="ko-pii"),
    "nocz": dict(repo="noczero/pii-xlmr-bilingual", rev="3843a350c1a559db7e9b3131f1e7adfc8b0c26e0", kind="tc",
                 person=["PER"], group="ko-pii"),
    "mncai": dict(repo="mncai/Korean-PII-Masking-Model", rev="8e260ff4fba6ba94dab608cf6dbe0b1c6c4a58b9", kind="tc",
                  subfolder="bert", person=["이름"], group="ko-pii"),
    "sch4": dict(repo="schift-io/schift-ko-pii-v4", rev="733372320fd5fd855e0c18bac07d237095d2ecc6", kind="tc",
                 person=["private_person"], group="ko-pii"),
    "schax": dict(repo="schift-io/schift-ko-pii-ax-v1", rev="d0fd48e688f383d5bca27f4b15e2f3b61a0b010e", kind="schiftax",
                  file="onnx/pii_int8.onnx", person=["private_person"], group="ko-pii"),
    "seong": dict(repo="seongyeon1/ko-pii-ner-roberta-base", rev="6d4685be52c021db6955483fc99329819f5affad", kind="tc",
                  person=["PERSON_NAME"], group="ko-pii"),
    "seong2": dict(repo="seongyeon1/ko-pii-ner-roberta-base-v2", rev="3659f8445df0a0686df313959109c36a9d0af18f", kind="tc",
                   person=["PERSON_NAME"], group="ko-pii"),
    "tbkd": dict(repo="townboy/kpfbert-kdpii", rev="21ebf057890808caa074c85af46088114391a344", kind="tc",
                 person=["PS_NAME", "PS_NICKNAME"], group="ko-pii"),
    "tbner": dict(repo="townboy/kpfbert-ner", rev="cd757b09b27e5ae64a95c66dd55882004526110c", kind="tc",
                  person=["NAME", "NICKNAME"], group="ko-pii"),
    "bcc": dict(repo="BCCard/MoAI-Privacy-Filter", rev="cbe1ba28aa96a0020611c4604d806edc45455654", kind="tc",
                person=["PERSON"], decode="viterbi", special=False, group="ko-pii"),
    "piilot": dict(repo="ParkJunSeong/PIILOT_NER_Model", rev="8bcef3f322c2c8974b35774a1f4ab358ddc071c1", kind="tc",
                   person=["p_nm"], group="ko-pii"),
    "yeah": dict(repo="yeah95/koelectra-pii-onnx", rev="5bc66299a328678ba04ed3996efce51959db5542", kind="onnx",
                 file="model.onnx", person=["PS"], group="ko-pii"),
    "locon": dict(repo="locon-team/ko-pii-mask-base", rev="74812f8442d9e66ac5edb9a8f00fe5164aaf243b", kind="onnx",
                  file="model_int8w8.onnx", tags="tags.json", wrap=(2, 3), person=["PERSON"], group="ko-pii"),
    "cjk": dict(repo="CheezOne/pii-detector-chinese-japanese-korean-english-small",
                rev="333854f6b01cbf265590c5f34ddf7b97f8d6365f", kind="tc", person=["GIVENNAME", "SURNAME"], merge=True,
                group="ko-pii"),
    # --- 다국어 개인정보 ---
    "oai": dict(repo="openai/privacy-filter", rev="7ffa9a043d54d1be65afb281eddf0ffbe629385b", kind="tc",
                person=["private_person"], decode="viterbi", group="multi-pii"),
    "omml": dict(repo="OpenMed/privacy-filter-multilingual-v2", rev="0d0c0430fa386435ace1d9f842f0f966903a9ac8", kind="tc",
                 person=["FIRSTNAME", "LASTNAME", "MIDDLENAME"], merge=True, decode="viterbi", group="multi-pii"),
    "omnem": dict(repo="OpenMed/privacy-filter-nemotron-v2", rev="a04eea90487c9fedccc6eb6ec3ad98daf480e13a", kind="tc",
                  person=["first_name", "last_name"], merge=True, decode="viterbi", group="multi-pii"),
    "a4p": dict(repo="ai4privacy/llama-ai4privacy-multilingual-categorical-anonymiser-openpii",
                rev="83ef30d5e7c9d113ad80ce745b564cdd2320c5d5", kind="tc", person=["GIVENNAME", "SURNAME"], merge=True,
                group="multi-pii"),
    "nym": dict(repo="Wismut/nym-pii-multilingual", rev="0ed0242d67a30ca6a83e5f118506ff1e1daf83ca", kind="tc",
                person=["GIVEN_NAME", "SURNAME"], merge=True, group="multi-pii"),
    "glm": dict(repo="urchade/gliner_multi_pii-v1", rev="1fcf13e85f4eef5394e1fcd406cf2ca9ea82351d", kind="gliner",
                person=["person"], threshold=0.5, group="multi-pii"),
    "glk": dict(repo="knowledgator/gliner-pii-large-v1.0", rev="f847f54fbc97ad6e78bfa20ed9c5e5d5c43327b9", kind="gliner",
                person=["name"], threshold=0.3, group="multi-pii"),
    "gln": dict(repo="nvidia/gliner-PII", rev="bd23e8ef4425fd04e34c5204ab49ffaa706eae79", kind="gliner",
                person=["first_name", "last_name"], merge=True, threshold=0.3, group="multi-pii"),
    "gl2": dict(repo="fastino/gliner2-privacy-filter-PII-multi", rev="bb79244e189b0b5ae62b0abe00922b5931800864",
                kind="gliner2", person=["person"], threshold=0.5, group="multi-pii"),
    # --- 일반 한국어 개체명 (참고) ---
    "jiyo": dict(repo="jiyobang/kor-naver-ner-name", rev="090abf8b67f3cb60c1343163c8d82e6fabae34a6", kind="onnx",
                 file="onnx/model.onnx", person=["PER"], join_same=True, group="ko-ner"),
    # 가중치는 ONNX(fp32)만 있음. 낱말 조각마다 B-PER 을 붙이므로(I- 없음) 붙은 같은 종류를 하나로 잇는다
    "kpf": dict(repo="KPF/KPF-bert-ner", rev="efff871f686098933bf76d699c437c3f53abc19e", kind="tc",
                id2label={96: "B-PS_NAME", 246: "I-PS_NAME"}, pre="space_dash", person=["PS_NAME"], group="ko-ner"),
    # --- 생성형 (정답 줄만 판단) ---
    "teeem": dict(repo="flowos/teeem-pii-ko-1.2b", rev="27a1d1da88ab51ef1b0798248f767f749f511c3f", kind="llm", fmt="teeem",
                  group="llm"),
    "mtape": dict(repo="StayAlive1/maskingtape-name-1.5b", rev="0371aece2b6d5903360e801f58924fe6361afec5", kind="llm",
                  fmt="names", group="llm"),
}

# 비교하지 않은 공개 모델과 이유 (--list 에 함께 보인다)
EXCLUDED = {
    "schift-io/schift-ko-pii-v5": "원격 코드(LFM2 양방향 패치)와 분류 층을 따로 조립해야 함 (같은 회사의 v4·ax-v1 은 포함)",
    "schift-io/schift-ko-pii-v6": "전용 패키지 구버전(<=0.5.2)에서만 동작",
    "schift-io/schift-ko-pii-v7": "전용 패키지(schift-ko-pii) + 원격 코드 필요",
    "id4thomas/ko-pii-detector-ax-crf": "원격 코드 + 별도 패키지(pyt_crf) 필요 (같은 저자의 토큰 분류판 id4t 는 포함)",
    "DeTars/DeTars-PII": "전용 패키지(detars-pii) 필요, 한국어는 그 패키지 안의 별도 경로로 처리",
    "orqan137/Kanana-OR137-Korean-Name-Masking-3B": "3B 생성형 기반 + 저장소의 전용 코드 + transformers 5.26 고정",
    "alphagyuu/Korean-PII-Masking-BertForTokenClassification": "TensorFlow 가중치만 있음 (transformers 5 는 TF 미지원)",
    "beniso/pii-ko-en-xlmr": "실행 코드(pii 패키지)가 공개되지 않음",
    "psh3333/roberta-large-korean-pii5": "접근 제한(gated), 설명 없음",
    "QuoQA-NLP/konec-privacy": "표지 이름(LABEL_x)의 뜻과 토크나이저가 없음",
    "YooSangHak/koelectra-pii-onnx": "표지 정보가 없음",
    "upgle/bert-pii-korean": "문장 분류(개인정보 있음/없음) 모델, 위치를 내지 않음",
    "hae8hae8/laya-pii-ko-v3": "문장 분류 모델, 위치를 내지 않음",
    "bbanany/qwen25-3b-korean-pii-merged": "주어진 후보 하나가 개인정보인지만 판단 (스스로 찾지 않음)",
    "atonlee/supra-ko-pii-router": "문장 분류(라우터) 모델",
    "jaichang/korean-toxicity-pii-guard-qwen3": "유해성 판별 모델, 이름 탐지 없음",
    "OpenMed/mmBERT-PII-Multilingual-Base-v1": "개인정보 종류를 구분하지 않음 (PII 한 가지 표지)",
    "tobykim/klue-roberta-pii-ner": "가중치 없음",
    "tasoo/ko-pii-detector-ax-tokenclf-onnx": "id4t 의 ONNX 변환판 (중복)",
    "BCCard/MoAI-Privacy-Filter-INT8": "bcc 의 양자화판 (중복)",
    "DeTars/DeTars-PII-v1": "DeTars/DeTars-PII 로 이름이 바뀜 (중복)",
    "OpenMed/*-onnx-android": "omed·omedq 의 변환판 (중복)",
}

ALIAS = {"B": "B", "I": "I", "E": "E", "S": "S", "L": "E", "U": "S", "M": "I"}


def parse_label(name):
    """'B-PER' / 'PER-B' / 'PER' -> (접두, 종류)."""
    if len(name) > 2 and name[1] == "-" and name[0] in ALIAS:
        return ALIAS[name[0]], name[2:]
    if len(name) > 2 and name[-2] == "-" and name[-1] in ALIAS:
        return ALIAS[name[-1]], name[:-2]
    return "", name


def merge_kinds(text, spans, merge=False, join_same=False, join_ws=False):
    """[(s, e, 종류)] -> [(s, e)]. merge: 붙어 있는 성+이름(종류가 다름, 공백 하나까지)을 합친다.
    join_same: B 표지만 있는 모델처럼 같은 종류가 빈틈없이 붙어 나오면 합친다.
    join_ws: 같은 종류 사이에 공백만 있으면 합친다 (thaki2 설명서의 merge_adjacent_types)."""
    out = []
    for s, e, k in sorted(spans):
        if out:
            ps, pe, pk = out[-1]
            gap = text[pe:s]
            if s < pe:  # 같은 글자를 나눠 가진 구간 (바이트 단위 토크나이저): 하나로
                out[-1] = (ps, max(pe, e), pk)
                continue
            if ((merge and k != pk and s - pe <= 1 and not gap.strip()) or (join_same and k == pk and s == pe)
                    or (join_ws and k == pk and not gap.strip())):
                out[-1] = (ps, e, k)
                continue
        out.append((s, e, k))
    return [(s, e) for s, e, _ in out]


def spans_from_labels(text, offs, labels, person, merge=False, scores=None, min_score=None, join_same=False,
                      join_ws=False):
    """토큰마다 표지 이름 -> 사람 이름 글자 구간. eval_gold.HubTagger 와 같은 규칙에 '성+이름 합치기'와 점수 기준만 더함.
    점수 = 구간 토큰들의 (고른 표지) 확률 평균 (transformers pipeline 'simple' 과 같은 방식)."""
    # 바이트 단위 토크나이저는 한글 한 글자를 여러 토큰으로 쪼개고, 그 토큰들이 같은 글자 위치를 가리킨다 (구간이 겹침).
    # 한 글자를 둘로 나눌 수는 없으므로, 앞 토큰과 글자를 나눠 가진 토큰(inside)은 지금 구간을 끊거나 새로 열지 않는다.
    # 토큰 구간이 겹치지 않는 토크나이저에서는 inside 가 늘 거짓이라 결과가 전과 같다.
    spans, cur, prev_end = [], None, -1
    for j, ((s0, e0), lab) in enumerate(zip(offs, labels)):
        if e0 <= s0:
            continue
        inside = s0 < prev_end
        prev_end = max(prev_end, e0)
        pre, kind = parse_label(lab)
        sc = scores[j] if scores is not None else 1.0
        if kind in person:
            if cur is not None and inside and kind == cur[2]:
                cur[1] = max(cur[1], e0)
                cur[3].append(sc)
            elif cur is None or pre in ("B", "S") or s0 - cur[1] > 1 or kind != cur[2]:
                if cur:
                    spans.append(cur)
                cur = [s0, e0, kind, [sc]]
            else:
                cur[1] = e0
                cur[3].append(sc)
            if pre in ("E", "S") and not inside:
                spans.append(cur)
                cur = None
        elif cur and not inside:
            spans.append(cur)
            cur = None
    if cur:
        spans.append(cur)
    if min_score is not None:
        spans = [x for x in spans if sum(x[3]) / len(x[3]) >= min_score]
    # 토크나이저가 앞 공백까지 토큰 구간에 넣는 모델(o200k·Gemma·ModernBERT 계열)이 있어 양 끝 공백을 걷어낸다.
    # 합친 뒤에 걷으므로 final_compare 의 post(앞뒤 공백 제거)를 거친 결과는 전과 같다.
    out = []
    for s0, e0 in merge_kinds(text, [(s, e, k) for s, e, k, _ in spans], merge, join_same, join_ws):
        while s0 < e0 and text[s0].isspace():
            s0 += 1
        while e0 > s0 and text[e0 - 1].isspace():
            e0 -= 1
        if s0 < e0:
            out.append((s0, e0))
    return out


def bioes_viterbi(logp, labels):
    """제약 BIOES Viterbi (openai privacy-filter 계열과 veil 설명서가 쓰는 방식, 보정값 0). logp: [T, C] 로그 확률."""
    import numpy as np

    def pk(lab):
        p, k = parse_label(lab)
        return ("O", None) if lab == "O" or p == "" else (p, k)
    P = [pk(x) for x in labels]

    def ok(a, b):
        (pa, ta), (pb, tb) = a, b
        if pa in ("O", "E", "S"):
            return pb in ("O", "B", "S")
        return pb in ("I", "E") and ta == tb
    NEG = -1e9
    A = np.array([[0.0 if ok(a, b) else NEG for b in P] for a in P])
    st = np.array([0.0 if p[0] in ("O", "B", "S") else NEG for p in P])
    en = np.array([0.0 if p[0] in ("O", "E", "S") else NEG for p in P])
    dp = logp[0] + st
    bp = []
    for t in range(1, len(logp)):
        s = dp[:, None] + A
        bp.append(s.argmax(0))
        dp = s.max(0) + logp[t]
    path = [int((dp + en).argmax())]
    for b in reversed(bp):
        path.append(int(b[path[-1]]))
    return path[::-1]


class _Base:
    max_len = 256
    batch = 32
    lines_only = False

    def predict(self, lines):
        out = []
        for i in range(0, len(lines), self.batch):
            chunk = lines[i:i + self.batch]
            b = [t if t.strip() else " " for t in chunk]
            res = self._batch(b)
            out.extend(sp if t.strip() else [] for t, sp in zip(chunk, res))
        return out


class TokenClf(_Base):
    def __init__(self, cfg, device):
        import torch
        from transformers import AutoModelForTokenClassification, AutoTokenizer
        self.torch, self.cfg, self.device = torch, cfg, device
        kw = dict(revision=cfg["rev"])
        if cfg.get("subfolder"):
            kw["subfolder"] = cfg["subfolder"]
        if cfg.get("tok"):  # 토크나이저를 다른 저장소(고정 커밋)에서 받는 모델
            self.tok = AutoTokenizer.from_pretrained(cfg["tok"][0], revision=cfg["tok"][1])
        else:
            self.tok = AutoTokenizer.from_pretrained(cfg["repo"], **kw)
        if not self.tok.is_fast:
            raise RuntimeError("빠른 토크나이저(offset 지원)가 없습니다")
        mkw = dict(kw, attn_implementation=cfg["attn"]) if cfg.get("attn") else kw
        self.model = AutoModelForTokenClassification.from_pretrained(cfg["repo"], **mkw).to(device).eval()
        self.id2 = {int(k): v for k, v in self.model.config.id2label.items()}
        self.id2.update({int(k): v for k, v in (cfg.get("id2label") or {}).items()})
        self.names = [self.id2.get(i, "O") for i in range(len(self.id2))]
        kinds = {parse_label(v)[1] for v in self.id2.values()}
        miss = [p for p in cfg["person"] if p not in kinds]
        if miss:
            raise RuntimeError(f"사람 이름 표지 {miss} 가 모델에 없습니다: {sorted(kinds)[:30]}")

    def _batch(self, b):
        cfg = self.cfg
        src = [t.replace(" ", "-") for t in b] if cfg.get("pre") == "space_dash" else b  # KPF 공식 전처리 (글자 수 그대로)
        with self.torch.inference_mode():
            enc = self.tok(src, truncation=True, max_length=self.max_len, padding=True, return_offsets_mapping=True,
                           return_tensors="pt", add_special_tokens=cfg.get("special", True))
            offs = enc.pop("offset_mapping").tolist()
            mask = enc["attention_mask"].tolist()
            enc = {k: v.to(self.device) for k, v in enc.items() if k in ("input_ids", "attention_mask", "token_type_ids")}
            logp = self.model(**enc).logits.float().log_softmax(-1).cpu()
        out = []
        for j, t in enumerate(b):
            if cfg.get("decode") == "viterbi":
                keep = [i for i, (s0, e0) in enumerate(offs[j]) if e0 > s0 and mask[j][i]]
                ids = [self.names.index("O")] * len(offs[j]) if "O" in self.names else [0] * len(offs[j])
                if keep:
                    for i, c in zip(keep, bioes_viterbi(logp[j][keep].numpy(), self.names)):
                        ids[i] = c
            else:
                ids = logp[j].argmax(-1).tolist()
            sc = logp[j].exp().gather(-1, self.torch.tensor(ids)[:, None])[:, 0].tolist()
            out.append(spans_from_labels(t, offs[j], [self.names[x] for x in ids], set(cfg["person"]), cfg.get("merge"),
                                         sc, cfg.get("min_score"), cfg.get("join_same"), cfg.get("join_ws")))
        return out


class Onnx(_Base):
    def __init__(self, cfg, device):
        import onnxruntime as ort
        from huggingface_hub import hf_hub_download
        from transformers import AutoTokenizer
        self.cfg = cfg
        self.tok = AutoTokenizer.from_pretrained(cfg["repo"], revision=cfg["rev"])
        path = hf_hub_download(cfg["repo"], cfg["file"], revision=cfg["rev"])
        prov = ["CUDAExecutionProvider", "CPUExecutionProvider"] if str(device).startswith("cuda") else ["CPUExecutionProvider"]
        self.sess = ort.InferenceSession(path, providers=[p for p in prov if p in ort.get_available_providers()])
        self.inputs = [x.name for x in self.sess.get_inputs()]
        if cfg.get("tags"):
            tg = json.load(open(hf_hub_download(cfg["repo"], cfg["tags"], revision=cfg["rev"]), encoding="utf-8"))
            tg = tg.get("tags", tg.get("labels", tg)) if isinstance(tg, dict) else tg
            self.id2 = dict(enumerate(tg)) if isinstance(tg, list) else {int(k): v for k, v in tg.items()}
        else:
            c = json.load(open(hf_hub_download(cfg["repo"], "config.json", revision=cfg["rev"]), encoding="utf-8"))
            self.id2 = {int(k): v for k, v in c["id2label"].items()}

    def _batch(self, b):
        import numpy as np
        wrap = self.cfg.get("wrap")
        if wrap:  # [시작]+토큰+[끝] 을 직접 붙임 (locon 설명서의 ONNX 사용법)
            enc = self.tok(b, truncation=True, max_length=self.max_len - 2, add_special_tokens=False,
                           return_offsets_mapping=True)
            ids = [[wrap[0]] + x + [wrap[1]] for x in enc["input_ids"]]
            offs = [[(0, 0)] + [tuple(o) for o in x] + [(0, 0)] for x in enc["offset_mapping"]]
            n = max(map(len, ids))
            pad = self.tok.pad_token_id or 0
            am = np.array([[1] * len(x) + [0] * (n - len(x)) for x in ids], dtype=np.int64)
            ii = np.array([x + [pad] * (n - len(x)) for x in ids], dtype=np.int64)
            feed = {"input_ids": ii, "attention_mask": am}
            offs = [o + [(0, 0)] * (n - len(o)) for o in offs]
        else:
            enc = self.tok(b, truncation=True, max_length=self.max_len, padding=True, return_offsets_mapping=True,
                           return_tensors="np")
            offs = enc.pop("offset_mapping").tolist()
            feed = {k: enc[k].astype("int64") for k in ("input_ids", "attention_mask", "token_type_ids") if k in enc}
        feed = {k: v for k, v in feed.items() if k in self.inputs}
        if "token_type_ids" in self.inputs and "token_type_ids" not in feed:
            feed["token_type_ids"] = feed["input_ids"] * 0
        ids = self.sess.run(None, feed)[0].argmax(-1).tolist()
        return [spans_from_labels(t, offs[j], [self.id2.get(x, "O") for x in ids[j]], set(self.cfg["person"]),
                                  self.cfg.get("merge"), join_same=self.cfg.get("join_same")) for j, t in enumerate(b)]


class SchiftAx(_Base):
    """schift-ko-pii-ax-v1 의 저장소 안 pii_infer.py 와 같은 방법 (ONNX, 완결된 BIOES 만, 구간 최소 확률 >= 기준)."""
    batch = 1

    def __init__(self, cfg, device):
        import onnxruntime as ort
        from huggingface_hub import hf_hub_download
        from tokenizers import Tokenizer
        self.cfg = cfg
        g = lambda f: hf_hub_download(cfg["repo"], f, revision=cfg["rev"])  # noqa: E731
        c = json.load(open(g("pii_config.json"), encoding="utf-8"))
        self.labels, self.th, self.maxlen = c["labels"], c["thresholds"][cfg["file"]], c["max_length"]
        self.sess = ort.InferenceSession(g(cfg["file"]), providers=["CPUExecutionProvider"])
        self.tok = Tokenizer.from_file(g("tokenizer.json"))
        self.tok.no_truncation()
        self.tok.no_padding()

    def _decode(self, tags, offs):
        out, pending = [], None
        for t, (s, e) in zip(tags, offs):
            if t == 0 or e <= s:
                pending = None
                continue
            tag, _, lab = self.labels[t].partition("-")
            if tag == "S":
                out.append((s, e, lab))
            if tag == "E" and pending and pending[1] == lab:
                out.append((pending[0], e, lab))
            if tag == "B":
                pending = (s, lab)
            elif tag != "I" or not pending or pending[1] != lab:
                pending = None
        return out

    def _batch(self, b):
        import numpy as np
        res = []
        for text in b:
            enc = self.tok.encode(text)
            ids_ = enc.ids[:self.maxlen]
            offs = [(0, 0) if sp else o for sp, o in zip(enc.special_tokens_mask, enc.offsets)][:len(ids_)]
            ids = np.array([ids_], dtype=np.int64)
            lg = self.sess.run(None, {"input_ids": ids, "attention_mask": np.ones_like(ids)})[0][0]
            z = np.exp(lg - lg.max(-1, keepdims=True))
            prob = z / z.sum(-1, keepdims=True)
            tags, conf = prob.argmax(-1).tolist(), prob.max(-1).tolist()
            sp = []
            for s, e, lab in sorted(self._decode(tags, offs)):
                if lab not in self.cfg["person"]:
                    continue
                c = min(x for (l_, r), x in zip(offs, conf) if r > l_ and l_ < e and r > s)
                if c >= self.th:
                    sp.append((s, e))
            res.append(sp)
        return res


class Gliner(_Base):
    batch = 16

    def __init__(self, cfg, device):
        from gliner import GLiNER
        self.cfg = cfg
        self.model = GLiNER.from_pretrained(cfg["repo"], revision=cfg["rev"]).to(device).eval()

    def _batch(self, b):
        res = self.model.inference(b, self.cfg["person"], threshold=self.cfg["threshold"], flat_ner=True, batch_size=len(b))
        return [merge_kinds(t, [(e["start"], e["end"], e["label"]) for e in r], self.cfg.get("merge"))
                for t, r in zip(b, res)]


class Gliner2(_Base):
    batch = 16

    def __init__(self, cfg, device):
        from gliner2 import GLiNER2
        self.cfg = cfg
        self.model = GLiNER2.from_pretrained(cfg["repo"], revision=cfg["rev"])
        try:
            self.model = self.model.to(device)
        except Exception:  # noqa: BLE001
            pass

    def _batch(self, b):
        out = []
        for t in b:
            r = self.model.extract_entities(t, self.cfg["person"], include_spans=True, include_confidence=True,
                                            threshold=self.cfg["threshold"])
            ents = r.get("entities", {}) if isinstance(r, dict) else {}
            sp = [(e["start"], e["end"], lab) for lab in self.cfg["person"] for e in (ents.get(lab) or [])
                  if isinstance(e, dict) and "start" in e]
            out.append(merge_kinds(t, sp, self.cfg.get("merge")))
        return out


TEEEM_SYS = ("You are a Korean PII detection model. Return a JSON array of detected PII entities with type, value, start, end. "
             "Types: NAME, PHONE, ADDRESS, RRN, CARD, BRN, PASSPORT, LICENSE, HEALTH_INSURANCE, ACCOUNT, ORGANIZATION, EMAIL.")
NAMES_SYS = ("너는 한국어 텍스트에서 실제 '사람 이름(인명)'만 추출하는 도구다. 지명·기관명·일반명사·제품명은 절대 포함하지 마라. "
             "JSON만 출력한다: {\"names\": [\"이름1\", ...]}. 이름이 없으면 {\"names\": []}.")


def occurrences(text, values):
    """찾은 이름 문자열 -> 글에 나온 모든 위치 (겹치지 않게, 긴 것 먼저)."""
    taken, out = set(), []
    for v in sorted({v.strip() for v in values if isinstance(v, str) and v.strip()}, key=len, reverse=True):
        for m in re.finditer(re.escape(v), text):
            r = set(range(m.start(), m.end()))
            if not r & taken:
                taken |= r
                out.append((m.start(), m.end()))
    return sorted(out)


class LLM(_Base):
    """생성형 모델: 모델 설명서의 프롬프트로 이름 목록을 받아 글 속 위치로 바꾼다. 탐욕 해독(do_sample=False)."""
    batch = 8
    lines_only = True

    def __init__(self, cfg, device):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.torch, self.cfg, self.device = torch, cfg, device
        self.tok = AutoTokenizer.from_pretrained(cfg["repo"], revision=cfg["rev"])
        self.tok.padding_side = "left"
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        dt = torch.bfloat16 if str(device).startswith("cuda") else torch.float32
        self.model = AutoModelForCausalLM.from_pretrained(cfg["repo"], revision=cfg["rev"], dtype=dt).to(device).eval()

    def _parse(self, text, out):
        if self.cfg["fmt"] == "teeem":
            m = re.search(r"\[[\s\S]*\]", out)
            try:
                ents = json.loads(m.group(0)) if m else []
            except Exception:  # noqa: BLE001
                ents = []
            vals = [e.get("value") for e in ents if isinstance(e, dict) and str(e.get("type", "")).upper() == "NAME"]
        else:
            m = re.search(r"\{[\s\S]*\}", out)
            try:
                vals = (json.loads(m.group(0)) if m else {}).get("names", [])
            except Exception:  # noqa: BLE001
                vals = []
        return occurrences(text, vals)

    def _batch(self, b):
        sysmsg = TEEEM_SYS if self.cfg["fmt"] == "teeem" else NAMES_SYS
        prompts = [self.tok.apply_chat_template([{"role": "system", "content": sysmsg}, {"role": "user", "content": t}],
                                                tokenize=False, add_generation_prompt=True) for t in b]
        enc = self.tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(self.device)
        with self.torch.inference_mode():
            gen = self.model.generate(**enc, max_new_tokens=256, do_sample=False, pad_token_id=self.tok.pad_token_id)
        outs = self.tok.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
        return [self._parse(t, o) for t, o in zip(b, outs)]


KINDS = {"tc": TokenClf, "onnx": Onnx, "schiftax": SchiftAx, "gliner": Gliner, "gliner2": Gliner2, "llm": LLM}


def load(key, device="cpu"):
    cfg = REGISTRY[key]
    return KINDS[cfg["kind"]](cfg, device)


def purge(key):
    """이 모델의 허깅페이스 캐시를 지운다 (디스크 절약용, --purge 일 때만). 공유 blobs 까지 지운다."""
    from huggingface_hub import scan_cache_dir
    try:
        info = scan_cache_dir()
        ids = {REGISTRY[key]["repo"]} | ({REGISTRY[key]["tok"][0]} if REGISTRY[key].get("tok") else set())
        revs = [r.commit_hash for repo in info.repos if repo.repo_id in ids for r in repo.revisions]
        if revs:
            info.delete_revisions(*revs).execute()
    except Exception as e:  # noqa: BLE001
        print(f"(캐시 지우기 실패: {key} {type(e).__name__})", flush=True)


def keys(spec):
    if spec in ("all", "", None):
        return list(REGISTRY)
    if spec.startswith("group:"):
        gs = spec[6:].split("+")
        return [k for k, v in REGISTRY.items() if v["group"] in gs]
    if spec.startswith("-"):  # -llm,glk : 이것들만 빼고 전부
        drop = set(spec[1:].split(","))
        return [k for k, v in REGISTRY.items() if k not in drop and v["group"] not in drop]
    ks = [k for k in spec.split(",") if k]
    bad = [k for k in ks if k not in REGISTRY]
    if bad:
        raise SystemExit(f"등록되지 않은 모델 키: {bad}. python tools/hub_models.py --list 로 확인")
    return ks


SMOKE = ["어제 김민수랑 영화 봤어", "지수야 내일 몇 시에 만나?", "박서준 선생님께 연락드렸습니다", "ㅋㅋㅋ 오늘 날씨 좋다"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--smoke", default=None, help="키들 (쉼표) 또는 all: 합성 문장 4개로 불러지는지와 찾은 구간 수만 본다")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--purge", action="store_true")
    a = ap.parse_args()
    if a.list:
        for k, v in REGISTRY.items():
            print(f"{k:<8} {v['group']:<9} {v['kind']:<8} {v['repo']}")
        print(f"\n등록 {len(REGISTRY)}개. 제외 {len(EXCLUDED)}개:")
        for r, why in EXCLUDED.items():
            print(f"  (제외) {r}: {why}")
    if a.smoke:
        for k in keys(a.smoke):
            try:
                m = load(k, a.device)
                print(k, [len(x) for x in m.predict(SMOKE)], flush=True)
                del m
            except Exception as e:  # noqa: BLE001
                print(k, "실패:", type(e).__name__, str(e)[:200], flush=True)
            if a.purge:
                purge(k)


if __name__ == "__main__":
    sys.exit(main())
