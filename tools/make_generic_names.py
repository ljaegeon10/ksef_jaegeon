#!/usr/bin/env python3
"""공개 말뭉치에서 '대화방과 상관없는' 이름 목록을 만든다 (우리 카톡의 이름 사전 names_v3 를 대신하는 공정한 비교용).

  python tools/make_generic_names.py --nikl C:\\ksef_data\\extra_ner\\nikl2020.jsonl --klue --out C:\\ksef_data\\names\\names_generic.json

왜: names_v3 는 우리 대화방 참여자 이름을 사람이 직접 모은 것이라, 그것을 쓴 점수는 '그 방을 이미 아는' 경우의 점수다.
이 목록은 국립국어원 말뭉치와 KLUE 의 사람 이름(PS) 표지에서만 만들므로, 처음 보는 대화에도 그대로 쓸 수 있다.

만드는 법
  1. 사람 이름으로 표지된 말 중 한글 2~3글자만 모은다. 3글자이고 첫 글자가 흔한 성이면 성을 뗀 2글자(이름만)도 함께 센다
     (채팅에서는 성 없이 부르는 경우가 많다).
  2. 같은 문자열이 말뭉치 문장 전체에 몇 번 나오는지 센다. 이름으로 표지된 비율이 낮은 말(하늘, 보람, 지연 같은 일반 단어 겸용)은
     목록에서 뺀다 (--min-ratio). 너무 드문 이름도 뺀다 (--min-count).
출력: {"names": [...], "info": {...}} . 이 목록만으로 이름을 확정하지 않는다: eval_gold.py --lexicon 은 NER 확률이 기준 이상인
자리에서만 목록의 이름을 더한다 (목록은 재현율을 보태는 힌트).
말뭉치에서 나온 목록이므로 말뭉치와 같이 PC 밖으로 내보내지 않는다.
"""
import argparse
import json
import os
import sys
from collections import Counter

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from pipeline.pii import KOREAN_SURNAMES  # noqa: E402

hangul = lambda s: all("가" <= c <= "힣" for c in s)


def ps_spans(tokens, tags):
    """BIO 표지 -> 사람 이름 문자열들."""
    out, cur = [], None
    for ch, t in zip(tokens, tags):
        if t == "B-PS":
            if cur:
                out.append("".join(cur))
            cur = [ch]
        elif t == "I-PS" and cur is not None:
            cur.append(ch)
        else:
            if cur:
                out.append("".join(cur))
            cur = None
    if cur:
        out.append("".join(cur))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nikl", default=None, help="ner_import.py --format nikl 출력 jsonl")
    ap.add_argument("--klue", action="store_true", help="KLUE-NER 학습 문장의 사람 이름도 쓴다")
    ap.add_argument("--min-count", type=int, default=3, help="이름으로 표지된 횟수가 이 이상인 것만")
    ap.add_argument("--min-ratio", type=float, default=0.5, help="말뭉치에 나온 횟수 중 이름으로 표지된 비율이 이 이상인 것만")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if not (a.nikl or a.klue):
        ap.error("--nikl 과 --klue 중 하나는 필요합니다")

    sents = []  # 문장 글자열 (등장 횟수 세기용)
    ps = Counter()

    def add(tokens, tags):
        sents.append("".join(tokens))
        for x in ps_spans(tokens, tags):
            x = x.strip()
            if not hangul(x) or not 2 <= len(x) <= 3:
                continue
            ps[x] += 1
            if len(x) == 3 and x[0] in KOREAN_SURNAMES:
                ps[x[1:]] += 1  # 성을 뗀 이름

    if a.nikl:
        for line in open(a.nikl, encoding="utf-8"):
            r = json.loads(line)
            add(r["tokens"], r["ner_tags"])
        print(f"국립국어원: 문장 {len(sents)}개")
    if a.klue:
        from datasets import load_dataset
        ds = load_dataset("klue/klue", "ner")["train"]
        names = ds.features["ner_tags"].feature.names
        n0 = len(sents)
        for ex in ds:
            add(ex["tokens"], [names[i] for i in ex["ner_tags"]])
        print(f"KLUE: 문장 {len(sents) - n0}개")

    cand = {x for x, c in ps.items() if c >= a.min_count}
    total = Counter()
    for s in sents:  # 문장 안의 2·3글자 조각 중 후보인 것만 센다
        for n in (2, 3):
            for i in range(len(s) - n + 1):
                w = s[i:i + n]
                if w in cand:
                    total[w] += 1
    keep = sorted(x for x in cand if total[x] and ps[x] / total[x] >= a.min_ratio)
    dropped = len(cand) - len(keep)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump({"names": keep, "info": {"source": ("nikl " if a.nikl else "") + ("klue" if a.klue else ""),
                                       "min_count": a.min_count, "min_ratio": a.min_ratio, "candidates": len(cand),
                                       "kept": len(keep), "len2": sum(len(x) == 2 for x in keep),
                                       "len3": sum(len(x) == 3 for x in keep)}},
              open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=0)
    print(f"이름 후보 {len(cand)}개 중 {len(keep)}개 저장 (2글자 {sum(len(x) == 2 for x in keep)}, 3글자 "
          f"{sum(len(x) == 3 for x in keep)}), 일반 단어로도 자주 쓰여 뺀 것 {dropped}개 -> {a.out}")


if __name__ == "__main__":
    main()
