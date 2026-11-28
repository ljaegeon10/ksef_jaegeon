#!/usr/bin/env python3
"""큰 개체명 말뭉치(jsonl)에서 사람 이름이 든 문장을 더 많이 뽑아 학습용 파일을 만든다.

  python tools/ner_sample.py --src C:\\ksef_data\\extra_ner\\nikl2020.jsonl --n-ps 50000 --n-neg 50000 --out ...\\nikl_ps50.jsonl
  python tools/ner_sample.py --src ... --n-ps 50000 --n-neg 50000 --drop-surname 0.5 --out ...\\nikl_ps50_given.jsonl

왜: 무작위로 10만 문장을 뽑으면 사람 이름이 든 문장은 9% 뿐이다 (8,895문장). 말뭉치에는 이름이 든 문장이 10만 개 넘게 있으므로,
같은 학습 시간에 이름 예시를 5배 넘게 보여 줄 수 있다.
--drop-surname P: '성 + 이름 2글자'(예: 김민수) 꼴의 사람 이름에서 P 의 확률로 성을 뗀다 (민수). 채팅에서는 성 없이 부르는데
  웹 글에는 성을 붙인 이름이 대부분이라, 자연스러운 문장 속 '이름만' 예시를 만든다 (우리 카톡에서 가장 많이 놓치는 2글자 이름 대비).
같은 --seed 면 --drop-surname 을 주든 안 주든 같은 문장이 뽑힌다 (성을 떼는 것만 다름).
"""
import argparse
import json
import os
import random
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from pipeline.pii import KOREAN_SURNAMES  # noqa: E402

hangul = lambda s: all("가" <= c <= "힣" for c in s)


def drop_surnames(tokens, tags, rng, p):
    """-> (tokens, tags, 성을 뗀 이름 수). 한글 3글자이고 첫 글자가 흔한 성인 사람 이름만 대상."""
    out_t, out_g, n, i = [], [], 0, 0
    while i < len(tokens):
        if tags[i] == "B-PS":
            j = i + 1
            while j < len(tokens) and tags[j] == "I-PS":
                j += 1
            name = "".join(tokens[i:j])
            if j - i == 3 and hangul(name) and name[0] in KOREAN_SURNAMES and rng.random() < p:
                out_t += tokens[i + 1:j]
                out_g += ["B-PS", "I-PS"]
                n += 1
            else:
                out_t += tokens[i:j]
                out_g += tags[i:j]
            i = j
        else:
            out_t.append(tokens[i])
            out_g.append(tags[i])
            i += 1
    return out_t, out_g, n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--n-ps", type=int, default=50000, help="사람 이름이 든 문장 수")
    ap.add_argument("--n-neg", type=int, default=50000, help="사람 이름이 없는 문장 수")
    ap.add_argument("--drop-surname", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--kinds", default=None, help="make_nikl_test.py --kinds-out 으로 만든 줄별 출처 파일")
    ap.add_argument("--only-kind", default=None, help="이 출처의 문장만 뽑는다 (예: sns)")
    ap.add_argument("--exclude-texts", default="",
                    help="이 파일들(오리지널/test.jsonl 꼴의 {'text'} 줄 또는 tokens 줄)에 있는 문장은 뽑지 않는다, 쉼표로 (평가 세트)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    kinds = open(a.kinds, encoding="utf-8").read().split("\n") if a.kinds else None
    excl = set()
    for f in [x.strip() for x in a.exclude_texts.split(",") if x.strip()]:
        for l in open(f, encoding="utf-8"):
            if l.strip():
                r = json.loads(l)
                excl.add(r["text"] if "text" in r else "".join(r["tokens"]))
    ps, neg, n_ex = [], [], 0
    for k, line in enumerate(open(a.src, encoding="utf-8")):
        if not line.strip():
            continue
        if a.only_kind and (kinds is None or k >= len(kinds) or kinds[k] != a.only_kind):
            continue
        if excl and "".join(json.loads(line)["tokens"]) in excl:
            n_ex += 1
            continue
        (ps if '"B-PS"' in line else neg).append(k)
    if excl:
        print(f"평가 세트와 같은 문장 {n_ex}개를 뺐다")
    rng = random.Random(a.seed)
    pick = set(rng.sample(ps, min(a.n_ps, len(ps)))) | set(rng.sample(neg, min(a.n_neg, len(neg))))
    rng2 = random.Random(a.seed + 1)  # 성 떼기 전용: 문장 고르기에 영향을 주지 않는다
    n_out = n_ps = n_drop = n_names = 0
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as f:
        for k, line in enumerate(open(a.src, encoding="utf-8")):
            if k not in pick:
                continue
            r = json.loads(line)
            toks, tags = r["tokens"], r["ner_tags"]
            n_names += tags.count("B-PS")
            if a.drop_surname and "B-PS" in tags:
                toks, tags, d = drop_surnames(toks, tags, rng2, a.drop_surname)
                n_drop += d
            n_ps += "B-PS" in tags
            n_out += 1
            f.write(json.dumps({"tokens": toks, "ner_tags": tags}, ensure_ascii=False) + "\n")
    print(f"전체: 이름 든 문장 {len(ps)}, 이름 없는 문장 {len(neg)} -> 저장 {n_out}문장 (이름 든 문장 {n_ps}, 사람 이름 {n_names}개, "
          f"성을 뗀 이름 {n_drop}개) -> {a.out}")


if __name__ == "__main__":
    main()
