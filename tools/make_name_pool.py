#!/usr/bin/env python3
"""국립국어원 말뭉치의 사람 이름(PS) 표지에서 외국 이름·영문 이름·예명(아이돌 등)·유명인 이름 목록을 만든다 (숫자만 출력).

  python tools/make_name_pool.py --nikl C:\\ksef_data\\extra_ner\\nikl2020.jsonl --exclude-texts <평가 세트들> --out C:\\ksef_data\\names\\name_pool.json

왜: 채팅 학습 문장(chat_real)에 넣는 이름은 한국 이름 + 외국 이름 58개뿐이라, 새 공개 대화에서 외국 이름·아이돌 예명·영문 이름을 많이 놓쳤다.
말뭉치(SNS 가 절반 이상)에는 이런 이름이 사람 이름으로 표지돼 있으므로, 거기서 목록을 모아 채팅 문장에 넣어 배우게 한다.

나누는 법 (이름 글자에서 공백을 뺀 꼴로)
  영문     로마자가 든 이름 (RM, Jennie)
  띄어쓴   한글이고 공백으로 나뉜 두 부분 이상 (테일러 스위프트)
  한국식   성 + 이름 음절 2개 (3글자) 또는 이름 음절 2개 (2글자): 실제 이름에 흔한 음절로만 된 것
  외국·예명 그 밖의 한글 이름 (뷔, 슈가, 카리나, 마이클)
  유명인   한국식이면서 말뭉치에 이름으로 아주 많이 나온 것 (--celeb-count 이상): 대부분 연예인·선수·정치인
흔한 낱말과 겹치는 이름(윈터, 하늘)은 말뭉치에서 이름으로 표지된 비율이 낮으므로 --min-ratio 로 거른다.
평가 세트 문장은 세지 않는다. 말뭉치에서 나온 목록이므로 PC 밖으로 내보내지 않는다.
"""
import argparse
import json
import os
import re
import sys
from collections import Counter

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from pipeline.pii import KOREAN_SURNAMES, NATURAL_SYLLABLES  # noqa: E402

NS = set(NATURAL_SYLLABLES)


def kind(name):
    core = "".join(name.split())
    if re.search(r"[A-Za-z]", core):
        return "영문"
    if not re.fullmatch(r"[가-힣 ]+", name):
        return None
    if len(name.split()) >= 2:
        return "띄어쓴"
    if (len(core) == 3 and core[0] in KOREAN_SURNAMES and all(c in NS for c in core[1:])) or (len(core) == 2 and all(c in NS for c in core)):
        return "한국식"
    return "외국·예명"


def spans(tokens, tags):
    out, cur = [], None
    for i, g in enumerate(tags):
        if g == "B-PS":
            if cur:
                out.append(cur)
            cur = [i, i + 1]
        elif g == "I-PS" and cur:
            cur[1] = i + 1
        elif cur and tokens[i].isspace() and i + 1 < len(tags) and tags[i + 1] == "I-PS":
            continue  # 이름 안의 공백 (테일러 스위프트): 공백에 O 가 붙어 있어도 이어서 하나의 이름으로
        else:
            if cur:
                out.append(cur)
            cur = None
    if cur:
        out.append(cur)
    return ["".join(tokens[s:e]).strip() for s, e in out]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nikl", required=True)
    ap.add_argument("--exclude-texts", default="")
    ap.add_argument("--min-count", type=int, default=3, help="이름으로 표지된 횟수가 이 이상")
    ap.add_argument("--min-ratio", type=float, default=0.5, help="문장에 나온 횟수 중 이름으로 표지된 비율이 이 이상 (흔한 낱말 거르기)")
    ap.add_argument("--celeb-count", type=int, default=30)
    ap.add_argument("--max-len", type=int, default=12)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    excl = set()
    for p in [x for x in a.exclude_texts.split(",") if x.strip()]:
        for line in open(p, encoding="utf-8"):
            if line.strip():
                r = json.loads(line)
                excl.add((r["text"] if "text" in r else "".join(r["tokens"])).strip())
    texts, ps = [], Counter()
    n_skip = 0
    for line in open(a.nikl, encoding="utf-8"):
        if not line.strip():
            continue
        r = json.loads(line)
        t = "".join(r["tokens"])
        if t.strip() in excl:
            n_skip += 1
            continue
        texts.append(t)
        for nm in spans(r["tokens"], r["ner_tags"]):
            if 1 <= len(nm) <= a.max_len:
                ps[nm] += 1
    cand = {nm: c for nm, c in ps.items() if c >= a.min_count and kind(nm)}
    # 이름으로 표지된 비율: 어절(띄어쓰기 단위)의 앞부분이 그 이름인 횟수 대비. 이름 뒤에 조사가 붙어도 센다 ('지민이가' -> 지민).
    occ = Counter()
    cset = set(cand)
    for t in texts:
        w = t.split()
        seen = set()
        for i, x in enumerate(w):
            for L in range(1, min(len(x), a.max_len) + 1):
                if x[:L] in cset:
                    seen.add(x[:L])
            if i + 1 < len(w):
                y = w[i + 1]
                for L in range(1, min(len(y), a.max_len) + 1):
                    z = x + " " + y[:L]
                    if z in cset:
                        seen.add(z)
        for nm in seen:
            occ[nm] += 1
    pool = {"영문": [], "띄어쓴": [], "외국·예명": [], "유명인": []}
    drop = Counter()
    for nm, c in sorted(cand.items(), key=lambda x: -x[1]):
        k = kind(nm)
        ratio = min(1.0, c / max(1, occ[nm]))
        if ratio < a.min_ratio:
            drop[k] += 1
            continue
        if k == "한국식":
            if c >= a.celeb_count:
                pool["유명인"].append(nm)
        else:
            pool[k].append(nm)
    info = {"말뭉치 문장": len(texts), "평가 문장이라 뺀 문장": n_skip, "이름 표지 종류": len(ps),
            "후보 (횟수 조건)": len(cand), "흔한 낱말이라 뺀 수": dict(drop), "목록 크기": {k: len(v) for k, v in pool.items()}}
    json.dump({"pool": pool, "info": info}, open(a.out, "w", encoding="utf-8"), ensure_ascii=False)
    print(json.dumps(info, ensure_ascii=False, indent=1))
    print(f"저장: {a.out}  (말뭉치에서 나온 목록이므로 공유 금지)")


if __name__ == "__main__":
    main()
