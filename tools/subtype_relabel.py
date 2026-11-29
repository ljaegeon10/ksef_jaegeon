#!/usr/bin/env python3
"""학습 문장의 사람 이름 표지를 세부 종류로 나눈다: 실제 사람(PS) / 가상 인물(PC) / 반려동물(PP). 숫자만 출력.

  python tools/subtype_relabel.py --base C:\\ksef_data\\extra_ner\\distill_v16.jsonl --nikl-sub C:\\ksef_data\\extra_ner\\nikl2020_sub.jsonl ^
      --exclude-texts <평가 세트들> --out C:\\ksef_data\\extra_ner\\distill_v18.jsonl

왜: 지금까지는 말뭉치의 가상 인물(만화·게임 캐릭터)을 사람 이름과 같은 PS 로, 반려동물 이름을 '이름 아님'으로 가르쳤다.
그래서 모델은 캐릭터 이름은 사람 이름으로 잡고(개인정보가 아닌데 가림), 반려동물 이름은 확신을 갖고 지나친다(대화에서는 이름처럼 불림).
세 종류를 따로 배우게 하면 모델 하나로 '어디까지 이름으로 볼지'를 쓸 때 고를 수 있다 (예: 실제 사람만 / 반려동물 포함).

방법 (--base 의 문장 집합과 다른 표지는 그대로 둔다)
  1. --nikl-sub (ner_import.py --subtypes 출력)에서 PC·PP 가 든 문장을 글자 그대로 찾아 둔다.
  2. --base 문장이 거기 있으면: PC 와 겹치는 PS 는 PC 로 바꾸고, 겹치는 표지가 없는 PC·PP 는 더한다. PP 와 겹치는 PS 는 PP 로 바꾼다.
  3. --add-extra N: --base 에 없는 PC·PP 문장을 말뭉치 표지 그대로 N 개까지 더한다 (평가 문장 제외). 반려동물 문장은 드물어서 모두 쓴다.
"""
import argparse
import json
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from distill_data import entities, to_bio  # noqa: E402

SUB = ("PC", "PP")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--nikl-sub", required=True)
    ap.add_argument("--exclude-texts", default="")
    ap.add_argument("--add-extra", type=int, default=40000)
    ap.add_argument("--seed", type=int, default=18)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    excl = set()
    for p in [x for x in a.exclude_texts.split(",") if x.strip()]:
        for line in open(p, encoding="utf-8"):
            if line.strip():
                r = json.loads(line)
                excl.add((r["text"] if "text" in r else "".join(r["tokens"])).strip())

    idx = {}  # 글 -> (PC·PP 개체들, 원래 줄)
    n_ent = {"PC": 0, "PP": 0}
    for line in open(a.nikl_sub, encoding="utf-8"):
        if '-PC"' not in line and '-PP"' not in line:
            continue
        r = json.loads(line)
        t, en = entities(r["tokens"], r["ner_tags"])
        sub = [(s, e, k) for s, e, k in en if k in SUB]
        if sub and t not in idx:
            idx[t] = (sub, line)
            for _, _, k in sub:
                n_ent[k] += 1
    print(json.dumps({"말뭉치에서 가상 인물·반려동물이 든 문장": len(idx), "가상 인물 개체": n_ent["PC"], "반려동물 개체": n_ent["PP"]}, ensure_ascii=False), flush=True)

    st = {"문장": 0, "세부 종류가 든 문장": 0, "PS->PC 로 바꿈": 0, "PC 더함": 0, "PS->PP 로 바꿈": 0, "PP 더함": 0, "다른 표지와 겹쳐 넘김": 0}
    used = set()
    with open(a.out, "w", encoding="utf-8") as f:
        for line in open(a.base, encoding="utf-8"):
            if not line.strip():
                continue
            st["문장"] += 1
            r = json.loads(line)
            t = "".join(r["tokens"])
            if t not in idx:
                f.write(line if line.endswith("\n") else line + "\n")
                continue
            used.add(t)
            st["세부 종류가 든 문장"] += 1
            _, en = entities(r["tokens"], r["ner_tags"])
            en = [list(x) for x in en]
            for s, e, k in idx[t][0]:
                hit = [x for x in en if x[0] < e and s < x[1]]
                if not hit:
                    en.append([s, e, k])
                    st[f"{k} 더함"] += 1
                elif all(x[2] in ("PS", "PER") + SUB for x in hit):
                    for x in hit:
                        if x[2] != k:
                            x[2] = k
                            st[f"PS->{k} 로 바꿈"] += 1
                else:
                    st["다른 표지와 겹쳐 넘김"] += 1
            toks, tags = to_bio(t, [tuple(x) for x in en])
            f.write(json.dumps({"tokens": toks, "ner_tags": tags}, ensure_ascii=False) + "\n")
        rest = [t for t in idx if t not in used and t.strip() not in excl]
        pets = [t for t in rest if any(k == "PP" for _, _, k in idx[t][0])]
        others = [t for t in rest if t not in set(pets)]
        random.Random(a.seed).shuffle(others)
        extra = pets + others[:max(0, a.add_extra - len(pets))]
        for t in extra:
            line = idx[t][1]
            f.write(line if line.endswith("\n") else line + "\n")
    st["말뭉치 표지 그대로 더한 문장"] = len(extra)
    st["  그중 반려동물 문장"] = len(pets)
    st["평가 문장이라 뺀 문장"] = sum(1 for t in idx if t not in used and t.strip() in excl)
    print(json.dumps(st, ensure_ascii=False, indent=1))
    print(f"저장: {a.out}  (말뭉치에서 나온 파일이므로 공유 금지)")


if __name__ == "__main__":
    main()
