#!/usr/bin/env python3
"""놓친 이름과 헛잡음이 '어떤 종류의 이름'인지 말뭉치 표지로 가늠한다: 실제 사람 / 가상 인물 / 반려동물. 숫자만 출력 (이름·글은 내보내지 않음).

  python tools/kind_check.py --nikl-sub C:\\ksef_data\\extra_ner\\nikl2020_sub.jsonl --model ./ner_v16_distill ^
      --sets "공개대화=C:\\ksef_data\\ext_kakao|C:\\ksef_data\\ext_gold\\gold.json|all,..."

왜: 모델은 말뭉치의 기준대로 배웠다 (가상 인물 = 사람 이름, 반려동물 = 이름 아님). 사람이 단 정답의 기준이 이와 다르면,
그 차이가 그대로 '놓친 이름'(정답에는 있는 반려동물 이름)과 '헛잡음'(정답에는 없는 캐릭터 이름)이 된다. 모델을 고치기 전에 이것부터 센다.

세는 법
  말뭉치 표지  각 문자열이 말뭉치에서 사람(PS)·가상 인물(PC)·반려동물(PP)로 표지된 횟수 중 가장 많은 쪽 (합이 --min-count 미만이면 '말뭉치에 없음')
  줄의 낱말    그 줄에 반려동물 낱말(강아지·고양이·산책·사료 ...) / 작품 낱말(만화·게임·드라마 ...) / 연예·운동 낱말(배우·가수·선수 ...)이 있는지
칸: 정답 전체 / 맞힘 / 놓침 / 헛잡음. 모델 설정은 최종 설정과 같다 (끝말 정리 A, 공백 든 이름 묶기, 채팅 필터).
"""
import argparse
import json
import os
import re
import sys
from collections import Counter

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from combo_search import load_set  # noqa: E402
from distill_data import entities  # noqa: E402
from eval_gold import strip  # noqa: E402
from pipeline.name_filter import is_not_name  # noqa: E402
from pipeline.recall import trim_suffix  # noqa: E402

KIND = {"PS": "사람", "PER": "사람", "PC": "가상 인물", "PP": "반려동물"}
WORDS = {"반려동물 낱말": re.compile("강아지|댕댕|멍멍|고양이|냥이|야옹|산책|사료|간식|집사|애견|반려|목욕|털|꼬리|짖"),
         "작품 낱말": re.compile("만화|애니|게임|캐릭터|드라마|영화|웹툰|소설|주인공|시즌|회차|에피"),
         "연예·운동 낱말": re.compile("배우|가수|아이돌|선수|감독|유튜버|연예인|팬|콘서트|컴백|앨범|노래|무대|경기|방송|예능")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nikl-sub", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--sets", required=True)
    ap.add_argument("--min-count", type=int, default=2)
    ap.add_argument("--device", default=None)
    a = ap.parse_args()

    lex = {}
    n_ent = Counter()
    for line in open(a.nikl_sub, encoding="utf-8"):
        if '"B-P' not in line:
            continue
        r = json.loads(line)
        t, en = entities(r["tokens"], r["ner_tags"])
        for s, e, k in en:
            if k in KIND:
                w = "".join(t[s:e].split())
                lex.setdefault(w, Counter())[KIND[k]] += 1
                n_ent[KIND[k]] += 1
    print(json.dumps({"말뭉치 개체 수": dict(n_ent), "서로 다른 문자열": len(lex)}, ensure_ascii=False), flush=True)

    def kind_of(w):
        c = lex.get("".join(w.split()))
        if not c or sum(c.values()) < a.min_count:
            return "말뭉치에 없음"
        return c.most_common(1)[0][0]

    import torch
    import pipeline.ner as N
    from pipeline.ner import HFTagger, split_spec
    N.JOIN_SPACE = True
    device = a.device or ("cuda" if torch.cuda.is_available() else "cpu")
    path, person = split_spec(a.model)
    tg = HFTagger({"person_labels": person, "max_len": 256}, device)
    tg.load(path)
    rows = ["사람", "가상 인물", "반려동물", "말뭉치에 없음"] + list(WORDS)
    for spec in a.sets.split(","):
        name, L, G = load_set(spec)
        P = []
        for t, sp in zip(L, tg.predict(L)):
            sp = [z for z in (strip(t, s, e) for s, e in sp) if z]
            sp = trim_suffix(t, sp, "A")
            P.append([(s, e) for s, e in sp if not is_not_name(t[s:e])])
        cnt = {c: Counter() for c in ("정답 전체", "맞힘", "놓침", "헛잡음")}
        for t, g, p in zip(L, G, P):
            g, p = set(map(tuple, g)), set(map(tuple, p))
            ctx = [k for k, rx in WORDS.items() if rx.search(t)]
            for col, spans in (("정답 전체", g), ("맞힘", g & p), ("놓침", g - p), ("헛잡음", p - g)):
                for s, e in spans:
                    cnt[col]["전체"] += 1
                    cnt[col][kind_of(t[s:e])] += 1
                    for k in ctx:
                        cnt[col][k] += 1
        print(f"\n===== {name}: 줄 {len(L)}개 =====")
        print(f"  {'종류':<18}" + "".join(f"{c:>10}" for c in cnt))
        for k in ["전체"] + rows:
            if k == "반려동물 낱말":
                print("  -- 그 줄에 든 낱말 (한 이름이 여러 줄에 들 수 있음) --")
            print(f"  {k:<18}" + "".join(f"{cnt[c][k]:>10}" for c in cnt))


if __name__ == "__main__":
    main()
