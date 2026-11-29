#!/usr/bin/env python3
"""헛잡음(찾았는데 정답이 아닌 것)이 어떤 말인지 말뭉치 빈도로 나눠 센다. 맞힌 이름·놓친 이름도 같은 기준으로 센다. 숫자만 출력.

  python tools/fp_kinds.py --model ./ner_v16_distill --nikl C:\\ksef_data\\extra_ner\\nikl2020.jsonl --dataset didi0di/Kakao_ChatData ^
      --sets "공개대화=src|gold.json|all,..."

왜: 최종 설정의 정밀도를 깎는 헛잡음이 무엇인지 모르면, '이름이 아닌 말' 사전(준말·신조어 등)을 만들어야 할지,
정답에서 빠진 이름을 다시 봐야 할지 정할 수 없다. 이름·문장은 내보내지 않고 종류별 개수만 센다.

종류 (말뭉치 = 국립국어원 개체명 말뭉치, 공개 채팅 = 공개 대화 원문 전체. 평가 세트의 줄은 세지 않음. 위에서부터 먼저 맞는 것 하나)
  자음·영문       한글 자음/모음만, 또는 로마자가 든 말
  말뭉치 사람이름  말뭉치에서 사람 이름으로 2번 이상 표시된 말 (정답에서 빠진 이름일 수 있음)
  일반 낱말        말뭉치에서 낱말 처음에 --common 번 이상 나왔고, 그중 사람 이름 표시가 10% 미만
  채팅 낱말        말뭉치에는 --common 번 미만이지만 공개 채팅에서 --chat 번 이상 (준말·신조어 후보)
  드문 말          둘 다 드묾 (오타, 드문 이름, 별명 등)
열: 정답 전체(맞힘+놓침) / 맞힘 / 놓침 / 헛잡음.  '헛잡음이 많은 종류'에 '맞힌 이름'이 적어야, 그 종류를 거르는 사전이 정밀도를 올린다.
설정은 최종 설정과 같다: 모델 + 끝말 정리 A + 공백 든 이름 묶기 + 채팅 필터 + 대화 안 전파(3, 0.5).
"""
import argparse
import json
import os
import re
import sys
from collections import Counter

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from boost_lab import load  # noqa: E402
from eval_gold import strip  # noqa: E402
from make_name_pool import spans as ps_spans  # noqa: E402
from pipeline.name_filter import is_not_name  # noqa: E402
from pipeline.recall import apply_name_list, auto_name_list, trim_suffix  # noqa: E402

KINDS = ["자음·영문", "말뭉치 사람이름", "일반 낱말", "채팅 낱말", "드문 말"]


def count_prefix(texts, cset, max_len=8):
    """어절의 앞부분이 cset 의 말인 횟수 (이름 뒤에 조사가 붙어도 셈)."""
    occ = Counter()
    for t in texts:
        for x in t.split():
            for L in range(1, min(len(x), max_len) + 1):
                if x[:L] in cset:
                    occ[x[:L]] += 1
    return occ


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--nikl", required=True)
    ap.add_argument("--dataset", default=None, help="공개 채팅 (허깅페이스 데이터셋, req/res 열)")
    ap.add_argument("--sets", required=True)
    ap.add_argument("--common", type=int, default=20)
    ap.add_argument("--chat", type=int, default=10)
    ap.add_argument("--no-prop", action="store_true")
    ap.add_argument("--device", default=None)
    a = ap.parse_args()

    import torch
    import pipeline.ner as N
    from pipeline.ner import HFTagger, split_spec
    N.JOIN_SPACE = True
    device = a.device or ("cuda" if torch.cuda.is_available() else "cpu")
    path, person = split_spec(a.model)
    tg = HFTagger({"person_labels": person, "max_len": 256}, device)
    tg.load(path)

    def post(t, sp):
        sp = [z for z in (strip(t, s, e) for s, e in sp) if z]
        sp = trim_suffix(t, sp, "A")
        return [(s, e) for s, e in sp if not is_not_name(t[s:e])]

    def predict(L):
        with torch.inference_mode():
            return [post(t, sp) for t, sp in zip(L, tg.predict(L))]

    sets, eval_lines, words = [], set(), set()
    for spec in a.sets.split(","):
        name, L, G, allL, _ = load(spec)
        P = predict(L)
        if not a.no_prop:  # 대화 안 전파: 그 세트의 원문 전체에서 목록을 만든다 (최종 설정과 같음)
            names = auto_name_list(allL, predict(allL), 3, 0.5)
            P = apply_name_list(L, P, names)[0]
        sets.append((name, L, G, P))
        eval_lines |= {t.strip() for t in L}
        for t, g, p in zip(L, G, P):
            for s, e in set(map(tuple, g)) | set(map(tuple, p)):
                words.add("".join(t[s:e].split()))
    print(f"세트 {len(sets)}개, 따져 볼 서로 다른 말 {len(words)}개", flush=True)

    ps, texts = Counter(), []
    for line in open(a.nikl, encoding="utf-8"):
        if not line.strip():
            continue
        r = json.loads(line)
        t = "".join(r["tokens"])
        if t.strip() in eval_lines:
            continue
        texts.append(t)
        if '"B-PS"' in line:
            for nm in ps_spans(r["tokens"], r["ner_tags"]):
                w = "".join(nm.split())
                if w in words:
                    ps[w] += 1
    occ = count_prefix(texts, words)
    del texts
    chat = Counter()
    if a.dataset:
        from datasets import load_dataset
        ds = load_dataset(a.dataset, split="train")
        cols = ds.column_names
        pair = [c for c in ("req", "Q", "question", "input") if c in cols][:1] + [c for c in ("res", "A", "answer", "output") if c in cols][:1]
        ct = []
        for r in ds:
            for c in pair:
                t = (r[c] or "").replace("\n", " ").strip()
                if t and t not in eval_lines:
                    ct.append(t)
        chat = count_prefix(ct, words)
        print(f"공개 채팅 {len(ct)}줄", flush=True)

    def kind(w):
        if not w or re.search(r"[A-Za-z]", w) or all("ㄱ" <= c <= "ㅣ" for c in w):
            return "자음·영문"
        if ps[w] >= 2:
            return "말뭉치 사람이름"
        if occ[w] >= a.common and ps[w] < 0.1 * occ[w]:
            return "일반 낱말"
        if occ[w] < a.common and chat[w] >= a.chat:
            return "채팅 낱말"
        if occ[w] < a.common and chat[w] < a.chat:
            return "드문 말"
        return "말뭉치 사람이름"  # 자주 나오고 이름 표시도 10% 이상: 이름 겸용 낱말

    for name, L, G, P in sets:
        cnt = {c: Counter() for c in ("정답 전체", "맞힘", "놓침", "헛잡음")}
        lens = {c: Counter() for c in ("헛잡음",)}
        for t, g, p in zip(L, G, P):
            g, p = set(map(tuple, g)), set(map(tuple, p))
            for col, sp in (("정답 전체", g), ("맞힘", g & p), ("놓침", g - p), ("헛잡음", p - g)):
                for s, e in sp:
                    k = kind("".join(t[s:e].split()))
                    cnt[col]["전체"] += 1
                    cnt[col][k] += 1
                    if col == "헛잡음":
                        n = len("".join(t[s:e].split()))
                        lens[col][f"{k} {min(n, 4)}{'+' if n >= 4 else ''}글자"] += 1
        print(f"\n===== {name}: 줄 {len(L)}개 =====")
        print(f"  {'종류':<16}" + "".join(f"{c:>10}" for c in cnt))
        for k in ["전체"] + KINDS:
            print(f"  {k:<16}" + "".join(f"{cnt[c][k]:>10}" for c in cnt))
        top = ", ".join(f"{k} {v}" for k, v in lens["헛잡음"].most_common(6))
        print(f"  헛잡음 많은 꼴: {top}")


if __name__ == "__main__":
    main()
