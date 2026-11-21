#!/usr/bin/env python3
"""탐지기가 놓친 이름 찾기: 학습(train) 줄 중 '놓친 이름'이 있을 만한 줄을 모아 사람이 이름을 표시한다.

  python tools/missed_label.py --src C:\\ksef_data\\ksef_clean --abc C:\\ksef_data\\ksef_v7 \\
      --names C:\\ksef_data\\names\\names_v3.json --ner ./ner_v2_chat,./ner_v5_mix2 --out C:\\ksef_data\\gold_train

왜: 추출 공격은 탐지된 개인정보 위치에서만 시험하므로, 탐지가 놓친 이름이 B·C 데이터에 실명으로 남아 유출되는지는 재지 못했다.
놓친 이름은 정의상 아무도 모르므로, 놓쳤을 가능성이 큰 줄을 골라 사람이 정답을 단다.

뽑는 줄 (이유는 화면에 '힌트'로 표시)
  1. NER 약한 신호: 두 NER 의 평균 인명 확률이 --low 이상인데 최종 데이터에서 지워지지 않은 자리가 있는 줄
  2. 애매 단어: 사전의 '애매' 단어가 나오는데 지워지지 않은 줄 (최종 설정이 이름이 아니라고 본 자리)
  3. 무작위: 나머지 줄에서 --n-random 줄 (NER 이 전혀 못 본 이름이 얼마나 되는지 추정)
화면에는 최종 데이터에서 이미 지운 이름이 초록으로 칠해져 있다. 놓친 이름만 드래그해서 추가하면 된다.
저장한 gold_train.json 을 run_all.py --missed-gold 로 넘기면, '정답 이름 - 탐지된 이름' 자리가 '놓친 이름' 공격 지점이 된다.
gold_train.json 에는 줄 번호·위치·해시만 들어가고 원문은 없다. html 에는 원문이 있으니 PC 에서만 볼 것.
"""
import argparse
import json
import os
import random
import re
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gold_label import line_hash  # noqa: E402
from kakao_convert import align  # noqa: E402
from make_abc import find_dir, read  # noqa: E402


def overlaps(s, e, spans):
    return any(s < y and x < e for x, y in spans)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="정리된 원본 (오리지널 폴더가 있는 곳, 예: ksef_clean)")
    ap.add_argument("--abc", required=True, help="실험에 쓴 make_abc 출력 (예: ksef_v7) - 이미 지운 이름")
    ap.add_argument("--names", required=True, help="최종 이름 사전 (애매 단어 목록용)")
    ap.add_argument("--ner", required=True, help="두 NER 모델, 쉼표로 (확률 평균으로 약한 신호를 찾음)")
    ap.add_argument("--low", type=float, default=0.2, help="약한 신호 기준: 평균 인명 확률이 이 이상이면 후보")
    ap.add_argument("--n-random", type=int, default=150, help="후보가 아닌 줄에서 무작위로 뽑을 줄 수")
    ap.add_argument("--max-cand", type=int, default=400, help="후보 줄 최대 수 (넘으면 무작위로 줄임)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default=None)
    a = ap.parse_args()

    A = read(os.path.join(find_dir(a.src, "오리지널"), "train.jsonl"))
    A2 = read(os.path.join(find_dir(a.abc, "오리지널"), "train.jsonl"))
    B = read(os.path.join(find_dir(a.abc, "제거"), "train.jsonl"))
    if A != A2:
        raise SystemExit("--src 와 --abc 의 오리지널 train 이 다릅니다. 같은 정리본으로 만든 결과를 주세요.")
    det = []
    for x, y in zip(A, B):
        sp = align(x, y) or []
        det.append([(s, e) for s, e, lab in sp if lab == "PER"])

    import torch
    from pipeline.ner import AvgTagger, HFTagger
    device = a.device or ("cuda" if torch.cuda.is_available() else "cpu")
    taggers = []
    for p in a.ner.split(","):
        t = HFTagger({"person_labels": ["PS", "PER"], "max_len": 256}, device)
        t.load(p.strip())
        taggers.append(t)
    weak = AvgTagger(taggers, a.low).predict(A)

    amb = sorted({w for w in json.load(open(a.names, encoding="utf-8")).get("ambiguous", []) if len(w) >= 2}, key=len, reverse=True)
    amb_rx = re.compile("|".join(map(re.escape, amb))) if amb else None

    reason = {}
    for i, t in enumerate(A):
        hints = []
        for s, e in weak[i]:
            if not overlaps(s, e, det[i]) and t[s:e].strip():
                hints.append(t[s:e].strip())
        if amb_rx:
            for m in amb_rx.finditer(t):
                if not overlaps(m.start(), m.end(), det[i]):
                    hints.append(m.group())
        if hints:
            reason[i] = sorted(set(hints))
    rng = random.Random(a.seed)
    cand = sorted(reason)
    n_cand_all = len(cand)
    if len(cand) > a.max_cand:
        cand = sorted(rng.sample(cand, a.max_cand))
    others = [i for i, t in enumerate(A) if i not in reason and len(t.strip()) >= 2]
    rand = sorted(rng.sample(others, min(a.n_random, len(others))))

    rows = [{"i": i, "h": line_hash(A[i]), "text": A[i], "pre": [list(x) for x in det[i]], "split": "train",
             "group": "cand", "hint": "놓쳤을 수 있는 말: " + ", ".join(reason[i])} for i in cand]
    rows += [{"i": i, "h": line_hash(A[i]), "text": A[i], "pre": [list(x) for x in det[i]], "split": "train",
              "group": "random", "hint": ""} for i in rand]
    rng.shuffle(rows)
    os.makedirs(a.out, exist_ok=True)
    tpl = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "gold_label_template.html"), encoding="utf-8").read()
    data = {"seed": a.seed, "mode": "train", "filename": "gold_train.json", "rows": rows,
            "meta": {"candidate_lines_total": n_cand_all, "candidate_lines": len(cand), "random_lines": len(rand),
                     "random_pool": len(others), "low": a.low}}
    out = os.path.join(a.out, "missed_label.html")
    open(out, "w", encoding="utf-8").write(tpl.replace("/*__DATA__*/null", json.dumps(data, ensure_ascii=False).replace("</", "<\\/")))
    print(f"후보 줄 {len(cand)}개 (전체 후보 {n_cand_all}), 무작위 줄 {len(rand)}개 (뽑은 범위 {len(others)}줄)")
    print(f"저장: {out}  <- 놓친 이름만 추가하고 '저장' (gold_train.json). 이 폴더는 어디에도 올리지 말 것")


if __name__ == "__main__":
    main()
