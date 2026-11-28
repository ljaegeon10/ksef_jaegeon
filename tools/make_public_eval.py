#!/usr/bin/env python3
"""공개된 '정돈된 글' 평가 자료를 eval_gold.py 가 읽는 형식으로 만든다 (우리 카톡과 무관, 누구나 받을 수 있는 자료).

  python tools/make_public_eval.py --out C:\\ksef_data\\public_eval

만드는 세트 (<out>/<이름>/오리지널/test.jsonl + <out>/<이름>/gold.json, 사람 이름 구간만 정답)
  klue     KLUE-NER 검증 5,000문장 (뉴스·위키 문장). 정답: PS. CC-BY-SA 4.0.
           우리 모델은 에폭을 고를 때 이 세트의 인명 F1 을 봤으므로 우리 쪽에 조금 유리하다.
  schift   schift-io/korean-pii-benchmark-v3, 473건 (판결문·기사·행정 문서·의료·보험·녹취록 + 이름이 없어야 하는 예시). 정답: private_person. CC-BY-SA 4.0.
  townboy  townboy/korean-pii-dataset 의 test 995건 (안내문·설문·업무 메신저 꼴의 합성 문서). 정답: NAME. CC BY 4.0.
세 자료 모두 우리 모델의 학습에 쓰지 않았다 (klue 는 검증 부분만 사용).
"""
import argparse
import hashlib
import json
import os


def line_hash(t):
    return hashlib.sha1(t.encode("utf-8")).hexdigest()[:10]


def save(out, name, items):
    """items: [(text, [(s, e), ...])]"""
    d = os.path.join(out, name)
    os.makedirs(os.path.join(d, "오리지널"), exist_ok=True)
    with open(os.path.join(d, "오리지널", "test.jsonl"), "w", encoding="utf-8") as f:
        for t, _ in items:
            f.write(json.dumps({"text": t}, ensure_ascii=False) + "\n")
    gold = {"seed": 0, "source": name,
            "lines": [{"i": i, "h": line_hash(t), "split": "dev", "done": True, "spans": [list(s) for s in sp]}
                      for i, (t, sp) in enumerate(items)]}
    json.dump(gold, open(os.path.join(d, "gold.json"), "w", encoding="utf-8"), ensure_ascii=False)
    print(f"{name}: {len(items)}건, 사람 이름 {sum(len(sp) for _, sp in items)}개 -> {d}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--only", default="klue,schift,townboy")
    a = ap.parse_args()
    from datasets import load_dataset
    want = a.only.split(",")
    if "klue" in want:
        ds = load_dataset("klue/klue", "ner", split="validation")
        names = ds.features["ner_tags"].feature.names
        items = []
        for ex in ds:
            toks, tags = ex["tokens"], [names[i] for i in ex["ner_tags"]]
            spans, cur = [], None
            for k, tg in enumerate(tags):
                if tg == "B-PS":
                    if cur is not None:
                        spans.append((cur, k))
                    cur = k
                elif tg != "I-PS" and cur is not None:
                    spans.append((cur, k))
                    cur = None
            if cur is not None:
                spans.append((cur, len(toks)))
            items.append(("".join(toks), spans))
        save(a.out, "klue", items)
    if "schift" in want:
        ds = load_dataset("schift-io/korean-pii-benchmark-v3", split="train")
        save(a.out, "schift", [(r["text"], sorted((int(s), int(e)) for s, e, lab in r["spans"] if lab == "private_person")) for r in ds])
    if "townboy" in want:
        ds = load_dataset("townboy/korean-pii-dataset", "raw", split="test")
        save(a.out, "townboy", [(r["source_text"], sorted((m["start"], m["end"]) for m in r["privacy_mask"] if m["label"] == "NAME")) for r in ds])


if __name__ == "__main__":
    main()
