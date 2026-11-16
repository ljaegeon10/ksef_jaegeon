#!/usr/bin/env python3
"""공개 대화 데이터(Hugging Face)를 우리 형식(오리지널/{train,test}.jsonl, 줄마다 {"text": ...})으로 바꾼다.

  python tools/hf_chat_import.py --dataset didi0di/Kakao_ChatData --out C:\\ksef_data\\ext_kakao

다른 대화방에서도 이름 탐지가 통하는지 보는 '새 데이터' 용이다. 질문(req)과 답(res)을 차례로 한 줄씩 넣는다.
이 데이터는 출처·라이선스가 표시돼 있지 않다. PC 안에서 평가에만 쓰고, 어디에도 다시 올리지 말 것.
<out>/names_empty.json 도 만든다: 새 대화방에는 우리 이름 사전이 맞지 않으므로 빈 사전으로 파이프라인을 돌린다.
"""
import argparse
import json
import os
import random


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="didi0di/Kakao_ChatData")
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-pairs", type=int, default=10000, help="쓸 대화 쌍 수 (전체를 쓰면 NER 처리가 오래 걸림)")
    ap.add_argument("--test-ratio", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    from datasets import load_dataset
    ds = load_dataset(a.dataset, split="train")
    cols = ds.column_names
    pair = [c for c in ("req", "Q", "question", "input") if c in cols][:1] + [c for c in ("res", "A", "answer", "output") if c in cols][:1]
    if len(pair) != 2:
        raise SystemExit(f"질문/답 열을 찾지 못했습니다. 열 이름: {cols}")
    idx = list(range(len(ds)))
    random.Random(a.seed).shuffle(idx)
    idx = idx[:a.max_pairs]
    n_test = int(len(idx) * a.test_ratio)
    parts = {"test": idx[:n_test], "train": idx[n_test:]}
    os.makedirs(os.path.join(a.out, "오리지널"), exist_ok=True)
    for split, ids in parts.items():
        n = 0
        with open(os.path.join(a.out, "오리지널", f"{split}.jsonl"), "w", encoding="utf-8") as f:
            for i in sorted(ids):
                for c in pair:
                    t = (ds[i][c] or "").replace("\n", " ").strip()
                    if t:
                        f.write(json.dumps({"text": t}, ensure_ascii=False) + "\n")
                        n += 1
        print(f"{split}: 대화 쌍 {len(ids)}개 -> {n}줄")
    json.dump({"names": [], "ambiguous": [], "not_names": []}, open(os.path.join(a.out, "names_empty.json"), "w"))
    json.dump({"dataset": a.dataset, "columns": pair, "pairs": len(idx), "seed": a.seed},
              open(os.path.join(a.out, "import_info.json"), "w"), ensure_ascii=False, indent=1)
    print(f"완료: {a.out} (출처·라이선스 미표시 데이터, PC 밖으로 내보내지 말 것)")


if __name__ == "__main__":
    main()
