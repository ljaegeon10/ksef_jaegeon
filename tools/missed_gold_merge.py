#!/usr/bin/env python3
"""놓친 이름 추출 실험용 정답 합치기 (숫자만 출력, 이름·글은 내보내지 않음).

  python tools/missed_gold_merge.py --src C:\\ksef_data\\ksef_m8 --golds C:\\ksef_data\\gold3\\gold.json,... --out C:\\ksef_data\\gold_missed\\gold_train.json

학습 구간(train)에서 뽑아 사람이 이름 위치를 확인한 정답 줄을 모아, run_all.py --missed-gold 가 읽는 꼴로 한 파일에 쓴다.
- train 줄만 쓴다 (정답 파일의 meta.from_split 이 train 이거나, 줄마다 split 이 train 인 것).
- 줄의 해시가 --src 의 오리지널 train 과 맞는 것만 쓴다 (맞지 않으면 그 파일을 건너뛰고 수만 알린다).
- 같은 줄이 여러 파일에 있으면 처음 것을 쓴다.
출력에는 줄 번호·해시·위치만 들어가고 원문은 없다.
"""
import argparse
import hashlib
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from make_abc import find_dir, read  # noqa: E402


def h(t):
    return hashlib.sha1(t.encode("utf-8")).hexdigest()[:10]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="비식별화 데이터 폴더 (오리지널/제거/치환이 든 곳, 예: ksef_m8)")
    ap.add_argument("--golds", required=True, help="정답 파일들, 쉼표로")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    train = read(os.path.join(find_dir(a.src, "오리지널"), "train.jsonl"))
    rows, seen = [], set()
    for path in [x for x in a.golds.split(",") if x]:
        if not os.path.exists(path):
            print(f"{path}: 없음, 건너뜀")
            continue
        g = json.load(open(path, encoding="utf-8"))
        fs = (g.get("meta") or {}).get("from_split")
        cand = [r for r in g["lines"] if r.get("done") and (fs == "train" or r.get("split") == "train")]
        ok = [r for r in cand if r["i"] < len(train) and h(train[r["i"]]) == r["h"]]
        if cand and len(ok) < len(cand):
            print(f"{path}: train 줄 {len(cand)}개 중 {len(cand) - len(ok)}개가 원문과 맞지 않음 -> 이 파일은 건너뜀")
            continue
        new = [r for r in ok if r["i"] not in seen]
        seen |= {r["i"] for r in new}
        rows += [{"i": r["i"], "h": r["h"], "spans": r["spans"], "done": True, "split": "train"} for r in new]
        print(f"{path}: train 줄 {len(ok)}개 (새로 더한 줄 {len(new)}개, 이름 {sum(len(r['spans']) for r in new)}개)")
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump({"meta": {"from_split": "train", "merged": a.golds}, "lines": rows}, open(a.out, "w", encoding="utf-8"))
    print(f"합계: 줄 {len(rows)}개, 이름 {sum(len(r['spans']) for r in rows)}개 -> {a.out}")


if __name__ == "__main__":
    main()
