#!/usr/bin/env python3
"""국립국어원 개체명 말뭉치 폴더의 구조만 숫자로 본다 (문장 내용은 출력하지 않음).

  python tools/nikl_inspect.py C:\\ksef_data\\nikl_ne2020

파일마다: 크기, 문서 수, 문장 수, 개체 수, 사람 이름(PS) 수. 전체: 맨 위 / 문서 / 문장 / 개체의 키 이름, 큰 분류(앞 두 글자)별 개체 수,
문서 메타데이터 중 글 종류를 나타낼 만한 키의 값 분포(예: 웹·SNS·뉴스 구분).
"""
import glob
import json
import os
import sys
from collections import Counter


def main():
    root = sys.argv[1]
    files = sorted(glob.glob(os.path.join(root, "**", "*.json"), recursive=True)) if os.path.isdir(root) else [root]
    if not files:
        raise SystemExit(f"{root} 안에 .json 파일이 없습니다 (압축을 풀었는지 확인)")
    keys = {"top": Counter(), "doc": Counter(), "sent": Counter(), "ne": Counter(), "meta": Counter()}
    big, meta_vals, tot = Counter(), {}, Counter()
    print(f"{'파일':<40} {'MB':>7} {'문서':>7} {'문장':>9} {'개체':>9} {'PS':>8}")
    for f in files:
        d = json.load(open(f, encoding="utf-8-sig"))
        docs = d.get("document", []) if isinstance(d, dict) else d
        if isinstance(d, dict):
            keys["top"].update(d.keys())
        n_s = n_ne = n_ps = 0
        for doc in docs:
            keys["doc"].update(doc.keys())
            md = doc.get("metadata") or {}
            if isinstance(md, dict):
                keys["meta"].update(md.keys())
                for k in ("category", "type", "genre", "source", "topic", "medium"):
                    v = md.get(k)
                    if isinstance(v, str) and len(v) <= 40:
                        meta_vals.setdefault(k, Counter())[v] += 1
            for s in doc.get("sentence", []):
                n_s += 1
                keys["sent"].update(s.keys())
                for ne in s.get("NE") or []:
                    keys["ne"].update(ne.keys())
                    lab = str(ne.get("label", ""))
                    big[lab[:2].upper()] += 1
                    n_ne += 1
                    n_ps += lab[:2].upper() == "PS" and not lab.upper().startswith("PS_PET")
        tot.update({"docs": len(docs), "sents": n_s, "ne": n_ne, "ps": n_ps})
        print(f"{os.path.basename(f)[:40]:<40} {os.path.getsize(f) / 2**20:>7.1f} {len(docs):>7} {n_s:>9} {n_ne:>9} {n_ps:>8}")
    print(f"{'합계':<40} {'':>7} {tot['docs']:>7} {tot['sents']:>9} {tot['ne']:>9} {tot['ps']:>8}")
    for k, c in keys.items():
        print(f"키 [{k}]: {', '.join(x for x, _ in c.most_common(20))}")
    print("큰 분류별 개체 수: " + ", ".join(f"{k} {v}" for k, v in big.most_common(20)))
    for k, c in meta_vals.items():
        if len(c) <= 30:
            print(f"메타데이터 {k}: " + ", ".join(f"{v} {n}" for v, n in c.most_common(15)))


if __name__ == "__main__":
    main()
