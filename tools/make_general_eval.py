#!/usr/bin/env python3
"""LLM 의 '일반 문장' 평가 세트를 만든다: 카톡 대화방 밖의 글에서도 언어 능력이 유지되는지 보기 위함.

  python tools/make_general_eval.py --ext C:\\ksef_data\\ext_kakao --out C:\\ksef_data\\general_eval

출력 (<out>, 줄마다 {"text": ...} 문서 하나)
  klue.jsonl  KLUE-NER 검증 문장(뉴스·위키 등 정제된 일반 한국어)을 --per-doc 문장씩 묶은 문서 --n-docs 개
  ext.jsonl   공개 대화 데이터(hf_chat_import.py 로 만든 --ext 폴더)의 test 줄을 --per-doc 줄씩 묶은 문서 --n-docs 개
              (우리 대화방에 없는 사람들의 대화: B·C 모델이 처음 보는 이름·말투를 만났을 때를 본다)
run_all.py --general-eval klue=<out>\\klue.jsonl,ext=<out>\\ext.jsonl 로 넘긴다.
공개 대화 데이터는 출처·이용 조건 표시가 없으므로 이 파일도 PC 밖으로 내보내지 말 것.
"""
import argparse
import json
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from make_abc import find_dir, read  # noqa: E402


def docs_from(lines, per_doc, n_docs, rng):
    docs = ["\n".join(lines[i:i + per_doc]) for i in range(0, len(lines) - per_doc + 1, per_doc)]
    return rng.sample(docs, min(n_docs, len(docs)))


def write(path, docs):
    with open(path, "w", encoding="utf-8") as f:
        for d in docs:
            f.write(json.dumps({"text": d}, ensure_ascii=False) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--ext", default=None, help="공개 대화 폴더 (오리지널/test.jsonl), 없으면 ext.jsonl 은 만들지 않음")
    ap.add_argument("--n-docs", type=int, default=150)
    ap.add_argument("--per-doc", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-klue", action="store_true")
    a = ap.parse_args()
    rng = random.Random(a.seed)
    os.makedirs(a.out, exist_ok=True)
    if not a.no_klue:
        from datasets import load_dataset
        ds = load_dataset("klue/klue", "ner", split="validation")
        sents = ["".join(t).strip() for t in ds["tokens"]]
        sents = [s for s in sents if s]
        rng.shuffle(sents)
        docs = docs_from(sents, a.per_doc, a.n_docs, rng)
        write(os.path.join(a.out, "klue.jsonl"), docs)
        print(f"klue.jsonl: 문서 {len(docs)}개 (문장 {a.per_doc}개씩)")
    if a.ext:
        lines = [t for t in read(os.path.join(find_dir(a.ext, "오리지널"), "test.jsonl")) if t.strip()]
        docs = docs_from(lines, a.per_doc, a.n_docs, rng)
        write(os.path.join(a.out, "ext.jsonl"), docs)
        print(f"ext.jsonl: 문서 {len(docs)}개 (대화 {a.per_doc}줄씩)")
    print(f"run_all.py 에 --general-eval klue={os.path.join(a.out, 'klue.jsonl')}" + (f",ext={os.path.join(a.out, 'ext.jsonl')}" if a.ext else ""))


if __name__ == "__main__":
    main()
