#!/usr/bin/env python3
"""외부 개체명 말뭉치를 train_ner.py --extra-ner 가 읽는 형식으로 바꾼다.

  python tools/ner_import.py --format kmou --src C:\\ksef_data\\kmou\\ner.train --out C:\\ksef_data\\extra_ner\\kmou_train.jsonl

출력: 줄마다 {"tokens": 글자 리스트, "ner_tags": 표지 문자열 리스트 (B-PS, I-LC, O ...)}.
표지는 KLUE-NER 의 6종(PS, LC, OG, DT, TI, QT)으로 맞추고, 그 밖의 종류는 O 로 둔다.
사람 이름(PS)만 '이름'이고 나머지는 모두 '이름이 아닌 말'로 학습되므로, 이름의 여집합 예시를 늘리는 데 쓴다.

--format
  kmou   한국해양대 NER (github.com/kmounlp/NER, 2016klp): '$' 로 시작하는 줄의 <말:종류> 표지를 읽는다.
         라이선스: 비상업적 학술 목적만 허용. 이 데이터로 학습한 모델은 배포하지 말고 성능 수치만 보고할 것.
  inline <말:종류> 표지가 있는 평문 (한 줄에 한 문장). 다른 말뭉치를 이 꼴로 바꿔 쓸 때.
--ps-free: 사람 이름이 없는 문장만 남긴다 (순수한 '이름 아님' 예시만 더하고 싶을 때).
"""
import argparse
import json
import os
import re

KLUE = {"PS", "LC", "OG", "DT", "TI", "QT"}
ALIAS = {"PER": "PS", "LOC": "LC", "ORG": "OG", "DAT": "DT", "TIM": "TI", "NUM": "QT"}
TAG = re.compile(r"<([^<>:\n]+):([A-Z]{2,3})>")


def parse_inline(line):
    """'<홍길동:PS>이 <서울:LC>에 갔다' -> (글자들, 표지들). 표지 모양이 아닌 '<' 는 글자로 둔다."""
    toks, tags, pos = [], [], 0
    for m in TAG.finditer(line):
        for ch in line[pos:m.start()]:
            toks.append(ch), tags.append("O")
        kind = ALIAS.get(m.group(2), m.group(2))
        for i, ch in enumerate(m.group(1)):
            toks.append(ch)
            tags.append("O" if kind not in KLUE or ch.isspace() else ("B-" if i == 0 else "I-") + kind)
        pos = m.end()
    for ch in line[pos:]:
        toks.append(ch), tags.append("O")
    return toks, tags


def read_lines(path, fmt):
    for raw in open(path, encoding="utf-8"):
        line = raw.rstrip("\n")
        if fmt == "kmou":
            if line.startswith("$"):
                yield line[1:]
        elif line.strip():
            yield line


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--format", required=True, choices=["kmou", "inline"])
    ap.add_argument("--src", required=True, help="원본 파일, 쉼표로 여러 개")
    ap.add_argument("--out", required=True)
    ap.add_argument("--ps-free", action="store_true", help="사람 이름이 없는 문장만 남긴다")
    a = ap.parse_args()
    n = kept = 0
    counts = {}
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as f:
        for path in a.src.split(","):
            for line in read_lines(path.strip(), a.format):
                n += 1
                toks, tags = parse_inline(line)
                if not toks or (a.ps_free and "B-PS" in tags):
                    continue
                for t in tags:
                    if t.startswith("B-"):
                        counts[t[2:]] = counts.get(t[2:], 0) + 1
                f.write(json.dumps({"tokens": toks, "ner_tags": tags}, ensure_ascii=False) + "\n")
                kept += 1
    print(f"문장 {n}개 중 {kept}개 저장 -> {a.out}  개체 수 {counts}")


if __name__ == "__main__":
    main()
