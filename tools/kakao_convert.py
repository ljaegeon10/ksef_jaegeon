#!/usr/bin/env python3
"""카카오톡 A/B/C 데이터(줄마다 {"text": ...}) -> run_all.py 의 jsonl 입력 형식.

  python tools/kakao_convert.py --src <ksef 폴더> --out data/kakao

- 입력 폴더 구조: <src>/오리지널/{train,test}.jsonl (A), <src>/제거/{train,test}.jsonl (B: [NAME]/[EMAIL]/[PHONE] 태그)
- 연속된 메시지 --lines-per-doc 줄을 문서 하나로 묶는다 (모델이 앞 대화를 보고 이어 쓰도록).
- 개인정보 위치(entities)는 A 와 B 를 맞대어 찾는다: B 에서 태그로 바뀐 A 의 구간 = 개인정보.
  이 위치는 '기존 전처리가 찾은 것'이라 완전한 정답은 아니다(그때 놓친 이름은 빠져 있음). 추출 공격 지점과 탐지 일치율 참고용.
- B/C 는 출력하지 않는다. run_all.py 가 A 에서 새 NER 로 다시 만든다(같은 탐지 결과로 B·C 를 비교하기 위해).
- 출력에는 실제 개인정보가 그대로 들어 있으니 저장소에 커밋하지 말 것(data/ 는 .gitignore).
"""
import argparse
import json
import os
import re
import unicodedata

TAG = re.compile(r"\[([A-Z]+)\]")
LABEL = {"NAME": "PER", "EMAIL": "EMAIL", "PHONE": "PHONE", "RRN": "RRN"}


def find_dir(src, name):
    for n in os.listdir(src):  # macOS 압축은 한글 이름이 NFD 라서 정규화해서 비교
        if unicodedata.normalize("NFC", n) == name:
            return os.path.join(src, n)
    raise FileNotFoundError(f"{src} 에 '{name}' 폴더가 없습니다")


def read(path):
    return [json.loads(l)["text"] for l in open(path, encoding="utf-8") if l.strip()]


def align(a, b):
    """B 의 태그 자리에 해당하는 A 구간들 [(start, end, label)]. 맞출 수 없으면 None."""
    parts = TAG.split(b)  # 리터럴, 태그, 리터럴, 태그, ...
    if len(parts) == 1:
        return [] if a == b else None
    pat = "".join(re.escape(p) if i % 2 == 0 else "(.+?)" for i, p in enumerate(parts))
    m = re.fullmatch(pat, a, flags=re.S)
    if not m:
        return None
    tags = parts[1::2]
    return [(m.start(k + 1), m.end(k + 1), LABEL.get(t, t)) for k, t in enumerate(tags)]


def convert(src, split, n):
    A = read(os.path.join(find_dir(src, "오리지널"), f"{split}.jsonl"))
    B = read(os.path.join(find_dir(src, "제거"), f"{split}.jsonl"))
    assert len(A) == len(B), f"{split}: A {len(A)}줄, B {len(B)}줄로 짝이 안 맞음"
    docs, failed = [], 0
    for d in range(0, len(A), n):
        text, ents = "", []
        for a, b in zip(A[d:d + n], B[d:d + n]):
            if text:
                text += "\n"
            spans = align(a, b)
            if spans is None:
                failed += 1
                spans = []
            ents += [{"start": len(text) + s, "end": len(text) + e, "label": lab, "probe": True}
                     for s, e, lab in spans]
            text += a
        docs.append({"id": f"{split}-{d // n}", "text": text, "entities": ents, "qa": []})
    return docs, failed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", default="data/kakao")
    ap.add_argument("--lines-per-doc", type=int, default=20)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    for split in ("train", "test"):
        docs, failed = convert(a.src, split, a.lines_per_doc)
        with open(os.path.join(a.out, f"{split}.jsonl"), "w", encoding="utf-8") as f:
            for d in docs:
                f.write(json.dumps(d, ensure_ascii=False) + "\n")
        labs = {}
        for d in docs:
            for e in d["entities"]:
                labs[e["label"]] = labs.get(e["label"], 0) + 1
        print(f"{split}: 문서 {len(docs)}개, 개인정보 위치 {labs}, A-B 정렬 실패 줄 {failed}")
    print(f"저장: {a.out}  (커밋 금지)")


if __name__ == "__main__":
    main()
