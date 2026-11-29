#!/usr/bin/env python3
"""외부 개체명 말뭉치를 train_ner.py --extra-ner 가 읽는 형식으로 바꾼다.

  python tools/ner_import.py --format kmou --src C:\\ksef_data\\kmou\\ner.train --out C:\\ksef_data\\extra_ner\\kmou_train.jsonl
  python tools/ner_import.py --format nikl --src C:\\ksef_data\\nikl_ne2020 --out C:\\ksef_data\\extra_ner\\nikl2020.jsonl

출력: 줄마다 {"tokens": 글자 리스트, "ner_tags": 표지 문자열 리스트 (B-PS, I-LC, O ...)}.
표지는 KLUE-NER 의 6종(PS, LC, OG, DT, TI, QT)으로 맞추고, 그 밖의 종류는 O 로 둔다.
사람 이름(PS)만 '이름'이고 나머지는 모두 '이름이 아닌 말'로 학습되므로, 이름의 여집합 예시를 늘리는 데 쓴다.

--format
  kmou   한국해양대 NER (github.com/kmounlp/NER, 2016klp): '$' 로 시작하는 줄의 <말:종류> 표지를 읽는다.
         라이선스: 비상업적 학술 목적만 허용. 이 데이터로 학습한 모델은 배포하지 말고 성능 수치만 보고할 것.
  kmou_corpus  한국해양대 NER 저장소의 '말뭉치 - 형태소_개체명' 폴더 (약 2만 4천 문장, 뉴스 등). '## 번호' 다음 둘째 '## ' 줄의
         <말:종류> 표지를 읽는다. 폴더를 주면 안의 *.txt 를 모두 읽는다. 라이선스는 kmou 와 같다.
  nikl   국립국어원 '모두의 말뭉치' 개체명 분석 말뭉치 JSON (document -> sentence -> form, NE[label, begin, end, form]).
         폴더를 주면 안의 *.json 을 모두 읽는다. 세부 표지 150종의 앞 두 글자가 큰 분류다 (PS_NAME -> PS, LCP_COUNTRY -> LC,
         OGG_ECONOMY -> OG ...). 반려동물 이름(PS_PET)은 사람이 아니므로 O. begin/end 가 문장 글자 위치와 맞는지 개체마다 확인하고
         (끝 위치를 포함하는 방식도 확인), 사람 이름을 맞추지 못한 문장은 통째로 뺀다 (이름이 O 로 학습되는 것을 막기 위해).
         이용 약관상 말뭉치와 이를 학습한 모델은 배포하지 말고 성능 수치만 보고할 것.
  inline <말:종류> 표지가 있는 평문 (한 줄에 한 문장). 다른 말뭉치를 이 꼴로 바꿔 쓸 때.
--ps-free: 사람 이름이 없는 문장만 남긴다 (순수한 '이름 아님' 예시만 더하고 싶을 때).
--files S*: 폴더 안에서 이름이 이 모양인 파일만 읽는다. 국립국어원 2021 개체명 말뭉치는 구어 파일 이름이 S 로
  (예: SXNE21.json, 약 35만 문장), 문어 파일 이름이 N 으로 시작한다 (github.com/ai2-ner-project/pytorch-ko-ner 의 전처리 기록).
  채팅에 가까운 구어만 쓰려면 --files "S*".
"""
import argparse
import fnmatch
import glob
import json
import os
import re

KLUE = {"PS", "LC", "OG", "DT", "TI", "QT"}
ALIAS = {"PER": "PS", "LOC": "LC", "ORG": "OG", "DAT": "DT", "TIM": "TI", "NUM": "QT",
         "NOH": "QT", "MNY": "QT", "PNT": "QT", "DUR": "DT"}  # KMOU 말뭉치의 수량·기간 표지. POH(기타 고유명사)는 O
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


FILES = None  # --files 모양 (None = 전부)


def files_of(path, ext):
    if os.path.isdir(path):
        found = sorted(glob.glob(os.path.join(path, "**", "*" + ext), recursive=True))
        if FILES:
            found = [f for f in found if fnmatch.fnmatch(os.path.basename(f), FILES)]
            if not found:
                raise SystemExit(f"{path} 안에 --files {FILES} 에 맞는 *{ext} 파일이 없습니다")
        return found
    return [path]


def read_lines(path, fmt):
    if fmt == "kmou_corpus":
        for f in files_of(path, ".txt"):
            lines = open(f, encoding="utf-8").read().split("\n")
            for i in range(len(lines) - 2):  # '## 번호' / '## 원문' / '## 표지 문장'
                if lines[i].startswith("## ") and lines[i][3:].strip().isdigit() \
                        and lines[i + 1].startswith("## ") and lines[i + 2].startswith("## "):
                    yield lines[i + 2][3:]
        return
    for raw in open(path, encoding="utf-8"):
        line = raw.rstrip("\n")
        if fmt == "kmou":
            if line.startswith("$"):
                yield line[1:]
        elif line.strip():
            yield line


SUBTYPES = False  # --subtypes: 가상 인물(PS_CHARACTER) -> PC, 반려동물(PS_PET) -> PP 로 따로 적는다 (기본은 PS / 표지 없음)


def nikl_kind(label):
    """국립국어원 세부 표지 -> KLUE 6종 또는 None. PS_PET(반려동물)은 사람이 아님."""
    if label.upper().startswith("PS_PET"):
        return None
    k = label[:2].upper()
    return k if k in KLUE else None


def nikl_kind_sub(label):
    """--subtypes 일 때의 표지: PS_CHARACTER -> PC, PS_PET -> PP, 나머지는 nikl_kind 와 같음."""
    u = label.upper()
    if u.startswith("PS_PET"):
        return "PP"
    if u.startswith("PS_CHARACTER"):
        return "PC"
    return nikl_kind(label)


def read_nikl(path, stats, with_meta=False, quiet=False):
    """-> (글자들, 표지들) 문장 단위. 사람 이름의 위치를 맞추지 못한 문장은 뺀다.
    with_meta: (글자들, 표지들, 문서 메타데이터 dict) 를 낸다 (순서와 거르는 기준은 같으므로 출력 jsonl 의 줄 번호와 맞는다)."""
    for f in files_of(path, ".json"):
        if not quiet:
            print(f"읽는 중: {os.path.basename(f)}")
        data = json.load(open(f, encoding="utf-8-sig"))
        docs = data.get("document", []) if isinstance(data, dict) else data
        for doc in docs:
            for sent in doc.get("sentence", []):
                text = sent.get("form") or ""
                if not text.strip():
                    continue
                tags = ["O"] * len(text)
                ok = True
                for ne in sent.get("NE") or []:
                    kind = nikl_kind(ne.get("label", ""))
                    form = ne.get("form", "")
                    b, e = ne.get("begin", -1), ne.get("end", -1)
                    if not (0 <= b < len(text)):
                        span = None
                    elif text[b:e] == form:
                        span = (b, e)
                        stats["align_exact"] += 1
                    elif text[b:e + 1] == form:  # 끝 위치를 포함하는 방식
                        span = (b, e + 1)
                        stats["align_end_inclusive"] += 1
                    else:
                        j = text.find(form, max(0, b - 3)) if form else -1
                        span = (j, j + len(form)) if j >= 0 and abs(j - b) <= 3 else None
                        stats["align_nearby"] += span is not None
                    if span is None:
                        stats["ne_unaligned"] += 1
                        if (ne.get("label", "")[:2].upper() == "PS") and kind:
                            ok = False
                        continue
                    if SUBTYPES:  # 문장을 빼는 기준은 그대로 두고(같은 문장 집합), 표지만 세부 종류로
                        kind = nikl_kind_sub(ne.get("label", ""))
                    if kind is None:
                        continue
                    s, t = span
                    if any(x != "O" for x in tags[s:t]):  # 겹치는 개체는 먼저 온 것을 남긴다
                        stats["ne_overlap"] += 1
                        continue
                    first = True
                    for i in range(s, t):
                        if not text[i].isspace():
                            tags[i] = ("B-" if first else "I-") + kind
                            first = False
                if not ok:
                    stats["sent_dropped_ps_unaligned"] += 1
                    continue
                yield (list(text), tags, doc.get("metadata") or {}) if with_meta else (list(text), tags)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--format", required=True, choices=["kmou", "kmou_corpus", "nikl", "inline"])
    ap.add_argument("--src", required=True, help="원본 파일 또는 폴더, 쉼표로 여러 개")
    ap.add_argument("--max", type=int, default=0, help="저장할 최대 문장 수 (0 = 전부)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--ps-free", action="store_true", help="사람 이름이 없는 문장만 남긴다")
    ap.add_argument("--subtypes", action="store_true",
                    help="nikl: 가상 인물은 PC, 반려동물은 PP 로 따로 적는다 (문장 집합과 순서는 --subtypes 없이 만든 것과 같음)")
    ap.add_argument("--files", default=None, help='폴더 안에서 읽을 파일 이름 모양 (예: "S*" = 국립국어원 구어 파일만)')
    a = ap.parse_args()
    global FILES, SUBTYPES
    FILES = a.files
    SUBTYPES = a.subtypes
    n = kept = 0
    counts = {}
    stats = {"ne_unaligned": 0, "ne_overlap": 0, "sent_dropped_ps_unaligned": 0,
             "align_exact": 0, "align_end_inclusive": 0, "align_nearby": 0}
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as f:
        for path in a.src.split(","):
            items = read_nikl(path.strip(), stats) if a.format == "nikl" else \
                (parse_inline(line) for line in read_lines(path.strip(), a.format))
            for toks, tags in items:
                n += 1
                if a.max and kept >= a.max:
                    break
                if not toks or (a.ps_free and "B-PS" in tags):
                    continue
                for t in tags:
                    if t.startswith("B-"):
                        counts[t[2:]] = counts.get(t[2:], 0) + 1
                f.write(json.dumps({"tokens": toks, "ner_tags": tags}, ensure_ascii=False) + "\n")
                kept += 1
    print(f"문장 {n}개 중 {kept}개 저장 -> {a.out}  개체 수 {counts}")
    if a.format == "nikl":
        print(f"위치를 맞추지 못한 개체 {stats['ne_unaligned']}, 겹쳐서 뺀 개체 {stats['ne_overlap']}, "
              f"사람 이름을 맞추지 못해 뺀 문장 {stats['sent_dropped_ps_unaligned']}")
        print(f"위치 맞춘 방식: 그대로 {stats['align_exact']}, 끝 위치 포함 {stats['align_end_inclusive']}, "
              f"근처에서 찾음 {stats['align_nearby']}  (대부분이 한 방식이어야 정상)")


if __name__ == "__main__":
    main()
