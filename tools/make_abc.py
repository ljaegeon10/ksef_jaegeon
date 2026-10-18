#!/usr/bin/env python3
"""원본(A) 카카오톡 데이터 + NER 모델 -> 오리지널 / 제거 / 치환 데이터셋 (입력과 같은 형식).

  python tools/make_abc.py --src <ksef 폴더> --ner ./ner_large_sentence --out ./ksef_v2

입력: <src>/오리지널/{train,test}.jsonl  (줄마다 {"text": ...})
출력: <out>/오리지널, <out>/제거, <out>/치환 각각 {train,test}.jsonl  + <out>/stats.json
  제거: 탐지된 개인정보를 [NAME] / [EMAIL] / [PHONE] / [RRN] 태그로 바꾼다 (기존 제거 데이터와 같은 태그)
  치환: HMAC-SHA256(비밀키, 유형||값) 결정적 가명화. 같은 이름은 train/test 전체에서 항상 같은 가명.
        전화·이메일은 해시에서 만든 가짜 값, 주민번호는 [RRN].
탐지: 정규식(이메일·전화·주민번호) + NER(인명). 같은 탐지 결과로 제거·치환을 만들므로 둘의 차이는 '처리 방식'뿐이다.
비밀키: 환경변수 KSEF_SECRET 또는 <out>/secret.key (없으면 새로 생성). 키와 출력 데이터는 커밋/공유 금지.
--compare-with <기존 ksef 폴더> 를 주면 기존 제거 데이터의 [NAME] 위치와 새 탐지 결과의 일치율도 기록한다.
"""
import argparse
import json
import os
import sys
import unicodedata

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from pipeline.pii import Detector, Pseudonymizer, apply, load_or_create_secret  # noqa: E402

TAGS = {"PER": "[NAME]", "EMAIL": "[EMAIL]", "PHONE": "[PHONE]", "RRN": "[RRN]"}


def find_dir(src, name):
    for n in os.listdir(src):  # macOS 압축은 한글 폴더 이름이 NFD
        if unicodedata.normalize("NFC", n) == name:
            return os.path.join(src, n)
    raise FileNotFoundError(f"{src} 에 '{name}' 폴더가 없습니다")


def read(path):
    return [json.loads(l)["text"] for l in open(path, encoding="utf-8") if l.strip()]


def write(path, texts):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for t in texts:
            f.write(json.dumps({"text": t}, ensure_ascii=False) + "\n")


def tag_replace(text, spans):
    out, last = [], 0
    for s, e, lab in spans:
        out += [text[last:s], TAGS.get(lab, f"[{lab}]")]
        last = e
    return "".join(out + [text[last:]])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="오리지널 폴더가 들어 있는 상위 폴더")
    ap.add_argument("--ner", required=True, help="NER 모델 폴더 또는 HF 허브 id. 'none' 이면 정규식만")
    ap.add_argument("--out", required=True)
    ap.add_argument("--ps-bias", type=float, default=0.0)
    ap.add_argument("--device", default=None)
    ap.add_argument("--compare-with", default=None, help="기존 ksef 폴더 (제거 데이터와 일치율 비교)")
    ap.add_argument("--no-name-filter", action="store_true", help="채팅체 오탐 제거 규칙(ㅇㅃㄴ, 야야야 등)을 끈다")
    a = ap.parse_args()

    import torch
    device = a.device or ("cuda" if torch.cuda.is_available() else "cpu")
    ner = None
    if a.ner != "none":
        from pipeline.ner import HFTagger
        ner = HFTagger({"person_labels": ["PS", "PER"], "ps_bias": a.ps_bias, "max_len": 256}, device)
        ner.load(a.ner)
        print(f"NER: {a.ner} (입력 방식 {ner.mode}, ps_bias {a.ps_bias}, {device})")

    src_dir = find_dir(a.src, "오리지널")
    splits = {s: read(os.path.join(src_dir, f"{s}.jsonl")) for s in ("train", "test")}
    det = Detector(ner, name_filter=not a.no_name_filter)
    spans = {s: det.detect_many(t) for s, t in splits.items()}

    names = {t[x:y] for s in splits for t, sp in zip(splits[s], spans[s]) for x, y, lab in sp if lab == "PER"}
    pseudo = Pseudonymizer(load_or_create_secret(os.path.join(a.out, "secret.key")), names)

    stats = {"ner": a.ner, "ps_bias": a.ps_bias, "lines": {}, "detected": {}}
    for s in ("train", "test"):  # train 부터 처리 -> 가명 배정 순서 고정
        texts, sp = splits[s], spans[s]
        write(os.path.join(a.out, "오리지널", f"{s}.jsonl"), texts)
        write(os.path.join(a.out, "제거", f"{s}.jsonl"), [tag_replace(t, x) for t, x in zip(texts, sp)])
        write(os.path.join(a.out, "치환", f"{s}.jsonl"), [apply(t, x, "pseudo", pseudo)[0] for t, x in zip(texts, sp)])
        stats["lines"][s] = len(texts)
        for x in sp:
            for *_, lab in x:
                stats["detected"].setdefault(s, {}).setdefault(lab, 0)
                stats["detected"][s][lab] += 1
    stats["unique_names"] = len(names)
    stats["filtered_non_names"] = det.filtered  # 이름이 아니라고 걸러낸 NER 결과 수
    pseudo.save(os.path.join(a.out, "pseudonym_map.json"))

    if a.compare_with:  # 기존 제거 데이터의 [NAME] 위치와 비교
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        from kakao_convert import align
        old_dir = find_dir(a.compare_with, "제거")
        agree = {"old_names": 0, "found_by_new": 0, "new_names": 0}
        for s in ("train", "test"):
            for t, old, new in zip(splits[s], read(os.path.join(old_dir, f"{s}.jsonl")), spans[s]):
                o = {(x, y) for x, y, lab in (align(t, old) or []) if lab == "PER"}
                n = {(x, y) for x, y, lab in new if lab == "PER"}
                agree["old_names"] += len(o)
                agree["new_names"] += len(n)
                agree["found_by_new"] += len(o & n)
        agree["old_found_ratio"] = agree["found_by_new"] / max(1, agree["old_names"])
        stats["compare_with_old_removed"] = agree

    json.dump(stats, open(os.path.join(a.out, "stats.json"), "w"), ensure_ascii=False, indent=1)
    print(json.dumps(stats, ensure_ascii=False, indent=1))
    print(f"완료: {a.out}/{{오리지널,제거,치환}}/{{train,test}}.jsonl  (데이터·secret.key 는 커밋/공유 금지)")


if __name__ == "__main__":
    main()
