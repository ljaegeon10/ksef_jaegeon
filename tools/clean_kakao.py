#!/usr/bin/env python3
"""카카오톡 원본 정리: 이상한 감탄사(아아ㅏ아ㅏㅏㅏ 등)와 멘션(@별명)을 지우고 새 오리지널로 저장한다.

  python tools/clean_kakao.py --src C:\\ksef_data\\ksef --out C:\\ksef_data\\ksef_clean

입력: <src>/오리지널/{train,test}.jsonl  (줄마다 {"text": ...})
출력: <out>/오리지널/{train,test}.jsonl + <out>/clean_stats.json  -> 이 폴더를 make_abc.py --src 로 쓴다.

지우는 것
  1. 멘션: 공백(또는 줄 처음) 바로 뒤의 '@별명' 한 덩어리. 이메일(abc@naver.com)은 앞에 글자가 붙어 있어 건드리지 않는다.
  2. 글자에 붙은 모음 자모: '아ㅏㅏ', '진짜ㅏ', '으ㅡㅡ' 의 ㅏ·ㅡ 부분. (ㅠ·ㅜ 는 우는 표현이라 남긴다)
  3. 모음 자모만으로 된 덩어리: 'ㅏㅏㅏ', 'ㅓㅓ' (2글자 이상). 'ㅡㅡ' 처럼 2글자인 짜증 표현도 지워진다.
  4. 늘어진 감탄사: 감탄 음절(아, 어, 으, 하, 흐, 크 …)로만 되어 있고 같은 글자가 3번 이상 나오는 덩어리 ('아아아', '으아아악', '하하하').
  ㅋㅋ·ㅎㅎ·ㅠㅠ 는 채팅에서 흔한 표현이라 기본으로 남긴다 (--drop-laughter 로 지울 수 있음).
지운 뒤 공백을 정리하고, 빈 줄은 버린다. 멘션 내용(별명)은 출력·통계 어디에도 남기지 않는다.
"""
import argparse
import json
import os
import re
import sys
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from make_abc import find_dir, read, write  # noqa: E402

MENTION = re.compile(r"(?<![^\s])@[^\s@]+")
ODD_VOWELS = "ㅏㅐㅑㅒㅓㅔㅕㅖㅗㅘㅙㅚㅛㅝㅞㅟㅡㅢㅣ"  # ㅠ, ㅜ 제외
GLUED_VOWELS = re.compile(rf"(?<=[가-힣])[{ODD_VOWELS}]+|[{ODD_VOWELS}]+(?=[가-힣])")
VOWEL_ONLY = re.compile(rf"[{ODD_VOWELS}]{{2,}}")
INTERJ = set("아어오우으이에애야여요유와워하허호후흐히헤해햐흑엉앙잉헉크키캬쿠끄끼꺄꺅악억윽앜읔앙")
LAUGH = re.compile(r"[ㅋㅎㅠㅜ]{2,}")
PUNCT = ".,!?~…·'\"()[]{}^;:-_"


def is_elongated(tok):
    core = tok.strip(PUNCT)
    return len(core) >= 3 and set(core) <= INTERJ and Counter(core).most_common(1)[0][1] >= 3


def clean(text, st, drop_laughter=False):
    n = len(MENTION.findall(text))
    st["mentions"] += n
    text = MENTION.sub(" ", text)
    for rx, key in ((GLUED_VOWELS, "glued_vowels"), (VOWEL_ONLY, "vowel_only")) + \
            (((LAUGH, "laughter"),) if drop_laughter else ()):
        for m in rx.finditer(text):
            st[key] += 1
            st["forms"][m.group()] += 1
        text = rx.sub("", text)
    out = []
    for tok in text.split():
        if is_elongated(tok):
            st["elongated"] += 1
            st["forms"][tok.strip(PUNCT)] += 1
        else:
            out.append(tok)
    return " ".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="오리지널 폴더가 들어 있는 상위 폴더")
    ap.add_argument("--out", required=True)
    ap.add_argument("--drop-laughter", action="store_true", help="ㅋㅋ, ㅎㅎ, ㅠㅠ 같은 자모 웃음·울음도 지운다")
    a = ap.parse_args()
    if os.path.abspath(a.src) == os.path.abspath(a.out):
        ap.error("--out 은 --src 와 다른 폴더여야 합니다 (원본을 덮어쓰지 않도록)")

    stats = {"src": os.path.abspath(a.src), "drop_laughter": a.drop_laughter, "splits": {}}
    forms = Counter()
    for s in ("train", "test"):
        lines = read(os.path.join(find_dir(a.src, "오리지널"), f"{s}.jsonl"))
        st = Counter()
        st["forms"] = forms
        cleaned = [clean(t, st, a.drop_laughter) for t in lines]
        kept = [t for t in cleaned if t.strip()]
        write(os.path.join(a.out, "오리지널", f"{s}.jsonl"), kept)
        del st["forms"]
        stats["splits"][s] = {"lines_in": len(lines), "lines_out": len(kept), "lines_dropped_empty": len(lines) - len(kept),
                              "lines_changed": sum(x != y for x, y in zip(lines, cleaned)), **dict(st)}
    # 지운 감탄사·자모 모양 (멘션은 제외라 개인정보 없음) — 규칙이 맞게 동작하는지 확인용
    stats["top_removed_forms"] = forms.most_common(40)
    json.dump(stats, open(os.path.join(a.out, "clean_stats.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(json.dumps(stats, ensure_ascii=False, indent=1))
    print(f"완료: {a.out}/오리지널/{{train,test}}.jsonl  (데이터는 커밋/공유 금지)")


if __name__ == "__main__":
    main()
