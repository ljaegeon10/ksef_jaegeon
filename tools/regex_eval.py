#!/usr/bin/env python3
"""정규표현식 탐지(전화번호·이메일 주소·주민등록번호)와 가명 치환의 성질을 숫자로 확인한다. 모델·GPU 가 필요 없다.

  python tools/regex_eval.py --public                 공개 합성 개인정보 자료 2종에서 정밀도·재현율 (처음 규칙 / 넓힌 규칙)
  python tools/regex_eval.py --chat C:\\ksef_data\\ksef_clean   대화 폴더(오리지널/train.jsonl, test.jsonl)에서 유형별 탐지 수
  python tools/regex_eval.py --pseudo                 가명 치환의 성질 (가상 인명으로 확인)

--public 자료: schift-io/korean-pii-benchmark-v3 (473건), townboy/korean-pii-dataset 의 test (995건). 둘 다 합성 자료.
  --local <폴더> 를 주면 그 폴더의 schift.jsonl, townboy_test.jsonl 을 읽는다 (내려받지 않음).
--chat 은 개수만 출력한다. 대화 내용, 탐지한 값은 출력하지 않는다.
"""
import argparse
import json
import os
import random
import sys
import unicodedata

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from pipeline.pii import PHONE_RE, PHONE_RE_V1, Pseudonymizer, final_class, has_final, regex_spans  # noqa: E402
from pipeline.synth import R1, R2, SURNAMES, _NAME_SYLLABLES  # noqa: E402

RULES = (("처음 규칙 (휴대전화만)", PHONE_RE_V1), ("넓힌 규칙 (유선 전화 포함)", PHONE_RE))


def public_items(local):
    """[(자료 이름, 글, [(시작, 끝, 유형)])]"""
    out = []
    m = {"private_phone": "PHONE", "private_email": "EMAIL", "resident_id": "RRN"}
    if local:
        a = [json.loads(l) for l in open(os.path.join(local, "schift.jsonl"), encoding="utf-8")]
        b = [json.loads(l) for l in open(os.path.join(local, "townboy_test.jsonl"), encoding="utf-8")]
    else:
        from datasets import load_dataset
        a = load_dataset("schift-io/korean-pii-benchmark-v3", split="train")
        b = load_dataset("townboy/korean-pii-dataset", "raw", split="test")
    for r in a:
        out.append(("문서", r["text"], [(int(s), int(e), m[lab]) for s, e, lab in r["spans"] if lab in m]))
    for r in b:
        out.append(("안내문", r["source_text"], [(k["start"], k["end"], k["label"]) for k in r["privacy_mask"] if k["label"] in ("PHONE", "EMAIL")]))
    return out


def run_public(local):
    items = public_items(local)
    print(f"공개 합성 자료: 문서 {sum(1 for x in items if x[0] == '문서')}건, 안내문 {sum(1 for x in items if x[0] == '안내문')}건")
    for name, rx in RULES:
        print(f"\n[{name}]")
        print(f"  {'유형':8s} {'정답':>5s} {'맞힘':>5s} {'놓침':>5s} {'헛잡음':>5s} {'정밀도':>7s} {'재현율':>7s}")
        for lab, ko in (("PHONE", "전화번호"), ("EMAIL", "이메일"), ("RRN", "주민번호")):
            tp = fp = fn = 0
            for _, t, gold in items:
                g = {(s, e) for s, e, l in gold if l == lab}
                p = {(s, e) for s, e, l in regex_spans(t, rx) if l == lab}
                tp, fp, fn = tp + len(g & p), fp + len(p - g), fn + len(g - p)
            P = f"{tp / (tp + fp):.3f}" if tp + fp else "-"
            R = f"{tp / (tp + fn):.3f}" if tp + fn else "-"
            print(f"  {ko:8s} {tp + fn:5d} {tp:5d} {fn:5d} {fp:5d} {P:>7s} {R:>7s}")
    # 처음 규칙이 놓친 전화번호의 종류 (휴대전화인지 아닌지만)
    mob = other = 0
    for _, t, gold in items:
        p = {(s, e) for s, e, l in regex_spans(t, PHONE_RE_V1) if l == "PHONE"}
        for s, e, l in gold:
            if l == "PHONE" and (s, e) not in p:
                if t[s:e].replace(" ", "").startswith("01"):
                    mob += 1
                else:
                    other += 1
    print(f"\n처음 규칙이 놓친 전화번호: 휴대전화(01X) {mob}개, 유선 전화 등 그 밖의 번호 {other}개")


def find_dir(src, name):
    for n in os.listdir(src):
        if unicodedata.normalize("NFC", n) == name:
            return os.path.join(src, n)
    return src


def run_chat(src):
    d = find_dir(src, "오리지널")
    for name, rx in RULES:
        print(f"\n[{name}]")
        for split in ("train", "test"):
            p = os.path.join(d, split + ".jsonl")
            if not os.path.exists(p):
                continue
            lines = [json.loads(l)["text"] for l in open(p, encoding="utf-8") if l.strip()]
            c = {"PHONE": 0, "EMAIL": 0, "RRN": 0}
            hit = 0
            for t in lines:
                sp = regex_spans(t, rx)
                hit += bool(sp)
                for _, _, lab in sp:
                    c[lab] += 1
            print(f"  {split}: 발화 {len(lines)}개, 전화번호 {c['PHONE']}, 이메일 {c['EMAIL']}, 주민번호 {c['RRN']} (하나라도 있는 발화 {hit}개)")
    print("\n(개수만 출력함. 두 규칙의 전화번호 수가 같으면 넓힌 규칙으로 바꿔도 비식별화 결과가 같다.)")


def run_pseudo(n, seed, style="v2"):
    """가상 인명 n 개(성+이름 3글자, 이름만 2글자, 외자)를 가명으로 바꿔 성질을 센다. style: v2(논문 실험) 또는 v3(ㄹ 받침 구분)."""
    rng = random.Random(seed)
    syl = list(dict.fromkeys(R1 + R2 + list(_NAME_SYLLABLES)))
    given = sorted({a + b for a in syl for b in syl if a != b})
    rng.shuffle(given)
    given = given[:n]
    full = [rng.choice(SURNAMES) + g for g in given]
    names = full + given  # '김민수' 와 '민수' 를 모두 넣는다
    key = b"regex_eval_test_key_1"
    ps = Pseudonymizer(key, names, style)
    out = {x: ps.replace("PER", x) for x in names}
    ps2 = Pseudonymizer(key, names, style)
    out2 = {x: ps2.replace("PER", x) for x in reversed(names)}
    ps3 = Pseudonymizer(b"regex_eval_test_key_2", names, style)
    out3 = {x: ps3.replace("PER", x) for x in names}
    real = set(names)
    print(f"가상 인명 {len(names)}개 (성+이름 {len(full)}, 이름만 {len(given)}), 가명 방식 {style}")
    print(f"  음절 수가 같은 가명               {sum(len(out[x]) == len(x) for x in names)} / {len(names)}")
    print(f"  끝 음절의 받침 유무가 같은 가명    {sum(has_final(out[x][-1]) == has_final(x[-1]) for x in names)} / {len(names)}")
    rieul = [x for x in names if final_class(x[-1]) == 1]
    print(f"  끝 음절의 받침 종류(없음/ㄹ/그 밖)가 같은 가명  {sum(final_class(out[x][-1]) == final_class(x[-1]) for x in names)} / {len(names)}")
    print(f"  ㄹ 받침 인명 중 '(으)로'가 그대로 맞는 가명      {sum(final_class(out[x][-1]) in (0, 1) for x in rieul)} / {len(rieul)}")
    print(f"  서로 다른 인명이 같은 가명이 된 경우  {len(names) - len(set(out.values()))}")
    print(f"  입력 인명과 같은 가명이 나온 경우     {sum(v in real for v in out.values())}")
    print(f"  '성+이름'과 '이름만'의 이름 부분이 같은 가명  {sum(out[f][1:] == out[g] for f, g in zip(full, given))} / {len(given)}")
    ps4 = Pseudonymizer(key, names, style)
    out4 = {x: ps4.replace("PER", x) for x in names}
    print(f"  같은 키, 같은 순서로 다시 실행했을 때 같은 가명  {sum(out[x] == out4[x] for x in names)} / {len(names)}")
    # 겹치는 가명을 피하려고 다음 후보로 넘어가므로, 인명이 나오는 순서가 달라지면 일부 가명이 달라진다
    print(f"  같은 키, 반대 순서로 실행했을 때 같은 가명       {sum(out[x] == out2[x] for x in names)} / {len(names)}")
    print(f"  다른 키로 실행했을 때 달라진 가명               {sum(out[x] != out3[x] for x in names)} / {len(names)}")
    ph = ["010-1234-5678", "01012345678", "010 1234 5678"]
    print(f"  표기만 다른 같은 전화번호 3개의 가명 종류        {len({ps.replace('PHONE', v) for v in ph})}")
    print(f"  대소문자만 다른 같은 이메일 2개의 가명 종류       {len({ps.replace('EMAIL', v) for v in ('Abc@Example.com', 'abc@example.com')})}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--public", action="store_true")
    ap.add_argument("--local", default="")
    ap.add_argument("--chat", default="")
    ap.add_argument("--pseudo", action="store_true")
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--pseudo-style", default="v2", choices=["v2", "v3"], help="v2: 논문 실험의 가명 방식, v3: ㄹ 받침까지 구분")
    a = ap.parse_args()
    if a.public:
        run_public(a.local)
    if a.chat:
        run_chat(a.chat)
    if a.pseudo:
        run_pseudo(a.n, a.seed, a.pseudo_style)


if __name__ == "__main__":
    main()
