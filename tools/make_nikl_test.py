#!/usr/bin/env python3
"""국립국어원 개체명 말뭉치에서 '학습에 쓰지 않은' 문장으로 평가 세트를 만든다 (출처별: SNS·커뮤니티 / 블로그 / 기사 등).

  python tools/make_nikl_test.py --src C:\\ksef_data\\nikl_ne2020 --jsonl C:\\ksef_data\\extra_ner\\nikl2020.jsonl ^
      --exclude-files C:\\ksef_data\\extra_ner\\nikl_ps50.jsonl,C:\\ksef_data\\extra_ner\\nikl_ps50_given.jsonl ^
      --out C:\\ksef_data\\public_eval

학습에 쓴 문장 빼기
  - train_ner.py --extra-max 100000 이 뽑은 10만 문장(v11, v12): 같은 방법(빈 줄 뺀 줄 목록에서 random.Random(42).sample)으로 다시 뽑아 뺀다.
  - --exclude-files 에 준 파일(ner_sample.py 로 만든 v13 의 학습 파일)의 문장도 뺀다.
  - 같은 문장이 말뭉치에 여러 번 있으면 모두 뺀다 (글자열로 비교).
출처 나누기: 문서 메타데이터의 url 호스트로 sns(트위터·인스타그램·페이스북·카페·커뮤니티 게시판), blog, news, other 로 나눈다.
  호스트별 문서 수를 먼저 숫자로 보여 준다 (호스트 이름만, 문장은 출력하지 않음).
출력: <out>/nikl_<출처>/오리지널/test.jsonl + gold.json (사람 이름 PS 만 정답, eval_gold.py 형식). 말뭉치에서 나온 것이므로 PC 밖으로 내보내지 말 것.
"""
import argparse
import hashlib
import json
import os
import random
import re
import sys
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ner_import  # noqa: E402

SNS = re.compile(r"twitter|instagram|facebook|cafe\.|dcinside|clien|ruliweb|theqoo|ppomppu|fmkorea|instiz|inven|todayhumor|"
                 r"mlbpark|bobaedream|82cook|pann|natepann|humoruniv|ygosu|etoland|slrclub|dogdrip|community|board|gall|kin\.naver")
BLOG = re.compile(r"blog|tistory|brunch|egloos|velog")
NEWS = re.compile(r"news|press|ytn|kbs|mbc|sbs|jtbc|chosun|joongang|donga|hani|khan|yonhap|yna|hankyung|mk\.co|edaily|newsis|"
                   r"nocutnews|ohmynews|sedaily|asiae|heraldcorp|mt\.co")


def host_of(url):
    m = re.match(r"^[a-z]+://([^/]+)", (url or "").strip().lower())
    return m.group(1) if m else ""


def kind_of(host):
    if not host:
        return "other"
    if SNS.search(host):
        return "sns"
    if BLOG.search(host):
        return "blog"
    if NEWS.search(host):
        return "news"
    return "other"


def spans_of(tags):
    out, cur = [], None
    for k, t in enumerate(tags):
        if t == "B-PS":
            if cur is not None:
                out.append((cur, k))
            cur = k
        elif t != "I-PS" and cur is not None:
            out.append((cur, k))
            cur = None
    if cur is not None:
        out.append((cur, len(tags)))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="말뭉치 JSON 폴더 (ner_import.py 에 준 것과 같은 것)")
    ap.add_argument("--jsonl", required=True, help="ner_import.py --format nikl 의 출력 (학습에 쓴 파일)")
    ap.add_argument("--exclude-files", default="", help="학습에 쓴 다른 jsonl, 쉼표로")
    ap.add_argument("--train-seed", type=int, default=42, help="train_ner.py 의 --seed (기본 42)")
    ap.add_argument("--train-max", type=int, default=100000, help="train_ner.py 의 --extra-max")
    ap.add_argument("--kinds", default="sns,blog,news", help="만들 출처")
    ap.add_argument("--n", type=int, default=3000, help="출처마다 뽑을 문장 수 (자연 그대로의 비율: 이름이 없는 문장도 섞임)")
    ap.add_argument("--min-len", type=int, default=5)
    ap.add_argument("--max-len", type=int, default=200)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", default=None)
    ap.add_argument("--kinds-out", default=None,
                    help="--jsonl 의 줄마다 출처(sns/blog/news/other)를 한 줄씩 적은 파일을 만든다 (ner_sample.py --kinds 용)")
    ap.add_argument("--kinds-only", action="store_true", help="--kinds-out 만 만들고 평가 세트는 만들지 않는다 (기존 평가 세트를 건드리지 않음)")
    a = ap.parse_args()
    if not a.kinds_only and not a.out:
        ap.error("--out 이 필요합니다 (--kinds-only 가 아니면)")

    raw = [l for l in open(a.jsonl, encoding="utf-8") if l.strip()]
    if a.kinds_only:
        if not a.kinds_out:
            ap.error("--kinds-only 에는 --kinds-out 이 필요합니다")
        stats = {"ne_unaligned": 0, "ne_overlap": 0, "sent_dropped_ps_unaligned": 0,
                 "align_exact": 0, "align_end_inclusive": 0, "align_nearby": 0}
        kinds, bad = [], 0
        for k, (toks, tags, meta) in enumerate(ner_import.read_nikl(a.src, stats, with_meta=True, quiet=True)):
            if k < len(raw) and k % 5000 == 0 and "".join(json.loads(raw[k])["tokens"]) != "".join(toks):
                bad += 1
            kinds.append(kind_of(host_of(meta.get("url"))))
        if len(kinds) != len(raw) or bad:
            raise SystemExit(f"말뭉치({len(kinds)}문장)와 --jsonl({len(raw)}줄)의 순서가 맞지 않습니다")
        open(a.kinds_out, "w", encoding="utf-8").write("\n".join(kinds) + "\n")
        print(f"출처 파일 {len(kinds)}줄 -> {a.kinds_out}  " + ", ".join(f"{k} {v}" for k, v in Counter(kinds).most_common()))
        return
    used = set()
    pick = random.Random(a.train_seed).sample(raw, a.train_max) if len(raw) > a.train_max else raw
    used |= {"".join(json.loads(l)["tokens"]) for l in pick}
    for f in [x for x in a.exclude_files.split(",") if x.strip()]:
        for l in open(f.strip(), encoding="utf-8"):
            if l.strip():
                r = json.loads(l)
                used.add(r["text"] if "text" in r else "".join(r["tokens"]))
    print(f"학습에 쓴 서로 다른 문장 {len(used)}개를 뺀다")

    stats = {"ne_unaligned": 0, "ne_overlap": 0, "sent_dropped_ps_unaligned": 0,
             "align_exact": 0, "align_end_inclusive": 0, "align_nearby": 0}
    hosts, pools, n, mismatch = Counter(), {}, 0, 0
    for k, (toks, tags, meta) in enumerate(ner_import.read_nikl(a.src, stats, with_meta=True, quiet=True)):
        n += 1
        text = "".join(toks)
        if k < len(raw) and k % 5000 == 0 and "".join(json.loads(raw[k])["tokens"]) != text:
            mismatch += 1
        h = host_of(meta.get("url"))
        kind = kind_of(h)
        hosts[(kind, h)] += 1
        if text in used or not (a.min_len <= len(text.strip()) <= a.max_len):
            continue
        pools.setdefault(kind, []).append((text, spans_of(tags)))
    if n != len(raw) or mismatch:
        raise SystemExit(f"말뭉치({n}문장)와 --jsonl({len(raw)}줄)의 순서가 맞지 않습니다 (표본 불일치 {mismatch}). 같은 --src 로 만든 jsonl 을 주세요.")
    print("출처별 문장 수: " + ", ".join(f"{k} {sum(v for (kk, _), v in hosts.items() if kk == k)}" for k in ("sns", "blog", "news", "other")))
    for kind in ("sns", "blog", "news", "other"):
        top = [(h or "(url 없음)", c) for (kk, h), c in hosts.most_common() if kk == kind][:12]
        print(f"  {kind} 상위 호스트: " + ", ".join(f"{h} {c}" for h, c in top))
    rng = random.Random(a.seed)
    for kind in [x.strip() for x in a.kinds.split(",") if x.strip()]:
        pool = pools.get(kind, [])
        if len(pool) < 200:
            print(f"{kind}: 학습에 안 쓴 문장이 {len(pool)}개뿐이라 만들지 않음")
            continue
        items = rng.sample(pool, min(a.n, len(pool)))
        d = os.path.join(a.out, "nikl_" + kind)
        os.makedirs(os.path.join(d, "오리지널"), exist_ok=True)
        with open(os.path.join(d, "오리지널", "test.jsonl"), "w", encoding="utf-8") as f:
            for t, _ in items:
                f.write(json.dumps({"text": t}, ensure_ascii=False) + "\n")
        hsh = lambda t: hashlib.sha1(t.encode("utf-8")).hexdigest()[:10]
        json.dump({"seed": a.seed, "source": "nikl_" + kind,
                   "lines": [{"i": i, "h": hsh(t), "split": "dev", "done": True, "spans": [list(s) for s in sp]}
                             for i, (t, sp) in enumerate(items)]}, open(os.path.join(d, "gold.json"), "w", encoding="utf-8"))
        print(f"nikl_{kind}: 학습에 안 쓴 {len(pool)}문장 중 {len(items)}문장, 사람 이름 {sum(len(sp) for _, sp in items)}개, "
              f"이름 든 문장 {sum(bool(sp) for _, sp in items)}개 -> {d}")


if __name__ == "__main__":
    main()
