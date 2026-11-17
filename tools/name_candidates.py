#!/usr/bin/env python3
"""이름 사전 만들기 1단계: NER 들이 찾은 이름 후보를 모아 사람이 검수하는 html 을 만든다.

  python tools/name_candidates.py --src C:\\ksef_data\\ksef_clean --ner ./ner_v2_chat,C:\\ksef_archive\\v1\\ner_large_sentence --out C:\\ksef_data\\names

출력 (<out>, 저장소 밖에 둘 것):
  candidates.json    후보 문자열, 등장 횟수, NER 이 잡은 횟수, 예시 문장
  name_review.html   브라우저로 열어 후보마다 [이름 / 애매 / 아님] 을 고르고 '저장' -> names.json 다운로드
검수가 끝난 names.json 을 make_abc.py --names 로 넘기면 사전 + 정규식으로 제거/치환 데이터를 만든다.
  이름  데이터 어디에 나오든 모두 지운다 (NER 이 그 줄에서 놓쳐도)
  애매  이름이기도 하고 일반 단어이기도 함 ('지연'): NER 이 그 자리를 이름이라고 할 때만 지운다
  아님  NER 이 이름이라고 해도 지우지 않는다
후보·예시 문장·names.json 에는 실제 이름과 대화가 들어 있다. PC 에서만 보고 어디에도 올리지 말 것.

남은 후보만 검수 (이미 만든 사전에 이어서):
  python tools/name_candidates.py --src C:\\ksef_data\\ksef_clean --ner ./ner_v2_chat,./ner_v5_mix2 --names C:\\ksef_data\\names\\names_v2.json --out C:\\ksef_data\\names_rest
  -> 사전에 아직 없는 후보만 name_review_rest.html 에 보여 준다 (채팅 필터가 이미 버리는 것도 뺌).
     저장하면 기존 사전 + 새 결정이 합쳐진 names.json 이 나온다 (새 결정이 우선).
"""
import argparse
import json
import os
import random
import sys
from collections import defaultdict

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from make_abc import find_dir, read  # noqa: E402
from pipeline.name_filter import is_not_name  # noqa: E402
from pipeline.pii import regex_spans  # noqa: E402

CTX = 28  # 예시 문장에서 후보 앞뒤로 보여 줄 글자 수


def snippet(line, s, e):
    a, b = max(0, s - CTX), min(len(line), e + CTX)
    return {"pre": ("…" if a else "") + line[a:s], "hit": line[s:e], "post": line[e:b] + ("…" if b < len(line) else "")}


def write_html(out, meta, cands, fname="name_review.html"):
    tpl = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "name_review_template.html"), encoding="utf-8").read()
    data = json.dumps({"meta": meta, "candidates": cands}, ensure_ascii=False).replace("</", "<\\/")
    open(os.path.join(out, fname), "w", encoding="utf-8").write(tpl.replace("/*__DATA__*/null", data))


def only_rest(meta, cands, names_path):
    """이미 사전에 있는 후보와 채팅 필터가 버리는 후보를 빼고, 기존 사전을 meta.base 로 넘긴다 (저장 시 합침)."""
    d = json.load(open(names_path, encoding="utf-8"))
    base = {k: sorted(set(d.get(k, []))) for k in ("names", "ambiguous", "not_names")}
    done = set().union(*base.values())
    rest = [c for c in cands if c["text"] not in done and not c["filter"]]
    meta = dict(meta, base=base, rest_of=os.path.basename(names_path), candidates=len(rest))
    occ = sum(c["total"] for c in rest)
    print(f"남은 후보 {len(rest)}개 (이미 사전에 있음 {sum(c['text'] in done for c in cands)}개, "
          f"채팅 필터가 버림 {sum(c['filter'] and c['text'] not in done for c in cands)}개 제외). 남은 후보 등장 횟수 합 {occ}")
    return meta, rest


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", help="오리지널 폴더가 들어 있는 상위 폴더 (정리본)")
    ap.add_argument("--ner", help="NER 모델 폴더/허브 id, 쉼표로 여러 개 (많을수록 후보를 덜 놓침)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--ps-bias", type=float, default=0.0)
    ap.add_argument("--splits", default="train,test",
                    help="후보를 모을 부분 (새 데이터를 정답 test 로도 쓸 때는 train 만: 정답 줄을 보고 사전을 만들지 않도록)")
    ap.add_argument("--device", default=None)
    ap.add_argument("--html-only", action="store_true", help="NER 없이 <out>/candidates.json 으로 검수 html 만 다시 만든다")
    ap.add_argument("--names", default=None, help="이미 검수한 names.json: 사전에 없는 후보만 보여 주고, 저장할 때 기존 사전과 합친다")
    a = ap.parse_args()
    if a.html_only:
        d = json.load(open(os.path.join(a.out, "candidates.json"), encoding="utf-8"))
        if a.names:
            meta, rest = only_rest(d["meta"], d["candidates"], a.names)
            write_html(a.out, meta, rest, "name_review_rest.html")
            print(f"저장: {a.out}/name_review_rest.html")
            return
        write_html(a.out, d["meta"], d["candidates"])
        print(f"저장: {a.out}/name_review.html (검수 진행 상황은 브라우저에 남아 있음, 없으면 '불러오기'로 names.json)")
        return
    if not (a.src and a.ner):
        ap.error("--src 와 --ner 가 필요합니다")

    import torch
    from pipeline.ner import HFTagger
    device = a.device or ("cuda" if torch.cuda.is_available() else "cpu")
    lines = [t for s in a.splits.split(",") for t in read(os.path.join(find_dir(a.src, "오리지널"), f"{s.strip()}.jsonl"))]
    pii = [regex_spans(t) for t in lines]

    hits = defaultdict(lambda: defaultdict(set))  # 후보 -> 줄 번호 -> {(시작, 모델)}
    models = [m.strip() for m in a.ner.split(",") if m.strip()]
    for mi, path in enumerate(models):
        ner = HFTagger({"person_labels": ["PS", "PER"], "ps_bias": a.ps_bias, "max_len": 256}, device)
        ner.load(path)
        print(f"NER {mi + 1}/{len(models)}: {path} ({ner.mode}) ...", flush=True)
        for i, spans in enumerate(ner.predict(lines)):
            for s, e in spans:
                if any(s < y and x < e for x, y, _ in pii[i]):
                    continue
                raw = lines[i][s:e]
                hits[raw.strip()][i].add((s + raw.find(raw.strip()), mi))
        del ner
    hits.pop("", None)

    rng = random.Random(0)
    cands = []
    for x, by_line in hits.items():
        ner_lines = sorted(by_line)
        total = sum(t.count(x) for t in lines)
        n_hit = sum(len({p for p, _ in v}) for v in by_line.values())
        ex_hit = []
        for i in rng.sample(ner_lines, min(3, len(ner_lines))):
            s = min(p for p, _ in by_line[i])
            ex_hit.append(snippet(lines[i], s, s + len(x)))
        miss_lines = [i for i, t in enumerate(lines) if x in t and i not in by_line]
        ex_miss = []
        for i in rng.sample(miss_lines, min(3, len(miss_lines))):
            s = lines[i].find(x)
            ex_miss.append(snippet(lines[i], s, s + len(x)))
        cands.append({"text": x, "total": total, "ner_hits": n_hit,
                      "models": sorted({m for v in by_line.values() for _, m in v}),
                      "filter": is_not_name(x), "ex_hit": ex_hit, "ex_miss": ex_miss})
    cands.sort(key=lambda c: (-c["total"], -c["ner_hits"], c["text"]))

    os.makedirs(a.out, exist_ok=True)
    meta = {"src": os.path.abspath(a.src), "models": models, "lines": len(lines), "candidates": len(cands)}
    json.dump({"meta": meta, "candidates": cands}, open(os.path.join(a.out, "candidates.json"), "w", encoding="utf-8"),
              ensure_ascii=False)
    if a.names:
        meta2, rest = only_rest(meta, cands, a.names)
        write_html(a.out, meta2, rest, "name_review_rest.html")
        print(f"저장: {a.out}/name_review_rest.html  <- 남은 후보만 검수 후 '저장' (기존 사전 + 새 결정이 합쳐진 names.json). "
              f"이 폴더는 어디에도 올리지 말 것")
        return
    write_html(a.out, meta, cands)
    occ = sum(c["total"] for c in cands)
    top = sum(c["total"] for c in cands[:200])
    print(f"후보 {len(cands)}개 (전체 {len(lines)}줄). 상위 200개가 후보 등장 횟수의 {top / max(1, occ) * 100:.0f}% 를 차지")
    print(f"저장: {a.out}/name_review.html  <- 브라우저로 열어 검수 후 '저장' (names.json). 이 폴더는 어디에도 올리지 말 것")


if __name__ == "__main__":
    main()
