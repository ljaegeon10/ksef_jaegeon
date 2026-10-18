#!/usr/bin/env python3
"""NER 결과 확인용 뷰어.

1) 데이터 보기: 원본 문장에 새 NER 이 찾은 이름(초록)과 예전 제거 데이터의 이름(주황 밑줄)을 표시한 HTML 을 만든다.
   python tools/view_ner.py --orig C:\\ksef_data\\ksef --new C:\\ksef_data\\ksef_v2 --old C:\\ksef_data\\ksef --out ner_view.html
   -> 브라우저로 ner_view.html 을 열면 '둘 다 / 새로만 / 예전만 / 전체' 버튼으로 걸러 볼 수 있다.

2) 직접 입력해서 보기: 모델에 문장을 넣고 찾은 이름을 바로 출력한다.
   python tools/view_ner.py --ner LA2CA/detact_ner_large --text "민수야 내일 지연이랑 같이 가자"
   python tools/view_ner.py --ner LA2CA/detact_ner_large          # 대화형 입력 (빈 줄이면 종료)

HTML 에는 실제 대화와 이름이 그대로 들어간다. 로컬에서만 보고 공유·업로드하지 말 것.
"""
import argparse
import html
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from kakao_convert import align, find_dir, read  # noqa: E402


def names(orig, removed):
    sp = align(orig, removed)
    return [] if sp is None else [(s, e) for s, e, lab in sp if lab == "PER"]


def render(text, new, old):
    """글자마다 표시: 새로 찾은 곳은 초록 배경, 예전에 찾은 곳은 주황 밑줄."""
    out = []
    for i, ch in enumerate(text):
        cls = []
        if any(s <= i < e for s, e in new):
            cls.append("n")
        if any(s <= i < e for s, e in old):
            cls.append("o")
        c = "<br>" if ch == "\n" else html.escape(ch)
        out.append(f'<span class="{" ".join(cls)}">{c}</span>' if cls else c)
    return "".join(out)


PAGE = """<!doctype html><html lang="ko"><meta charset="utf-8"><title>NER 결과 확인</title>
<style>
body{font-family:system-ui,'Noto Sans KR',sans-serif;margin:24px;background:#fafaf7;color:#1a1a1a}
h1{font-size:22px} .sum{margin:8px 0 16px;color:#444}
button{margin-right:6px;padding:6px 12px;border:1px solid #bbb;border-radius:8px;background:#fff;cursor:pointer}
button.on{background:#1f3158;color:#fff}
table{border-collapse:collapse;width:100%} td{border-bottom:1px solid #e3e3dc;padding:6px 8px;vertical-align:top}
td.k{width:70px;color:#666;font-size:13px} .n{background:#bfe8c4} .o{text-decoration:underline 3px #e07a2f}
.legend span{padding:2px 6px;margin-right:10px}
</style>
<h1>NER 결과 확인 (실제 개인정보 포함 · 공유 금지)</h1>
<div class="legend"><span class="n">새 NER 이 찾은 이름</span><span class="o">예전 제거 데이터의 이름</span></div>
<div class="sum">%SUMMARY%</div>
<div><button data-f="all" class="on">전체</button><button data-f="both">둘 다</button><button data-f="new">새로만</button><button data-f="old">예전만</button><button data-f="none">이름 없음</button></div>
<table>%ROWS%</table>
<script>
document.querySelectorAll('button').forEach(b=>b.onclick=()=>{
 document.querySelectorAll('button').forEach(x=>x.classList.toggle('on',x===b));
 const f=b.dataset.f; document.querySelectorAll('tr').forEach(r=>r.style.display=(f==='all'||r.dataset.k.split(' ').includes(f))?'':'none');});
</script></html>"""


def build_html(a):
    orig = read(os.path.join(find_dir(a.orig, "오리지널"), f"{a.split}.jsonl"))
    new = read(os.path.join(find_dir(a.new, "제거"), f"{a.split}.jsonl"))
    old = read(os.path.join(find_dir(a.old, "제거"), f"{a.split}.jsonl")) if a.old else [None] * len(orig)
    rows, stat = [], {"both": 0, "new": 0, "old": 0, "none": 0}
    for t, n, o in zip(orig, new, old):
        sn, so = names(t, n), (names(t, o) if o is not None else [])
        ov = lambda x, ys: any(x[0] < y[1] and y[0] < x[1] for y in ys)
        kinds = set()
        if any(ov(x, so) for x in sn):
            kinds.add("both")
        if any(not ov(x, so) for x in sn):
            kinds.add("new")
        if any(not ov(x, sn) for x in so):
            kinds.add("old")
        if not kinds:
            kinds.add("none")
        for k in kinds:
            stat[k] += 1
        rows.append((kinds, t, sn, so))
    rng = random.Random(a.seed)
    named = [r for r in rows if r[0] != {"none"}]
    plain = [r for r in rows if r[0] == {"none"}]
    pick = rng.sample(named, min(a.n, len(named))) + rng.sample(plain, min(a.n // 10, len(plain)))
    body = "".join(f'<tr data-k="{" ".join(sorted(k))}"><td class="k">{"·".join(sorted(k))}</td><td>{render(t, sn, so)}</td></tr>'
                   for k, t, sn, so in pick)
    summary = (f"{a.split} {len(rows)}줄 중 이름이 있는 줄: 둘 다 찾음 {stat['both']} · 새 NER 만 {stat['new']} · "
               f"예전만 {stat['old']} · 이름 없음 {stat['none']}  (표시: 이름 있는 줄 {min(a.n, len(named))}개 + 없는 줄 일부, 무작위)")
    open(a.out, "w", encoding="utf-8").write(PAGE.replace("%SUMMARY%", html.escape(summary)).replace("%ROWS%", body))
    print(summary)
    print(f"저장: {os.path.abspath(a.out)}  <- 브라우저로 열기 (공유 금지)")


def interactive(a):
    import torch
    from pipeline.ner import HFTagger
    from pipeline.name_filter import is_not_name
    from pipeline.pii import regex_spans
    tg = HFTagger({"person_labels": ["PS", "PER"], "ps_bias": a.ps_bias, "max_len": 256},
                  "cuda" if torch.cuda.is_available() else "cpu")
    tg.load(a.ner)

    def show(t):
        found = tg.predict([t])[0]
        kept = [(s, e) for s, e in found if a.no_name_filter or not is_not_name(t[s:e])]
        dropped = [t[s:e] for s, e in found if (s, e) not in kept]
        sp = sorted([(s, e, "이름") for s, e in kept] + [(s, e, lab) for s, e, lab in regex_spans(t)])
        marked, last = "", 0
        for s, e, lab in sp:
            marked += t[last:s] + f"[{t[s:e]}:{lab}]"
            last = e
        print(marked + t[last:] + (f"   (필터로 제외: {', '.join(dropped)})" if dropped else ""))

    if a.text:
        show(a.text)
        return
    print("문장을 입력하세요 (빈 줄이면 종료)")
    while True:
        t = input("> ").strip()
        if not t:
            break
        show(t)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--orig", help="오리지널 폴더가 있는 상위 폴더")
    ap.add_argument("--new", help="새 제거 폴더가 있는 상위 폴더 (make_abc.py 출력)")
    ap.add_argument("--old", help="(선택) 비교할 예전 제거 폴더의 상위 폴더")
    ap.add_argument("--split", default="test", choices=["train", "test"])
    ap.add_argument("--n", type=int, default=300, help="보여줄 '이름 있는 줄' 수")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="ner_view.html")
    ap.add_argument("--ner", help="직접 입력 모드: NER 모델 폴더 또는 허브 id")
    ap.add_argument("--text", help="직접 입력 모드: 확인할 문장 하나")
    ap.add_argument("--ps-bias", type=float, default=0.0)
    ap.add_argument("--no-name-filter", action="store_true", help="직접 입력 모드에서 채팅체 오탐 필터를 끈다")
    a = ap.parse_args()
    if a.ner:
        interactive(a)
    elif a.orig and a.new:
        build_html(a)
    else:
        ap.error("--orig 와 --new 를 주거나(데이터 보기), --ner 를 주세요(직접 입력)")


if __name__ == "__main__":
    main()
