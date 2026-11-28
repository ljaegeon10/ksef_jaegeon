#!/usr/bin/env python3
"""이름 찾기 속도 재기 (숫자만 출력): 모델 하나 vs 여러 모델 평균, GPU 와 CPU.

  python tools/speed_test.py --models n11=./ner_v11_nikl,ps=./ner_v13_ps,v14=./ner_v14_sns,v16=./ner_v16_distill ^
      --src C:\\ksef_data\\public_eval\\klue --n 2000 --cpu-n 200 --out speed.json

줄마다 걸린 시간 = (모든 모델의 확률 계산 + 평균 + 후처리) / 줄 수. 모델을 불러오는 시간은 뺀다. 처음 한 묶음은 데우기로 버린다.
평가와 같은 함수(HFTagger.token_probs, combo_search.decode)를 쓴다.
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from combo_search import avg_probs, decode  # noqa: E402
from eval_gold import strip  # noqa: E402
from make_abc import find_dir, read  # noqa: E402
from pipeline.name_filter import is_not_name  # noqa: E402
from pipeline.recall import trim_suffix  # noqa: E402


def post(t, sp):
    sp = [z for z in (strip(t, s, e) for s, e in sp) if z]
    sp = trim_suffix(t, sp, "A")
    return [(s, e) for s, e in sp if not is_not_name(t[s:e])]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", required=True)
    ap.add_argument("--src", required=True, help="make_abc 꼴 폴더 (오리지널/test.jsonl)")
    ap.add_argument("--n", type=int, default=2000, help="GPU 에서 잴 줄 수")
    ap.add_argument("--cpu-n", type=int, default=200, help="CPU 에서 잴 줄 수 (0 이면 CPU 는 안 잼)")
    ap.add_argument("--groups", default=None, help="잴 묶음, 세미콜론으로 (예: n11;n11+ps+v14;v16). 없으면 모델마다 하나 + 전부")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    import torch
    import pipeline.ner as N
    from pipeline.ner import HFTagger
    N.JOIN_SPACE = True
    models = [x.split("=", 1) for x in a.models.split(",")]
    labs = [m for m, _ in models]
    groups = [g.split("+") for g in a.groups.split(";")] if a.groups else [[m] for m in labs] + [labs]
    lines_all = [t for t in read(os.path.join(find_dir(a.src, "오리지널"), "test.jsonl")) if t.strip()]
    res = {}
    devs = (["cuda"] if torch.cuda.is_available() else []) + (["cpu"] if a.cpu_n else [])
    for dev in devs:
        n = a.n if dev == "cuda" else a.cpu_n
        lines = (lines_all * (n // max(1, len(lines_all)) + 1))[:n]
        warm = lines[:32]
        tgs = {}
        for lab, path in models:
            if not any(lab in g for g in groups):
                continue
            tg = HFTagger({"person_labels": ["PS", "PER"], "max_len": 256}, dev)
            tg.load(path)
            tgs[lab] = tg
        if dev == "cuda":
            mem = torch.cuda.memory_allocated() / 2 ** 30
        for g in groups:
            with torch.inference_mode():
                for m in g:
                    tgs[m].token_probs(warm)
                if dev == "cuda":
                    torch.cuda.synchronize()
                t0 = time.perf_counter()
                per = [tgs[m].token_probs(lines) for m in g]
                decode(lines, avg_probs(per) if len(per) > 1 else per[0], 0.5, post)
                if dev == "cuda":
                    torch.cuda.synchronize()
                el = time.perf_counter() - t0
            key = f"{dev} {'+'.join(g)}"
            res[key] = {"줄": n, "초": round(el, 2), "줄당 ms": round(el * 1000 / n, 2), "1만 줄 예상(분)": round(el / n * 10000 / 60, 1)}
            print(f"{key:<28} {n}줄 {el:7.2f}초  줄당 {el * 1000 / n:7.2f} ms  1만 줄 약 {el / n * 10000 / 60:5.1f}분", flush=True)
        if dev == "cuda":
            print(f"  (GPU 메모리: 모델 {len(tgs)}개 올렸을 때 약 {mem:.1f} GB)")
        del tgs
        if dev == "cuda":
            torch.cuda.empty_cache()
    if a.out:
        json.dump(res, open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
