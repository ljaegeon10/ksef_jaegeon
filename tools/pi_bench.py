#!/usr/bin/env python3
"""작은 기기(라즈베리 파이 5 등)에서 최종 구성의 속도·메모리·정확도를 잰다. 인터넷 없이, CPU 만으로. 숫자만 출력.

  python3 tools/pi_bench.py --model ./ner_v16_distill --n 1000 --threads 4

평가 문장: 실제 대화가 아니라 채팅 말투 합성 문장(가상 이름, 이름 없는 줄 포함)을 그 자리에서 만든다. 그래서 기기에 실제 대화를
옮기지 않아도 되고, 이름 위치를 알고 있으므로 정밀도·재현율도 함께 잰다 (합성 문장이라 실제보다 쉬운 값).
재는 것 (기본 모델과 8비트 양자화 모델 각각)
  불러오기 시간, 메모리(최대 상주 메모리), 한 줄씩 넣을 때의 지연(중앙값·95%), 묶음 처리량(줄/초)과 1만 3천 줄 예상 시간,
  합성 문장에서의 P/R/F1, 기본 모델과 양자화 모델의 결과 일치율.
"""
import argparse
import json
import os
import platform
import statistics
import sys
import time
from collections import defaultdict

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))


def synth_with_gold(n, seed=0):
    """chat_ner 의 생성기로 (줄, 이름 구간) 을 만든다."""
    from pipeline import chat_ner
    lab = {"O": 0, "B-PS": 1, "I-PS": 2}
    rows = chat_ner.make(n, defaultdict(int, lab), seed=seed)
    out = []
    for r in rows:
        toks, tags = r["tokens"], r["ner_tags"]
        t = "".join(toks)
        sp, cur, pos = [], None, 0
        for tok, g in zip(toks, tags):
            s, e = pos, pos + len(tok)
            if g == 1:
                if cur:
                    sp.append(tuple(cur))
                cur = [s, e]
            elif g == 2 and cur:
                cur[1] = e
            else:
                if cur:
                    sp.append(tuple(cur))
                cur = None
            pos = e
        if cur:
            sp.append(tuple(cur))
        out.append((t, sp))
    return out


def rss_mb():
    """최대 상주 메모리(MB). 리눅스·맥은 resource, 윈도는 psutil(있으면)의 최대 작업 집합."""
    try:
        import resource
        r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return r / 1024 / (1024 if sys.platform == "darwin" else 1)  # 리눅스: KB, 맥: 바이트
    except ImportError:
        try:
            import psutil
            m = psutil.Process().memory_info()
            return getattr(m, "peak_wset", m.rss) / 2**20
        except ImportError:
            return float("nan")


def run(model, data, quantize, threads, n_single):
    from pipeline.deid_api import Deidentifier
    lines = [t for t, _ in data]
    t0 = time.perf_counter()
    d = Deidentifier(model, quantize=quantize, threads=threads)
    load = time.perf_counter() - t0
    d.find(lines[:16])  # 데우기
    lat = []
    for t in lines[:n_single]:
        s = time.perf_counter()
        d.find([t])
        lat.append((time.perf_counter() - s) * 1000)
    s = time.perf_counter()
    found = d.find(lines)
    thr = len(lines) / (time.perf_counter() - s)
    pred = [[(a, b) for a, b, lab in sp if lab == "PER"] for sp in found]
    tp = sum(len(set(g) & set(p)) for (_, g), p in zip(data, pred))
    npd, ng = sum(map(len, pred)), sum(len(g) for _, g in data)
    P, R = tp / max(1, npd), tp / max(1, ng)
    lat.sort()
    return pred, {"불러오기(초)": round(load, 1), "최대 메모리(MB)": round(rss_mb()), "한 줄 지연 중앙값(ms)": round(statistics.median(lat), 1),
                  "한 줄 지연 95%(ms)": round(lat[int(0.95 * len(lat)) - 1], 1), "묶음 처리량(줄/초)": round(thr, 1),
                  "1만 3천 줄 예상(분)": round(12979 / thr / 60, 1),
                  "합성 문장 P/R/F1": f"{P:.3f}/{R:.3f}/{(2 * P * R / (P + R) if P + R else 0):.3f}"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--n", type=int, default=1000, help="묶음 처리량을 잴 합성 줄 수")
    ap.add_argument("--single", type=int, default=100, help="한 줄씩 지연을 잴 줄 수")
    ap.add_argument("--threads", type=int, default=None)
    ap.add_argument("--only", default="both", choices=["both", "fp32", "int8"])
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    import torch
    import transformers
    size = sum(os.path.getsize(os.path.join(a.model, f)) for f in os.listdir(a.model)) / 2**30
    info = {"기기": platform.machine(), "운영체제": platform.platform(), "CPU 수": os.cpu_count(), "파이썬": platform.python_version(),
            "torch": torch.__version__, "transformers": transformers.__version__, "스레드": a.threads or torch.get_num_threads(),
            "모델 폴더 크기(GB)": round(size, 2)}
    try:
        mem = [l for l in open("/proc/meminfo") if l.startswith("MemTotal")][0].split()[1]
        info["전체 메모리(GB)"] = round(int(mem) / 2**20, 1)
    except OSError:
        pass
    info["CPU 이름"] = platform.processor() or ""
    try:
        info["CPU 이름"] = [l.split(":", 1)[1].strip() for l in open("/proc/cpuinfo") if l.startswith(("model name", "Model"))][0]
    except (OSError, IndexError):
        pass
    print(json.dumps(info, ensure_ascii=False, indent=1), flush=True)
    data = synth_with_gold(a.n, seed=7)
    info["합성 줄 평균 글자 수"] = round(sum(len(t) for t, _ in data) / len(data), 1)
    print(f"합성 줄 {len(data)}개, 평균 {info['합성 줄 평균 글자 수']}글자", flush=True)
    res, preds = {}, {}
    for name, q in (("기본(fp32)", False), ("8비트 양자화", True)):
        if (a.only == "fp32" and q) or (a.only == "int8" and not q):
            continue
        preds[name], res[name] = run(a.model, data, q, a.threads, a.single)
        print(f"\n[{name}] " + json.dumps(res[name], ensure_ascii=False), flush=True)
    if len(preds) == 2:
        p1, p2 = preds.values()
        same = sum(set(x) == set(y) for x, y in zip(p1, p2)) / len(p1)
        print(f"\n두 모델의 줄별 결과 일치율: {same:.3f}")
        res["일치율"] = round(same, 3)
    if a.out:
        json.dump({"info": info, "results": res}, open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
