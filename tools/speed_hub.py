#!/usr/bin/env python3
"""공개 모델과 우리 모델(M8)의 CPU 속도를 같은 조건으로 잰다 (GPU 끔, 숫자만 출력).

  python tools/speed_hub.py --ours m8=./ner_v16_distill --hub-reg all --threads 4 --out results/speed_hub.json

입력: pi_bench 와 같은 채팅 말투 합성 문장 1,000개 (가상 이름). 실제 대화는 쓰지 않는다.
재는 것: 한 줄씩 넣을 때의 지연(앞 100줄의 중앙값), 32줄씩 묶을 때의 처리량(줄/초), 매개변수 수.
모두 8비트 양자화 없이(fp32) 잰다 (논문 표 6의 M8 값은 양자화를 한 값이므로 여기 값과 다름).
"""
import argparse
import json
import os
import statistics
import sys
import time

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def n_params(obj):
    for name in ("model", "sess"):
        m = getattr(obj, name, None)
        if m is not None and hasattr(m, "parameters"):
            try:
                return sum(p.numel() for p in m.parameters())
            except Exception:  # noqa: BLE001
                return None
    return None


def bench(predict, lines, n_single=100, batch=32):
    predict(lines[:batch])  # 데우기
    lat = []
    for t in lines[:n_single]:
        t0 = time.perf_counter()
        predict([t])
        lat.append(1000 * (time.perf_counter() - t0))
    t0 = time.perf_counter()
    for i in range(0, len(lines), batch):
        predict(lines[i:i + batch])
    dt = time.perf_counter() - t0
    return {"ms_single_median": round(statistics.median(lat), 2), "lines_per_s": round(len(lines) / dt, 1)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ours", default="", help="이름=폴더 (우리 모델, 줄 단위 판단까지 같은 조건으로 잼)")
    ap.add_argument("--hub-reg", default="all")
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--purge", action="store_true")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    import torch
    torch.set_num_threads(a.threads)
    from pi_bench import synth_with_gold
    lines = [t for t, _ in synth_with_gold(a.n, seed=0)]
    res = {}
    for item in [x for x in a.ours.split(",") if x]:
        lab, path = item.split("=", 1)
        import pipeline.ner as N
        from combo_search import decode
        from final_compare import post
        from pipeline.ner import HFTagger
        N.JOIN_SPACE = True
        tg = HFTagger({"person_labels": ["PS", "PER"], "max_len": 256}, "cpu")
        tg.load(path)

        def pred(b, tg=tg):
            with torch.inference_mode():
                return decode(b, tg.token_probs(b), 0.8, post)
        r = bench(pred, lines)
        r["params_m"] = round(sum(p.numel() for p in tg.model.parameters()) / 1e6, 1)
        res[lab] = r
        print(f"{lab:<8} 매개변수 {r['params_m']}M  한 줄 {r['ms_single_median']} ms  묶음 {r['lines_per_s']} 줄/초", flush=True)
        del tg
    import hub_models as HM
    for key in HM.keys(a.hub_reg):
        try:
            m = HM.load(key, "cpu")
            r = bench(m.predict, lines)
            p = n_params(m)
            r["params_m"] = round(p / 1e6, 1) if p else None
            res[key] = r
            print(f"{key:<8} 매개변수 {r['params_m']}M  한 줄 {r['ms_single_median']} ms  묶음 {r['lines_per_s']} 줄/초", flush=True)
            del m
        except Exception as e:  # noqa: BLE001
            res[key] = {"error": f"{type(e).__name__}: {str(e)[:200]}"}
            print(f"{key:<8} 실패: {res[key]['error']}", flush=True)
        if a.purge:
            HM.purge(key)
    if a.out:
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        json.dump(res, open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        print(f"저장: {a.out}")


if __name__ == "__main__":
    main()
