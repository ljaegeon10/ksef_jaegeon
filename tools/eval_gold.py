#!/usr/bin/env python3
"""사람이 단 카톡 정답(gold.json)으로 이름 탐지를 공정하게 평가한다.

  python tools/eval_gold.py --src C:\\ksef_data\\ksef_clean --gold C:\\ksef_data\\gold\\gold.json \\
      --ner v2=./ner_v2_chat,old=C:\\경로\\checkpoint-XXXX --names C:\\ksef_data\\names\\names.json --split dev

각 NER 마다 세 가지를 잰다.
  NER 단독        모델 출력 그대로
  NER + 필터      채팅체 오탐 규칙(ㅇㅃㄴ, 야야야 …)을 거친 것
  NER + 사전      실제 파이프라인 (검수한 이름 사전 + NER + 필터, make_abc.py --names 와 같음)
  NER + 사전(엄격) 사전에 없는(검수 안 된) NER 판단은 버림 (make_abc.py --names --strict-names 와 같음)
--ner 의 경로는 모델 폴더면 되고, Hugging Face 캐시 폴더(models--소유자--이름/snapshots/<해시>)도 된다.
점수: 이름 구간이 정답과 정확히 같을 때만 맞음(정확), 겹치기만 해도 맞음(겹침) 두 가지.
--split dev 로 설정(ps_bias 등)을 고르고, test 는 마지막에 한 번만 잴 것. --sweep 은 dev 에서만 쓸 것.
출력에는 숫자만 나오고 이름·대화는 나오지 않는다.
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gold_label import line_hash  # noqa: E402
from make_abc import find_dir, read  # noqa: E402
from pipeline.name_filter import is_not_name  # noqa: E402
from pipeline.pii import Detector, load_names  # noqa: E402


def strip(t, s, e):
    x = t[s:e]
    if not x.strip():
        return None
    s += len(x) - len(x.lstrip())
    return s, s + len(x.strip())


def score(gold, pred):
    """gold, pred: 줄마다 (시작, 끝) 리스트. 정확 일치와 겹침 일치 P/R/F1."""
    tp = ng = npd = otp_p = otp_g = 0
    for g, p in zip(gold, pred):
        g, p = set(map(tuple, g)), set(map(tuple, p))
        ng += len(g)
        npd += len(p)
        tp += len(g & p)
        otp_p += sum(any(s < y and x < e for x, y in g) for s, e in p)
        otp_g += sum(any(s < y and x < e for x, y in p) for s, e in g)

    def f(pr, rc):
        return 2 * pr * rc / (pr + rc) if pr + rc else 0.0
    P, Rc = tp / max(1, npd), tp / max(1, ng)
    oP, oR = otp_p / max(1, npd), otp_g / max(1, ng)
    return {"P": P, "R": Rc, "F1": f(P, Rc), "P_overlap": oP, "R_overlap": oR, "F1_overlap": f(oP, oR),
            "gold": ng, "pred": npd}


class Fixed:
    """이미 계산한 NER 결과를 Detector 에 넘기기 위한 껍데기."""
    def __init__(self, spans):
        self.spans = spans

    def predict(self, lines):
        return self.spans


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--gold", required=True)
    ap.add_argument("--ner", required=True, help="이름=경로 를 쉼표로 (예: v2=./ner_v2_chat,old=C:\\...\\checkpoint-3000)")
    ap.add_argument("--names", default=None, help="검수한 이름 사전 (있으면 'NER + 사전' 도 잰다)")
    ap.add_argument("--split", default="dev", choices=["dev", "test", "all"])
    ap.add_argument("--ps-bias", type=float, default=0.0)
    ap.add_argument("--sweep", action="store_true", help="dev 에서 ps_bias 0~3 을 바꿔 가며 잰다")
    ap.add_argument("--pair", default=None, help="두 NER 을 합친 방식도 잰다: 주모델+보조모델 (예: v4+v2, --ner 의 이름으로). "
                                                 "합집합 = 둘 중 하나라도 찾으면, 합의 = 검수 안 된 것은 둘 다 찾을 때만")
    ap.add_argument("--device", default=None)
    ap.add_argument("--out", default=None, help="결과 json 경로")
    a = ap.parse_args()
    if a.sweep and a.split != "dev":
        ap.error("--sweep 은 --split dev 에서만 쓰세요 (test 로 설정을 고르면 점수가 부풀려짐)")

    import torch
    from pipeline.ner import HFTagger
    device = a.device or ("cuda" if torch.cuda.is_available() else "cpu")
    lines_all = read(os.path.join(find_dir(a.src, "오리지널"), "test.jsonl"))
    g = json.load(open(a.gold, encoding="utf-8"))
    rows = [r for r in g["lines"] if r["done"] and (a.split == "all" or r["split"] == a.split)]
    bad = [r for r in rows if r["i"] >= len(lines_all) or line_hash(lines_all[r["i"]]) != r["h"]]
    if bad:
        raise SystemExit(f"정답 {len(bad)}줄이 --src 의 test 와 맞지 않습니다. 정답을 만들 때 쓴 정리본을 주세요.")
    lines = [lines_all[r["i"]] for r in rows]
    gold = [[tuple(s) for s in r["spans"]] for r in rows]
    names = load_names(a.names) if a.names else None
    print(f"정답 {len(rows)}줄 ({a.split}), 정답 이름 {sum(map(len, gold))}개")

    res, raws = {}, {}
    for item in a.ner.split(","):
        label, path = item.split("=", 1) if "=" in item else (os.path.basename(item.rstrip("/\\")), item)
        ner = HFTagger({"person_labels": ["PS", "PER"], "ps_bias": a.ps_bias, "max_len": 256}, device)
        ner.load(path)
        for b in ([-2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0] if a.sweep else [a.ps_bias]):  # 음수 = 이름을 덜 잡음(정밀도↑)
            ner.ps_bias = b
            raw = [[x for x in (strip(t, s, e) for s, e in sp) if x] for t, sp in zip(lines, ner.predict(lines))]
            filt = [[(s, e) for s, e in sp if not is_not_name(t[s:e])] for t, sp in zip(lines, raw)]
            raws[label] = raw
            key = f"{label} ({ner.mode}" + (f", bias {b:+.1f})" if a.sweep or b else ")")
            res[f"{key} NER 단독"] = score(gold, raw)
            res[f"{key} NER + 필터"] = score(gold, filt)
            if names:
                det = Detector(Fixed(raw), names=names)
                pipe = [[(s, e) for s, e, lab in sp if lab == "PER"] for sp in det.detect_many(lines)]
                res[f"{key} NER + 사전"] = score(gold, pipe)
                det = Detector(Fixed(raw), names=names, strict=True)
                pipe = [[(s, e) for s, e, lab in sp if lab == "PER"] for sp in det.detect_many(lines)]
                res[f"{key} NER + 사전(엄격)"] = score(gold, pipe)
        del ner
        if device.startswith("cuda"):
            torch.cuda.empty_cache()

    if a.pair and names and not a.sweep:
        for pr in a.pair.split(","):
            x, y = pr.split("+")
            for mode, title in (("keep", "합집합"), ("agree", "합의")):
                det = Detector(Fixed(raws[x]), names=names, ner2=Fixed(raws[y]), unreviewed=mode)
                pipe = [[(s, e) for s, e, lab in sp if lab == "PER"] for sp in det.detect_many(lines)]
                res[f"{x}+{y} 두 모델 {title} + 사전"] = score(gold, pipe)

    w = max(len(k) for k in res)
    print(f"\n{'':<{w}}  {'정확 P':>7} {'R':>6} {'F1':>6}  |  {'겹침 P':>7} {'R':>6} {'F1':>6}  | 예측 수")
    for k, v in res.items():
        print(f"{k:<{w}}  {v['P']:>7.3f} {v['R']:>6.3f} {v['F1']:>6.3f}  |  {v['P_overlap']:>7.3f} {v['R_overlap']:>6.3f} "
              f"{v['F1_overlap']:>6.3f}  | {v['pred']}")
    if a.out:
        json.dump({"split": a.split, "lines": len(rows), "results": res}, open(a.out, "w", encoding="utf-8"),
                  ensure_ascii=False, indent=1)
        print(f"저장: {a.out}")


if __name__ == "__main__":
    main()
