#!/usr/bin/env python3
"""대화방 단위로 처리할 때 정밀도 0.8·재현율 0.9 를 동시에 넘는 구성을 찾는다 (숫자만 출력).

  python tools/room_lab.py --models v16=./ner_v16_distill,n11=./ner_v11_nikl,ps=./ner_v13_ps,v14=./ner_v14_sns ^
      --sets "R1=C:\\ksef_data\\ksef_clean|...\\gold\\gold.json|all,R2=...,R3=...,P1=...,P2=..." --pick R1,R2 --check R3

왜: 비식별화는 실제로는 대화방(또는 대화 묶음) 하나를 통째로 처리한다. 그러면 한 줄만 보고는 알 수 없는 증거를 쓸 수 있다:
같은 말이 대화 전체에서 어떻게 쓰이는지. 이름은 여러 줄에서 이름처럼 쓰이고, 일반 낱말은 대부분의 줄에서 낱말로 쓰인다.

구성 = (줄 단위 판단) × (대화 단위 판단). 모든 구성에 같은 후처리(끝말 정리 A, 공백 든 이름 묶기, 채팅 필터)를 먼저 한다.
  줄 단위   v16 기준값 0.5~0.8 / v16·n11 확률 평균 / 검토식(한 모델이 찾고 다른 모델이 확률 기준 이상일 때만 남김)
  대화 단위 없음 / 전파(3번 이상·절반 이상 이름으로 잡힌 말을 놓친 자리에 채움) / 전파 + 걸러내기(5번 이상 나왔는데 이름으로
            잡힌 비율이 0.3 미만인 말은 버림) / 투표(새 방법): 대화 전체에서 2번 이상 나온 말마다, 그 말이 나온 모든 자리의
            v16 인명 확률을 평균한다. 평균이 hi 이상이면 그 말을 모든 자리에서 이름으로, lo 미만이면 모든 자리에서 이름이 아닌
            것으로 정한다 (그 사이면 줄 단위 판단을 그대로 둔다). 한 줄의 판단이 아니라 대화 전체의 다수결로 정하는 것.
고르는 규칙 (미리 정함): --pick 세트 모두에서 P ≥ 0.80 이고 R ≥ 0.90 인 구성 중, 그 세트들의 F1 최솟값이 가장 큰 것
  (같으면 모델 수가 적은 것). 없으면 목표에 가장 덜 모자란 것을 보인다. 고른 구성을 --check 세트에서 잰다 (고르기에 쓰지 않음).
대화 단위 판단의 바탕(대화 전체)은 각 세트의 원문 파일 전체(train + test)다.
"""
import argparse
import json
import os
import re
import sys
from collections import Counter, defaultdict

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from combo_search import avg_probs, decode  # noqa: E402
from eval_gold import score, span_conf, strip  # noqa: E402
from gold_label import line_hash  # noqa: E402
from make_abc import find_dir, read  # noqa: E402
from pipeline.name_filter import is_not_name  # noqa: E402
from pipeline.recall import apply_name_list, auto_name_list, drop_names, rare_name_list, trim_suffix  # noqa: E402

HG = re.compile(r"[가-힣]")


def load(spec):
    """'이름=src|gold|split' -> (이름, 원문 묶음 id, 원문 전체 줄, 정답 줄의 원문 안 번호, 정답)."""
    name, rest = spec.split("=", 1)
    src, gold_path, split = rest.split("|")
    g = json.load(open(gold_path, encoding="utf-8"))
    from_split = (g.get("meta") or {}).get("from_split") or "test"
    d = find_dir(src, "오리지널")
    train = read(os.path.join(d, "train.jsonl")) if os.path.exists(os.path.join(d, "train.jsonl")) else []
    test = read(os.path.join(d, "test.jsonl")) if os.path.exists(os.path.join(d, "test.jsonl")) else []
    corpus = train + test
    off = 0 if from_split == "train" else len(train)
    part = train if from_split == "train" else test
    rows = [r for r in g["lines"] if r["done"] and (split == "all" or r["split"] == split)]
    bad = [r for r in rows if r["i"] >= len(part) or line_hash(part[r["i"]]) != r["h"]]
    if bad:
        raise SystemExit(f"{name}: 정답 {len(bad)}줄이 원문과 맞지 않습니다")
    return name, d, corpus, [off + r["i"] for r in rows], [[tuple(s) for s in r["spans"]] for r in rows]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", required=True, help="--base 모델은 꼭 있어야 함 (투표의 바탕 확률)")
    ap.add_argument("--base", default="v16", help="줄 단위 판단과 투표의 바탕 모델 이름 (--models 안의 것)")
    ap.add_argument("--sets", required=True)
    ap.add_argument("--pick", required=True, help="고르기에 쓸 세트 이름들, 쉼표로")
    ap.add_argument("--check", default="", help="고른 구성을 한 번 잴 세트 이름들, 쉼표로")
    ap.add_argument("--min-p", type=float, default=0.80)
    ap.add_argument("--min-r", type=float, default=0.90)
    ap.add_argument("--top", type=int, default=15)
    ap.add_argument("--show", default="", help="표에 꼭 보일 구성 이름들, 세미콜론으로")
    ap.add_argument("--out", default=None, help="모든 구성의 결과를 저장할 json (나중에 다시 재지 않고 꺼내 보기)")
    ap.add_argument("--device", default=None)
    a = ap.parse_args()

    import torch
    import pipeline.ner as N
    from pipeline.ner import HFTagger, split_spec
    N.JOIN_SPACE = True
    device = a.device or ("cuda" if torch.cuda.is_available() else "cpu")
    models = [x.split("=", 1) for x in a.models.split(",")]
    labs = [m for m, _ in models]
    sets = [load(x) for x in a.sets.split(",")]
    corpora = {}
    for name, d, corpus, idx, G in sets:
        corpora.setdefault(d, corpus)
    print(f"세트 {len(sets)}개, 원문 묶음 {len(corpora)}개 ({', '.join(str(len(c)) + '줄' for c in corpora.values())})", flush=True)

    probs = {}
    for lab, path in models:
        path, person = split_spec(path)
        tg = HFTagger({"person_labels": person, "max_len": 256}, device)
        tg.load(path)
        with torch.inference_mode():
            for d, corpus in corpora.items():
                probs[(d, lab)] = tg.token_probs(corpus)
        del tg
        if device.startswith("cuda"):
            torch.cuda.empty_cache()
        print(f"확률 계산: {lab}", flush=True)

    def post(t, sp):
        sp = [z for z in (strip(t, s, e) for s, e in sp) if z]
        sp = trim_suffix(t, sp, "A")
        return [(s, e) for s, e in sp if not is_not_name(t[s:e])]

    # ---- 줄 단위 구성: 원문 묶음 전체의 예측 ----
    B = a.base
    line_cfg = {}
    for th in (0.5, 0.6, 0.7, 0.8):
        line_cfg[f"{B} @{th}"] = (1, lambda d, th=th: decode(corpora[d], probs[(d, B)], th, post))
    if "n11" in labs:
        for th in (0.5, 0.6, 0.7):
            line_cfg[f"평균 {B}+n11 @{th}"] = (2, lambda d, th=th: decode(corpora[d], avg_probs([probs[(d, B)], probs[(d, "n11")]]), th, post))

    def cascade(d, p_, r_, th):
        base = decode(corpora[d], probs[(d, p_)], 0.5, post)
        return [[(s, e) for s, e in sp if span_conf(*probs[(d, r_)][k], s, e) >= th] for k, sp in enumerate(base)]
    for p_, r_, ths in ((B, "n11", (0.1, 0.3, 0.5)), (B, "v14", (0.3,)), ("ps", "v14", (0.3,)), ("ps", "n11", (0.1,))):
        if p_ in labs and r_ in labs:
            for th in ths:
                line_cfg[f"검토 {p_}→{r_} @{th}"] = (2, lambda d, p_=p_, r_=r_, th=th: cascade(d, p_, r_, th))

    # ---- 대화 단위 구성 ----
    def vote(d, P, hi, lo):
        corpus, pr = corpora[d], probs[(d, B)]
        words = Counter(t[s:e] for t, sp in zip(corpus, P) for s, e in sp if 2 <= e - s <= 4 and HG.match(t[s]))
        occ = defaultdict(list)  # 말 -> [(줄, 시작, 끝)] (낱말 처음에 나온 자리)
        for k, t in enumerate(corpus):
            for n in (4, 3, 2):
                for i in range(len(t) - n + 1):
                    w = t[i:i + n]
                    if w in words and (i == 0 or not HG.match(t[i - 1])):
                        occ[w].append((k, i, i + n))
        yes, no = set(), set()
        for w, lst in occ.items():
            if len(lst) < 2:
                continue
            m = sum(span_conf(*pr[k], s, e) for k, s, e in lst) / len(lst)
            if m >= hi:
                yes.add(w)
            elif m < lo:
                no.add(w)
        out = [[(s, e) for s, e in sp if t[s:e] not in no] for t, sp in zip(corpus, P)]
        return apply_name_list(corpus, out, yes)[0]

    room_cfg = {"없음": lambda d, P: P,
                "전파": lambda d, P: apply_name_list(corpora[d], P, auto_name_list(corpora[d], P, 3, 0.5))[0],
                "전파+걸러내기": lambda d, P: drop_names(corpora[d], apply_name_list(corpora[d], P, auto_name_list(corpora[d], P, 3, 0.5))[0],
                                                    rare_name_list(corpora[d], P, 5, 0.3))[0]}
    for hi, lo in ((0.5, 0.2), (0.5, 0.3), (0.6, 0.3), (0.5, 0.0)):
        room_cfg[f"투표 {hi}/{lo}"] = (lambda hi=hi, lo=lo: lambda d, P: vote(d, P, hi, lo))()

    res, nmod = {}, {}
    for ln, (nm_, fn) in line_cfg.items():
        base = {d: fn(d) for d in corpora}
        for rn, rf in room_cfg.items():
            key = f"{ln} + {rn}"
            nmod[key] = nm_
            res[key] = {}
            for d in corpora:
                P = rf(d, base[d])
                for name, dd, _, idx, G in sets:
                    if dd == d:
                        res[key][name] = score(G, [P[i] for i in idx])
    names = [s[0] for s in sets]
    pick_s = [x for x in a.pick.split(",") if x]
    check_s = [x for x in a.check.split(",") if x]

    def short(k):
        return sum(max(0, a.min_p - res[k][s]["P"]) + max(0, a.min_r - res[k][s]["R"]) for s in pick_s)
    ok = [k for k in res if short(k) == 0]
    order = sorted(ok, key=lambda k: (min(res[k][s]["F1"] for s in pick_s), -nmod[k]), reverse=True) if ok else \
        sorted(res, key=lambda k: (short(k), -min(res[k][s]["F1"] for s in pick_s)))
    w = max(len(k) for k in res)
    print(f"\n[구성 {len(res)}개] 고르기 세트 {pick_s} 모두 P ≥ {a.min_p}, R ≥ {a.min_r} 인 구성 {len(ok)}개" +
          ("" if ok else " -> 없음. 목표에 가장 덜 모자란 순") + "  (칸 = P / R / F1)")
    print(f"{'구성':<{w}}  " + "".join(f"{s:>20}" for s in names))
    for k in order[:a.top]:
        print(f"{k:<{w}}  " + "".join(f"{res[k][s]['P']:>8.3f}/{res[k][s]['R']:.3f}/{res[k][s]['F1']:.3f}" for s in names))
    print("\n[참고] 대화 단위 판단 없이 줄 단위만 (기준값 0.5) 와 지금의 최종 설정:")
    for k in (f"{B} @0.5 + 없음", f"{B} @0.5 + 전파"):
        print(f"{k:<{w}}  " + "".join(f"{res[k][s]['P']:>8.3f}/{res[k][s]['R']:.3f}/{res[k][s]['F1']:.3f}" for s in names))
    want = [x.strip() for x in a.show.split(";") if x.strip()]
    if want:
        print("\n[보여 달라고 한 구성]")
        for k in want:
            if k in res:
                print(f"{k:<{w}}  " + "".join(f"{res[k][s]['P']:>8.3f}/{res[k][s]['R']:.3f}/{res[k][s]['F1']:.3f}" for s in names))
            else:
                print(f"{k:<{w}}  (없는 구성 이름)")
    one = [k for k in ok if nmod[k] == 1]  # 모델 하나 조건 (미리 정한 두 번째 규칙: 목표를 넘는 모델 하나짜리 중 F1 최솟값 최고)
    print(f"\n[모델 하나로 목표를 넘는 구성] {len(one)}개")
    for k in sorted(one, key=lambda k: min(res[k][s]["F1"] for s in pick_s), reverse=True)[:8]:
        print(f"{k:<{w}}  " + "".join(f"{res[k][s]['P']:>8.3f}/{res[k][s]['R']:.3f}/{res[k][s]['F1']:.3f}" for s in names))
    if one:
        k1 = max(one, key=lambda k: min(res[k][s]["F1"] for s in pick_s))
        print(f"[모델 하나 조건으로 고른 구성] {k1}")
        for s in check_s:
            r = res[k1][s]
            hit = r["P"] >= a.min_p and r["R"] >= a.min_r
            print(f"  확인 {s}: P {r['P']:.3f} / R {r['R']:.3f} / F1 {r['F1']:.3f}  -> {'목표 달성' if hit else '목표 미달'}")
    if a.out:
        json.dump({"sets": names, "models": nmod, "results": res}, open(a.out, "w", encoding="utf-8"), ensure_ascii=False)
    if ok:
        k = order[0]
        print(f"\n[고른 구성] {k}")
        for s in check_s:
            r = res[k][s]
            hit = r["P"] >= a.min_p and r["R"] >= a.min_r
            print(f"  확인 {s}: P {r['P']:.3f} / R {r['R']:.3f} / F1 {r['F1']:.3f}  -> {'목표 달성' if hit else '목표 미달'}")
    else:
        print("\n[고른 구성] 없음 (목표를 넘는 구성이 없음)")


if __name__ == "__main__":
    main()
