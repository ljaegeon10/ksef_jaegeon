#!/usr/bin/env python3
"""'자동 + 애매한 줄만 사람이 확인' 을 정답 세트로 흉내 낸다: 몇 % 의 줄만 보면 재현율 0.9 에 닿나. 숫자만 출력.

  python tools/review_sim.py --models v16=./ner_v16_distill,ps=./ner_v13_ps,n11=./ner_v11_nikl --main v16 ^
      --sets "새공개대화=C:\\ksef_data\\ext_kakao|C:\\ksef_data\\ext_gold2\\gold.json|all,..."

왜: 모델만으로는 처음 보는 대화에서 재현율이 0.82 근처에서 멈췄다 (조합·증류·전파·조사 떼기·틀 넣기 모두 시험).
남은 이름은 말뭉치에 한 번도 이름으로 나온 적 없는 이름이라, 문맥을 사람처럼 읽어야 찾는다.
그렇다면 모든 줄을 사람이 보는 대신, 모델이 '애매하다'고 표시한 줄만 사람이 보면 얼마나 적게 보고도 목표에 닿는지 잰다.

흉내 내는 법: 최종 설정(--main 모델 + 끝말 정리 A + 공백 묶기 + 채팅 필터)의 결과에서, 줄을 아래 점수 순으로 위에서부터 사람이 본다고 친다.
사람이 본 줄은 정답대로 고쳐진다 (놓친 이름은 더하고 헛잡음은 지움). 본 줄의 비율마다 전체 P / R / F1 을 낸다.
  확률 애매       줄 안 토큰의 인명 확률이 0.5 에 가장 가까운 정도 (0.5 = 가장 애매)
  모델 의견 다름   --models 의 모델들이 그 줄에서 찾은 이름이 서로 다른 수 (+ 확률 애매 를 작은 가중치로)
  이름 후보 있음   위 둘 + 이름을 찾은 줄 (헛잡음을 지우려면 찾은 줄도 봐야 함)
  무작위          비교용 (아무 기준 없이 고르면 얼마나 봐야 하나)
"""
import argparse
import os
import random
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from combo_search import decode, load_set  # noqa: E402
from eval_gold import score, strip  # noqa: E402
from pipeline.name_filter import is_not_name  # noqa: E402
from pipeline.recall import trim_suffix  # noqa: E402

BUDGETS = (0, 1, 2, 3, 5, 7, 10, 15, 20, 30, 50, 100)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", required=True)
    ap.add_argument("--main", required=True, help="최종 설정의 모델 이름 (--models 안의 것)")
    ap.add_argument("--sets", required=True)
    ap.add_argument("--target-r", type=float, default=0.9)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default=None)
    a = ap.parse_args()

    import torch
    import pipeline.ner as N
    from pipeline.ner import HFTagger, split_spec
    N.JOIN_SPACE = True
    device = a.device or ("cuda" if torch.cuda.is_available() else "cpu")
    models = [x.split("=", 1) for x in a.models.split(",")]
    sets = [load_set(x) for x in a.sets.split(",")]

    def post(t, sp):
        sp = [z for z in (strip(t, s, e) for s, e in sp) if z]
        sp = trim_suffix(t, sp, "A")
        return [(s, e) for s, e in sp if not is_not_name(t[s:e])]

    probs = {}
    for lab, path in models:
        path, person = split_spec(path)
        tg = HFTagger({"person_labels": person, "max_len": 256}, device)
        tg.load(path)
        with torch.inference_mode():
            for sname, L, _ in sets:
                probs[(sname, lab)] = tg.token_probs(L)
        del tg
        if device.startswith("cuda"):
            torch.cuda.empty_cache()

    for sname, L, G in sets:
        preds = {lab: decode(L, probs[(sname, lab)], 0.5, post) for lab, _ in models}
        main = preds[a.main]
        amb = []
        for t, (offs, pr) in zip(L, probs[(sname, a.main)]):
            v = [pb + pi for (s0, e0), (_, pb, pi) in zip(offs, pr) if e0 > s0]
            amb.append(max((1 - abs(p - 0.5) * 2 for p in v), default=0.0))
        dis = []
        for k in range(len(L)):
            allsp = [set(preds[lab][k]) for lab, _ in models]
            union = set().union(*allsp)
            dis.append(sum(1 for z in union if not all(z in s for s in allsp)))
        has = [1 if main[k] else 0 for k in range(len(L))]
        rng = random.Random(a.seed)
        rnd = [rng.random() for _ in L]
        orders = {"확률 애매": amb, "모델 의견 다름": [d + 0.1 * u for d, u in zip(dis, amb)],
                  "이름 후보 있음": [d + 0.1 * u + 0.5 * h for d, u, h in zip(dis, amb, has)], "무작위": rnd}
        ng = sum(map(len, G))
        print(f"\n===== {sname}: 줄 {len(L)}개, 정답 이름 {ng}개 =====")
        r0 = score(G, main)
        print(f"  사람 확인 없이: P {r0['P']:.3f} / R {r0['R']:.3f} / F1 {r0['F1']:.3f}")
        print(f"  {'본 줄 %':>8}" + "".join(f"{k:>24}" for k in orders) + "   (칸 = P / R / F1)")
        need = {}
        for b in BUDGETS:
            row = []
            for k, sc in orders.items():
                n = round(len(L) * b / 100)
                top = set(sorted(range(len(L)), key=lambda i: -sc[i])[:n])
                fixed = [G[i] if i in top else main[i] for i in range(len(L))]
                r = score(G, fixed)
                row.append(f"{r['P']:.3f}/{r['R']:.3f}/{r['F1']:.3f}")
                if r["R"] >= a.target_r and k not in need:
                    need[k] = b
            print(f"  {b:>7}%" + "".join(f"{x:>24}" for x in row))
        for k in orders:  # 1% 단위로 목표에 닿는 가장 적은 비율
            sc = orders[k]
            idx = sorted(range(len(L)), key=lambda i: -sc[i])
            for n in range(len(L) + 1):
                top = set(idx[:n])
                if score(G, [G[i] if i in top else main[i] for i in range(len(L))])["R"] >= a.target_r:
                    need[k] = (n, 100 * n / len(L))
                    break
        print(f"  재현율 {a.target_r} 에 닿으려면 사람이 봐야 하는 줄: " +
              ", ".join(f"{k} {v[0]}줄 ({v[1]:.1f}%)" for k, v in need.items() if isinstance(v, tuple)))


if __name__ == "__main__":
    main()
