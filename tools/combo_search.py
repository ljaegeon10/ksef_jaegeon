#!/usr/bin/env python3
"""모델 조합과 합치는 방식을 빠짐없이 시험해 가장 좋은 조합을 찾는다 (숫자만 출력).

  python tools/combo_search.py --models n11=./ner_v11_nikl,ps=./ner_v13_ps,v14=./ner_v14_sns,v15=./ner_v15_mix ^
      --sets "카톡=C:\\ksef_data\\ksef_clean|C:\\ksef_data\\gold\\gold.json|all,..." --out combo_search.json

모델마다 글마다 토큰별 인명 확률을 한 번만 계산해 두고, 아래 방식을 모두 같은 확률로 만든다 (모두 같은 기반 모델이어야 함).
  단독      한 모델, 인명 확률(B+I) 기준값 0.3~0.7
  평균      두~네 모델의 확률 평균, 기준값 0.3~0.7
  합집합    여러 모델이 찾은 이름을 모두 (재현율 쪽)
  투표      n 개 중 k 개 이상이 찾은 이름만 (정밀도 쪽)
  검토식    한 모델이 제안, 다른 모델이 그 자리의 인명 확률로 검토 (기준 0.02~0.5, 제안 모델이 0.99 이상 확신하면 통과 여부)
모든 조합에 같은 후처리: 끝말 정리 A, 공백 든 이름 묶기, 채팅 필터 (--no-filter 면 필터 없음).

고르는 규칙 (미리 정함)
  1) 평균 F1 이 가장 높은 조합보다 0.02 넘게 낮으면 제외
  2) 어느 한 글에서 그 글의 최고 F1 보다 0.10 넘게 낮으면 제외
  3) 남은 것 중 평균 재현율이 가장 높은 것 (같으면 평균 F1 이 높은 것)
--only '조합 이름' 을 주면 그 조합만 잰다 (세미콜론으로 여러 개, 최종 확인용 세트에서 한 번만 잴 때).
--goal 0.9,0.7 : 재현율 목표 모드. 낮은 기준값(0.05~0.2)과 낮은 기준값 합집합도 만들고,
  평균 재현율이 0.9 이상인 조합 중 평균 정밀도가 가장 높은 것을 고른다 (그 정밀도가 0.7 이상이면 목표 달성).
"""
import argparse
import itertools
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eval_gold import score, span_conf, strip  # noqa: E402
from gold_label import line_hash  # noqa: E402
from make_abc import find_dir, read  # noqa: E402
from pipeline.name_filter import is_not_name  # noqa: E402
from pipeline.recall import trim_suffix  # noqa: E402

THRESH = (0.3, 0.4, 0.5, 0.6, 0.7)
LOW = (0.05, 0.1, 0.2)  # --goal 일 때 더하는 낮은 기준값 (재현율 쪽)
REVIEW = (0.02, 0.1, 0.3, 0.5)


def load_set(spec):
    """'이름=src|gold|split' -> (이름, 줄들, 정답)."""
    name, rest = spec.split("=", 1)
    src, gold_path, split = rest.split("|")
    g = json.load(open(gold_path, encoding="utf-8"))
    src_split = (g.get("meta") or {}).get("from_split") or "test"
    lines_all = read(os.path.join(find_dir(src, "오리지널"), src_split + ".jsonl"))
    rows = [r for r in g["lines"] if r["done"] and (split == "all" or r["split"] == split)]
    bad = [r for r in rows if r["i"] >= len(lines_all) or line_hash(lines_all[r["i"]]) != r["h"]]
    if bad:
        raise SystemExit(f"{name}: 정답 {len(bad)}줄이 원문과 맞지 않습니다")
    return name, [lines_all[r["i"]] for r in rows], [[tuple(s) for s in r["spans"]] for r in rows]


def decode(lines, probs, thresh, post):
    """확률 [(offs, [[pO, pB, pI], ...])] -> 줄마다 이름 구간."""
    from pipeline.ner import spans_from_tokens
    out = []
    for t, (offs, pr) in zip(lines, probs):
        if not t.strip():
            out.append([])
            continue
        tags = [(1 if pb >= pi else 2) if pb + pi >= thresh else 0 for _, pb, pi in pr]
        out.append(post(t, spans_from_tokens(t, offs, tags)))
    return out


def avg_probs(per):
    """여러 모델의 확률을 토큰마다 평균 (같은 토크나이저)."""
    out = []
    for rows in zip(*per):
        offs = rows[0][0]
        n = len(rows)
        out.append((offs, [[sum(r[1][j][c] for r in rows) / n for c in range(3)] for j in range(len(offs))]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", required=True, help="이름=폴더 를 쉼표로 (모두 같은 기반 모델의 문장 단위 모델)")
    ap.add_argument("--sets", required=True, help="이름=src|gold.json|split 을 쉼표로")
    ap.add_argument("--no-filter", action="store_true")
    ap.add_argument("--only", default=None, help="이 조합들만 잰다 (조합 이름 그대로, 여러 개는 세미콜론으로)")
    ap.add_argument("--goal", default=None, help="재현율,정밀도 목표 (예: 0.9,0.7)")
    ap.add_argument("--analyze", type=int, default=0,
                    help="--only 와 함께: 부트스트랩 횟수 (예: 2000). 글마다 P/R/F1 95%% 구간, 첫 조합과의 F1 차이, 놓친 이름·헛잡음 종류")
    ap.add_argument("--top", type=int, default=25)
    ap.add_argument("--out", default=None)
    ap.add_argument("--device", default=None)
    a = ap.parse_args()

    import torch
    import pipeline.ner as N
    from pipeline.ner import HFTagger
    N.JOIN_SPACE = True
    device = a.device or ("cuda" if torch.cuda.is_available() else "cpu")
    models = [x.split("=", 1) for x in a.models.split(",")]
    labs = [m for m, _ in models]
    sets = [load_set(x) for x in a.sets.split(",")]

    def post(t, sp):
        sp = [z for z in (strip(t, s, e) for s, e in sp) if z]
        sp = trim_suffix(t, sp, "A")
        return sp if a.no_filter else [(s, e) for s, e in sp if not is_not_name(t[s:e])]

    probs = {}  # (글, 모델) -> 확률
    for lab, path in models:
        path, person = N.split_spec(path)  # '폴더#PS+PC+PP' = 이름으로 볼 종류를 고름
        tg = HFTagger({"person_labels": person, "max_len": 256}, device)
        tg.load(path)
        if tg.mode != "sentence":
            raise SystemExit(f"{lab}: 문장 단위 모델만 조합할 수 있습니다")
        for sname, lines, _ in sets:
            probs[(sname, lab)] = tg.token_probs(lines)
        del tg
        if device.startswith("cuda"):
            torch.cuda.empty_cache()
        print(f"확률 계산: {lab}", flush=True)

    goal = tuple(float(x) for x in a.goal.split(",")) if a.goal else None
    ths = (LOW + THRESH) if goal else THRESH

    # 조합 정의: 이름 -> 함수(글 이름, 줄들) -> 예측
    combos = {}
    for lab in labs:
        for th in ths:
            combos[f"단독 {lab} @{th}"] = (lambda lab=lab, th=th: lambda s, L: decode(L, probs[(s, lab)], th, post))()
    for k in range(2, len(labs) + 1):
        for sub in itertools.combinations(labs, k):
            for th in ths:
                combos[f"평균 {'+'.join(sub)} @{th}"] = (lambda sub=sub, th=th:
                                                       lambda s, L: decode(L, avg_probs([probs[(s, m)] for m in sub]), th, post))()
            combos[f"합집합 {'+'.join(sub)}"] = (lambda sub=sub: lambda s, L: union_of(s, L, sub))()
            if goal:
                for th in (0.2, 0.3):
                    combos[f"합집합 {'+'.join(sub)} @{th}"] = (lambda sub=sub, th=th: lambda s, L: union_of(s, L, sub, th))()
            for need in range(2, k + 1):
                if need < k or k == 2:
                    combos[f"투표 {need}/{k} {'+'.join(sub)}"] = (lambda sub=sub, need=need: lambda s, L: vote_of(s, L, sub, need))()
    for p_, r_ in itertools.permutations(labs, 2):
        for th in REVIEW:
            for keep in (None, 0.99):
                nm = f"검토 {p_}→{r_} @{th}" + (f" 통과{keep}" if keep else "")
                combos[nm] = (lambda p_=p_, r_=r_, th=th, keep=keep: lambda s, L: cascade_of(s, L, p_, r_, th, keep))()

    base_cache = {}

    def base(s, L, lab, th=0.5):
        if (s, lab, th) not in base_cache:
            base_cache[(s, lab, th)] = decode(L, probs[(s, lab)], th, post)
        return base_cache[(s, lab, th)]

    def union_of(s, L, sub, th=0.5):
        out = []
        for rows in zip(*[base(s, L, m, th) for m in sub]):
            sp = list(rows[0])
            for other in rows[1:]:
                sp += [(x, y) for x, y in other if not any(x < e and b < y for b, e in sp)]
            out.append(sorted(sp))
        return out

    def vote_of(s, L, sub, need):
        out = []
        for rows in zip(*[base(s, L, m) for m in sub]):
            cand = sorted({sp for r in rows for sp in r})
            keep = []
            for x, y in cand:
                n = sum(any(x < e and b < y for b, e in r) for r in rows)
                if n >= need and not any(x < e and b < y for b, e in keep):
                    keep.append((x, y))
            out.append(keep)
        return out

    def cascade_of(s, L, p_, r_, th, keep):
        out = []
        for k_, (t, sp) in enumerate(zip(L, base(s, L, p_))):
            po, pp = probs[(s, p_)][k_]
            ro, rp = probs[(s, r_)][k_]
            out.append([(x, y) for x, y in sp if span_conf(ro, rp, x, y) >= th or (keep and span_conf(po, pp, x, y) >= keep)])
        return out

    if a.only:  # 세미콜론으로 여러 개 (고른 조합 + 비교용)
        want = [x.strip().replace("->", "→") for x in a.only.split(";") if x.strip()]  # '->' 로 써도 됨
        miss = [x for x in want if x not in combos]
        if miss:
            raise SystemExit(f"없는 조합 이름입니다: {miss}")
        combos = {x: combos[x] for x in want}
    print(f"조합 {len(combos)}개 × 글 {len(sets)}종", flush=True)
    res = {}
    for nm, fn in combos.items():
        res[nm] = {s: score(G, fn(s, L)) for s, L, G in sets}

    names = [s for s, _, _ in sets]
    avg = {nm: (sum(r[s]["R"] for s in names) / len(names), sum(r[s]["F1"] for s in names) / len(names)) for nm, r in res.items()}
    best_f1 = max(f for _, f in avg.values())
    best_by_set = {s: max(r[s]["F1"] for r in res.values()) for s in names}
    ok = {nm for nm in res if avg[nm][1] >= best_f1 - 0.02 and all(res[nm][s]["F1"] >= best_by_set[s] - 0.10 for s in names)}
    order = sorted(res, key=lambda nm: (nm in ok, avg[nm][0], avg[nm][1]), reverse=True)

    w = max(len(nm) for nm in res)
    head = f"{'조합':<{w}}  " + "".join(f"{s[:12]:>20}" for s in names) + f"{'평균 R':>9}{'평균 F1':>9}  통과"
    print(f"\n[조합 찾기] 칸 = 정확 P / R / F1. 통과 = 규칙 1·2 를 만족 (평균 F1 최고 {best_f1:.3f}, 하한 {best_f1 - 0.02:.3f})")
    print(head)
    shown = order[:a.top] if not a.only else order
    for nm in shown:
        r = res[nm]
        print(f"{nm:<{w}}  " + "".join(f"{r[s]['P']:>8.3f}/{r[s]['R']:.3f}/{r[s]['F1']:.3f}" for s in names) +
              f"{avg[nm][0]:>9.3f}{avg[nm][1]:>9.3f}  {'O' if nm in ok else '-'}")
    if not a.only:
        fams = {}
        for nm in res:
            fams.setdefault(nm.split()[0], []).append(nm)
        print("\n[방식별 최고] 평균 F1 기준 / 평균 재현율 기준")
        for fam, lst in fams.items():
            bf = max(lst, key=lambda z: avg[z][1])
            br = max(lst, key=lambda z: (avg[z][0], avg[z][1]))
            print(f"  {fam:<4} F1 최고: {bf} ({avg[bf][0]:.3f} / {avg[bf][1]:.3f})   재현율 최고: {br} ({avg[br][0]:.3f} / {avg[br][1]:.3f})")
        pick = order[0] if order and order[0] in ok else None
        print(f"\n[규칙으로 고른 조합] {pick}  (평균 재현율 {avg[pick][0]:.3f}, 평균 F1 {avg[pick][1]:.3f})" if pick else "\n통과한 조합이 없습니다")
    if goal and not a.only:
        gr, gp = goal
        avp = {nm: sum(r[s]["P"] for s in names) / len(names) for nm, r in res.items()}
        hit = sorted((nm for nm in res if avg[nm][0] >= gr), key=lambda nm: (avp[nm], avg[nm][1]), reverse=True)
        print(f"\n[재현율 목표] 평균 재현율 {gr} 이상인 조합 {len(hit)}개, 평균 정밀도 순 (칸 = P / R / F1)")
        print(f"{'조합':<{w}}  " + "".join(f"{s[:12]:>20}" for s in names) + f"{'평균 P':>9}{'평균 R':>9}{'평균 F1':>9}")
        for nm in hit[:a.top]:
            r = res[nm]
            print(f"{nm:<{w}}  " + "".join(f"{r[s]['P']:>8.3f}/{r[s]['R']:.3f}/{r[s]['F1']:.3f}" for s in names) +
                  f"{avp[nm]:>9.3f}{avg[nm][0]:>9.3f}{avg[nm][1]:>9.3f}")
        if hit:
            g = hit[0]
            print(f"\n[목표로 고른 조합] {g}  (평균 정밀도 {avp[g]:.3f}, 평균 재현율 {avg[g][0]:.3f}, 평균 F1 {avg[g][1]:.3f})"
                  f"  -> 정밀도 {gp} {'달성' if avp[g] >= gp else '미달'}")
        else:
            best = max(res, key=lambda nm: avg[nm][0])
            print(f"\n평균 재현율 {gr} 에 닿는 조합이 없습니다. 가장 높은 것: {best} (평균 R {avg[best][0]:.3f}, 평균 P {avp[best]:.3f})")
        print("\n[글마다] 재현율 목표를 넘는 조합 중 정밀도 최고 / 넘는 게 없으면 재현율 최고")
        for sn in names:
            cand = [nm for nm in res if res[nm][sn]["R"] >= gr]
            b = max(cand, key=lambda nm: res[nm][sn]["P"]) if cand else max(res, key=lambda nm: res[nm][sn]["R"])
            z = res[b][sn]
            print(f"  {sn:<8} {'O' if cand else '-'} {b}  P {z['P']:.3f} / R {z['R']:.3f} / F1 {z['F1']:.3f}")
    if a.analyze and a.only:
        from err_cats import ORDER, bootstrap, count
        cn = list(combos)
        for sname, L, G in sets:
            preds = {nm: combos[nm](sname, L) for nm in cn}
            ci, diff = bootstrap(G, preds, a.analyze)
            print(f"\n===== {sname}: 정답 이름 {sum(map(len, G))}개, 줄 {len(L)}개, 부트스트랩 {a.analyze}회 =====")
            print(f"[95% 구간] P / R / F1 (괄호 = 구간). 차이 = '{cn[0]}' 와의 F1 차이 [구간], 구간에 0 이 없으면 우연이 아님")
            for nm in cn:
                r = res[nm][sname]
                (pl, ph), (rl, rh), (fl, fh) = ci[nm]
                tail = ""
                if nm in diff:
                    d, lo, hi, win = diff[nm]
                    tail = f"   차이 {d:+.3f} [{lo:+.3f}, {hi:+.3f}] 더 높을 확률 {win:.2f}"
                print(f"  {nm:<{w}}  P {r['P']:.3f} ({pl:.3f}-{ph:.3f})  R {r['R']:.3f} ({rl:.3f}-{rh:.3f})  F1 {r['F1']:.3f} ({fl:.3f}-{fh:.3f}){tail}")
            cnt = {nm: count(L, G, preds[nm]) for nm in cn}
            allg = cnt[cn[0]][2]
            cw = max(12, max(len(x) for x in cn) // 2)
            for title, j in (("놓친 이름 (칸 = 놓친 수, 맨 끝 = 그 종류의 정답 이름 수)", 0), ("헛잡음 (칸 = 헛잡음 수)", 1)):
                print(f"\n[{title}]")
                print(f"  {'종류':<34}" + "".join(f"{nm[:cw]:>{cw + 2}}" for nm in cn) + (f"{'정답 수':>10}" if j == 0 else ""))
                for k in ORDER:
                    vals = [cnt[nm][j].get(k, 0) for nm in cn]
                    if not any(vals) and not (j == 0 and allg.get(k)):
                        continue
                    print(f"  {k:<34}" + "".join(f"{v:>{cw + 2}}" for v in vals) + (f"{allg.get(k, 0) if not k.startswith('결과') else '':>10}" if j == 0 else ""))
    if a.out:
        json.dump({"sets": names, "results": res, "avg": avg, "ok": sorted(ok)}, open(a.out, "w", encoding="utf-8"), ensure_ascii=False)
        print(f"저장: {a.out}")


if __name__ == "__main__":
    main()
