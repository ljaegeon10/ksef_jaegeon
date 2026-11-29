#!/usr/bin/env python3
"""조합 찾기 결과(json)에서 조건에 맞는 조합만 다시 골라 본다 (새로 재지 않음, 숫자만 출력).

  python tools/combo_query.py --json eval_search_goal.json --sets 카톡400,공개대화 --min-r 0.9 --min-p 0.7

--sets 로 고른 글 '모두에서' 재현율 >= min-r, 정밀도 >= min-p 인 조합을, 고른 글들의 평균 정밀도 순으로 보여 준다.
조건을 다 만족하는 게 없으면 가장 덜 모자란 것(모자란 양의 합이 가장 작은 것)을 보여 준다.
"""
import argparse
import json
import re


def n_models(nm):
    """조합 이름 -> 들어간 모델 수 ('투표 2/3 a+b+c' 는 셋째 칸, '검토 a→b' 는 둘)."""
    p = nm.split()
    return len(re.split("[+→]", p[2] if p[0] == "투표" else p[1]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", required=True)
    ap.add_argument("--sets", required=True, help="글 이름을 쉼표로")
    ap.add_argument("--min-r", type=float, default=0.9)
    ap.add_argument("--min-p", type=float, default=0.7)
    ap.add_argument("--rank", default=None, help="글이름:P|R|F1 - 이 글의 이 점수 순으로 (없으면 고른 글들의 평균 정밀도 순)")
    ap.add_argument("--names", default=None, help="이 조합들만 보기 (세미콜론으로), 조건 없이 글마다 전부")
    ap.add_argument("--models-only", default=None, help="이 모델들로만 만든 조합만 (예: ps,v16)")
    ap.add_argument("--pick-out", default=None, help="조건을 만족한 것 중 1등 조합 이름을 이 파일에 쓴다 (다음 단계가 읽음)")
    ap.add_argument("--top", type=int, default=15)
    a = ap.parse_args()
    d = json.load(open(a.json, encoding="utf-8"))
    res = d["results"]
    if a.models_only:
        allow = set(a.models_only.split(","))

        def used(nm):
            p = nm.split()
            return set(re.split("[+→]", p[2] if p[0] == "투표" else p[1]))
        res = {nm: r for nm, r in res.items() if used(nm) <= allow}
        print(f"[모델] {a.models_only} 로만 만든 조합 {len(res)}개")
    if a.sets == "all":
        a.sets = ",".join(d["sets"])
    sets = [s.strip() for s in a.sets.split(",")]
    if a.names:
        want = [x.strip().replace("->", "→") for x in a.names.split(";") if x.strip()]  # '->' 로 써도 됨
        miss = [x for x in want if x not in res]
        if miss:
            print(f"이 결과 파일에 없는 조합: {miss}")
        res = {x: res[x] for x in want if x in res}
        if not res:
            return
        a.min_r = a.min_p = 0
    miss = [s for s in sets if s not in d["sets"]]
    if miss:
        raise SystemExit(f"없는 글 이름: {miss} (있는 것: {d['sets']})")

    def mean(nm, k):
        return sum(res[nm][s][k] for s in sets) / len(sets)

    def short(nm):  # 모자란 양의 합
        return sum(max(0, a.min_r - res[nm][s]["R"]) + max(0, a.min_p - res[nm][s]["P"]) for s in sets)

    hit = [nm for nm in res if short(nm) == 0]
    w = max(len(nm) for nm in res)
    head = f"{'조합':<{w}}  " + "".join(f"{s[:10]:>20}" for s in sets) + f"{'평균 P':>9}{'평균 R':>9}{'평균 F1':>9}"
    print(f"[조건] {', '.join(sets)} 모두에서 R >= {a.min_r}, P >= {a.min_p}  (전체 {len(res)}개 중 {len(hit)}개, 칸 = P / R / F1)")
    if a.rank:
        rs, rk = a.rank.rsplit(":", 1)
        if rs != "평균" and rs not in d["sets"]:
            raise SystemExit(f"없는 글 이름: {rs}")
        print(f"[순서] {rs if rs != '평균' else '고른 글들 평균'} 의 {rk} 가 높은 순 (소수 셋째 자리까지, 같으면 모델 수가 적은 것 = 빠른 것, 그다음 평균 F1)")

    def val(nm):
        return round(mean(nm, rk), 3) if rs == "평균" else res[nm][rs][rk]
    key = (lambda nm: (val(nm), -n_models(nm), mean(nm, "F1"))) if a.rank else \
        (lambda nm: (mean(nm, "P"), mean(nm, "F1")))
    lst = sorted(hit, key=key, reverse=True) if hit else \
        sorted(res, key=lambda nm: (short(nm), -mean(nm, "F1")))
    if not hit:
        print("조건을 다 만족하는 조합이 없습니다. 가장 덜 모자란 순:")
    if a.pick_out and hit:
        open(a.pick_out, "w", encoding="utf-8").write(lst[0])
        print(f"[1등] {lst[0]}  -> {a.pick_out}")
    print(head)
    for nm in lst[:a.top]:
        print(f"{nm:<{w}}  " + "".join(f"{res[nm][s]['P']:>8.3f}/{res[nm][s]['R']:.3f}/{res[nm][s]['F1']:.3f}" for s in sets) +
              f"{mean(nm, 'P'):>9.3f}{mean(nm, 'R'):>9.3f}{mean(nm, 'F1'):>9.3f}")


if __name__ == "__main__":
    main()
