#!/usr/bin/env python3
"""steps.py allpub run 의 결과(results/allpub_compare.json)를 한 장짜리 표로 줄인다 (숫자만 출력).

  python tools/allpub_table.py [results/allpub_compare.json]

행: 우리 최종 구성(M8) + 공개 모델마다 '+ 대화 단위 판단' 행 (논문 표 5와 같은 처리; 생성형은 그 행이 없어 발화 단위 행).
열: 세트별 정확 일치 F1. 표 아래에 겹침 일치 F1 (조사까지 잡은 것도 맞음으로 셈) 표를 하나 더 낸다.
*  = M8 과의 F1 차이의 95% 구간이 0을 포함하지 않음 (부트스트랩을 한 세트만).
정렬: 대화 세트(R1~R3, P1~P3) 평균 F1 이 높은 순.
"""
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DIALOG = ["R1", "R2", "R3", "P1", "P2", "P3"]


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "results", "allpub_compare.json")
    r = json.load(open(path, encoding="utf-8"))
    meta = r.pop("_hub_meta", {})
    sets = list(r)
    keys = list(next(iter(r.values())))
    ref = keys[0]
    rows = [ref]
    for k in keys[1:]:
        if k.endswith("+ 대화 단위 판단"):
            rows.append(k)
        elif k.endswith("(공개)") and f"{k} + 대화 단위 판단" not in keys:
            rows.append(k)  # 생성형: 발화 단위 행만 있음
    dsets = [s for s in DIALOG if s in sets]

    def name(k):
        if k == ref:
            return "M8 (최종 구성)"
        key = k.split(" ")[0]
        return key + ("" if "대화 단위" in k else " (발화)")

    def avg(k, m):
        v = [r[s][k][m] for s in dsets if k in r[s]]
        return sum(v) / len(v) if v else -1
    rows = [rows[0]] + sorted(rows[1:], key=lambda k: -avg(k, "F1"))
    for metric, title in (("F1", "정확 일치 F1"), ("F1_overlap", "겹침 일치 F1 (조사 포함 등 경계가 달라도 맞음)")):
        print(f"\n[{title}]  대화 평균 = {', '.join(dsets)} 평균")
        print(f"{'모델':<16}" + "".join(f"{s:>8}" for s in sets) + f"{'대화평균':>9}")
        for k in rows:
            cells = []
            for s in sets:
                x = r[s].get(k)
                if not x:
                    cells.append(f"{'-':>8}")
                    continue
                star = "*" if metric == "F1" and x.get("diff") and (x["diff"][1] > 0 or x["diff"][2] < 0) else " "
                cells.append(f"{x[metric]:>7.3f}{star}")
            a_ = avg(k, metric)
            print(f"{name(k):<16}" + "".join(cells) + (f"{a_:>9.3f}" if a_ >= 0 else f"{'-':>9}"))
    bad = {k: v["error"] for k, v in meta.items() if "error" in v}
    ok = {k: v for k, v in meta.items() if "error" not in v}
    print(f"\n공개 모델 {len(meta)}개 중 잰 것 {len(ok)}개, 불러오지 못한 것 {len(bad)}개")
    for k, v in bad.items():
        print(f"  실패 {k}: {v[:160]}")
    if ok:
        print("줄당 처리 시간(ms, 이 PC, 평가 장치 기준): " + ", ".join(f"{k} {v['ms_per_line']}" for k, v in ok.items()))


if __name__ == "__main__":
    main()
