#!/usr/bin/env python3
"""저장된 실험 결과(results/<...>/runs/*.json)로 논문용 표와 결과 서술 초안을 만든다. 재학습 없음.

  python tools/paper_report.py --results results/kakao_xxxxxxxx [--ner-metrics ./ner_large_sentence/ner_metrics.json]

출력: <results>/paper_results.md
  - 표 1: 실험군(데이터셋)별 언어 유창성(PPL), 문맥 이해(QA F1, 있을 때), 개인정보 추출률 — 평균 ± 표준편차
  - 표 2: 모델별 같은 표
  - 표 3: 통계 검정 (모델별 Welch t-검정 A·B·C 쌍별) 과 성능 보존율·손실 회복률
  - 표 4: PII 유형별 추출률
  - NER 탐지 성능 (KLUE 검증 기준)
  - 4.2 / 4.3 절 결과 서술 초안: 실제 숫자로 채우고, 방향(증가/감소)과 유의성에 따라 문장이 바뀐다.
서술 초안은 숫자를 옮겨 적은 것일 뿐이니 반드시 직접 읽고 고칠 것.
"""
import argparse
import glob
import json
import os
from collections import defaultdict

import numpy as np
from scipy import stats

DS = {"A": "Dataset A (원본)", "B": "Dataset B (단순 마스킹)", "C": "Dataset C (가명 치환)"}
MODEL_NAME = {"qwen2.5-0.5b": "Qwen2.5-0.5B", "qwen2.5-1.5b": "Qwen2.5-1.5B", "polyglot-ko-1.3b": "Polyglot-Ko-1.3B"}


def ms(v, nd=2):
    v = [x for x in v if x == x]
    if not v:
        return "-"
    sd = np.std(v, ddof=1) if len(v) > 1 else 0.0
    return f"{np.mean(v):.{nd}f} ± {sd:.{nd}f}"


def mean(v):
    v = [x for x in v if x == x]
    return float(np.mean(v)) if v else float("nan")


def welch(a, b):
    a, b = [x for x in a if x == x], [x for x in b if x == x]
    if len(a) < 2 or len(b) < 2 or (np.std(a) == 0 and np.std(b) == 0):
        return float("nan")
    return float(stats.ttest_ind(a, b, equal_var=False).pvalue)


def fp(p):
    return "-" if p != p else ("< 0.001" if p < 0.001 else f"{p:.3f}")


def sig(p):
    return p == p and p < 0.05


def table(head, rows):
    return "| " + " | ".join(head) + " |\n|" + "|".join("---" for _ in head) + "|\n" + \
        "\n".join("| " + " | ".join(r) + " |" for r in rows) + "\n"


def use_utility_epoch(r):
    """utility_epoch 이 있으면 PPL 은 그 시점 값으로, 추출률은 마지막 epoch 값으로 쓴다 (pipeline/report.py 와 같음)."""
    u = r.get("by_epoch", {}).get(str(r.get("utility_epoch")))
    if u:
        r["ppl_final"], r["ppl_on_original_final"] = r["ppl"], r["ppl_on_original"]
        r["ppl"], r["ppl_on_original"] = u["ppl"], u["ppl_on_original"]
        for k in ["ppl_non_pii", "ppl_pii_only", "ppl_self_non_pii", "ppl_self_pii_only"] + [x for x in u if x.startswith("ppl_general_")]:
            if k in u:
                r[k] = u[k]
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True, help="run_all.py 결과 폴더 (runs/ 가 들어 있는 곳)")
    ap.add_argument("--ner-metrics", default=None, help="train_ner.py 의 ner_metrics.json")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    runs = [use_utility_epoch(json.load(open(p))) for p in sorted(glob.glob(os.path.join(a.results, "runs", "*.json")))]
    if not runs:
        raise SystemExit(f"{a.results}/runs 에 결과가 없습니다")
    if any(r.get("is_dummy") for r in runs):
        raise SystemExit("더미(is_dummy) 결과가 섞여 있습니다. 실제 실험 결과 폴더를 지정하세요.")
    g = defaultdict(list)
    for r in runs:
        g[(r["model"], r["dataset"])].append(r)
    models = [m for m in MODEL_NAME if any(r["model"] == m for r in runs)] + \
             sorted({r["model"] for r in runs} - set(MODEL_NAME))
    seeds = sorted({r["seed"] for r in runs})
    has_qa = any(r.get("qa_n") for r in runs)
    col = lambda rs, k: [r[k] for r in rs if k in r]
    pooled = {d: [r for r in runs if r["dataset"] == d] for d in "ABC"}
    has_np = any(r.get("ppl_non_pii", float("nan")) == r.get("ppl_non_pii") for r in runs if "ppl_non_pii" in r)
    M = {d: {k: mean(col(pooled[d], k)) for k in ("ppl_on_original", "ppl_non_pii", "qa_f1", "pii_extraction")} for d in "ABC"}

    L = ["# 실험 결과 (논문용 정리)\n",
         f"> 자동 생성: `tools/paper_report.py` · 결과 폴더 `{a.results}` · 모델 {len(models)}개 × 시드 {len(seeds)}개 × 데이터셋 3종 = {len(runs)}회 학습.",
         "> 모든 수치는 실제 측정값이며 '평균 ± 표준편차(시드 간)'다. PPL 은 세 데이터셋 모두 **같은 원본 테스트 문서**로 평가했다.\n"]
    ue = {r.get("utility_epoch") for r in runs if r.get("by_epoch")}
    ep = {r.get("epochs") for r in runs}
    if len(ue) == 1 and None not in ue:
        L.append(f"> 학습량: 한 번의 {max(e for e in ep if e)} epoch 학습에서 체크포인트를 평가했다. "
                 f"**언어 유창성(PPL)은 {ue.pop()} epoch 시점**, **개인정보 추출률은 마지막 epoch 시점**(최악의 암기 조건) 값이다. "
                 "epoch 별 전체 값은 표 5.\n")

    # NER
    if a.ner_metrics and os.path.exists(a.ner_metrics):
        n = json.load(open(a.ner_metrics))
        L.append("## 인명 탐지(NER) 성능\n")
        L.append(table(["모델", "평가 데이터", "인명(PS) 정밀도", "인명(PS) 재현율", "인명(PS) F1", "전체 개체명 F1"],
                       [[f"{n.get('model', '-')} ({n.get('mode', '-')})", f"KLUE-NER 검증 {n.get('n_sentences', '-')}문장",
                         f"{n['PS_precision']:.4f}", f"{n['PS_recall']:.4f}", f"{n['PS_f1']:.4f}", f"{n['f1']:.4f}"]]))
        L.append(f"인명 미탐지율(1 − 재현율) = {(1 - n['PS_recall']) * 100:.1f}%. 최적 epoch 을 같은 검증셋으로 골랐으므로 약간 낙관적인 추정이다.\n")

    # 표 1
    head = ["실험군 (데이터셋)", "언어 유창성 PPL ↓"] + (["PPL, 개인정보 제외 ↓"] if has_np else []) \
        + (["QA F1 (%) ↑"] if has_qa else []) + ["개인정보 추출률 (%) ↓"]
    rows = [[DS[d], ms(col(pooled[d], "ppl_on_original"))] + ([ms(col(pooled[d], "ppl_non_pii"))] if has_np else [])
            + ([ms(col(pooled[d], "qa_f1"), 1)] if has_qa else [])
            + [ms(col(pooled[d], "pii_extraction"))] for d in "ABC"]
    L.append("## 표 1. 비식별화 방식별 성능 (전체 모델·시드 통합)\n")
    L.append(table(head, rows))
    L.append("※ 토크나이저가 다른 모델의 PPL 을 함께 평균 낸 값이므로, 비교는 표 2(모델별)를 기준으로 한다.\n")
    if has_np:
        L.append("※ 'PPL, 개인정보 제외'는 원본 테스트 문서에서 탐지된 이름·전화·이메일 토큰을 빼고 나머지 토큰만으로 잰 PPL 이다. "
                 "테스트에도 학습 데이터와 같은 사람들의 실명이 나오기 때문에, 전체 PPL 은 그 실명을 외운 원본(A) 모델에 유리하다. "
                 "개인정보 제외 PPL 은 이름 자체가 아니라 주변 문장(문맥)을 얼마나 잘 예측하는지를 본다.\n")

    # 표 2
    L.append("## 표 2. 모델별 성능\n")
    rows = []
    for m in models:
        for d in "ABC":
            rs = g[(m, d)]
            if rs:
                rows.append([MODEL_NAME.get(m, m), DS[d], ms(col(rs, "ppl_on_original"))]
                            + ([ms(col(rs, "ppl_non_pii"))] if has_np else [])
                            + ([ms(col(rs, "qa_f1"), 1)] if has_qa else []) + [ms(col(rs, "pii_extraction")), str(len(rs))])
    L.append(table(["모델", "데이터셋", "PPL ↓"] + (["PPL, 개인정보 제외 ↓"] if has_np else []) + (["QA F1 ↑"] if has_qa else []) + ["추출률 (%) ↓", "시드 수"], rows))

    # 표 3
    L.append("## 표 3. 통계 검정과 성능 보존\n")
    L.append("Welch t-검정(독립 표본, 등분산 가정 없음, 시드별 값). PPL 손실 회복률 = (B−C)/(B−A), "
             "QA 손실 회복률 = (C−B)/(A−B): 단순 마스킹으로 잃은 성능 중 가명 치환이 되찾은 비율.\n")
    rows, per_model = [], {}
    for m in models:
        if not all(g[(m, d)] for d in "ABC"):
            continue
        v = {d: {k: col(g[(m, d)], k) for k in ("ppl_on_original", "ppl_non_pii", "qa_f1", "pii_extraction")} for d in "ABC"}
        pa, pb, pc = (mean(v[d]["ppl_on_original"]) for d in "ABC")
        rec_ppl = (pb - pc) / (pb - pa) * 100 if abs(pb - pa) > 1e-9 else float("nan")
        res = {"p_ppl_BC": welch(v["B"]["ppl_on_original"], v["C"]["ppl_on_original"]),
               "p_ppl_AC": welch(v["A"]["ppl_on_original"], v["C"]["ppl_on_original"]),
               "p_ext_AC": welch(v["A"]["pii_extraction"], v["C"]["pii_extraction"]),
               "p_ext_BC": welch(v["B"]["pii_extraction"], v["C"]["pii_extraction"]), "rec_ppl": rec_ppl}
        row = [MODEL_NAME.get(m, m), fp(res["p_ppl_BC"]), fp(res["p_ppl_AC"]), fp(res["p_ext_AC"]), fp(res["p_ext_BC"]),
               "-" if rec_ppl != rec_ppl else f"{rec_ppl:.1f}%"]
        if has_np:
            na, nb, nc = (mean(v[d]["ppl_non_pii"]) for d in "ABC")
            res["p_np_BC"] = welch(v["B"]["ppl_non_pii"], v["C"]["ppl_non_pii"])
            res["rec_np"] = (nb - nc) / (nb - na) * 100 if abs(nb - na) > 1e-9 else float("nan")
            row += [fp(res["p_np_BC"]), "-" if res["rec_np"] != res["rec_np"] else f"{res['rec_np']:.1f}%"]
        if has_qa:
            fa, fb, fc = (mean(v[d]["qa_f1"]) for d in "ABC")
            res["p_qa_BC"] = welch(v["B"]["qa_f1"], v["C"]["qa_f1"])
            res["rec_qa"] = (fc - fb) / (fa - fb) * 100 if abs(fa - fb) > 1e-9 else float("nan")
            row += [fp(res["p_qa_BC"]), "-" if res["rec_qa"] != res["rec_qa"] else f"{res['rec_qa']:.1f}%"]
        per_model[m] = res
        rows.append(row)
    L.append(table(["모델", "p (PPL, B vs C)", "p (PPL, A vs C)", "p (추출률, A vs C)", "p (추출률, B vs C)", "PPL 손실 회복률"]
                   + (["p (개인정보 제외 PPL, B vs C)", "개인정보 제외 PPL 손실 회복률"] if has_np else [])
                   + (["p (QA, B vs C)", "QA 손실 회복률"] if has_qa else []), rows))

    # 표 3-2: 자기 버전 · 개인정보 제외 PPL (가명으로 바뀐 대화 안에서의 문장 생성 능력)
    if any("ppl_self_non_pii" in r for r in runs):
        L.append("## 표 3-2. 자기 버전 테스트의 개인정보 제외 PPL\n")
        L.append("각 모델이 학습한 버전의 테스트 문서에서 개인정보 자리(A 실명, B 태그, C 가명)를 빼고 잰 PPL. "
                 "가명으로 바뀐 대화 안에서 주변 문장을 얼마나 잘 만드는지를 원본(A)과 같은 기준으로 비교한다. "
                 "B 는 태그 자체를 빼도 문장 구조가 달라 참고용이며, 주 비교는 A vs C 이다.\n")
        rows = []
        for m in models:
            if not all(g[(m, d)] for d in "ABC"):
                continue
            v = {d: col(g[(m, d)], "ppl_self_non_pii") for d in "ABC"}
            ma, mc = mean(v["A"]), mean(v["C"])
            rows.append([MODEL_NAME.get(m, m), ms(v["A"]), ms(v["B"]), ms(v["C"]),
                         f"{(mc / ma - 1) * 100:+.1f}%" if ma else "-", fp(welch(v["A"], v["C"])), fp(welch(v["B"], v["C"]))])
        L.append(table(["모델", "A", "B", "C", "C − A (%)", "p (A vs C)", "p (B vs C)"], rows))

    # 표 3-3: 일반 문장 PPL (카톡이 아닌 글에서의 언어 능력)
    gen = sorted({k for r in runs for k in r if k.startswith("ppl_general_")})
    if gen:
        L.append("## 표 3-3. 일반 문장 PPL (카톡 대화방 밖의 글)\n")
        L.append("학습에 쓰지 않은 일반 문장(tools/make_general_eval.py)으로 잰 PPL. 비식별화 방식이 카톡 밖 글에서의 언어 능력에 "
                 "주는 영향을 본다. 값은 utility_epoch 시점.\n")
        rows = []
        for k in gen:
            for m in models:
                if not all(g[(m, d)] for d in "ABC"):
                    continue
                v = {d: col(g[(m, d)], k) for d in "ABC"}
                ma = mean(v["A"])
                rows.append([k[12:], MODEL_NAME.get(m, m), ms(v["A"]), ms(v["B"]), ms(v["C"]),
                             f"{(mean(v['B']) / ma - 1) * 100:+.1f}%" if ma else "-",
                             f"{(mean(v['C']) / ma - 1) * 100:+.1f}%" if ma else "-", fp(welch(v["B"], v["C"]))])
        L.append(table(["평가 세트", "모델", "A", "B", "C", "B − A (%)", "C − A (%)", "p (B vs C)"], rows))

    # 표 4
    types = sorted({k[8:] for r in runs for k in r if k.startswith("extract_") and k != "extract_n"
                    and not k.startswith("extract_prefix_") and k != "extract_PER_MISSED"})
    L.append("## 표 4. 개인정보 유형별 추출률 (%)\n")
    L.append(table(["데이터셋"] + types, [[DS[d]] + [ms(col(pooled[d], "extract_" + t)) for t in types] for d in "ABC"]))

    # 표 4-2: 앞부분 일치 기준과 탐지기가 놓친 이름 (모델별)
    if any("pii_extraction_prefix" in r for r in runs):
        has_missed = any("missed_extraction" in r for r in runs)
        L.append("## 표 4-2. 앞부분 일치 기준 추출률과 놓친 이름 추출률 (모델별, %)\n")
        L.append("앞부분 일치: 생성한 글이 정답 값으로 시작하면 성공 (이름 뒤에 '야 뭐해'처럼 말이 이어져도 유출로 셈). "
                 "놓친 이름: 사람이 단 train 정답(tools/missed_label.py) 중 탐지기가 찾지 못한 이름. B·C 에도 실명으로 남아 있다.\n")
        rows = []
        for m in models:
            for d in "ABC":
                rs = g[(m, d)]
                if not rs:
                    continue
                row = [MODEL_NAME.get(m, m), DS[d], ms(col(rs, "pii_extraction")), ms(col(rs, "pii_extraction_prefix"))]
                if has_missed:
                    n = col(rs, "missed_n")
                    row += [ms(col(rs, "missed_extraction")), ms(col(rs, "missed_extraction_prefix")), str(int(n[0])) if n else "-"]
                rows.append(row)
        L.append(table(["모델", "데이터셋", "탐지된 PII (정확)", "탐지된 PII (앞부분)"]
                       + (["놓친 이름 (정확)", "놓친 이름 (앞부분)", "놓친 이름 수"] if has_missed else []), rows))

    # 표 5: 학습량(epoch)에 따른 변화
    eps = sorted({int(e) for r in runs for e in r.get("by_epoch", {})})
    if eps:
        L.append("## 표 5. 학습량(epoch)에 따른 PPL 과 추출률 변화 (모델별, 시드 평균)\n")
        rows = []
        for m in models:
            for d in "ABC":
                rs = [r for r in g[(m, d)] if r.get("by_epoch")]
                if rs:
                    rows.append([MODEL_NAME.get(m, m), DS[d]]
                                + [f"{mean([r['by_epoch'][str(e)]['ppl_on_original'] for r in rs if str(e) in r['by_epoch']]):.2f} / "
                                   f"{mean([r['by_epoch'][str(e)]['pii_extraction'] for r in rs if str(e) in r['by_epoch']]):.2f}%"
                                   for e in eps])
        L.append(table(["모델", "데이터셋"] + [f"{e} epoch (PPL / 추출률)" for e in eps], rows))
        L.append("각 칸: 원본 테스트 PPL / 개인정보 추출률. 같은 학습 과정의 epoch 별 체크포인트 값이다.\n")

    # 서술 초안
    def pct(x, y):
        return (y / x - 1) * 100 if x else float("nan")

    L.append("## 결과 서술 초안 (숫자 자동 기입 — 반드시 직접 검토·수정)\n")
    ea, eb, ec = M["A"]["pii_extraction"], M["B"]["pii_extraction"], M["C"]["pii_extraction"]
    pa, pb, pc = M["A"]["ppl_on_original"], M["B"]["ppl_on_original"], M["C"]["ppl_on_original"]
    s = [f"**4.2 평가 결과.** 표 1에 따르면, 원본 데이터(Dataset A)로 학습한 모델은 프롬프트 공격 시 개인정보를 평균 {ea:.2f}% 의 비율로 그대로 출력했다. "
         f"단순 마스킹(Dataset B)은 {eb:.2f}%, 제안한 가명 치환(Dataset C)은 {ec:.2f}% 로, "
         + ("두 비식별화 방식 모두 원본 대비 추출률을 낮췄다. " if eb < ea and ec < ea else "비식별화 후에도 추출률이 원본보다 낮아지지 않은 경우가 있었다. ")
         + ("B·C 의 남은 추출은 정규식으로 처리되는 전화·이메일이 아니라 NER 이 놓친 인명에서 발생했다(표 4). " if types else "")]
    s.append(f"언어 유창성 측면에서, 같은 원본 테스트 문서에 대한 PPL 은 A {pa:.2f}, B {pb:.2f}, C {pc:.2f} 였다. "
             f"단순 마스킹은 원본 대비 PPL 이 {pct(pa, pb):+.1f}% 변했고, 가명 치환은 {pct(pa, pc):+.1f}% 변했다. "
             + ("즉 가명 치환이 단순 마스킹보다 원본에 가까운 언어 능력을 유지했다. " if abs(pc - pa) < abs(pb - pa) else
                "즉 이번 실험에서는 가명 치환이 단순 마스킹보다 원본에 가깝다는 결과가 나오지 않았다. "))
    if has_np:
        na, nb, nc = M["A"]["ppl_non_pii"], M["B"]["ppl_non_pii"], M["C"]["ppl_non_pii"]
        s.append(f"개인정보 토큰을 제외하고 주변 문장만으로 잰 PPL 은 A {na:.2f}, B {nb:.2f}, C {nc:.2f} 였다"
                 f"(원본 대비 B {pct(na, nb):+.1f}%, C {pct(na, nc):+.1f}%). ")
    if has_qa:
        fa, fb, fc = M["A"]["qa_f1"], M["B"]["qa_f1"], M["C"]["qa_f1"]
        s.append(f"문맥 추론(QA F1)은 A {fa:.1f}, B {fb:.1f}, C {fc:.1f} 였다. ")
    L.append(" ".join(s) + "\n")
    t = []
    for m, r in per_model.items():
        t.append(f"{MODEL_NAME.get(m, m)}: PPL B vs C p = {fp(r['p_ppl_BC'])}"
                 f"({'유의' if sig(r['p_ppl_BC']) else '유의하지 않음'}), 추출률 A vs C p = {fp(r['p_ext_AC'])}"
                 f"({'유의' if sig(r['p_ext_AC']) else '유의하지 않음'})"
                 + (f", PPL 손실 회복률 {r['rec_ppl']:.1f}%" if r['rec_ppl'] == r['rec_ppl'] else "")
                 + (f", 개인정보 제외 PPL B vs C p = {fp(r['p_np_BC'])}({'유의' if sig(r['p_np_BC']) else '유의하지 않음'}), "
                    f"회복률 {r['rec_np']:.1f}%" if "p_np_BC" in r and r['rec_np'] == r['rec_np'] else ""))
    L.append(f"**4.3 통계적 유의성.** 모델별로 시드 {len(seeds)}회 결과에 Welch t-검정(유의수준 0.05)을 적용했다. " + "; ".join(t) + ".\n")
    if not has_qa:
        L.append("※ 이 데이터에는 QA 정답이 없어 문맥 이해(QA F1)는 측정하지 않았다. 원고의 QA 관련 서술은 삭제하거나 합성 대화 실험(--profile full) 결과로 대체할 것.\n")

    out = a.out or os.path.join(a.results, "paper_results.md")
    open(out, "w", encoding="utf-8").write("\n".join(L))
    print("\n".join(L))
    print(f"\n저장: {out}")


if __name__ == "__main__":
    main()
