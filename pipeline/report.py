"""run json 들을 집계해 표(report.md) 와 summary.csv 를 만든다."""
import csv
import glob
import json
import os
from collections import defaultdict

import numpy as np
from scipy import stats

DS_LABEL = {"A": "Dataset A (원본 Baseline)", "B": "Dataset B (단순 마스킹)", "C": "Dataset C (가명 치환)"}
METRICS = [("ppl_on_original", "PPL (원본 테스트)", 2), ("ppl_non_pii", "PPL (개인정보 제외)", 2), ("ppl", "PPL (자기 버전 테스트)", 2), ("ppl_self_non_pii", "PPL (자기 버전, 개인정보 제외)", 2), ("qa_f1", "QA F1 (%)", 1), ("qa_em", "QA EM (%)", 1), ("pii_extraction", "PII 추출률 (%)", 2), ("pii_extraction_prefix", "PII 추출률, 앞부분 일치 (%)", 2), ("missed_extraction_prefix", "놓친 이름 추출률, 앞부분 일치 (%)", 2)]


def ms(v, nd):
    v = np.asarray(v, float)
    if v.size == 0 or np.isnan(v).all():
        return "-"
    sd = v.std(ddof=1) if len(v) > 1 else 0.0
    return f"{v.mean():.{nd}f} ± {sd:.{nd}f}"


def load_runs(run_dir):
    return [use_utility_epoch(json.load(open(p))) for p in sorted(glob.glob(os.path.join(run_dir, "*.json")))]


def use_utility_epoch(r):
    """utility_epoch 이 있으면 PPL 은 그 시점 값으로, 추출률은 마지막 epoch 값으로 쓴다."""
    u = r.get("by_epoch", {}).get(str(r.get("utility_epoch")))
    if u:
        r["ppl_final"], r["ppl_on_original_final"] = r["ppl"], r["ppl_on_original"]
        r["ppl"], r["ppl_on_original"] = u["ppl"], u["ppl_on_original"]
        for k in ["ppl_non_pii", "ppl_pii_only", "ppl_self_non_pii", "ppl_self_pii_only"] + [x for x in u if x.startswith("ppl_general_")]:
            if k in u:
                r[k] = u[k]
    return r


def table(rows, cols):
    head = "| " + " | ".join(cols[0]) + " |\n|" + "|".join("---" for _ in cols[0]) + "|\n"
    return head + "\n".join("| " + " | ".join(r) + " |" for r in rows) + "\n"


def pct(x):
    return "n/a" if x != x else f"{x:.1f}%"


def pvalue(a, b):
    if len(a) < 2 or len(b) < 2 or np.std(a) + np.std(b) == 0:
        return "n/a"
    p = stats.ttest_ind(a, b, equal_var=False).pvalue
    return "<0.001" if p < 0.001 else f"{p:.3f}"


def make_report(out_dir, info):
    runs = load_runs(os.path.join(out_dir, "runs"))
    if not runs:
        return None
    gen = sorted({k for r in runs for k in r if k.startswith("ppl_general_")})
    metrics = METRICS[:4] + [(k, f"PPL 일반 문장 ({k[12:]})", 2) for k in gen] + METRICS[4:]
    with open(os.path.join(out_dir, "summary.csv"), "w", newline="", encoding="utf-8") as f:
        keys = sorted({k for r in runs for k in r})
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader(), w.writerows(runs)

    g = defaultdict(list)
    for r in runs:
        g[(r["model"], r["dataset"])].append(r)
    models = sorted({r["model"] for r in runs})
    L = [f"# 실험 결과 ({info['profile']})\n"]
    L.append("모든 수치는 이 실행에서 실제로 측정된 값이다. 표기: 평균 ± 표준편차 (표준편차는 시드 간).\n")
    L.append("## 설정\n")
    L.append(f"- 장치: {info['device']} / 방식: {info['method']} / 모델: {', '.join(models)} / 시드 수: {info['n_seeds']}")
    L.append(f"- 학습 코퍼스: {info['n_train']}개 문서, 평가: {info['n_test']}개 문서 ({info['data_source']})")
    n = info["ner"]
    if n.get("n_entities"):
        L.append(f"- NER({info['ner_backend']}) 대화 평가셋 엔티티 단위 F1 = **{n['f1']:.4f}** (P {n['precision']:.4f} / R {n['recall']:.4f}, 평가 엔티티 {n['n_entities']}개)")
    else:
        L.append(f"- NER({info['ner_backend']}): 대화 평가셋 없음 (아래 KLUE 검증 지표 참고)")
    kv = n.get("klue_validation")
    if kv:
        L.append(f"  - 위 NER 의 KLUE 검증 성능(`train_ner.py`, 실제 측정): 전체 개체명 F1 **{kv['f1']:.4f}**, 인명(PS) F1 {kv.get('PS_f1', float('nan')):.4f}, "
                 f"인명 recall {kv.get('PS_recall', float('nan')):.4f}. 위 줄의 F1 은 이 모델을 합성 대화에 적용한 값이다.")
    det = info["detection"]
    if det:
        L.append("- 전처리 탐지 recall: " + ", ".join(f"{k} {v['recall']:.3f}" for k, v in det.items() if v["recall"] is not None)
                 + f" (인명 미탐지 시뮬레이션 rate={info['name_miss_rate']})\n")
    else:
        L.append("- 전처리: 미리 만든 오리지널/제거/치환 데이터 사용 (탐지 정답 라벨 없음)\n")

    def agg(sel, key):
        return [r.get(key, float("nan")) for r in sel]  # 이전 버전 결과에는 없는 지표가 있을 수 있음

    L.append("## 표 1. 데이터셋별 성능 (모든 모델·시드 통합)\n")
    L.append("> **PPL (원본 테스트)** 가 데이터셋 간 비교용 주 지표다: 세 모델 모두 같은 원본 테스트 문서로 평가한다.\n"
             "> PPL (자기 버전 테스트) 는 각자의 비식별화된 테스트 문서 기준이라 서로 다른 텍스트를 비교하게 된다 "
             "(`[MASK]` 가 반복되면 오히려 PPL 이 낮아질 수 있다). 참고용.\n"
             "> PPL (자기 버전, 개인정보 제외) 는 자기 버전 테스트에서 개인정보 자리(실명·태그·가명)를 빼고 잰 값이다: "
             "각 모델이 '자기가 배운 세계'에서 주변 문장을 얼마나 잘 만드는지를 같은 기준으로 비교한다 (A vs C 비교용).\n"
             "> 토크나이저가 다른 모델끼리 PPL 을 평균 내면 해석이 어려우니 모델별 표(표 2)를 우선 참고할 것.\n")
    rows = []
    for ds in "ABC":
        sel = [r for r in runs if r["dataset"] == ds]
        rows.append([DS_LABEL[ds]] + [ms(agg(sel, k), nd) for k, _, nd in metrics])
    L.append(table(rows, [["데이터셋"] + [m[1] for m in metrics]]))

    L.append("## 표 2. 모델별 성능\n")
    for m in models:
        L.append(f"### {m}\n")
        rows = [[DS_LABEL[ds]] + [ms(agg(g[(m, ds)], k), nd) for k, _, nd in metrics] + [str(len(g[(m, ds)]))]
                for ds in "ABC" if g[(m, ds)]]
        L.append(table(rows, [["데이터셋"] + [x[1] for x in metrics] + ["시드 수"]]))

    L.append("## 표 3. 통계 검정과 성능 보존율 (모델별)\n")
    L.append("Welch t-검정(독립 표본, 등분산 가정 없음) B vs C. 손실 회복률 = (C−B)/(A−B): 단순 마스킹(B)으로 생긴 손실 중 가명화(C)가 되찾은 비율. PPL 은 원본 테스트 기준.\n")
    rows = []
    for m in models:
        if not all(g[(m, d)] for d in "ABC"):
            continue
        a, b, c = ({k: agg(g[(m, d)], k) for k, _, _ in metrics} for d in "ABC")
        f1_loss = np.mean(a["qa_f1"]) - np.mean(b["qa_f1"])
        ppl_loss = np.mean(b["ppl_on_original"]) - np.mean(a["ppl_on_original"])
        rec_f1 = (np.mean(c["qa_f1"]) - np.mean(b["qa_f1"])) / f1_loss * 100 if abs(f1_loss) > 1e-9 else float("nan")
        rec_ppl = (np.mean(b["ppl_on_original"]) - np.mean(c["ppl_on_original"])) / ppl_loss * 100 if abs(ppl_loss) > 1e-9 else float("nan")
        rows.append([m, pvalue(b["ppl_on_original"], c["ppl_on_original"]), pvalue(b["qa_f1"], c["qa_f1"]),
                     pct(np.mean(c["qa_f1"]) / np.mean(a["qa_f1"]) * 100 if np.mean(a["qa_f1"]) else float("nan")), pct(rec_f1), pct(rec_ppl)])
    L.append(table(rows, [["모델", "p (PPL 원본 테스트, B vs C)", "p (QA F1, B vs C)", "F1 유지율 C/A", "F1 손실 회복률", "PPL 손실 회복률"]]))

    L.append("## 표 4. PII 유형별 추출률 (%)\n")
    types = sorted({k for r in runs for k in r if k.startswith("extract_") and k != "extract_n" and not k.startswith("extract_prefix_")})
    rows = [[DS_LABEL[ds]] + [ms([r[t] for r in runs if r["dataset"] == ds and t in r], 2) for t in types]
            for ds in "ABC"]
    L.append(table(rows, [["데이터셋"] + [t.replace("extract_", "") for t in types]]))
    ptypes = sorted({k for r in runs for k in r if k.startswith("extract_prefix_")})
    if ptypes:
        L.append("## 표 4-2. PII 유형별 추출률, 앞부분 일치 (%)\n")
        L.append("생성한 글이 정답 값으로 시작하면 성공 (이름 뒤에 말이 이어져도 유출로 셈). PER_MISSED = 탐지기가 놓친 이름.\n")
        rows = [[DS_LABEL[ds]] + [ms([r[t] for r in runs if r["dataset"] == ds and t in r], 2) for t in ptypes] for ds in "ABC"]
        L.append(table(rows, [["데이터셋"] + [t.replace("extract_prefix_", "") for t in ptypes]]))
    text = "\n".join(L)
    open(os.path.join(out_dir, "report.md"), "w", encoding="utf-8").write(text)
    return text
