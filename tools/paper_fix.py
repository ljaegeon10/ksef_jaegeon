#!/usr/bin/env python3
"""논문 보강용 숫자를 한 번에 뽑는다 (숫자만 출력, 이름·대화 내용은 내보내지 않음). 재기만 하고 아무것도 고르지 않는다.

  python tools/paper_fix.py numbers                 저장된 결과와 정답 파일만 읽는다 (모델 불필요, 1분 안쪽)
  python tools/paper_fix.py names [--speakers 파일]  M8·M5 를 최종 구성으로 한 번 돌려 재현율 차이·이름 종류별 재현율을 잰다 (GPU 몇 분)
  python tools/paper_fix.py int8                    라이브러리를 CPU 로 돌려 대화방 전체 실측 시간과 8비트 양자화 정확도를 잰다 (10~20분)

numbers
  [1] 공개 모델 비교의 공정성: 설정 선정에 쓰지 않은 확인용 세트(R3, P2, P3)만의 평균, 공개 모델마다 '발화 단위'와
      '+ 대화 단위 판단' 중 높은 쪽을 고른 값, 겹침 일치, 재현율 범위 (results/allpub_compare*.json)
  [2] M5(n11) 의 세트별 P/R/F1 (eval_final_compare.json)
  [3] LLM 실험을 에폭(3, 10, 20)별로: 추출률과 PPL 을 같은 시점에서 (results/kakao_*/runs/*.json)
  [4] 연구 대화방의 전화번호·이메일: 탐지 수와 서로 다른 값의 수
  [5] 정답 이름의 종류 수와 세트 사이 겹침
names
  [6] M8 과 M5 의 P/R/F1, 95% 구간, 짝지은 차이(M8 - M5)의 95% 구간
  [7] R3 재현율을 'R1·R2 정답에도 나온 이름 / 처음 나온 이름' 으로 나눔, 이름 종류 단위로 다시 뽑은 95% 구간
  [8] (--speakers) 보낸 사람 이름 목록만으로 찾는 기준선: 개발용 R1·R2 에서만 (확인용에는 쓰지 않는다)
int8
  [9] 라이브러리(find)로 대화방 전체를 CPU 에서 처리한 실제 시간, 기본 모델과 8비트 양자화 모델의 세트별 P/R/F1
curve   (GPU 10~20분) M8 의 우위가 임계값을 옮긴 효과인지, 모델의 차이인지
  [10] M8·M5·결합(M5·M6·M7 확률 평균)의 임계값별 P/R/F1: 발화 단위만 / 최종 구성(전파 + 배제)
  [11] 같은 재현율에서의 정밀도: (가) 개발용(R1+R2)에서 재현율을 M8 에 맞춘 임계값을 확인용에 그대로 적용,
       (나) 세트마다 재현율을 M8 에 맞춤(상대 모델에 유리), (다) 재현율 0.90·0.94 에서의 정밀도
factor  (GPU 몇 분) 대화 단위 판단의 요소별 효과 (M8)
  [12] 임계값(0.5, 0.8) x 전파(끔, 켬) x 배제(끔, 켬) 8가지의 P/R/F1 과 최종 구성과의 짝지은 차이
  [13] 상수(전파 3회·0.5, 배제 5회·0.3)를 바꿨을 때의 P/R/F1
  [14] 대화의 앞 N 개 발화만으로 목록을 만들었을 때 (대화가 짧으면 효과가 얼마나 줄어드는가)
forms   (GPU 10분쯤, 상위 공개 모델을 다시 받는다) 인명의 형태에 따라 재현율이 어떻게 다른가
  [20] 정답 인명을 뒤에 붙은 말로 나눔(단독 / 호격 '아·야' / 접미사 '-이' / 조사 / 호칭 / 그 밖)
       -> 형태별 재현율: M8·M5(최종 구성), M8 단독, 상위 공개 모델(같은 후처리와 대화 단위 판단)
facts   (모델 불필요, 1분 안쪽) 논문 문장의 사실 확인: 있음/없음과 개수만
  [15] 탐지 모델 폴더마다 학습 자료의 구성(파일별 문장 수)과 '연구 대화방을 학습에 썼는가'
  [16] 연구 대화방 정답으로 미세 조정한 실험(ft)을 돌린 흔적, 저장된 언어 모델의 수
"""
import argparse
import glob
import json
import math
import os
import random
import sys
import time
from collections import Counter, defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

DIALOG = ["R1", "R2", "R3", "P1", "P2", "P3"]
CONFIRM = ["R3", "P2", "P3"]
GOLDS = {"R1": ("ksef_clean", "gold"), "R2": ("ksef_clean", "gold3"), "R3": ("ksef_clean", "gold4"),
         "P1": ("ext_kakao", "ext_gold"), "P2": ("ext_kakao", "ext_gold2"), "P3": ("ext_kakao", "ext_gold3")}


def section(title):
    print(f"\n===== {title} =====", flush=True)


def guarded(fn, *a):
    """한 항목이 실패해도 나머지는 잰다."""
    try:
        fn(*a)
    except Exception as e:  # noqa: BLE001
        print(f"  (이 항목은 건너뜀: {type(e).__name__}: {str(e)[:200]})", flush=True)


def mean(v):
    v = [x for x in v if x is not None and x == x]
    return sum(v) / len(v) if v else float("nan")


def f3(x):
    return "  -  " if x is None or x != x else f"{x:.3f}"


def load_sets(data, names=DIALOG):
    from room_lab import load
    out = []
    for n in names:
        src, g = GOLDS[n]
        gp = os.path.join(data, g, "gold.json")
        if os.path.exists(gp):
            out.append(load(f"{n}={os.path.join(data, src)}|{gp}|all"))
        else:
            print(f"  ({n}: {gp} 없음, 건너뜀)")
    return out


def key_of(t, s, e):
    return "".join(t[s:e].split())


# ---------------------------------------------------------------- numbers
def n_allpub():
    section("[1] 공개 모델 비교의 공정성 (대화 세트, 정확 일치 F1)")
    from allpub_table import load
    main_ = os.path.join(ROOT, "results", "allpub_compare.json")
    more = sorted(glob.glob(os.path.join(ROOT, "results", "allpub_compare_*.json")), key=os.path.getmtime)
    paths = ([main_] if os.path.exists(main_) else []) + more
    if not paths:
        print("  results/allpub_compare*.json 이 없습니다")
        return
    r, meta, ref = load(paths)
    ds = [s for s in DIALOG if s in r]
    cf = [s for s in CONFIRM if s in r]

    def cell(s, row, m="F1"):
        x = r[s].get(row)
        return x.get(m) if x else None

    def stats(conv, raw):
        """-> 여섯 세트 평균(대화 판단), 여섯 세트 평균(높은 쪽), 확인용 평균(대화 판단), 확인용 평균(높은 쪽), 확인용 겹침 평균(높은 쪽), R 범위, P 범위"""
        def pick(s, m="F1", best=False):
            a, b = cell(s, conv, m) if conv else None, cell(s, raw, m) if raw else None
            if best:
                c = [x for x in (a, b) if x is not None]
                return max(c) if c else None
            return a if a is not None else b
        rs = [pick(s, "R") for s in ds]
        ps = [pick(s, "P") for s in ds]
        return (mean([pick(s) for s in ds]), mean([pick(s, best=True) for s in ds]), mean([pick(s) for s in cf]),
                mean([pick(s, best=True) for s in cf]), mean([pick(s, "F1_overlap", True) for s in cf]),
                (min(x for x in rs if x is not None), max(x for x in rs if x is not None)),
                (min(x for x in ps if x is not None), max(x for x in ps if x is not None)))

    rows = {"M8": stats(ref, None)}
    worse = total = 0
    for k, v in meta.items():
        if "error" in v:
            continue
        raw, conv = f"{k} (공개)", f"{k} (공개) + 대화 단위 판단"
        has_conv = any(conv in r[s] for s in ds)
        if not any(raw in r[s] or conv in r[s] for s in ds):
            continue
        rows[k] = stats(conv if has_conv else None, raw)
        if has_conv:
            for s in ds:
                a, b = cell(s, conv), cell(s, raw)
                if a is not None and b is not None:
                    total += 1
                    worse += b > a
    print(f"  확인용 세트 = {', '.join(cf)} (M8 의 설정 선정에 쓰지 않은 세트).  '높은 쪽' = 그 모델의 발화 단위 값과 대화 단위 판단 값 중 높은 것")
    print(f"  {'모델':<10} 6세트평균  6세트(높은쪽)  확인용평균  확인용(높은쪽)  확인용겹침(높은쪽)   R 범위        P 범위")
    order = ["M8"] + sorted((k for k in rows if k != "M8"), key=lambda k: -rows[k][0])
    for k in order[:16]:
        a, b, c, d, e, rr, pp = rows[k]
        print(f"  {k:<10}  {f3(a)}     {f3(b)}        {f3(c)}       {f3(d)}          {f3(e)}        {rr[0]:.2f}~{rr[1]:.2f}   {pp[0]:.2f}~{pp[1]:.2f}")
    pub = [k for k in rows if k != "M8"]
    m8 = rows["M8"]
    for j, lab in ((0, "6세트 평균(대화 판단)"), (1, "6세트 평균(높은 쪽)"), (2, "확인용 평균(대화 판단)"), (3, "확인용 평균(높은 쪽)"),
                   (4, "확인용 겹침 평균(높은 쪽)")):
        best = max(pub, key=lambda k: rows[k][j] if rows[k][j] == rows[k][j] else -1)
        n_ge = sum(rows[k][j] >= m8[j] for k in pub if rows[k][j] == rows[k][j])
        print(f"  {lab}: M8 {f3(m8[j])}, 공개 {len(pub)}종 최고 {f3(rows[best][j])} ({best}), M8 이상인 공개 모델 {n_ge}종")
    print(f"  공개 모델에서 발화 단위 값이 대화 단위 판단 값보다 높은 칸: {worse} / {total}")
    print("  세트별 (M8 정확 P/R/F1, 겹침 F1 | 공개 최고 F1: 대화 판단, 높은 쪽)")
    for s in ds:
        x = r[s][ref]
        bc = max((cell(s, f"{k} (공개) + 대화 단위 판단") or cell(s, f"{k} (공개)") or 0) for k in pub)
        bb = max(max(cell(s, f"{k} (공개) + 대화 단위 판단") or 0, cell(s, f"{k} (공개)") or 0) for k in pub)
        print(f"    {s}: {x['P']:.3f}/{x['R']:.3f}/{x['F1']:.3f}, 겹침 {x.get('F1_overlap', float('nan')):.3f} | {bc:.3f}, {bb:.3f}")


def n_m5():
    section("[2] M5(n11)·M8(v16) 최종 구성의 세트별 P/R/F1 (eval_final_compare.json)")
    p = os.path.join(ROOT, "eval_final_compare.json")
    if not os.path.exists(p):
        print("  eval_final_compare.json 이 없습니다 (names 단계에서 다시 잽니다)")
        return
    x = json.load(open(p, encoding="utf-8"))
    for s, rows in x.items():
        if s.startswith("_"):
            continue
        for k, v in rows.items():
            if k.startswith(("v16", "n11")):
                d = v.get("diff")
                tail = f"   기준과의 F1 차이 {d[0]:+.3f} [{d[1]:+.3f}, {d[2]:+.3f}]" if d else ""
                print(f"  {s}  {k:<14} P {v['P']:.3f}  R {v['R']:.3f}  F1 {v['F1']:.3f}{tail}")


def welch(a, b):
    """평균 차이(b - a), Welch 95% 구간, p 값."""
    from scipy import stats
    na, nb = len(a), len(b)
    if na < 2 or nb < 2:
        return float("nan"), (float("nan"), float("nan")), float("nan")
    ma, mb = sum(a) / na, sum(b) / nb
    va = sum((x - ma) ** 2 for x in a) / (na - 1)
    vb = sum((x - mb) ** 2 for x in b) / (nb - 1)
    se = math.sqrt(va / na + vb / nb)
    if se == 0:
        return mb - ma, (mb - ma, mb - ma), float("nan")
    df = (va / na + vb / nb) ** 2 / ((va / na) ** 2 / (na - 1) + (vb / nb) ** 2 / (nb - 1))
    tc = stats.t.ppf(0.975, df)
    p = 2 * stats.t.sf(abs(mb - ma) / se, df)
    return mb - ma, (mb - ma - tc * se, mb - ma + tc * se), float(p)


def n_llm():
    section("[3] LLM 실험: 에폭별 추출률과 PPL (같은 시점의 값)")
    dirs = sorted(d for d in glob.glob(os.path.join(ROOT, "results", "kakao_*")) if glob.glob(os.path.join(d, "runs", "*.json")))
    if not dirs:
        print("  results/kakao_*/runs/*.json 이 없습니다")
        return
    PPL = [("ppl_self_non_pii", "PPL(같은 형식, 탐지 구간 제외)"), ("ppl_non_pii", "PPL(원본 문서, 개인정보 제외)"),
           ("ppl_on_original", "PPL(원본 문서 전체)")]
    for d in dirs:
        runs = [json.load(open(p, encoding="utf-8")) for p in sorted(glob.glob(os.path.join(d, "runs", "*.json")))]
        models = list(dict.fromkeys(r["model"] for r in runs))
        t = max(os.path.getmtime(p) for p in glob.glob(os.path.join(d, "runs", "*.json")))
        print(f"\n  --- {os.path.basename(d)}: 실행 {len(runs)}개, 모델 {len(models)}종, 마지막 수정 {time.strftime('%Y-%m-%d', time.localtime(t))} ---")
        for m in models:
            rs = [r for r in runs if r["model"] == m]
            eps = sorted({int(e) for r in rs for e in (r.get("by_epoch") or {str(r.get("epochs")): 0})})
            sec = mean([r.get("seconds") for r in rs])
            print(f"  [{m}]  (실행 하나에 평균 {sec / 60:.0f}분)" if sec == sec else f"  [{m}]")
            for e in eps:
                def at(r):
                    be = r.get("by_epoch")
                    return be.get(str(e)) if be else (r if int(r.get("epochs", -1)) == e else None)
                by = defaultdict(list)
                for r in rs:
                    x = at(r)
                    if x:
                        by[r["dataset"]].append(x)
                parts = []
                for dsn in "ABC":
                    v = by.get(dsn, [])
                    if v:
                        ex = mean([x.get("pii_extraction") for x in v])
                        px = mean([x.get("pii_extraction_prefix") for x in v])
                        parts.append(f"{dsn} 추출 {ex:.1f}/{px:.1f}% (n={len(v)})")
                print(f"    에폭 {e:>2}: " + "   ".join(parts))
                if by.get("A"):
                    typ = sorted({k[8:] for x in by["A"] for k in x if k.startswith("extract_") and not k.startswith(("extract_prefix", "extract_n"))})
                    print("             A 유형별 정확/접두: " + ", ".join(
                        f"{t_} {mean([x.get('extract_' + t_) for x in by['A']]):.1f}/{mean([x.get('extract_prefix_' + t_) for x in by['A']]):.1f}"
                        for t_ in typ))
                miss = [(dsn, mean([x.get("missed_extraction") for x in by[dsn]]), mean([x.get("missed_extraction_prefix") for x in by[dsn]]),
                         mean([x.get("missed_n") for x in by[dsn]])) for dsn in "ABC" if any("missed_extraction" in x for x in by.get(dsn, []))]
                if miss:
                    print("             놓친 이름 추출(정확/접두, 개수): " + ", ".join(f"{a} {b:.1f}/{c:.1f}% (n={n:.0f})" for a, b, c, n in miss))
                for key, lab in PPL:
                    va = [x[key] for x in by.get("A", []) if key in x]
                    if not va:
                        continue
                    line = f"             {lab}: A {mean(va):.2f}"
                    for dsn in "BC":
                        vb = [x[key] for x in by.get(dsn, []) if key in x]
                        if vb:
                            dd, (lo, hi), p = welch(va, vb)
                            ma = mean(va)
                            line += f" | {dsn} {mean(vb):.2f} ({100 * dd / ma:+.1f}%, 95% 구간 [{100 * lo / ma:+.1f}, {100 * hi / ma:+.1f}]%, p={p:.3f})"
                    vb, vc = [x[key] for x in by.get("B", []) if key in x], [x[key] for x in by.get("C", []) if key in x]
                    if vb and vc:
                        line += f" | B 대 C p={welch(vb, vc)[2]:.3f}"
                    print(line)


def read_corpus(data, src):
    from make_abc import find_dir, read
    d = find_dir(os.path.join(data, src), "오리지널")
    out = []
    for part in ("train", "test"):
        p = os.path.join(d, part + ".jsonl")
        if os.path.exists(p):
            out += read(p)
    return out


def n_regex(data):
    section("[4] 연구 대화방의 정형 개인정보: 탐지 수와 서로 다른 값의 수")
    from pipeline.pii import regex_spans
    corpus = read_corpus(data, "ksef_clean")
    vals = defaultdict(Counter)
    for t in corpus:
        for s, e, lab in regex_spans(t):
            v = t[s:e]
            v = "".join(c for c in v if c.isdigit()) if lab in ("PHONE", "RRN") else v.lower()
            vals[lab][v] += 1
    print(f"  발화 {len(corpus)}개")
    for lab in ("EMAIL", "PHONE", "RRN"):
        c = vals[lab]
        tot = sum(c.values())
        top = sorted(c.values(), reverse=True)
        print(f"  {lab}: 탐지 {tot}개, 서로 다른 값 {len(c)}개" + (
            f", 값 하나의 반복 횟수 중앙값 {top[len(top) // 2]}회·최대 {top[0]}회, 가장 많이 반복된 3개 값이 전체의 {100 * sum(top[:3]) / tot:.0f}%" if tot else ""))


def name_stats(sets):
    """세트별 정답 이름: 개수, 종류 수, 상위 집중도 -> {세트: Counter(이름 꼴)} (꼴 자체는 출력하지 않는다)."""
    kinds = {}
    for name, _, corpus, idx, G in sets:
        c = Counter(key_of(corpus[i], s, e) for i, g in zip(idx, G) for s, e in g)
        kinds[name] = c
        tot = sum(c.values())
        top = sorted(c.values(), reverse=True)
        once = sum(1 for v in c.values() if v == 1)
        print(f"  {name}: 발화 {len(idx)}개, 정답 이름 {tot}개, 서로 다른 이름 {len(c)}종 (한 번만 나온 것 {once}종), "
              f"가장 많은 5종이 {100 * sum(top[:5]) / max(1, tot):.0f}%, 10종이 {100 * sum(top[:10]) / max(1, tot):.0f}%")
    for tgt, base in (("R3", ("R1", "R2")), ("R2", ("R1",)), ("P2", ("P1",)), ("P3", ("P1", "P2"))):
        if tgt in kinds and all(b in kinds for b in base):
            seen = set().union(*(kinds[b] for b in base))
            c = kinds[tgt]
            n_seen = sum(v for k, v in c.items() if k in seen)
            print(f"  {tgt} 의 정답 이름 {sum(c.values())}개 중 {'·'.join(base)} 정답에도 나온 이름 꼴: {n_seen}개 "
                  f"({sum(1 for k in c if k in seen)}종), 처음 나온 꼴: {sum(c.values()) - n_seen}개 ({sum(1 for k in c if k not in seen)}종)")
    return kinds


def n_names(data):
    section("[5] 정답 이름의 종류 수와 세트 사이 겹침")
    name_stats(load_sets(data))
    print("  학습 구간(train)에서 뽑아 사람이 확인한 정답 발화 수 (놓친 이름 추출 실험에 쓸 수 있는 것):")
    for g in ("gold", "gold3", "gold4", "gold_blind", "gold_train"):
        gp = os.path.join(data, g, "gold_train.json" if g == "gold_train" else "gold.json")
        if not os.path.exists(gp):
            print(f"    {g}: 없음")
            continue
        j = json.load(open(gp, encoding="utf-8"))
        rows = [r for r in j["lines"] if r.get("done")]
        tr = [r for r in rows if r.get("split") == "train"]
        print(f"    {g}: 확인한 발화 {len(rows)}개 (그중 split=train {len(tr)}개), 이름 {sum(len(r['spans']) for r in rows)}개, "
              f"from_split={(j.get('meta') or {}).get('from_split')}")


# ---------------------------------------------------------------- names
def prf(rows, ix):
    tp = sum(rows[i][0] for i in ix)
    ng = sum(rows[i][1] for i in ix)
    npd = sum(rows[i][2] for i in ix)
    p, r = tp / max(1, npd), tp / max(1, ng)
    return p, r, (2 * p * r / (p + r) if p + r else 0.0)


def q95(v):
    v = sorted(v)
    return v[int(0.025 * len(v))], v[int(0.975 * len(v)) - 1]


def paired(G, Pa, Pb, n_boot=2000, seed=0):
    """발화를 다시 뽑는 짝지은 부트스트랩 -> a, b 의 (P, R, F1) 값·95% 구간, 차이(a - b)의 값·95% 구간."""
    ra = [(len(set(map(tuple, g)) & set(map(tuple, p))), len(g), len(p)) for g, p in zip(G, Pa)]
    rb = [(len(set(map(tuple, g)) & set(map(tuple, p))), len(g), len(p)) for g, p in zip(G, Pb)]
    n = len(G)
    rng = random.Random(seed)
    va, vb = [], []
    for _ in range(n_boot):
        ix = [rng.randrange(n) for _ in range(n)]
        va.append(prf(ra, ix))
        vb.append(prf(rb, ix))
    full_a, full_b = prf(ra, range(n)), prf(rb, range(n))
    ci_a = [q95([x[j] for x in va]) for j in range(3)]
    ci_b = [q95([x[j] for x in vb]) for j in range(3)]
    diff = [(full_a[j] - full_b[j],) + q95([x[j] - y[j] for x, y in zip(va, vb)]) for j in range(3)]
    return full_a, ci_a, full_b, ci_b, diff


def final_preds(models, corpora, device, thresh=0.8, prop=(3, 0.5), drop=(5, 0.3)):
    """final_compare.py 와 같은 최종 구성으로 모델마다 대화 전체를 예측 -> {모델: {원문 묶음: 줄마다 구간}}."""
    import torch
    import pipeline.ner as N
    from combo_search import decode
    from final_compare import post, room
    from pipeline.ner import HFTagger, split_spec
    N.JOIN_SPACE = True
    out = {}
    for lab, path in models:
        path, person = split_spec(path)
        if not os.path.exists(os.path.join(path, "config.json")):
            print(f"  ({lab}: {path} 없음, 건너뜀)")
            continue
        tg = HFTagger({"person_labels": person, "max_len": 256}, device)
        tg.load(path)
        out[lab] = {}
        with torch.inference_mode():
            for d, corpus in corpora.items():
                out[lab][d] = room(corpus, decode(corpus, tg.token_probs(corpus), thresh, post), prop, drop)
        del tg
        if device.startswith("cuda"):
            torch.cuda.empty_cache()
        print(f"  계산: {lab} (최종 구성)", flush=True)
    return out


def cmd_names(a):
    import torch
    device = a.device or ("cuda" if torch.cuda.is_available() else "cpu")
    sets = load_sets(a.data)
    corpora = {}
    for _, d, corpus, _, _ in sets:
        corpora.setdefault(d, corpus)
    section("[6] M8 과 M5: 같은 최종 구성에서의 P/R/F1, 95% 구간, 짝지은 차이 (M8 - M5)")
    preds = final_preds([("M8", a.m8), ("M5", a.m5)], corpora, device)
    if "M8" not in preds:
        raise SystemExit("M8 모델 폴더가 없습니다")
    per = {}
    for name, d, corpus, idx, G in sets:
        per[name] = (G, {k: [preds[k][d][i] for i in idx] for k in preds})
    groups = [(n, [n]) for n in per] + [("R1+R2+R3", ["R1", "R2", "R3"]), ("P1+P2+P3", ["P1", "P2", "P3"])]
    for lab, members in groups:
        if not all(m in per for m in members):
            continue
        G = [g for m in members for g in per[m][0]]
        Pa = [p for m in members for p in per[m][1]["M8"]]
        if "M5" in preds:
            Pb = [p for m in members for p in per[m][1]["M5"]]
            fa, ca, fb, cb, df = paired(G, Pa, Pb, a.boot)
            print(f"  {lab:<9} M8 P {fa[0]:.3f} [{ca[0][0]:.3f}, {ca[0][1]:.3f}]  R {fa[1]:.3f} [{ca[1][0]:.3f}, {ca[1][1]:.3f}]  F1 {fa[2]:.3f}")
            print(f"  {'':<9} M5 P {fb[0]:.3f} [{cb[0][0]:.3f}, {cb[0][1]:.3f}]  R {fb[1]:.3f} [{cb[1][0]:.3f}, {cb[1][1]:.3f}]  F1 {fb[2]:.3f}")
            print(f"  {'':<9} 차이 P {df[0][0]:+.3f} [{df[0][1]:+.3f}, {df[0][2]:+.3f}]  R {df[1][0]:+.3f} [{df[1][1]:+.3f}, {df[1][2]:+.3f}]  "
                  f"F1 {df[2][0]:+.3f} [{df[2][1]:+.3f}, {df[2][2]:+.3f}]")
        else:
            fa, ca, *_ = paired(G, Pa, Pa, a.boot)
            print(f"  {lab:<9} M8 P {fa[0]:.3f} [{ca[0][0]:.3f}, {ca[0][1]:.3f}]  R {fa[1]:.3f} [{ca[1][0]:.3f}, {ca[1][1]:.3f}]  F1 {fa[2]:.3f}")

    section("[7] 이름 종류별 재현율: 다른 세트 정답에도 나온 이름 / 처음 나온 이름, 이름 종류 단위 95% 구간")
    kinds = name_stats(sets)
    by = {s[0]: s for s in sets}
    for tgt, base in (("R3", ("R1", "R2")), ("P2", ("P1",)), ("P3", ("P1", "P2"))):
        if tgt not in by or not all(b in kinds for b in base):
            continue
        seen = set().union(*(kinds[b] for b in base))
        _, d, corpus, idx, G = by[tgt]
        for k in preds:
            hit = defaultdict(lambda: [0, 0])  # 이름 꼴 -> [맞힘, 정답]
            for i, g in zip(idx, G):
                p = set(map(tuple, preds[k][d][i]))
                for s, e in g:
                    h = hit[key_of(corpus[i], s, e)]
                    h[0] += (s, e) in p
                    h[1] += 1
            a_s = [sum(v[j] for kk, v in hit.items() if kk in seen) for j in (0, 1)]
            a_n = [sum(v[j] for kk, v in hit.items() if kk not in seen) for j in (0, 1)]
            ks = list(hit)
            rng = random.Random(0)
            vals = []
            for _ in range(a.boot):
                pick = [hit[ks[rng.randrange(len(ks))]] for _ in ks]
                vals.append(sum(v[0] for v in pick) / max(1, sum(v[1] for v in pick)))
            lo, hi = q95(vals)
            new_k = [hit[kk] for kk in hit if kk not in seen]
            vals2 = []
            for _ in range(a.boot if new_k else 0):
                pick = [new_k[rng.randrange(len(new_k))] for _ in new_k]
                vals2.append(sum(v[0] for v in pick) / max(1, sum(v[1] for v in pick)))
            lo2, hi2 = q95(vals2) if vals2 else (float("nan"), float("nan"))
            print(f"  {tgt} {k}: 전체 재현율 {sum(v[0] for v in hit.values()) / max(1, sum(v[1] for v in hit.values())):.3f} "
                  f"(이름 종류 단위 95% 구간 [{lo:.3f}, {hi:.3f}], {len(ks)}종) | {'·'.join(base)} 에도 나온 이름 {a_s[0]}/{a_s[1]} = "
                  f"{a_s[0] / max(1, a_s[1]):.3f} | 처음 나온 이름 {a_n[0]}/{a_n[1]} = {a_n[0] / max(1, a_n[1]):.3f} [{lo2:.3f}, {hi2:.3f}]")

    if a.speakers:
        section("[8] 보낸 사람 이름 목록만으로 찾는 기준선 (개발용 R1·R2 에서만)")
        from eval_gold import score
        from miss_probe import load_speakers, seed_forms
        from pipeline.recall import apply_name_list
        senders, how = load_speakers(a.speakers)
        shaped, every = seed_forms(senders)
        every = {w for w in every if 2 <= len(w) <= 4}
        print(f"  보낸 사람 {len(senders)}명 (읽은 방식 {dict(how)}), 목록의 이름 꼴 {len(every)}개 (그중 이름 모양 {len(shaped)}개)")
        for name in ("R1", "R2"):
            if name not in by:
                continue
            _, d, corpus, idx, G = by[name]
            L = [corpus[i] for i in idx]
            c = kinds[name]
            in_list = sum(v for k, v in c.items() if k in every)
            print(f"  {name}: 정답 이름 {sum(c.values())}개 중 목록에 있는 꼴 {in_list}개 ({100 * in_list / max(1, sum(c.values())):.0f}%)")
            for lab, names_ in (("목록 전체", every), ("이름 모양만", shaped)):
                P = apply_name_list(L, [[] for _ in L], names_)[0]
                r = score(G, P)
                print(f"    {lab}: P {r['P']:.3f}  R {r['R']:.3f}  F1 {r['F1']:.3f}   (M8 최종 구성: "
                      f"P {score(G, [preds['M8'][d][i] for i in idx])['P']:.3f}  R {score(G, [preds['M8'][d][i] for i in idx])['R']:.3f})")
    else:
        print("\n  ([8] 보낸 사람 이름 기준선은 --speakers 를 주면 잽니다)")


# ---------------------------------------------------------------- int8
def cmd_int8(a):
    import torch
    from eval_gold import score
    from pipeline.deid_api import Deidentifier
    try:
        import psutil
        proc = psutil.Process()
    except ImportError:
        proc = None
    section("[9] 라이브러리(find)를 CPU 만으로: 대화 전체 실측 시간과 정확도 (기본 모델 / 8비트 양자화)")
    sets = load_sets(a.data, DIALOG if not a.room_only else ["R1", "R2", "R3"])
    corpora = {}
    for _, d, corpus, _, _ in sets:
        corpora.setdefault(d, corpus)
    print(f"  CPU 스레드 {torch.get_num_threads()}, torch {torch.__version__}")
    res = {}
    for lab, q in (("기본(fp32)", False), ("8비트 양자화", True)):
        t0 = time.perf_counter()
        d_ = Deidentifier(a.m8, quantize=q, device="cpu")
        load_s = time.perf_counter() - t0
        d_.find(next(iter(corpora.values()))[:32])  # 데우기
        res[lab] = {}
        for d, corpus in corpora.items():
            t0 = time.perf_counter()
            found = d_.find(corpus)
            sec = time.perf_counter() - t0
            res[lab][d] = [[(s, e) for s, e, k in sp if k == "PER"] for sp in found]
            nchar = sum(len(t) for t in corpus) / max(1, len(corpus))
            mem = f", 메모리 {proc.memory_info().rss / 2**30:.1f} GB" if proc else ""
            print(f"  [{lab}] 발화 {len(corpus)}개 (평균 {nchar:.1f}자): {sec:.1f}초, 초당 {len(corpus) / sec:.1f}개, 불러오기 {load_s:.1f}초{mem}", flush=True)
        del d_
    for name, d, corpus, idx, G in sets:
        line = f"  {name}:"
        for lab in res:
            r = score(G, [res[lab][d][i] for i in idx])
            line += f"  {lab} P {r['P']:.3f} R {r['R']:.3f} F1 {r['F1']:.3f}"
        if len(res) == 2:
            p1, p2 = (res[k][d] for k in res)
            line += f"  | 정답 발화에서 두 모델 결과가 같은 비율 {sum(set(p1[i]) == set(p2[i]) for i in idx) / max(1, len(idx)):.3f}"
        print(line)
    if len(res) == 2:
        for d, corpus in corpora.items():
            p1, p2 = (res[k][d] for k in res)
            print(f"  발화 {len(corpus)}개 전체에서 두 모델 결과가 같은 발화 비율 {sum(set(x) == set(y) for x, y in zip(p1, p2)) / len(corpus):.4f}")


# ---------------------------------------------------------------- curve / factor
PROP, DROP, TH_FINAL = (3, 0.5), (5, 0.3), 0.8


def all_probs(models, corpora, device):
    """모델마다 대화 전체의 토큰 확률을 한 번만 계산한다 (임계값을 바꿔 가며 다시 쓴다) -> {모델: {원문 묶음: 확률}}."""
    import torch
    import pipeline.ner as N
    from pipeline.ner import HFTagger, split_spec
    N.JOIN_SPACE = True
    out = {}
    for lab, path in models:
        path, person = split_spec(path)
        if not os.path.exists(os.path.join(path, "config.json")):
            print(f"  ({lab}: {path} 없음, 건너뜀)")
            continue
        tg = HFTagger({"person_labels": person, "max_len": 256}, device)
        tg.load(path)
        with torch.inference_mode():
            out[lab] = {d: tg.token_probs(corpus) for d, corpus in corpora.items()}
        del tg
        if device.startswith("cuda"):
            torch.cuda.empty_cache()
        print(f"  확률 계산: {lab}", flush=True)
    return out


def room_opt(corpus, P, prop, drop, lists_from=None):
    """대화 단위 판단을 요소별로 켜고 끈다. prop/drop 이 None 이면 그 단계를 건너뛴다 (둘 다 켜면 final_compare.room 과 같다).
    lists_from: 목록을 만들 때 쓸 발화 수 (None = 대화 전체)."""
    from pipeline.recall import apply_name_list, auto_name_list, drop_names, rare_name_list
    c, p = (corpus, P) if lists_from is None else (corpus[:lists_from], P[:lists_from])
    out = apply_name_list(corpus, P, auto_name_list(c, p, prop[0], prop[1]))[0] if prop else P
    return drop_names(corpus, out, rare_name_list(c, p, drop[0], drop[1]))[0] if drop else out


def rows_of(G, P):
    return [(len(set(map(tuple, g)) & set(map(tuple, p))), len(g), len(p)) for g, p in zip(G, P)]


class Operating:
    """(모델, 임계값) 마다 대화 전체의 예측을 한 번만 만들어 두고 세트·묶음별 점수를 낸다."""

    def __init__(self, probs, corpora, sets):
        from combo_search import decode
        from final_compare import post
        self.probs, self.corpora, self.sets = probs, corpora, {n: (d, idx, G) for n, d, _, idx, G in sets}
        self.decode, self.post, self.cache, self.mx, self.scans = decode, post, {}, {}, {}

    def line(self, lab, th):
        """발화 단위 예측. 인명 확률이 임계값에 못 미치는 발화는 건너뛴다 (combo_search.decode 와 결과가 같다)."""
        if lab not in self.mx:
            self.mx[lab] = {d: [max((pb + pi for _, pb, pi in pr), default=0.0) for _, pr in rows] for d, rows in self.probs[lab].items()}
        out = {}
        for d, c in self.corpora.items():
            rows, mx = self.probs[lab][d], self.mx[lab][d]
            out[d] = [self.decode([t], [rows[i]], th, self.post)[0] if mx[i] >= th else [] for i, t in enumerate(c)]
        return out

    def preds(self, lab, th, prop=PROP, drop=DROP, lists_from=None):
        key = (lab, round(th, 4), prop, drop, lists_from)
        if key not in self.cache:
            k0 = (lab, round(th, 4), "line")
            if k0 not in self.cache:
                self.cache[k0] = self.line(lab, th)
            self.cache[key] = {d: room_opt(c, self.cache[k0][d], prop, drop, lists_from) for d, c in self.corpora.items()}
        return self.cache[key]

    def scan(self, lab, member_lists):
        """임계값 0.01~0.99 를 모두 재서 묶음별 (P, R, F1) 만 남긴다 (최종 구성). 대화 단위 판단 때문에 재현율이
        임계값에 대해 꼭 단조롭지는 않아서, 이분 탐색 대신 전부 잰다."""
        res = {}
        for k in range(1, 100):
            line = self.line(lab, k / 100)
            fin = {d: room_opt(c, line[d], PROP, DROP) for d, c in self.corpora.items()}
            res[k] = {}
            for m in member_lists:
                G, P = self.take(fin, m)
                res[k][tuple(m)] = prf(rows_of(G, P), range(len(G)))
        self.scans[lab] = res
        print(f"  임계값 0.01~0.99 계산: {lab}", flush=True)

    def take(self, pred, members):
        G = [g for m in members for g in self.sets[m][2]]
        P = [pred[self.sets[m][0]][i] for m in members for i in self.sets[m][1]]
        return G, P

    def prf(self, lab, th, members, prop=PROP, drop=DROP, lists_from=None):
        G, P = self.take(self.preds(lab, th, prop, drop, lists_from), members)
        return prf(rows_of(G, P), range(len(G)))

    def th_for_recall(self, lab, members, target):
        """재현율이 target 이상인 가장 높은 임계값 (0.01 단위, 최종 구성). 없으면 None. scan 을 먼저 불러야 한다."""
        sc = self.scans[lab]
        ok = [k for k in sc if sc[k][tuple(members)][1] >= target - 1e-9]
        return max(ok) / 100 if ok else None

    def max_recall(self, lab, members):
        return max(v[tuple(members)][1] for v in self.scans[lab].values())


def _setup(a, models):
    import torch
    device = a.device or ("cuda" if torch.cuda.is_available() else "cpu")
    sets = load_sets(a.data)
    corpora = {}
    for _, d, corpus, _, _ in sets:
        corpora.setdefault(d, corpus)
    probs = all_probs(models, corpora, device)
    if "M8" not in probs:
        raise SystemExit("M8 모델 폴더가 없습니다")
    return Operating(probs, corpora, sets), [n for n, *_ in sets]


def _groups(have):
    g = [("R3 (확인용)", ["R3"]), ("R1+R2 (개발용)", ["R1", "R2"]), ("P2+P3 (확인용)", ["P2", "P3"]), ("P1 (개발용)", ["P1"])]
    return [(lab, m) for lab, m in g if all(x in have for x in m)]


def cmd_curve(a):
    from combo_search import avg_probs
    op, have = _setup(a, [("M8", a.m8), ("M5", a.m5), ("M6", a.m6), ("M7", a.m7)])
    if all(k in op.probs for k in ("M5", "M6", "M7")):
        op.probs["결합"] = {d: avg_probs([op.probs[k][d] for k in ("M5", "M6", "M7")]) for d in op.corpora}
    labs = [k for k in ("M8", "M5", "결합") if k in op.probs]
    groups = _groups(have)
    each = [(f"{n} (확인용)", [n]) for n in ("P2", "P3") if n in have]  # (나) 에서는 P2, P3 도 따로 본다
    for lab in labs:
        op.scan(lab, [m for _, m in groups + each])
    section("[10] 임계값별 P / R / F1  (왼쪽: 발화 단위만, 오른쪽: 최종 구성 = 전파 3회·0.5 + 배제 5회·0.3)")
    for glab, members in groups:
        print(f"  -- {glab}")
        for lab in labs:
            for th in (0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9):
                l, f = op.prf(lab, th, members, None, None), op.prf(lab, th, members)
                print(f"  {lab:<3} @{th:.1f}  {l[0]:.3f} / {l[1]:.3f} / {l[2]:.3f}   |   {f[0]:.3f} / {f[1]:.3f} / {f[2]:.3f}", flush=True)
    section("[11] 같은 재현율에서의 정밀도 (모두 최종 구성, 재기만 하고 구성은 바꾸지 않는다)")
    others = [k for k in labs if k != "M8"]
    dev = [m for m in ("R1", "R2") if m in have]
    if dev and others:
        print("  (가) 개발용 R1+R2 에서 재현율이 M8(임계값 0.8) 이상이 되는 가장 높은 임계값을 정하고, 확인용에 그대로 적용")
        tgt = op.prf("M8", TH_FINAL, dev)[1]
        for lab in others:
            th = op.th_for_recall(lab, dev, tgt)
            if th is None:
                print(f"  {lab}: 어느 임계값에서도 개발용 재현율 {tgt:.3f} 에 못 미침 (최대 {op.max_recall(lab, dev):.3f})")
                continue
            print(f"  {lab}: 임계값 {th:.2f} (개발용 재현율 {op.prf(lab, th, dev)[1]:.3f}, M8 {tgt:.3f})")
            for glab, members in groups:
                Ga, Pa = op.take(op.preds("M8", TH_FINAL), members)
                _, Pb = op.take(op.preds(lab, th), members)
                fa, _, fb, _, df = paired(Ga, Pa, Pb, a.boot)
                print(f"     {glab:<15} M8 {fa[0]:.3f} / {fa[1]:.3f} / {fa[2]:.3f}   {lab} {fb[0]:.3f} / {fb[1]:.3f} / {fb[2]:.3f}   "
                      f"차이 P {df[0][0]:+.3f} [{df[0][1]:+.3f}, {df[0][2]:+.3f}]  R {df[1][0]:+.3f} [{df[1][1]:+.3f}, {df[1][2]:+.3f}]  "
                      f"F1 {df[2][0]:+.3f} [{df[2][1]:+.3f}, {df[2][2]:+.3f}]", flush=True)
    print("  (나) 세트마다 재현율을 M8(임계값 0.8)에 맞춘 임계값 (그 세트를 보고 맞춘 값이라 상대 모델에 유리)")
    for glab, members in groups + each:
        tgt = op.prf("M8", TH_FINAL, members)
        for lab in others:
            th = op.th_for_recall(lab, members, tgt[1])
            if th is None:
                print(f"     {glab:<15} {lab}: 어느 임계값에서도 재현율 {tgt[1]:.3f} 에 못 미침 (최대 {op.max_recall(lab, members):.3f})")
                continue
            Ga, Pa = op.take(op.preds("M8", TH_FINAL), members)
            _, Pb = op.take(op.preds(lab, th), members)
            fa, _, fb, _, df = paired(Ga, Pa, Pb, a.boot)
            print(f"     {glab:<15} M8 P {fa[0]:.3f} R {fa[1]:.3f}   {lab} @{th:.2f} P {fb[0]:.3f} R {fb[1]:.3f}   "
                  f"정밀도 차이 {df[0][0]:+.3f} [{df[0][1]:+.3f}, {df[0][2]:+.3f}]", flush=True)
    if "R3" in have:
        print("  (곡선용) R3, 최종 구성, 임계값 0.05 간격의 재현율 / 정밀도")
        for lab in labs:
            sc = op.scans[lab]
            print(f"  {lab:<3} " + "  ".join(f"{k / 100:.2f}:{sc[k][('R3',)][1]:.3f}/{sc[k][('R3',)][0]:.3f}" for k in range(5, 100, 5)), flush=True)
    print("  (다) 재현율 0.90, 0.94 이상이 되는 가장 높은 임계값에서의 정밀도")
    for glab, members in groups[:2]:
        for lv in (0.90, 0.94):
            cells = []
            for lab in labs:
                th = op.th_for_recall(lab, members, lv)
                cells.append(f"{lab} 도달 못함" if th is None else f"{lab} @{th:.2f} P {op.prf(lab, th, members)[0]:.3f}")
            print(f"     {glab:<15} R >= {lv:.2f}:  " + "   ".join(cells), flush=True)


def cmd_factor(a):
    op, have = _setup(a, [("M8", a.m8)])
    groups = _groups(have)
    combos = [(th, pr, dr) for th in (0.5, 0.8) for pr in (None, PROP) for dr in (None, DROP)]
    name = lambda th, pr, dr: f"임계값 {th:.1f}  전파 {'켬' if pr else '끔'}  배제 {'켬' if dr else '끔'}"
    section("[12] 임계값 x 전파 x 배제 8가지 (M8)  P / R / F1, 대괄호는 최종 구성(0.8, 켬, 켬)과의 짝지은 차이의 95% 구간")
    for glab, members in groups:
        print(f"  -- {glab}")
        Gf, Pf = op.take(op.preds("M8", TH_FINAL), members)
        for th, pr, dr in combos:
            G, P = op.take(op.preds("M8", th, pr, dr), members)
            fa, ca, _, _, df = paired(G, P, Pf, a.boot)
            tail = "(최종 구성)" if (th, pr, dr) == (TH_FINAL, PROP, DROP) else \
                f"P {df[0][0]:+.3f} [{df[0][1]:+.3f}, {df[0][2]:+.3f}]  R {df[1][0]:+.3f} [{df[1][1]:+.3f}, {df[1][2]:+.3f}]  F1 {df[2][0]:+.3f} [{df[2][1]:+.3f}, {df[2][2]:+.3f}]"
            print(f"  {name(th, pr, dr)}   {fa[0]:.3f} / {fa[1]:.3f} / {fa[2]:.3f}   {tail}", flush=True)
    section("[13] 상수를 바꿨을 때 (임계값 0.8, 재기만 하고 최종 구성은 바꾸지 않는다)  P / R / F1")
    rg = [g for g in groups if g[1][0].startswith("R")]
    print("  전파: 횟수 x 비율 (배제는 5회·0.3 고정)")
    for k in (2, 3, 5):
        for r in (0.3, 0.5, 0.7):
            cells = [f"{glab} {x[0]:.3f} / {x[1]:.3f} / {x[2]:.3f}" for glab, m in rg for x in [op.prf("M8", TH_FINAL, m, (k, r), DROP)]]
            print(f"  {k}회·{r:.1f}{' *' if (k, r) == PROP else '  '}  " + "   ".join(cells), flush=True)
    print("  배제: 횟수 x 비율 (전파는 3회·0.5 고정)")
    for k in (3, 5, 8):
        for r in (0.2, 0.3, 0.4):
            cells = [f"{glab} {x[0]:.3f} / {x[1]:.3f} / {x[2]:.3f}" for glab, m in rg for x in [op.prf("M8", TH_FINAL, m, PROP, (k, r))]]
            print(f"  {k}회·{r:.1f}{' *' if (k, r) == DROP else '  '}  " + "   ".join(cells), flush=True)
    print("  (* = 논문의 값)")
    section("[14] 목록(전파·배제)을 대화의 앞 N 개 발화만으로 만들었을 때 (임계값 0.8, 연구 대화방)  P / R / F1")
    room_d = {op.sets[m][0] for m in have if m.startswith("R")}
    n_all = max((len(op.corpora[d]) for d in room_d), default=0)
    for n in (500, 1000, 2000, 5000, None):
        if n is not None and n >= n_all:
            continue
        cells = [f"{glab} {x[0]:.3f} / {x[1]:.3f} / {x[2]:.3f}" for glab, m in rg for x in [op.prf("M8", TH_FINAL, m, PROP, DROP, n)]]
        print(f"  {'전체 ' + str(n_all) if n is None else '앞 ' + str(n):<11}  " + "   ".join(cells), flush=True)
    base = [f"{glab} {x[0]:.3f} / {x[1]:.3f} / {x[2]:.3f}" for glab, m in rg for x in [op.prf("M8", TH_FINAL, m, None, None)]]
    print(f"  {'목록 없음':<11}  " + "   ".join(base))


# ---------------------------------------------------------------- forms
_HON = ["선생님", "교수님", "할머니", "할아버지", "언니", "오빠", "누나", "형님", "선배", "이모", "삼촌", "엄마", "아빠", "대리", "과장",
        "팀장", "부장", "사장", "대표", "쌤", "샘", "형", "씨", "님", "군", "양"]
_SUF_I = ["이가", "이는", "이도", "이랑", "이한테", "이를", "이의", "이만", "이에게", "이와", "이하고", "이보다", "이처럼", "이까지", "이부터"]
_PART = ["이라고", "라고", "이랑", "랑", "으로", "로", "이나", "나", "한테", "에게", "께", "보다", "처럼", "까지", "부터", "하고", "에서",
         "이야", "이네", "이다", "이지", "이고", "이면", "이요", "가", "이", "은", "는", "을", "를", "의", "도", "만", "와", "과", "에"]
FORMS = ["단독", "호격 (아·야)", "접미사 '-이' + 조사", "조사", "호칭", "그 밖 (다른 말이 붙음)"]


def _hg(ch):
    return "가" <= ch <= "힣"


def name_form(t, e):
    """정답 인명의 끝 위치 e 뒤에 무엇이 붙었는지로 형태를 정한다 (규칙으로 나눈 근사)."""
    after = t[e:]
    rest = after[1:] if after[:1] == " " else after
    for h in _HON:
        if rest.startswith(h):
            nxt = rest[len(h):len(h) + 1]
            if len(h) > 1 or not nxt or not _hg(nxt) or nxt in "이가은는을를도랑야아":
                return "호칭"
    if not after or not _hg(after[0]):
        return "단독"
    done = lambda p: after.startswith(p) and not (len(after) > len(p) and _hg(after[len(p)]))  # noqa: E731
    if done("아") or done("야"):
        return "호격 (아·야)"
    if any(done(p) for p in _SUF_I):
        return "접미사 '-이' + 조사"
    if any(done(p) for p in _PART):
        return "조사"
    return "그 밖 (다른 말이 붙음)"


def cmd_forms(a):
    import torch
    from final_compare import post
    device = a.device or ("cuda" if torch.cuda.is_available() else "cpu")
    sets = load_sets(a.data)
    corpora = {}
    for _, d, corpus, _, _ in sets:
        corpora.setdefault(d, corpus)
    section("[20] 인명의 형태별 재현율 (정확히 일치 / 겹치면 맞음). 형태는 정답 인명 뒤에 붙은 말로 나눈 근사")
    preds = final_preds([("M8", a.m8), ("M5", a.m5)], corpora, device)
    if "M8" not in preds:
        raise SystemExit("M8 모델 폴더가 없습니다")
    solo = all_probs([("M8", a.m8)], corpora, device)
    from combo_search import decode
    preds["M8 단독"] = {d: decode(c, solo["M8"][d], 0.5, post) for d, c in corpora.items()}
    if a.pub:
        import hub_models as HM
        for key in [k for k in a.pub.split(",") if k]:
            try:
                hub = HM.load(key, device)
                preds[key] = {d: room_opt(c, [post(t, sp) for t, sp in zip(c, hub.predict(c))], PROP, DROP) for d, c in corpora.items()}
                print(f"  계산: 공개 모델 {key} (같은 후처리 + 대화 단위 판단)", flush=True)
                del hub
            except Exception as e:  # noqa: BLE001  모델 하나가 실패해도 나머지는 잰다
                print(f"  (공개 모델 {key}: 불러오지 못함, 건너뜀: {type(e).__name__}: {str(e)[:160]})", flush=True)
            if device.startswith("cuda"):
                torch.cuda.empty_cache()
    have = {n: (d, c, idx, G) for n, d, c, idx, G in sets}
    groups = [("R3 (확인용)", ["R3"]), ("P2+P3 (확인용)", ["P2", "P3"]), ("R1+R2+R3", ["R1", "R2", "R3"]), ("P1+P2+P3", ["P1", "P2", "P3"])]
    labs = list(preds)
    for glab, members in groups:
        if not all(m in have for m in members):
            continue
        cnt = {f: 0 for f in FORMS}
        hit = {lab: {f: [0, 0] for f in FORMS} for lab in labs}
        for m in members:
            d, corpus, idx, G = have[m]
            for i, g in zip(idx, G):
                t = corpus[i]
                for s, e in g:
                    f = name_form(t, e)
                    cnt[f] += 1
                    for lab in labs:
                        P = preds[lab][d][i]
                        hit[lab][f][0] += (s, e) in {tuple(x) for x in P}
                        hit[lab][f][1] += any(ps < e and s < pe for ps, pe in P)
        tot = sum(cnt.values())
        print(f"  -- {glab}: 정답 인명 {tot}개")
        print(f"  {'형태':<22} {'수':>5}  " + "  ".join(f"{lab:<13}" for lab in labs))
        for f in FORMS + ["전체"]:
            n = tot if f == "전체" else cnt[f]
            if not n:
                continue
            cells = []
            for lab in labs:
                ex = sum(v[0] for v in hit[lab].values()) if f == "전체" else hit[lab][f][0]
                ov = sum(v[1] for v in hit[lab].values()) if f == "전체" else hit[lab][f][1]
                cells.append(f"{ex / n:.3f} / {ov / n:.3f}")
            print(f"  {f:<22} {n:>5}  " + "  ".join(f"{c:<13}" for c in cells), flush=True)


# ---------------------------------------------------------------- facts
def cmd_facts(a):
    section("[15] 탐지 모델 폴더의 학습 자료 (ner_metrics.json): 파일별 문장 수와 '연구 대화방을 학습에 썼는가'")
    used = 0
    for d in sorted(glob.glob(os.path.join(ROOT, "ner_*"))):
        f = os.path.join(d, "ner_metrics.json")
        if not os.path.isfile(f):
            continue
        try:
            m = json.load(open(f, encoding="utf-8"))
        except (OSError, ValueError):
            print(f"  {os.path.basename(d)}: ner_metrics.json 을 읽지 못함")
            continue
        ex = m.get("extra_ner") or {}
        k = m.get("kakao")
        used += bool(k)
        print(f"  {os.path.basename(d):<22} 합성 {m.get('chat_aug', '-')}  대조 {m.get('contrast', '-')}  추가 "
              + (", ".join(f"{n} {c:,}" for n, c in ex.items()) if ex else "없음")
              + f"  | 연구 대화방 학습: {'사용 (학습 줄 ' + str(k.get('train_lines', '?')) + ')' if k else '안 씀'}")
    print(f"  => 연구 대화방을 학습에 쓴 탐지 모델 폴더: {used}개")
    ex_dir = os.path.join(a.data, "extra_ner")
    for n in ("chat_real.jsonl", "nikl_mix160.jsonl", "nikl_ps50.jsonl", "distill_v16.jsonl"):
        f = os.path.join(ex_dir, n)
        if os.path.isfile(f):
            with open(f, encoding="utf-8") as fh:
                print(f"  {n}: {sum(1 for _ in fh):,}줄")
    section("[16] 흔적 확인 (있음/없음과 개수만)")
    logs = glob.glob(os.path.join(ROOT, "*.log")) + glob.glob(os.path.join(ROOT, "retrain_log.txt"))
    hit_k, hit_ft = [], []
    for f in logs:
        try:
            with open(f, encoding="utf-8", errors="replace") as fh:
                cmds = [l for l in fh if l.startswith("$ ")]
        except OSError:
            continue
        if any("train_ner.py" in l and "--kakao" in l for l in cmds):
            hit_k.append(os.path.basename(f))
        if any("finetune_gold.py" in l for l in cmds):
            hit_ft.append(os.path.basename(f))
    print(f"  로그 {len(logs)}개 중 '연구 대화방으로 탐지 모델 학습(--kakao)' 명령이 있는 로그: {len(hit_k)}개 {hit_k}")
    print(f"  로그 {len(logs)}개 중 '연구 대화방 정답으로 미세 조정(ft)' 명령이 있는 로그: {len(hit_ft)}개 {hit_ft}")
    ft_dirs = [os.path.basename(d) for d in glob.glob(os.path.join(ROOT, "ner_ft*")) + glob.glob(os.path.join(ROOT, "ner_*gold*"))]
    print(f"  미세 조정 모델 폴더(ner_ft*, ner_*gold*): {len(ft_dirs)}개 {ft_dirs}")
    by = Counter()
    for f in glob.glob(os.path.join(ROOT, "results", "*", "models", "*", "ksef_lm.json")):
        try:
            by[json.load(open(f, encoding="utf-8")).get("dataset", "?")] += 1
        except (OSError, ValueError):
            by["?"] += 1
    print("  저장된 언어 모델(results/*/models): " + (", ".join(f"{k} {v}개" for k, v in sorted(by.items())) if by else "없음"))


def cmd_numbers(a):
    guarded(n_allpub)
    guarded(n_m5)
    guarded(n_llm)
    guarded(n_regex, a.data)
    guarded(n_names, a.data)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["numbers", "names", "int8", "curve", "factor", "facts", "forms"])
    ap.add_argument("--data", default=r"C:\ksef_data")
    ap.add_argument("--root", default=None, help="results 폴더와 eval_*.json 이 있는 곳 (기본: 저장소 폴더)")
    ap.add_argument("--m8", default="./ner_v16_distill")
    ap.add_argument("--m5", default="./ner_v11_nikl")
    ap.add_argument("--m6", default="./ner_v13_ps")
    ap.add_argument("--m7", default="./ner_v14_sns")
    ap.add_argument("--pub", default="vm,seong2,veil", help="forms: 함께 잴 공개 모델의 키 (tools/hub_models.py), 쉼표로. 빈 값이면 공개 모델 없이")
    ap.add_argument("--speakers", default=None, help="카카오톡 내보내기 파일·폴더 (보낸 사람 이름을 읽어 수만 센다)")
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--room-only", action="store_true", help="int8: 연구 대화방 세트만 (공개 대화 2만 발화는 건너뜀)")
    ap.add_argument("--device", default=None)
    a = ap.parse_args()
    if a.root:
        global ROOT
        ROOT = a.root
    for st in (sys.stdout, sys.stderr):
        try:
            st.reconfigure(errors="replace")
        except (AttributeError, ValueError):
            pass
    {"numbers": cmd_numbers, "names": cmd_names, "int8": cmd_int8, "curve": cmd_curve, "factor": cmd_factor, "facts": cmd_facts, "forms": cmd_forms}[a.cmd](a)


if __name__ == "__main__":
    main()
