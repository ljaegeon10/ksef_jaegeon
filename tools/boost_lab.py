#!/usr/bin/env python3
"""학습 없이 재현율을 올리는 방법들을 한 번에 시험한다 (모델 하나 + 쓰는 단계의 처리). 숫자만 출력.

  python tools/boost_lab.py --model ./ner_v16_distill --sets "공개대화=src|gold.json|all,..." --dataset didi0di/Kakao_ChatData

기준(base) = 모델 하나 + 끝말 정리 A + 공백 든 이름 묶기 + 채팅 필터. 여기에 아래 방법을 하나씩 얹어 '더 맞힌 수 / 더 틀린 수'를 센다.
  가까운 줄 전파   앞뒤 W 줄 안에서 모델이 k 번 이상 이름으로 잡은 말이 이 줄의 낱말 처음에 나오면 이름으로 더한다.
                   한 대화 안에서는 같은 이름이 몰려 나오기 때문 (예: 반려동물·친구 이름이 몇 줄에 걸쳐 되풀이).
                   --dataset / --ordered 를 주면 원래 순서의 말뭉치에서 앞뒤 줄을 찾는다 (평가 세트는 줄을 무작위로 뽑아 순서가 끊겨 있음).
  전체 전파        원래 말뭉치 전체에서 3번 이상·절반 이상 이름으로 잡힌 말 (지금의 '대화 안 전파'를 말뭉치 전체로)
  조사 떼어 보기   '민지가' 같은 낱말을 '민지 가' 로 띄운 문장을 한 번 더 넣어 본다. 거기서 새로 잡힌 이름을 더한다.
  틀에 넣어 보기   아직 안 잡힌 낱말(조사 뗀 2~4글자)을 뜻이 분명한 틀('{X}아 뭐해', '어제 {X}랑 놀았어', '{X} 씨 안녕하세요')에 넣어
                   세 틀 모두에서 모델이 이름이라고 확신(기준 이상)하면 그 낱말을 이름으로 더한다 (모델을 이름 사전처럼 쓰기).
  LLM 에게 묻기    (--llm 모델) 아직 안 잡힌 낱말마다 로컬 지시형 LLM 에게 '이 문장에서 이 말이 사람 이름인가'를 묻는다 (앞 두 줄도 보여 줌).
                   지금까지는 LLM 을 NER 이 잡은 후보를 '거르는' 데만 썼다. 여기서는 NER 이 못 본 낱말을 '되찾는' 데 쓴다.
채택 규칙 (미리 정함): --pool 에 적은 세트들을 합쳐 '더 맞힌 수 >= 3 이고 더 맞힌 수 >= 2 × 더 틀린 수' 인 방법만 채택.
  --guard 세트(예: 우리 대화방)에서 '더 틀린 수 - 더 맞힌 수' 가 2 를 넘으면 채택하지 않는다.
  한 방법에 설정이 여러 개면 (더 맞힌 수 - 더 틀린 수)가 가장 큰 것, 같으면 먼저 적힌 것.
--apply "local:20:1,josa,probe:0.98,global" 을 주면 그 조합 하나만 잰다 (채택한 것을 새 세트에서 한 번 잴 때).
"""
import argparse
import json
import os
import re
import sys
import time
from collections import Counter

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eval_gold import score, span_conf, strip  # noqa: E402
from gold_label import line_hash  # noqa: E402
from make_abc import find_dir, read  # noqa: E402
from pipeline.name_filter import is_not_name  # noqa: E402
from pipeline.pii import has_final  # noqa: E402
from pipeline.recall import apply_name_list, auto_name_list, trim_suffix  # noqa: E402

JOSA = "한테서|에게서|이랑|한테|에게|까지|부터|이가|이는|이도|이를|은|는|이|가|을|를|과|와|의|도|만|랑|야|아"
EOJ = re.compile(rf"^([가-힣]{{2,4}}?)({JOSA})$")
TEMPLATES = [("{X}{V} 뭐해", 0), ("어제 {X}{R} 놀았어", 3), ("{X} 씨 안녕하세요", 0)]


def load(spec):
    """'이름=src|gold|split' -> (이름, 줄들, 정답, 원문 전체 줄, 줄 번호들)."""
    name, rest = spec.split("=", 1)
    src, gold_path, split = rest.split("|")
    g = json.load(open(gold_path, encoding="utf-8"))
    src_split = (g.get("meta") or {}).get("from_split") or "test"
    allL = read(os.path.join(find_dir(src, "오리지널"), src_split + ".jsonl"))
    rows = [r for r in g["lines"] if r["done"] and (split == "all" or r["split"] == split)]
    bad = [r for r in rows if r["i"] >= len(allL) or line_hash(allL[r["i"]]) != r["h"]]
    if bad:
        raise SystemExit(f"{name}: 정답 {len(bad)}줄이 원문과 맞지 않습니다")
    return name, [allL[r["i"]] for r in rows], [[tuple(s) for s in r["spans"]] for r in rows], allL, [r["i"] for r in rows]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="모델 폴더 ('폴더#PS+PP' 처럼 이름으로 볼 종류를 붙일 수 있음)")
    ap.add_argument("--sets", required=True)
    ap.add_argument("--pool", default=None, help="채택 규칙에 쓸 세트 이름들, 쉼표로 (없으면 전부)")
    ap.add_argument("--guard", default=None, help="지킬 세트 이름들, 쉼표로: 여기서 '더 틀림 - 더 맞힘' 이 2 를 넘는 방법은 채택하지 않는다")
    ap.add_argument("--dataset", default=None, help="원래 순서의 말뭉치 (허깅페이스 데이터셋 이름, req/res 열)")
    ap.add_argument("--ordered", default=None, help="원래 순서의 말뭉치 jsonl ({'text'} 줄)")
    ap.add_argument("--ordered-for", default=None, help="--dataset/--ordered 를 쓸 세트 이름들, 쉼표로 (없으면 전부). 나머지는 자기 원문 파일의 앞뒤 줄")
    ap.add_argument("--windows", default="2,10,30")
    ap.add_argument("--counts", default="1,2")
    ap.add_argument("--probe", default="0.9,0.98,0.995")
    ap.add_argument("--llm", default=None, help="LLM 에게 묻기에 쓸 모델 (예: Qwen/Qwen2.5-7B-Instruct)")
    ap.add_argument("--llm-4bit", action="store_true")
    ap.add_argument("--llm-thresh", default="0.5,0.8,0.95")
    ap.add_argument("--global-full", action="store_true", help="전체 전파도 시험 (원래 말뭉치 전체를 모델로 한 번 훑음, 몇 분)")
    ap.add_argument("--apply", default=None)
    ap.add_argument("--pick-out", default=None)
    ap.add_argument("--device", default=None)
    a = ap.parse_args()

    import torch
    import pipeline.ner as N
    from pipeline.ner import HFTagger, split_spec
    N.JOIN_SPACE = True
    device = a.device or ("cuda" if torch.cuda.is_available() else "cpu")
    path, person = split_spec(a.model)
    tg = HFTagger({"person_labels": person, "max_len": 256}, device)
    tg.load(path)

    def post(t, sp):
        sp = [z for z in (strip(t, s, e) for s, e in sp) if z]
        sp = trim_suffix(t, sp, "A")
        return [(s, e) for s, e in sp if not is_not_name(t[s:e])]

    cache = {}

    def predict(lines):
        todo = [t for t in dict.fromkeys(lines) if t not in cache]
        with torch.inference_mode():
            for t, sp in zip(todo, tg.predict(todo)):
                cache[t] = post(t, sp)
        return [list(cache[t]) for t in lines]

    ordered = None
    if a.ordered:
        ordered = [t for t in read(a.ordered)]
    elif a.dataset:
        from datasets import load_dataset
        ds = load_dataset(a.dataset, split="train")
        cols = ds.column_names
        pair = [c for c in ("req", "Q", "question", "input") if c in cols][:1] + [c for c in ("res", "A", "answer", "output") if c in cols][:1]
        ordered = []
        for r in ds:
            for c in pair:
                t = (r[c] or "").replace("\n", " ").strip()
                if t:
                    ordered.append(t)
    pos_of = {}
    if ordered:
        for i, t in enumerate(ordered):
            pos_of.setdefault(t, []).append(i)
        print(f"원래 순서의 말뭉치: {len(ordered)}줄", flush=True)
    use_ordered = set(a.ordered_for.split(",")) if a.ordered_for else None
    global_names = None
    if a.global_full or (a.apply and "global" in a.apply.split(",")):
        if not ordered:
            raise SystemExit("전체 전파에는 --dataset 또는 --ordered 가 필요합니다")
        global_names = auto_name_list(ordered, predict(ordered), 3, 0.5)
        print(f"전체 전파 목록: {len(global_names)}개", flush=True)

    # ---- 방법들: (줄들, 기준 예측, 세트 정보) -> 새 예측 ----
    def b_local(L, P, info, W, k):
        corpus, idx = info
        out = []
        for t, sp, p in zip(L, P, idx):
            if p is None:
                out.append(sp)
                continue
            near = corpus[max(0, p - W):p] + corpus[p + 1:p + W + 1]
            c = Counter(x[s:e] for x, q in zip(near, predict(near)) for s, e in q if 2 <= e - s <= 4)
            names = {w for w, n in c.items() if n >= k}
            out.append(apply_name_list([t], [sp], names)[0][0] if names else sp)
        return out

    def b_global(L, P, info):
        return apply_name_list(L, P, global_names)[0]

    def b_josa(L, P, info):
        out = []
        for t, sp in zip(L, P):
            v, mp, i, changed = [], [], 0, False
            for m in re.finditer(r"\S+|\s+", t):
                w = m.group()
                e = EOJ.match(w)
                if e and not any(s < m.end() and m.start() < x for s, x in sp):
                    cut = len(e.group(1))
                    v.append(w[:cut] + " " + w[cut:])
                    mp += list(range(m.start(), m.start() + cut)) + [m.start() + cut - 1] + list(range(m.start() + cut, m.end()))
                    changed = True
                else:
                    v.append(w)
                    mp += list(range(m.start(), m.end()))
            if not changed:
                out.append(sp)
                continue
            vt = "".join(v)
            sp = list(sp)
            for s, e in predict([vt])[0]:
                s0, e0 = mp[s], mp[e - 1] + 1
                z = post(t, [(s0, e0)])
                if z and not any(x < z[0][1] and z[0][0] < y for x, y in sp):
                    sp.append(z[0])
            out.append(sorted(sp))
        return out

    probe_cache = {}

    def probe_scores(words):
        todo = [w for w in dict.fromkeys(words) if w not in probe_cache]
        rows, meta = [], []
        for w in todo:
            fin = has_final(w[-1])
            for tpl, at in TEMPLATES:
                s = tpl.replace("{V}", "아" if fin else "야").replace("{R}", "이랑" if fin else "랑")
                rows.append(s.replace("{X}", w))
                meta.append((w, at))
        with torch.inference_mode():
            pr = tg.token_probs(rows) if rows else []
        sc = {}
        for (w, at), (offs, p) in zip(meta, pr):
            sc.setdefault(w, []).append(span_conf(offs, p, at, at + len(w)))
        for w in todo:
            probe_cache[w] = min(sc[w])
        return {w: probe_cache[w] for w in words}

    def candidates(L, P):
        """아직 이름으로 안 잡힌 낱말 (조사를 뗀 한글 2~4글자, 낱말 처음) -> 줄마다 [(시작, 끝, 낱말)]."""
        cands = []
        for t, sp in zip(L, P):
            row = []
            for m in re.finditer(r"[가-힣]+", t):
                if m.start() > 0 and t[m.start() - 1].isalnum():
                    continue
                w = m.group()
                e = EOJ.match(w)
                stem = e.group(1) if e else (w if 2 <= len(w) <= 4 else None)
                if not stem or is_not_name(stem):
                    continue
                s0, e0 = m.start(), m.start() + len(stem)
                if not any(x < e0 and s0 < y for x, y in sp):
                    row.append((s0, e0, stem))
            cands.append(row)
        return cands

    def b_probe(L, P, info, th):
        cands = candidates(L, P)
        sc = probe_scores([w for row in cands for _, _, w in row])
        return [sorted(list(sp) + [(s, e) for s, e, w in row if sc[w] >= th]) for sp, row in zip(P, cands)]

    llm, llm_cache = None, {}

    def b_llm(L, P, info, th):
        nonlocal llm
        if llm is None:
            from pipeline.verifier import LLMVerifier
            llm = LLMVerifier(a.llm, device, four_bit=a.llm_4bit, style="balanced")
        corpus, idx = info
        cands = candidates(L, P)
        todo = []
        for t, row, p in zip(L, cands, idx):
            ctx = corpus[max(0, p - 2):p] if p is not None else []
            for s0, e0, _ in row:
                if (t, s0, e0) not in llm_cache:
                    todo.append((t, s0, e0, ctx))
        if todo:
            t0 = time.time()
            for it, v in zip(todo, llm.score(todo)):
                llm_cache[it[:3]] = v
            print(f"    (LLM 에게 물은 낱말 {len(todo)}개, {time.time() - t0:.0f}초, 낱말당 {(time.time() - t0) * 1000 / len(todo):.0f} ms)", flush=True)
        return [sorted(list(sp) + [(s, e) for s, e, _ in row if llm_cache[(t, s, e)] >= th]) for t, sp, row in zip(L, P, cands)]

    def configs():
        out = [(f"local:{W}:{k}", "가까운 줄 전파") for W in a.windows.split(",") if W.strip() for k in a.counts.split(",")]
        if global_names is not None:
            out.append(("global", "전체 전파"))
        out.append(("josa", "조사 떼어 보기"))
        out += [(f"probe:{th}", "틀에 넣어 보기") for th in a.probe.split(",") if th.strip()]
        if a.llm:
            out += [(f"llm:{th}", "LLM 에게 묻기") for th in a.llm_thresh.split(",")]
        return out

    def run(cfg, L, P, info):
        k = cfg.split(":")
        if k[0] == "local":
            return b_local(L, P, info, int(k[1]), int(k[2]))
        if k[0] == "global":
            return b_global(L, P, info)
        if k[0] == "josa":
            return b_josa(L, P, info)
        if k[0] == "probe":
            return b_probe(L, P, info, float(k[1]))
        if k[0] == "llm":
            return b_llm(L, P, info, float(k[1]))
        raise SystemExit(f"모르는 방법: {cfg}")

    def tpfp(G, P):
        tp = sum(len(set(map(tuple, g)) & set(map(tuple, p))) for g, p in zip(G, P))
        return tp, sum(map(len, P)) - tp

    pool_names = set(a.pool.split(",")) if a.pool else None
    guard_names = set(a.guard.split(",")) if a.guard else set()
    pooled, guard = {}, {}
    for spec in a.sets.split(","):
        name, L, G, allL, idx = load(spec)
        if ordered and (use_ordered is None or name in use_ordered):
            corpus = ordered
            pidx = [pos_of[t][0] if len(pos_of.get(t, ())) == 1 else None for t in L]
        else:
            corpus, pidx = allL, idx
        info = (corpus, pidx)
        base = predict(L)
        tp0, fp0 = tpfp(G, base)
        r0 = score(G, base)
        print(f"\n===== {name}: 줄 {len(L)}개, 정답 이름 {sum(map(len, G))}개, 원래 순서에서 자리를 찾은 줄 {sum(p is not None for p in pidx)}개 =====")
        print(f"  {'방법':<22}{'P':>7}{'R':>7}{'F1':>7}{'더 맞힘':>8}{'더 틀림':>8}")
        print(f"  {'기준 (모델 + 후처리)':<22}{r0['P']:>7.3f}{r0['R']:>7.3f}{r0['F1']:>7.3f}{0:>8}{0:>8}")
        if a.apply:
            cur = base
            for cfg in [x for x in a.apply.split(",") if x.strip()]:
                cur = run(cfg.strip(), L, cur, info)
                tp, fp = tpfp(G, cur)
                r = score(G, cur)
                print(f"  {'+ ' + cfg.strip():<22}{r['P']:>7.3f}{r['R']:>7.3f}{r['F1']:>7.3f}{tp - tp0:>8}{fp - fp0:>8}  (여기까지 모두 얹은 값)")
            continue
        for cfg, _ in configs():
            out = run(cfg, L, base, info)
            tp, fp = tpfp(G, out)
            r = score(G, out)
            print(f"  {'+ ' + cfg:<22}{r['P']:>7.3f}{r['R']:>7.3f}{r['F1']:>7.3f}{tp - tp0:>8}{fp - fp0:>8}")
            if name in guard_names:
                guard[cfg] = max(guard.get(cfg, -99), (fp - fp0) - (tp - tp0))
            elif pool_names is None or name in pool_names:
                d = pooled.setdefault(cfg, [0, 0])
                d[0] += tp - tp0
                d[1] += fp - fp0
    if a.apply:
        return
    print(f"\n[채택] 합친 세트: {sorted(pool_names) if pool_names else '전부'} / 규칙: 더 맞힘 >= 3 이고 더 맞힘 >= 2 × 더 틀림")
    picks = {}
    for cfg, fam in configs():
        dtp, dfp = pooled.get(cfg, (0, 0))
        harm = guard.get(cfg, 0) > 2
        ok = dtp >= 3 and dtp >= 2 * dfp and not harm
        print(f"  {cfg:<16} 더 맞힘 {dtp:>3}  더 틀림 {dfp:>3}  {'O' if ok else '-'}" + ("  (지킬 세트에서 손해)" if harm else ""))
        if ok and (fam not in picks or dtp - dfp > picks[fam][1]):
            picks[fam] = (cfg, dtp - dfp)
    order = ["조사 떼어 보기", "틀에 넣어 보기", "LLM 에게 묻기", "가까운 줄 전파", "전체 전파"]
    chosen = ",".join(picks[f][0] for f in order if f in picks)
    print(f"[채택한 조합] {chosen or '(없음)'}")
    if a.pick_out:
        open(a.pick_out, "w", encoding="utf-8").write(chosen)


if __name__ == "__main__":
    main()
