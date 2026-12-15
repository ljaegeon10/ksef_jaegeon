#!/usr/bin/env python3
"""모든 비교를 최종 구성으로 다시 잰다 (숫자만 출력, 이름·글은 내보내지 않음).

  python tools/final_compare.py --ours v16=./ner_v16_distill,n11=./ner_v11_nikl,v20=./ner_v20_msgreal ^
      --hub e5=Prakani-Harness/korean-pii-e5-base,... --sets "R1=src|gold|all,...,P1=...,P2=...,P3=..." ^
      --nikl-sub C:\\ksef_data\\extra_ner\\nikl2020_sub.jsonl --bootstrap 2000 --out final_compare.json

최종 구성 (room_lab 의 'v16 @0.8 + 전파+걸러내기' 와 똑같이 만든다):
  줄 단위   인명 확률(B+I) ≥ 0.8 -> 끝말 정리 A -> 공백 든 이름 묶기 -> 채팅 낱말 거르기
  대화 단위 전파(3번 이상, 절반 이상 이름으로 잡힌 말을 놓친 자리에) -> 걸러내기(5번 이상 나왔는데 이름으로 잡힌 비율 0.3 미만)
  대화 단위 판단의 바탕(대화 전체)은 각 세트의 원문 파일 전체(train + test)다.
비교하는 행 (세트마다)
  우리 모델  --ours 의 모든 모델에 최종 구성을 똑같이 적용 (첫 모델 = 비교 기준 = 논문의 M8 최종 구성)
  공개 모델  같은 후처리만 한 것 / 같은 후처리 + 같은 대화 단위 판단(전파+걸러내기)을 붙인 것
  -> 기준과의 F1 차이를 짝지은 부트스트랩 95% 구간으로 낸다.
--avg "T=ps+v14+v20" --pool ps=폴더,v14=폴더,v20=폴더 --avg-thresh 0.7 을 주면 여러 모델의 토큰별 인명 확률을 평균한 결합도
  같은 후처리로 잰다: '(발화 단위)' = 후처리까지만, '+ 대화 단위 판단' = 같은 전파·걸러내기를 붙인 것.
--strata "R1=폴더,R2=폴더" 를 주면 그 세트에 층별 가중 보정 점수(wP, wR, wF1)도 낸다. 폴더는 정답 줄을 뽑을 때 쓴 --abc
  (tools/strata_find.py 로 재현해 찾은 것). 정답 세트는 '이름이 미리 잡힌 줄'을 많이 뽑았으므로, 줄마다 그 줄이 대표하는
  전체 줄 수로 가중해 대화 전체 기준의 정밀도·재현율을 추정한다 (eval_gold.py --strata-abc 와 같은 계산).
--nikl-sub 가 있으면 기준 행의 재현율을 '말뭉치에 사람 이름으로 2번 이상 나온 이름 / 아닌 이름' 으로 나눠 센다 (놓친 이름 분석).
"""
import argparse
import json
import os
import sys
from collections import Counter

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from combo_search import avg_probs, decode  # noqa: E402
from err_cats import bootstrap  # noqa: E402
import eval_gold as EG  # noqa: E402
from eval_gold import HubTagger, score, strip  # noqa: E402
from pipeline.name_filter import is_not_name  # noqa: E402
from pipeline.recall import apply_name_list, auto_name_list, drop_names, rare_name_list, trim_suffix  # noqa: E402
from room_lab import load  # noqa: E402


def post(t, sp):
    sp = [z for z in (strip(t, s, e) for s, e in sp) if z]
    sp = trim_suffix(t, sp, "A")
    return [(s, e) for s, e in sp if not is_not_name(t[s:e])]


def room(corpus, P, prop, drop):
    """대화 단위 판단: 전파 -> 걸러내기. 두 목록 모두 대화 단위 판단 전의 예측 P 로 만든다 (room_lab 과 같음)."""
    out = apply_name_list(corpus, P, auto_name_list(corpus, P, prop[0], prop[1]))[0]
    return drop_names(corpus, out, rare_name_list(corpus, P, drop[0], drop[1]))[0]


def strata_weights(abc, d, corpus, idx):
    """정답 줄마다 '이 줄이 대표하는 전체 줄 수'. 층 = --abc 결과에서 이름이 미리 잡힌 줄 / 안 잡힌 줄 (gold_label.py 와 같은 정의)."""
    from kakao_convert import align
    from make_abc import find_dir, read
    n_train = len(read(os.path.join(d, "train.jsonl"))) if os.path.exists(os.path.join(d, "train.jsonl")) else 0
    part = "train" if idx and max(idx) < n_train else "test"
    off = 0 if part == "train" else n_train
    A = read(os.path.join(find_dir(abc, "오리지널"), part + ".jsonl"))
    B = read(os.path.join(find_dir(abc, "제거"), part + ".jsonl"))
    if A != corpus[off:off + len(A)]:
        raise SystemExit(f"--strata 의 {abc} 오리지널 {part} 가 세트의 원문과 다릅니다")
    pos = [any(lab == "PER" for *_, lab in (align(x, y) or [])) and x.strip() != "" for x, y in zip(A, B)]
    N = {True: sum(pos), False: sum(1 for t, p in zip(A, pos) if not p and len(t.strip()) >= 2)}
    rows = [i - off for i in idx]
    n = {True: sum(pos[i] for i in rows), False: sum(not pos[i] for i in rows)}
    return [N[pos[i]] / max(1, n[pos[i]]) for i in rows], [pos[i] for i in rows], N


def strata_report(G, P, w, flag, n_boot, seed=0):
    """층별 개수(줄, 정답 이름, 예측, 맞힘)와, 층 안에서만 다시 뽑는 부트스트랩으로 가중 P/R/F1 의 95% 구간."""
    import random
    rows = [(len(set(map(tuple, g)) & set(map(tuple, p))), len(g), len(p)) for g, p in zip(G, P)]
    cnt = {}
    for f, r in zip(flag, rows):
        c = cnt.setdefault(f, [0, 0, 0, 0])
        c[0] += 1
        c[1] += r[1]
        c[2] += r[2]
        c[3] += r[0]

    def wprf(ix):
        tp = sum(w[i] * rows[i][0] for i in ix)
        ng = sum(w[i] * rows[i][1] for i in ix)
        npd = sum(w[i] * rows[i][2] for i in ix)
        p_, r_ = tp / max(1e-9, npd), tp / max(1e-9, ng)
        return p_, r_, (2 * p_ * r_ / (p_ + r_) if p_ + r_ else 0.0)
    groups = {f: [i for i, x in enumerate(flag) if x == f] for f in set(flag)}
    rng = random.Random(seed)
    vals = []
    for _ in range(n_boot):
        ix = [g[rng.randrange(len(g))] for g in groups.values() for _ in g]
        vals.append(wprf(ix))
    ci = []
    for j in range(3):
        v = sorted(x[j] for x in vals)
        ci.append((v[int(0.025 * len(v))], v[int(0.975 * len(v)) - 1]) if v else (float("nan"), float("nan")))
    return cnt, ci


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ours", default="", help="이름=폴더 를 쉼표로. 첫 모델이 비교 기준 (없으면 첫 공개 모델 행이 기준)")
    ap.add_argument("--hub", default="", help="공개 모델 이름=허브id 를 쉼표로")
    ap.add_argument("--hub-reg", default="", help="tools/hub_models.py 에 등록된 공개 모델 키를 쉼표로, 또는 all / group:ko-pii+paper "
                    "(커밋 고정, 표지 꼴 자동 처리). 불러오기에 실패한 모델은 건너뛰고 이유를 남긴다")
    ap.add_argument("--purge", action="store_true", help="--hub-reg 모델을 잰 뒤 그 모델의 허깅페이스 캐시를 지운다 (디스크 절약)")
    ap.add_argument("--room-only", action="store_true", help="공개 모델은 '+ 대화 단위 판단' 행만 표에 남긴다 (행이 많을 때)")
    ap.add_argument("--boot-room", action="store_true", help="부트스트랩은 기준 행과 '+ 대화 단위 판단' 행만 (논문 표 5와 같은 비교, 시간 절약)")
    ap.add_argument("--boot-max-lines", type=int, default=0, help="정답 줄이 이보다 많은 세트는 부트스트랩을 건너뜀 (0 = 모두)")
    ap.add_argument("--avg", default="", help="확률 평균 결합: 행이름=모델+모델+... 을 쉼표로 (모델 이름은 --pool 의 것)")
    ap.add_argument("--pool", default="", help="--avg 에 쓰는 모델 이름=폴더 를 쉼표로")
    ap.add_argument("--avg-thresh", type=float, default=0.5)
    ap.add_argument("--sets", required=True)
    ap.add_argument("--thresh", type=float, default=0.8)
    ap.add_argument("--prop", default="3:0.5")
    ap.add_argument("--drop", default="5:0.3")
    ap.add_argument("--nikl-sub", default=None)
    ap.add_argument("--min-count", type=int, default=2)
    ap.add_argument("--strata", default="", help="세트이름=정답을 뽑을 때 쓴 --abc 폴더 를 쉼표로 (층별 가중 보정)")
    ap.add_argument("--strata-boot", type=int, default=2000, help="가중 점수의 95%% 구간을 낼 층별 부트스트랩 횟수 (0 = 안 함)")
    ap.add_argument("--bootstrap", type=int, default=2000)
    ap.add_argument("--out", default=None)
    ap.add_argument("--ours-cache", default=None,
                    help="우리 모델 예측(줄마다 글자 위치만)을 저장·재사용할 파일. 세트·설정이 같을 때만 다시 쓴다 (모델별로 나눠 잴 때)")
    ap.add_argument("--device", default=None)
    a = ap.parse_args()
    prop = (int(a.prop.split(":")[0]), float(a.prop.split(":")[1]))
    drop = (int(a.drop.split(":")[0]), float(a.drop.split(":")[1]))

    import torch
    import pipeline.ner as N
    from pipeline.ner import HFTagger, split_spec
    N.JOIN_SPACE = True
    device = a.device or ("cuda" if torch.cuda.is_available() else "cpu")
    sets = [load(x) for x in a.sets.split(",")]
    corpora = {}
    for _, d, corpus, _, _ in sets:
        corpora.setdefault(d, corpus)
    print(f"세트 {len(sets)}개, 원문 묶음 {len(corpora)}개 ({', '.join(str(len(c)) + '줄' for c in corpora.values())})", flush=True)
    print(f"최종 구성: 기준값 {a.thresh}, 전파 {prop}, 걸러내기 {drop}, 끝말 정리 A, 공백 묶기, 채팅 낱말 거르기", flush=True)

    preds = {}  # 행 이름 -> {원문 묶음: 줄마다 구간}
    ours = [x.split("=", 1) for x in a.ours.split(",") if x]
    sig = json.dumps([a.ours, a.thresh, a.prop, a.drop, {d: len(c) for d, c in corpora.items()}], ensure_ascii=False)
    if a.ours_cache and os.path.exists(a.ours_cache):
        cache = json.load(open(a.ours_cache, encoding="utf-8"))
        if cache.get("sig") == sig:
            for key, per in cache["preds"].items():
                preds[key] = {d: [[tuple(x) for x in sp] for sp in P] for d, P in per.items()}
                print(f"저장해 둔 예측 사용: {key}", flush=True)
            ours = []
    for lab, path in ours:
        path, person = split_spec(path)
        if not os.path.exists(os.path.join(path, "config.json")):
            print(f"(없음, 건너뜀: {lab} {path})", flush=True)
            continue
        tg = HFTagger({"person_labels": person, "max_len": 256}, device)
        tg.load(path)
        key = f"{lab} 최종 구성"
        preds[key] = {}
        with torch.inference_mode():
            for d, corpus in corpora.items():
                P = decode(corpus, tg.token_probs(corpus), a.thresh, post)
                preds[key][d] = room(corpus, P, prop, drop)
        del tg
        if device.startswith("cuda"):
            torch.cuda.empty_cache()
        print(f"계산: {key}", flush=True)
    if a.ours_cache and ours and preds:
        json.dump({"sig": sig, "preds": preds}, open(a.ours_cache, "w", encoding="utf-8"))
    ref = next(iter(preds), None)
    pool = dict(x.split("=", 1) for x in a.pool.split(",") if x)
    for item in [x for x in a.avg.split(",") if x]:
        lab, members = item.split("=", 1)
        per = {d: [] for d in corpora}
        for m in members.split("+"):
            path, person = split_spec(pool[m])
            if not os.path.exists(os.path.join(path, "config.json")):
                raise SystemExit(f"결합 {lab} 의 모델 {m} ({path}) 이 없습니다")
            tg = HFTagger({"person_labels": person, "max_len": 256}, device)
            tg.load(path)
            with torch.inference_mode():
                for d, corpus in corpora.items():
                    per[d].append(tg.token_probs(corpus))
            del tg
            if device.startswith("cuda"):
                torch.cuda.empty_cache()
        k1, k2 = f"{lab} 평균 @{a.avg_thresh} (발화 단위)", f"{lab} 평균 @{a.avg_thresh} + 대화 단위 판단"
        preds[k1], preds[k2] = {}, {}
        for d, corpus in corpora.items():
            P = decode(corpus, avg_probs(per[d]), a.avg_thresh, post)
            preds[k1][d] = P
            preds[k2][d] = room(corpus, P, prop, drop)
        del per
        print(f"계산: {k1} ({members})", flush=True)
    for item in [x for x in a.hub.split(",") if x]:
        lab, repo = item.split("=", 1)
        repo, _, plabs = repo.partition(":")
        hub = HubTagger(repo, device, plabs.split("+") if plabs else None)
        k1, k2 = f"{lab} (공개)", f"{lab} (공개) + 대화 단위 판단"
        preds[k1], preds[k2] = {}, {}
        for d, corpus in corpora.items():
            P = [post(t, sp) for t, sp in zip(corpus, hub.predict(corpus))]
            preds[k1][d] = P
            preds[k2][d] = room(corpus, P, prop, drop)
        del hub
        if device.startswith("cuda"):
            torch.cuda.empty_cache()
        print(f"계산: {k1}", flush=True)
    meta = {}
    if a.hub_reg:
        import time
        import hub_models as HM
        for key in HM.keys(a.hub_reg):
            cfg = HM.REGISTRY[key]
            t0 = time.time()
            try:
                hub = HM.load(key, device)
            except Exception as e:  # noqa: BLE001  모델 하나가 실패해도 나머지는 잰다
                meta[key] = {"repo": cfg["repo"], "error": f"{type(e).__name__}: {str(e)[:300]}"}
                print(f"실패: {key} ({cfg['repo']}) {meta[key]['error']}", flush=True)
                if a.purge:
                    HM.purge(key)
                continue
            t1 = time.time()
            k1, k2 = f"{key} (공개)", f"{key} (공개) + 대화 단위 판단"
            preds[k1], preds[k2] = {}, {}
            n = 0
            only = getattr(hub, "lines_only", False)  # 생성형: 정답 줄만 판단, 대화 단위 판단 행은 만들지 않음
            try:
                for d, corpus in corpora.items():
                    if only:
                        need_i = sorted({i for _, dd, _, idx, _ in sets if dd == d for i in idx})
                        got = dict(zip(need_i, hub.predict([corpus[i] for i in need_i])))
                        P = [post(corpus[i], got[i]) if i in got else [] for i in range(len(corpus))]
                        n += len(need_i)
                    else:
                        P = [post(t, sp) for t, sp in zip(corpus, hub.predict(corpus))]
                        n += len(corpus)
                    preds[k1][d] = P
                    if not only:
                        preds[k2][d] = room(corpus, P, prop, drop)
                if only:
                    preds.pop(k2)
            except Exception as e:  # noqa: BLE001
                preds.pop(k1, None), preds.pop(k2, None)
                meta[key] = {"repo": cfg["repo"], "error": f"{type(e).__name__}: {str(e)[:300]}"}
                print(f"실패: {key} ({cfg['repo']}) {meta[key]['error']}", flush=True)
            else:
                meta[key] = {"repo": cfg["repo"], "group": cfg["group"], "load_s": round(t1 - t0, 1),
                             "ms_per_line": round(1000 * (time.time() - t1) / max(1, n), 2), "lines": n}
                print(f"계산: {k1}  ({n}줄, 줄당 {meta[key]['ms_per_line']} ms, {device})", flush=True)
            del hub
            if device.startswith("cuda"):
                torch.cuda.empty_cache()
            if a.purge:
                HM.purge(key)
        if a.room_only:
            for k in [k for k in preds if k.endswith("(공개)") and k.split(" ")[0] in meta
                      and f"{k} + 대화 단위 판단" in preds]:
                preds.pop(k)
    if ref is None:
        ref = next(iter(preds))

    lex = None
    if a.nikl_sub:
        from distill_data import entities
        lex = Counter()
        for line in open(a.nikl_sub, encoding="utf-8"):
            if '"B-P' not in line:
                continue
            r = json.loads(line)
            t, en = entities(r["tokens"], r["ner_tags"])
            for s, e, k in en:
                if k in ("PS", "PER"):
                    lex["".join(t[s:e].split())] += 1

    strata = dict(x.split("=", 1) for x in a.strata.split(",") if x)
    out = {}
    keys = list(preds)
    w = max(len(k) for k in keys)
    for name, d, corpus, idx, G in sets:
        L = [corpus[i] for i in idx]
        P = {k: [preds[k][d][i] for i in idx] for k in keys}
        wts = flags = None
        if name in strata:
            wts, flags, Npop = strata_weights(strata[name], d, corpus, idx)
        EG.WEIGHTS = wts
        res = {k: score(G, P[k]) for k in keys}
        EG.WEIGHTS = None
        bk = [k for k in keys if k == ref or not a.boot_room or "대화 단위 판단" in k
              or (k.endswith("(공개)") and f"{k} + 대화 단위 판단" not in P)]
        do_boot = a.bootstrap and (not a.boot_max_lines or len(L) <= a.boot_max_lines)
        ci, diff = bootstrap(G, {k: P[k] for k in bk}, a.bootstrap) if do_boot else ({}, {})
        print(f"\n===== {name}: 줄 {len(L)}개, 정답 이름 {sum(map(len, G))}개 =====")
        if wts is not None:
            print(f"  층별 보정 ({strata[name]}): 표본 한 줄이 대표하는 전체 줄 수 {min(wts):.1f} ~ {max(wts):.1f}")
        wh = "   가중 P  가중 R  가중 F1" if wts is not None else ""
        print(f"  {'행':<{w}}       P      R     F1{wh}   기준('{ref}')과의 F1 차이 [95% 구간]  더 높을 확률")
        for k in keys:
            r = res[k]
            tail = ""
            if k in diff:
                dd, lo, hi, win = diff[k]
                tail = f"   {dd:+.3f} [{lo:+.3f}, {hi:+.3f}]  {win:.2f}"
            wc = f"   {r['wP']:.3f}  {r['wR']:.3f}  {r['wF1']:.3f} " if "wP" in r else ""
            print(f"  {k:<{w}}  {r['P']:.3f}  {r['R']:.3f}  {r['F1']:.3f}{wc}{tail}")
        out[name] = {k: dict(res[k], diff=list(diff[k]) if k in diff else None) for k in keys}
        if wts is not None:
            cnt, wci = strata_report(G, P[ref], wts, flags, a.strata_boot)
            for f, lab in ((True, "이름이 미리 잡힌 줄"), (False, "안 잡힌 줄")):
                c = cnt.get(f, [0, 0, 0, 0])
                print(f"  [{lab}] 전체 {Npop[f]}줄 중 표본 {c[0]}줄: 정답 이름 {c[1]}, '{ref}' 예측 {c[2]}, 맞힘 {c[3]}, 틀린 예측 {c[2] - c[3]}")
            if a.strata_boot:
                print(f"  '{ref}' 가중 P 95% 구간 [{wci[0][0]:.3f}, {wci[0][1]:.3f}]  가중 R [{wci[1][0]:.3f}, {wci[1][1]:.3f}]  "
                      f"가중 F1 [{wci[2][0]:.3f}, {wci[2][1]:.3f}]  (층 안에서 다시 뽑기 {a.strata_boot}회)")
            out[name][ref]["strata"] = {"pop": {str(f): Npop[f] for f in Npop}, "counts": {str(f): cnt[f] for f in cnt},
                                        "wci": wci}
        if lex is not None:
            print(f"  [재현율을 말뭉치 이름 여부로 나눔] 말뭉치에 사람 이름으로 {a.min_count}번 이상 = 있음")
            for k in keys:
                if "(공개)" in k:
                    continue
                c = Counter()
                for t, g, p in zip(L, G, P[k]):
                    p = set(map(tuple, p))
                    for s, e in map(tuple, g):
                        grp = "있음" if lex["".join(t[s:e].split())] >= a.min_count else "없음"
                        c[grp, "정답"] += 1
                        c[grp, "맞힘"] += (s, e) in p
                cells = "  ".join(f"{grp} {c[grp, '맞힘']}/{c[grp, '정답']} = {c[grp, '맞힘'] / max(1, c[grp, '정답']):.3f}"
                                  for grp in ("있음", "없음"))
                print(f"    {k:<{w}}  {cells}")
                out[name][k]["by_corpus"] = {f"{g_}_{x}": c[g_, x] for g_ in ("있음", "없음") for x in ("정답", "맞힘")}
    if meta:
        out["_hub_meta"] = meta
        bad = {k: v["error"] for k, v in meta.items() if "error" in v}
        if bad:
            print(f"\n불러오지 못한 공개 모델 {len(bad)}개:")
            for k, v in bad.items():
                print(f"  {k}: {v}")
    if a.out:
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        json.dump(out, open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        print(f"\n저장: {a.out}")


if __name__ == "__main__":
    main()
