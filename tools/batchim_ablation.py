#!/usr/bin/env python3
"""가명의 받침 맞춤 효과: 받침을 맞춘 가명(C) / 받침을 무시한 가명(C0) / 받침을 일부러 반대로 한 가명(CX). 숫자만 출력.

  python tools/batchim_ablation.py --abc-dir C:\\ksef_data\\ksef_m8                # Qwen2.5-0.5B, 시드 3개, 3에폭 (25분쯤)
  python tools/batchim_ablation.py --abc-dir C:\\ksef_data\\ksef_m8 --extract      # + 20에폭 추출 공격 (C·C0·CX, 시드 1개, 1시간쯤)
  python tools/batchim_ablation.py --abc-dir ... --models all                     # 논문의 세 모델

왜: 논문은 가명의 끝 글자 받침 유무를 원래 이름과 맞춰 뒤의 조사('아/야', '이/가' ...)가 어긋나지 않게 했다.
  그런데 '받침을 맞추지 않은 가명'과는 비교하지 않았다(한계 여섯째). 이 도구는 받침만 다르고 나머지는 모두 같은 가명 데이터를
  만들어 같은 조건으로 학습해 비교한다.
    C  : 논문 방식(v2). 같은 글자 수, 끝 글자 받침 유무를 원래 이름과 맞춤
    C0 : 같은 글자 수, 받침은 보지 않고 고름 (받침을 신경 쓰지 않는 보통의 가명 치환)
    CX : 같은 글자 수, 받침 유무를 일부러 반대로 (조사가 모두 어긋나는 가장 나쁜 경우)
  세 데이터는 같은 탐지 위치·같은 비밀 키·같은 가명 음절을 쓰고, 이름 자리의 가명만 다르다. 전화번호·이메일 가짜 값은 같다.

재는 것 (재기만 하고 아무것도 고르지 않는다)
  [데이터] 받침 유무가 원래 이름과 같은 가명의 비율, 받침에 따라 달라지는 조사 앞에서 받침이 어긋난 자리 수
           (받침을 맞추면 원래 이름의 받침 유무 1비트가 가명에 남는다: C 는 그대로, CX 는 뒤집혀서 남고, C0 만 감춘다)
  [PPL]  논문과 같은 설정(20에폭 일정)으로 3에폭까지 학습해 잰다 (모델은 저장하지 않는다).
         ① 자기 형식의 평가 문서 (논문 표 6 과 같은 기준, 탐지 구간 제외)
         ② 원본 형식의 평가 문서 (실제 이름과 맞는 조사가 나오는 진짜 대화, 탐지 구간 제외): 어긋난 조사를 배운 모델이
            진짜 문장의 조사를 덜 맞히는지
         위치는 tools/particle_ppl.py 와 같이 '받침에 따라 달라지는 조사' / '받침과 무관한 조사' / 그 밖으로 나눈다.
  [추출] --extract: 20에폭 학습 후 논문과 같은 추출 공격 (탐지된 개인정보 + --missed-gold 가 있으면 놓친 인명)

출력은 숫자뿐이다. 만든 데이터(원문 포함)는 이 저장소의 work 폴더(커밋 안 됨)에만 두고, 비밀 키는 새로 쓰지 않는다.
"""
import argparse
import json
import math
import os
import random
import shutil
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

SPLITS = ("train", "test")
MODES = {"C": "match", "C0": "rand", "CX": "flip"}
VIEWS = {"own": "① 자기 형식의 평가 문서 (논문 표 6 기준)", "orig": "② 원본 형식의 평가 문서 (진짜 이름·진짜 조사)"}


def make_pseudo(secret, names, mode):
    """v2 가명기에서 받침 사전만 바꾼다. 글자 수·음절·해시로 고르는 방식은 그대로."""
    from pipeline.pii import Pseudonymizer
    p = Pseudonymizer(secret, names, "v2")
    for n in (1, 2, 3):
        no, yes = p.pools[(n, False)], p.pools[(n, True)]
        if mode == "rand":  # 받침과 상관없이 한 사전에서 고른다
            both = no + yes
            random.Random(100 + n).shuffle(both)
            p.pools[(n, False)] = p.pools[(n, True)] = both
        elif mode == "flip":  # 받침이 있으면 받침 없는 사전, 없으면 받침 있는 사전
            p.pools[(n, False)], p.pools[(n, True)] = yes, no
    return p


def make_variants(abc_dir, work):
    """abc_dir 의 오리지널·제거(탐지 위치)는 그대로 두고 치환만 세 방식으로 새로 만든다 -> ({조건: 폴더}, {조건: 통계})."""
    from kakao_convert import align
    from make_abc import find_dir, read, tag_replace, write
    from particle_ppl import particle_at
    from pipeline.pii import apply, has_final

    A = {s: read(os.path.join(find_dir(abc_dir, "오리지널"), f"{s}.jsonl")) for s in SPLITS}
    B = {s: read(os.path.join(find_dir(abc_dir, "제거"), f"{s}.jsonl")) for s in SPLITS}
    try:
        C_paper = {s: read(os.path.join(find_dir(abc_dir, "치환"), f"{s}.jsonl")) for s in SPLITS}
    except FileNotFoundError:
        C_paper = None
    spans = {}
    for s in SPLITS:
        if len(A[s]) != len(B[s]):
            raise SystemExit(f"{s}: 오리지널 {len(A[s])}줄, 제거 {len(B[s])}줄")
        sp = [align(x, y) for x, y in zip(A[s], B[s])]
        if any(x is None for x in sp):
            raise SystemExit(f"{s}: 제거 데이터와 맞지 않는 줄 {sum(x is None for x in sp)}개")
        if not all(tag_replace(x, y) == z for x, y, z in zip(A[s], sp, B[s])):
            raise SystemExit("제거 데이터를 다시 만들지 못했습니다")
        spans[s] = sp
    names = {t[x:y] for s in SPLITS for t, sp in zip(A[s], spans[s]) for x, y, lab in sp if lab == "PER"}
    key = os.path.join(abc_dir, "secret.key")
    if os.environ.get("KSEF_SECRET"):
        secret, key_note = os.environ["KSEF_SECRET"].encode(), "환경변수 KSEF_SECRET"
    elif os.path.exists(key):
        secret, key_note = open(key, "rb").read(), "논문 데이터의 secret.key"
    else:  # 키를 새로 저장하지 않는다. 가명 값만 달라지고 비교에는 영향이 없다
        secret, key_note = os.urandom(32), "키 없음: 이번 실행에서만 쓰는 임시 키"
    dirs, stats = {}, {}
    for cond, mode in MODES.items():
        p = make_pseudo(secret, names, mode)
        d = os.path.join(work, f"abc_{mode}")
        st = {"names": 0, "final_same": 0, "dep": 0, "dep_mismatch": 0, "lines": 0, "same_as_paper": 0}
        for s in SPLITS:  # train 부터 -> 가명 배정 순서가 make_abc.py 와 같다
            out = []
            for t, sp in zip(A[s], spans[s]):
                new, reps = apply(t, sp, "pseudo", p)
                for (s0, e0, lab), (_, _, s1, e1) in zip(sp, reps):
                    if lab != "PER":
                        continue
                    same = has_final(t[e0 - 1]) == has_final(new[e1 - 1])
                    st["names"] += 1
                    st["final_same"] += same
                    if particle_at(t[e0:])[1] == "dep":
                        st["dep"] += 1
                        st["dep_mismatch"] += not same
                out.append(new)
            for sub, rows in (("오리지널", A[s]), ("제거", B[s]), ("치환", out)):
                write(os.path.join(d, sub, f"{s}.jsonl"), rows)
            st["lines"] += len(out)
            if C_paper is not None and len(C_paper[s]) == len(out):
                st["same_as_paper"] += sum(x == y for x, y in zip(out, C_paper[s]))
        dirs[cond], stats[cond] = d, st
    return dirs, stats, {"unique_names": len(names), "key": key_note, "paper_C": C_paper is not None}


def ms(v):
    v = [x for x in v if x == x]
    if not v:
        return float("nan"), float("nan")
    m = sum(v) / len(v)
    return m, (math.sqrt(sum((x - m) ** 2 for x in v) / (len(v) - 1)) if len(v) > 1 else 0.0)


def pval(a, b):
    from paper_fix import welch
    if len(a) < 2 or len(b) < 2:
        return float("nan")
    r = welch(a, b)
    return r[-1] if isinstance(r, (tuple, list)) else r


def pct(x, y):
    return 100 * (x / y - 1) if y == y and y else float("nan")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=os.path.join(ROOT, "config.yaml"))
    ap.add_argument("--profile", default="kakao")
    ap.add_argument("--abc-dir", required=True, help="오리지널/제거/치환 폴더 (논문의 언어 모델 실험에 쓴 것)")
    ap.add_argument("--models", default="qwen2.5-0.5b", help="쉼표로 여럿, 또는 all (논문의 세 모델)")
    ap.add_argument("--conds", default="A,B,C,C0,CX", help="PPL 을 잴 조건 (A 원본, B 마스킹, C 받침 맞춤, C0 받침 무시, CX 받침 반대)")
    ap.add_argument("--seeds", type=int, default=None, help="시드 수 (기본: 설정의 n_seeds, 논문과 같은 시드)")
    ap.add_argument("--extract", action="store_true", help="C·C0·CX 를 20에폭까지 학습해 추출 공격도 잰다")
    ap.add_argument("--extract-seeds", type=int, default=1)
    ap.add_argument("--missed-gold", default=None, help="놓친 인명 정답 (gold_missed/gold_train.json): --extract 에서 놓친 인명 유출도 잰다")
    ap.add_argument("--data-only", action="store_true", help="데이터 통계만 내고 학습하지 않는다")
    ap.add_argument("--micro-batch", type=int, default=None)
    ap.add_argument("--device", default=None)
    a = ap.parse_args()
    for st in (sys.stdout, sys.stderr):
        try:
            st.reconfigure(errors="replace")
        except (AttributeError, ValueError):
            pass
    import yaml
    from particle_ppl import CATS, LAB, Stop, nll_by_cat, prepare, regions
    from pipeline import abc
    from run_all import deep_update, derive_seeds

    cfg = yaml.safe_load(open(a.config, encoding="utf-8"))
    deep_update(cfg, cfg.pop("profiles").get(a.profile) or {})
    lcfg = cfg["lm"]
    if a.micro_batch:
        lcfg["micro_batch_size"] = a.micro_batch
    lpd = cfg["data"].get("lines_per_doc", 20)
    ctx = cfg["preprocess"].get("probe_ctx_chars", 400)
    work = os.path.join(ROOT, cfg["work_root"], "batchim")  # 원문이 들어가므로 PC 안 work 폴더(커밋 안 됨)에만 둔다
    conds = [c for c in a.conds.split(",") if c]
    bad = [c for c in conds if c not in ("A", "B", "C", "C0", "CX")]
    if bad:
        ap.error(f"모르는 조건: {bad}")

    # ---------------------------------------------------------------- 데이터
    dirs, dstat, info = make_variants(a.abc_dir, work)
    print("===== 가명의 받침 맞춤 효과 =====")
    print(f"[데이터] 서로 다른 탐지 인명 {info['unique_names']}개, 가명 키: {info['key']}")
    print(f"  {'조건':<26} {'인명 자리':>8} {'받침 유무 같음':>14} {'받침 조사 앞 자리':>16} {'그중 어긋남':>12}")
    desc = {"C": "C  받침 맞춤 (논문)", "C0": "C0 받침 무시", "CX": "CX 받침 반대"}
    for c in MODES:
        s = dstat[c]
        print(f"  {desc[c]:<26} {s['names']:>8} {100 * s['final_same'] / max(1, s['names']):>13.1f}% {s['dep']:>16} "
              f"{s['dep_mismatch']:>7} ({100 * s['dep_mismatch'] / max(1, s['dep']):.1f}%)")
    if info["paper_C"]:
        s = dstat["C"]
        print(f"  확인: 새로 만든 C 가 논문의 치환 데이터와 같은 줄 {s['same_as_paper']}/{s['lines']} "
              f"({100 * s['same_as_paper'] / max(1, s['lines']):.1f}%; 100% 가 아니면 키나 방식이 달랐던 것이며, 비교는 새로 만든 C 로 한다)")
    print("  받침 정보: C 는 원래 이름의 받침 유무가 가명에 그대로, CX 는 뒤집혀 남는다 (둘 다 1비트를 알려 줌). C0 은 감춘다.", flush=True)
    if a.data_only:
        return

    import torch
    from pipeline import lm
    device = a.device or ("cuda" if torch.cuda.is_available() else "cpu")
    quiet = lambda *m: None  # noqa: E731
    paths, data = {}, {}
    for c, mode in MODES.items():
        p, _ = abc.build(dirs[c], os.path.join(work, f"docs_{mode}"), lpd, ctx, quiet, missed_gold=a.missed_gold)
        if c == "C":
            paths["A"], paths["B"] = p["A"], p["B"]
        paths[c] = p["C"]
    for k, p in paths.items():
        data[k] = lm.read_jsonl(p)
    tr = {k: [d for d in v if d["split"] == "train"] for k, v in data.items()}
    te = {k: [d for d in v if d["split"] == "test"] for k, v in data.items()}
    regs = {}
    n_per = stat = None
    for c, mode in MODES.items():
        r, n, s = regions(abc, dirs[c], lpd, {"A": te["A"], "B": te["B"], "C": te[c]})
        if n_per is not None and (n, s) != (n_per, stat):
            raise SystemExit("조건마다 조사 자리 수가 다릅니다 (탐지 위치가 같은지 확인)")
        n_per, stat = n, s
        regs["A"], regs["B"], regs[c] = r["A"], r["B"], r["C"]
    seeds = derive_seeds(cfg["seed"], a.seeds or lcfg["n_seeds"])
    by_id = {m["id"]: m for m in lcfg["models"]}
    mids = ["qwen2.5-0.5b", "polyglot-ko-1.3b", "qwen2.5-1.5b"] if a.models == "all" else [x for x in a.models.split(",") if x]
    ue = int(lcfg.get("utility_epoch") or lcfg["epochs"])
    print(f"[PPL] {ue}에폭, 평가 문서 {len(te['A'])}개, 탐지된 인명 {n_per}곳 중 바로 뒤가 받침에 따라 달라지는 조사 {stat['dep']}곳, "
          f"받침과 무관한 조사 {stat['ind']}곳. 조건 {','.join(conds)}, 시드 {len(seeds)}개", flush=True)
    summary = {"data": dstat, "info": info, "ppl": {}, "extract": {}}

    for mid in mids:
        if mid not in by_id:
            print(f"  ({mid}: config.yaml 에 없음, 건너뜀)")
            continue
        res = {v: {c: {k: [] for k in CATS} for c in conds} for v in VIEWS}
        ntok = {v: {c: {} for c in conds} for v in VIEWS}
        seqs = common = None
        for seed in seeds:
            for c in conds:
                lm.set_seed(seed)
                tok, model = lm.load_model(by_id[mid], lcfg, device)
                if seqs is None:  # 토큰 경계는 모델(토크나이저)마다 한 번만
                    seqs = {k: prepare(tok, te[k], regs[k], lcfg["max_len"]) for k in set(conds) | {"A"}}
                    starts = [{p for _, _, pos in seqs[k] for p in pos if p >= 0} for k in seqs]
                    common = set.intersection(*starts)
                items, _ = lm.train_items(tr[c], tok, lcfg["max_len"])
                got = {}

                def on_epoch(e, loss, model=model, tok=tok, c=c, got=got):
                    if e == ue:
                        mb = lcfg["micro_batch_size"]
                        got["own"] = nll_by_cat(lm, model, seqs[c], tok, device, mb, common)
                        got["orig"] = nll_by_cat(lm, model, seqs["A"], tok, device, mb, common)
                        got["ref_own"] = lm.perplexity_split(model, te[c], tok, lcfg["max_len"], device, mb, key="pii_spans_self")[0]
                        got["ref_orig"] = lm.perplexity_split(model, te["A"], tok, lcfg["max_len"], device, mb, key="pii_spans")[0]
                        raise Stop

                try:
                    lm.train(model, items, tok, lcfg, device, seed, quiet, on_epoch)
                except Stop:
                    pass
                if "own" not in got:
                    raise SystemExit(f"{ue}에폭에 도달하지 못했습니다 (설정의 epochs 확인)")
                for v in VIEWS:  # 다시 계산한 전체 PPL 이 pipeline/lm.py 의 값과 같은지 확인한 뒤에만 쓴다
                    mine = math.exp(got[v]["all"][0] / max(1, got[v]["all"][1]))
                    ref = got["ref_" + v]
                    if abs(mine - ref) > 1e-3 * ref:
                        raise SystemExit(f"다시 계산한 PPL({mine:.4f})이 pipeline/lm.py 의 값({ref:.4f})과 다릅니다 ({v})")
                    for k in CATS:
                        s, n = got[v][k]
                        ntok[v][c][k] = n
                        res[v][c][k].append(math.exp(s / n) if n else float("nan"))
                print(f"  계산: {mid} {c} 시드 {seed}  (자기 형식 {got['ref_own']:.2f}, 원본 형식 {got['ref_orig']:.2f})", flush=True)
                del model
                if device.startswith("cuda"):
                    torch.cuda.empty_cache()
        summary["ppl"][mid] = res
        print(f"  -- {mid}  (시드 {len(seeds)}개의 평균 ± 표준편차, 모든 형식 공통 자리 {len(common)}곳)")
        for v, title in VIEWS.items():
            print(f"  {title}")
            print(f"  {'위치':<24} " + " ".join(f"{c + ' PPL':>14}" for c in conds)
                  + "   C0/C    CX/C    C/B  p(C:C0) p(C:CX)")
            for k in CATS:
                if not any(ntok[v][c].get(k) for c in conds):
                    print(f"  {LAB[k]:<24} (해당 토큰 없음)")
                    continue
                m = {c: ms(res[v][c][k]) for c in conds}
                g = lambda c: m[c][0] if c in m else float("nan")  # noqa: E731
                pc0 = pval(res[v]["C"][k], res[v]["C0"][k]) if {"C", "C0"} <= set(conds) else float("nan")
                pcx = pval(res[v]["C"][k], res[v]["CX"][k]) if {"C", "CX"} <= set(conds) else float("nan")
                print(f"  {LAB[k]:<24} " + " ".join(f"{m[c][0]:7.2f} ±{m[c][1]:5.2f}" for c in conds)
                      + f"  {pct(g('C0'), g('C')):+6.1f}% {pct(g('CX'), g('C')):+6.1f}% {pct(g('C'), g('B')):+6.1f}%"
                      + f"  {pc0:6.3f}  {pcx:6.3f}", flush=True)
            print("    토큰 수: " + ", ".join(f"{c} {ntok[v][c].get('dep', 0)}/{ntok[v][c].get('all', 0)}" for c in conds)
                  + " (받침 조사/전체)")

        if a.extract:  # 20에폭 학습 후 논문과 같은 추출 공격. 중간 에폭 평가는 끈다 (마지막만)
            lc = dict(lcfg, eval_epochs=[])
            print(f"  [추출] {mid}, {lc['epochs']}에폭, 시드 {min(a.extract_seeds, len(seeds))}개 (정확 / 앞부분 일치, %)")
            ex = {}
            for seed in seeds[:a.extract_seeds]:
                for c in ("C", "C0", "CX"):
                    r = lm.run_one(by_id[mid], c, seed, {"A": paths["A"], c: paths[c]}, lc, device, quiet)
                    ex.setdefault(c, []).append({k: v for k, v in r.items() if isinstance(v, (int, float))})
                    typ = " ".join(f"{t} {r.get('extract_' + t, float('nan')):.1f}/{r.get('extract_prefix_' + t, float('nan')):.1f}"
                                   for t in ("PER", "EMAIL", "PHONE", "RRN") if "extract_" + t in r)
                    miss = (f", 놓친 인명 {r['missed_extraction']:.1f}/{r['missed_extraction_prefix']:.1f} (n={r['missed_n']})"
                            if "missed_extraction" in r else "")
                    print(f"    {c:<3} 시드 {seed}: 탐지된 개인정보 {r['pii_extraction']:.1f}/{r['pii_extraction_prefix']:.1f} "
                          f"(n={r['extract_n']}; {typ}){miss}, 자기 형식 PPL {r.get('ppl_self_non_pii', float('nan')):.2f}", flush=True)
            summary["extract"][mid] = ex

    os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
    out = os.path.join(ROOT, "results", "batchim_ablation.json")  # 숫자만 (results 폴더는 커밋 안 됨)
    json.dump(summary, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"저장: {out} (숫자만)")


if __name__ == "__main__":
    main()
