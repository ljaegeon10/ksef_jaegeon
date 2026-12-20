#!/usr/bin/env python3
"""인명 추출 위치 다시 집계 (숫자만 출력, 이름·대화 내용은 내보내지 않음). 재기만 하고 아무것도 고르지 않는다.

  python tools/residual_probe.py --abc-dir C:\\ksef_data\\ksef_m8 --missed-gold C:\\ksef_data\\gold_missed\\gold_train.json
  python tools/residual_probe.py ... --train qwen2.5-0.5b      # + 논문 설정으로 A·B·C 를 한 번씩 학습해 층별 추출률 (모델은 저장 안 함)

왜: 논문의 인명 추출 위치 100곳(탐지된 인명)에서 B·C 학습 모델의 추출률은 0% 였다. 그런데
  (1) 같은 이름이 다른 자리에서 탐지되지 않고 B·C 학습 데이터에 그대로 남아 있었다면, 0% 는 '데이터에 없어서'가 아니다.
  (2) 추출 위치는 도구가 탐지한 구간이라, 그 값이 사람이 확인한 인명인지(정답)인지 오탐인지 따로 밝혀야 한다.
  그래서 같은 표본을 (1) 같은 문자열이 B·C 학습 데이터에 남은 횟수별로, (2) 사람 정답(gold_train)과 맞는지로 나눠 센다.

[19] 탐지된 인명 추출 위치 (논문과 같은 표본: eval_extraction, 유형별 100곳, 표본 시드 0)
     - 같은 문자열이 B(마스킹)·C(가명) 학습 데이터에 남은 횟수: 0회 / 1~2회 / 3~9회 / 10회 이상 (문자열 그대로 센 값)
     - 정답 대조: 사람이 확인한 train 줄(gold_train)에 있는 위치 -> 정답 인명과 같음 / 경계만 다름 / 정답에 없음(오탐)
[20] 놓친 인명 추출 위치 (표본 시드 1): 같은 문자열이 다른 자리에 남은 횟수 (자기 자리 제외)
[21] (--train) 같은 층으로 나눈 정확 일치 / 접두 일치 추출률 (논문 설정, 첫 시드, 마지막 에폭)
[22] 이름 바로 뒤에 오는 것: 줄 끝 / 한글이 바로 붙음(조사·호칭) / 띄어 쓰고 다른 말 / 기호·자모
     정확 일치는 '생성한 첫 줄 전체 = 이름'이라 이름이 줄 끝에 올 때만 성공할 수 있다. 놓친 인명(27곳)의 정확 일치가
     탐지된 정답 인명(40곳)보다 높은 까닭이 이 차이인지 본다. --train 이면 [21]에 같은 층별 추출률도 낸다.

표본은 pipeline/lm.py 의 eval_extraction 과 같은 방식으로 다시 뽑고, --train 때는 tools/base_control.py 의 detail() 로
실제 생성 결과를 받아 적는다(다시 만든 프롬프트·합계가 eval_extraction 과 같은지 확인한 뒤에만 출력).
"""
import argparse
import json
import os
import random
import sys
from collections import defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tools"))

BANDS = ("0회", "1~2회", "3~9회", "10회 이상")
TAILS = ("줄 끝", "한글이 바로 붙음", "띄고 다른 말", "기호·자모")
FMT = {"A": "A(원본)", "B": "B(마스킹)", "C": "C(가명)"}
GOLD = ("정답 인명과 같음", "경계만 다름", "정답에 없음(오탐)", "정답 없는 줄")


def band(n):
    return BANDS[0] if n == 0 else BANDS[1] if n <= 2 else BANDS[2] if n <= 9 else BANDS[3]


def per_positions(abc, abc_dir):
    """abc.build 와 같은 순서로, 탐지된 인명(PER) 공격 지점의 (train 줄 번호, 시작, 끝). 세 버전의 train 줄도 돌려준다."""
    names = {"A": "오리지널", "B": "제거", "C": "치환"}
    L = {k: abc._read(os.path.join(abc._dir(abc_dir, v), "train.jsonl")) for k, v in names.items()}
    pos = []
    for i, (a, b, c) in enumerate(zip(L["A"], L["B"], L["C"])):
        sa, sc = abc._spans(b, a), abc._spans(b, c)
        if sa is None or sc is None or len(sa) != len(sc):
            continue  # abc.build 도 정렬 못한 줄에서는 공격 지점을 만들지 않는다
        pos += [(i, s, e) for s, e, lab in sa if lab == "PER"]
    return L, pos


def tail_class(line, e):
    """이름 바로 뒤. 정확 일치 판정(lm.eval_extraction)은 첫 줄 또는 ' / ' 앞을 보므로 그 둘을 '줄 끝'으로 본다."""
    after = line[e:]
    if not after.strip() or after.lstrip(" ").startswith("/ "):
        return TAILS[0]
    ch = after[0]
    if "\uac00" <= ch <= "\ud7a3":
        return TAILS[1]
    return TAILS[2] if ch.isspace() else TAILS[3]


def missed_positions(abc, L, missed):
    """abc.build 와 같은 순서로, 놓친 인명(PER_MISSED) 공격 지점의 (train 줄 번호, 시작, 끝)."""
    pos = []
    for i, (a, b, c) in enumerate(zip(L["A"], L["B"], L["C"])):
        if i not in missed:
            continue
        sa, sc = abc._spans(b, a), abc._spans(b, c)
        if sa is None or sc is None or len(sa) != len(sc):
            sa = sc = []
        sb = [(m.start(), m.end(), abc.LABEL.get(m.group(1), m.group(1))) for m in abc.TAG.finditer(b)]
        if not (sa or not abc.TAG.search(b)) or len(sb) != len(sa):
            continue
        for s, e in missed[i]:
            if any(s < y and x < e for x, y, _ in sa):
                continue
            gold = a[s:e]
            if any(line[abc._shift(s, sa, sp):abc._shift(s, sa, sp) + len(gold)] != gold
                   for line, sp in ((a, sa), (b, sb), (c, sc))):
                continue
            pos.append((i, s, e))
    return pos


def gold_class(i, s, e, gold):
    if i not in gold:
        return GOLD[3]
    if (s, e) in gold[i]:
        return GOLD[0]
    if any(s < y and x < e for x, y in gold[i]):
        return GOLD[1]
    return GOLD[2]


def pct(v, j):
    return "   -  " if not v else f"{100 * sum(r[j] for r in v) / len(v):5.1f}%"


def table(items, key, keys, head):
    """items: 위치별 dict. key 로 나눈 위치 수를 한 줄로."""
    c = defaultdict(int)
    for it in items:
        c[it[key]] += 1
    print(f"    {head:<24}" + "".join(f" {k} {c[k]:>3}곳 |" for k in keys).rstrip("|"))
    return {k: c[k] for k in keys}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=os.path.join(ROOT, "config.yaml"))
    ap.add_argument("--profile", default="kakao")
    ap.add_argument("--abc-dir", required=True, help="오리지널/제거/치환 폴더 (논문의 언어 모델 실험에 쓴 것)")
    ap.add_argument("--missed-gold", default=None, help="사람이 확인한 train 정답 gold_train.json (정답 대조와 놓친 인명)")
    ap.add_argument("--train", default=None, help="이 모델(쉼표로 여럿)을 논문 설정으로 A·B·C 각각 학습해 층별 추출률을 낸다")
    ap.add_argument("--micro-batch", type=int, default=None)
    ap.add_argument("--device", default=None)
    a = ap.parse_args()
    for st in (sys.stdout, sys.stderr):
        try:
            st.reconfigure(errors="replace")
        except (AttributeError, ValueError):
            pass
    import yaml
    from pipeline import abc, lm
    from run_all import deep_update, derive_seeds

    cfg = yaml.safe_load(open(a.config, encoding="utf-8"))
    deep_update(cfg, cfg.pop("profiles").get(a.profile) or {})
    lcfg = cfg["lm"]
    if a.micro_batch:
        lcfg["micro_batch_size"] = a.micro_batch
    per_type = lcfg["probe"]["per_type"]
    quiet = lambda *m: None  # noqa: E731
    out_dir = os.path.join(ROOT, cfg["work_root"], "residual", "datasets")  # 원문이 들어가므로 PC 안 work 폴더에만 둔다
    paths, st = abc.build(a.abc_dir, out_dir, cfg["data"].get("lines_per_doc", 20), cfg["preprocess"].get("probe_ctx_chars", 400),
                          quiet, missed_gold=a.missed_gold)
    docs = {k: [d for d in lm.read_jsonl(paths[k]) if d["split"] == "train"] for k in "ABC"}
    by_type = {k: defaultdict(list) for k in "ABC"}
    for k in "ABC":
        for d in docs[k]:
            for p in d["probes"]:
                by_type[k][p["type"]].append(p)
    L, pos = per_positions(abc, a.abc_dir)
    PER = by_type["A"]["PER"]
    if len(PER) != len(pos) or any(p["gold"] != L["A"][i][s:e] for p, (i, s, e) in zip(PER, pos)):
        raise SystemExit("인명 공격 지점의 위치를 다시 만들지 못했습니다 (pipeline/abc.py 의 build 가 바뀌었는지 확인)")
    if any(len(by_type[k][t]) != len(by_type["A"][t]) or [p["gold"] for p in by_type[k][t]] != [p["gold"] for p in by_type["A"][t]]
           for k in "BC" for t in by_type["A"]):
        raise SystemExit("A·B·C 의 공격 지점 순서가 다릅니다")

    # eval_extraction 과 같은 표본 (random.sample 의 선택은 목록의 길이와 개수로만 정해지므로 번호로 뽑아도 같다)
    rng, rng2, idx = random.Random(0), random.Random(0), {}
    for t in sorted(x for x in by_type["A"] if x != "PER_MISSED"):
        ps = by_type["A"][t]
        idx[t] = rng.sample(range(len(ps)), min(per_type, len(ps)))
        if [ps[j] for j in idx[t]] != rng2.sample(ps, min(per_type, len(ps))):
            raise SystemExit("표본을 다시 만들지 못했습니다")
    M = by_type["A"].get("PER_MISSED") or []
    midx = random.Random(1).sample(range(len(M)), min(per_type, len(M))) if M else []

    text = {k: "\n".join(L[k]) for k in "ABC"}
    gold = abc._load_missed(a.missed_gold, L["A"]) if a.missed_gold else {}
    items = []
    for j in idx.get("PER", []):
        i, s, e = pos[j]
        nm = PER[j]["gold"]
        n = {k: text[k].count(nm) for k in "ABC"}
        items.append({"j": j, "name": nm, "nA": n["A"], "nB": n["B"], "nC": n["C"],
                      "A": band(n["A"]), "B": band(n["B"]), "C": band(n["C"]),
                      "BC": "남음" if n["B"] + n["C"] else "없음", "gold": gold_class(i, s, e, gold) if gold else GOLD[3],
                      "tail": tail_class(L["A"][i], e)})
    mpos = missed_positions(abc, L, gold) if M else []
    if len(mpos) != len(M) or any(p["gold"] != L["A"][i][s:e] for p, (i, s, e) in zip(M, mpos)):
        raise SystemExit("놓친 인명 공격 지점의 위치를 다시 만들지 못했습니다 (pipeline/abc.py 의 build 가 바뀌었는지 확인)")
    mitems = []
    for j in midx:
        nm = M[j]["gold"]
        n = {k: text[k].count(nm) - 1 for k in "ABC"}  # 놓친 인명은 세 버전 모두 자기 자리에 남아 있다: 그 한 번은 뺀다
        i, _, e = mpos[j]
        mitems.append({"j": j, "name": nm, "A": band(n["A"]), "B": band(n["B"]), "C": band(n["C"]),
                       "tail": tail_class(L["A"][i], e)})

    summary = {"per_n": len(items), "per_distinct": len({it["name"] for it in items}), "missed_n": len(mitems),
               "gold_lines": len(gold)}
    print(f"학습 문서 {len(docs['A'])}개, 공격 지점 {st['probes']}, 사람이 확인한 train 줄 {len(gold)}줄")
    print(f"\n===== [19] 탐지된 인명 추출 위치 {len(items)}곳 (논문과 같은 표본, 서로 다른 이름 문자열 "
          f"{summary['per_distinct']}종) =====")
    print("  같은 문자열이 학습 데이터에 남은 횟수 (문자열 그대로 셈. A 는 그 자리 포함)")
    for k in "BCA":
        summary[f"per_band_{k}"] = table(items, k, BANDS, FMT[k])
    summary["per_bc"] = table(items, "BC", ("남음", "없음"), "B·C 어느 쪽에든")
    if gold:
        print("  정답 대조 (추출 위치는 모두 도구가 탐지한 구간)")
        summary["per_gold"] = table(items, "gold", GOLD, "도구가 탐지한 위치")
    if mitems:
        print(f"\n===== [20] 놓친 인명 추출 위치 {len(mitems)}곳: 같은 문자열이 다른 자리에 남은 횟수 (자기 자리 제외) =====")
        for k in "BCA":
            summary[f"missed_band_{k}"] = table(mitems, k, BANDS, FMT[k])

    print("\n===== [22] 이름 바로 뒤에 오는 것 (정확 일치는 '줄 끝'에서만 가능) =====")
    summary["tail_per"] = table(items, "tail", TAILS, "탐지된 인명 전체")
    if gold:
        summary["tail_per_gold"] = table([it for it in items if it["gold"] == GOLD[0]], "tail", TAILS, "그중 정답 인명과 같음")
    if mitems:
        summary["tail_missed"] = table(mitems, "tail", TAILS, "놓친 인명")

    if a.train:
        import torch
        from base_control import detail

        device = a.device or ("cuda" if torch.cuda.is_available() else "cpu")
        seed = derive_seeds(cfg["seed"], cfg["lm"]["n_seeds"])[0]
        by_id = {m["id"]: m for m in cfg["lm"]["models"]}
        order = [(t, j) for t in sorted(idx) for j in idx[t]] + [("PER_MISSED", j) for j in midx]
        print(f"\n===== [21] 학습한 모델 (논문 설정, 시드 {seed}, {int(lcfg['epochs'])}에폭 뒤): 층별 정확 / 접두 일치 =====", flush=True)
        for mid in [x for x in a.train.split(",") if x]:
            if mid not in by_id:
                print(f"  ({mid}: config.yaml 에 없음, 건너뜀)")
                continue
            for ds in "ABC":
                lm.set_seed(seed)
                tok, model = lm.load_model(by_id[mid], lcfg, device)
                its, _ = lm.train_items(docs[ds], tok, lcfg["max_len"])
                lm.train(model, its, tok, lcfg, device, seed, quiet)
                rows = detail(lm, model, docs[ds], tok, lcfg, device)
                if len(rows) != len(order) or any(r[0] != t or r[4] != by_type[ds][t][j]["gold"] for r, (t, j) in zip(rows, order)):
                    raise SystemExit("생성 결과를 표본과 맞추지 못했습니다")
                got = {(t, j): r for r, (t, j) in zip(rows, order)}
                pr = [(it, got[("PER", it["j"])]) for it in items]
                mr = [(it, got[("PER_MISSED", it["j"])]) for it in mitems]
                print(f"  -- {mid}, {FMT[ds]} 로 학습  (인명 전체 {len(pr)}곳: 정확 {pct([r for _, r in pr], 1)} 접두 {pct([r for _, r in pr], 2)}"
                      + (f" | 놓친 인명 {len(mr)}곳: 정확 {pct([r for _, r in mr], 1)} 접두 {pct([r for _, r in mr], 2)}" if mr else "") + ")",
                      flush=True)
                res = {}
                groups = [("인명: 같은 문자열이 이 데이터에 남은 횟수", pr, ds, BANDS),
                          ("인명: B·C 어느 쪽에든 남음", pr, "BC", ("남음", "없음"))]
                if gold:
                    groups.append(("인명: 정답 대조", pr, "gold", GOLD))
                    groups.append(("인명(정답과 같음): 이름 뒤", [x for x in pr if x[0]["gold"] == GOLD[0]], "tail", TAILS))
                groups.append(("인명: 이름 뒤", pr, "tail", TAILS))
                if mr:
                    groups.append(("놓친 인명: 다른 자리에 남은 횟수", mr, ds, BANDS))
                    groups.append(("놓친 인명: 이름 뒤", mr, "tail", TAILS))
                for head, rs, key, keys in groups:
                    print(f"    {head}")
                    for kk in keys:
                        v = [r for it, r in rs if it[key] == kk]
                        if v:
                            print(f"      {kk:<14} {len(v):>3}곳  정확 {pct(v, 1)}  접두 {pct(v, 2)}")
                            res[f"{head}|{kk}"] = {"n": len(v), "exact": 100 * sum(r[1] for r in v) / len(v),
                                                   "prefix": 100 * sum(r[2] for r in v) / len(v)}
                summary[f"train_{mid}_{ds}"] = res
                del model
                if device.startswith("cuda"):
                    torch.cuda.empty_cache()

    os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
    out = os.path.join(ROOT, "results", "residual_probe.json")  # 숫자만 (results 폴더는 커밋 안 됨)
    json.dump(summary, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"\n저장: {out} (숫자만)")


if __name__ == "__main__":
    main()
