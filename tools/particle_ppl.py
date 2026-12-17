#!/usr/bin/env python3
"""인명 바로 뒤 조사 위치의 PPL (숫자만 출력, 이름·대화 내용은 내보내지 않음). 재기만 하고 아무것도 고르지 않는다.

  python tools/particle_ppl.py --abc-dir C:\\ksef_data\\ksef_m8                     # Qwen2.5-0.5B, 시드 3개 (15분쯤)
  python tools/particle_ppl.py --abc-dir C:\\ksef_data\\ksef_m8 --models all        # 세 모델 (1~1.5시간)

왜: 가명 치환은 인명을 받침 유무가 같은 가명으로 바꿔 뒤의 조사('아/야', '이/가', '은/는' ...)가 어긋나지 않게 한다.
  마스킹은 인명을 '[NAME]' 으로 바꾸므로 받침 정보가 사라진다. 이 차이가 언어 모델의 학습에 실제로 남는지는
  '인명 바로 뒤 조사'를 예측하는 자리의 PPL 을 따로 재면 알 수 있다.
    조사 위치에서만 C 가 B 보다 뚜렷하게 낮고 나머지 위치에서는 비슷하다 -> 받침을 맞춘 효과
    차이가 모든 위치에 고르게 퍼져 있다                                 -> 가명 자체(문맥 유지)의 효과

방법 (논문의 PPL 과 같은 조건)
  - 논문과 같은 설정(20에폭 학습 일정)으로 학습을 시작해 3에폭이 끝난 시점에서 재고 멈춘다 (모델은 저장하지 않는다).
  - 각 모델이 학습한 형식의 평가 문서에서, 도구가 탐지한 구간(개인정보 자리)을 뺀 토큰만 쓴다 (논문 표 6 의 PPL 과 같음).
  - 그 토큰을 세 가지로 나눈다: 탐지된 인명 바로 뒤의 '받침에 따라 달라지는 조사' / '받침과 무관한 조사' / 그 밖의 위치.
  - '공통'은 A·B·C 세 형식 모두에서 조사가 토큰의 첫 글자로 시작하는 자리만 모은 것 (토큰 경계 차이를 없앤 비교).
  - 세 가지를 합친 PPL 이 pipeline/lm.py 의 값과 같은지 확인한 뒤에만 출력한다.
"""
import argparse
import math
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# 받침에 따라 달라지는 조사 (인명에 받침이 있으면 앞의 꼴, 없으면 뒤의 꼴). '이가·이는' 등은 접미사 '-이' 가 붙은 꼴.
DEP = ["이라고", "라고", "이랑", "랑", "으로", "로", "이나", "나", "이야", "이가", "이는", "이도", "이를", "이의", "이만", "이한테",
       "아", "야", "이", "가", "은", "는", "을", "를", "와", "과"]
# 받침과 무관한 조사
IND = ["한테", "에게", "께", "도", "만", "의", "보다", "처럼", "까지", "부터", "하고"]
PART = sorted([(p, "dep") for p in DEP] + [(p, "ind") for p in IND], key=lambda x: -len(x[0]))
CATS = ["dep", "dep_common", "ind", "rest", "all"]
LAB = {"dep": "받침에 따라 달라지는 조사", "dep_common": "  그중 세 형식 공통 자리", "ind": "받침과 무관한 조사", "rest": "그 밖의 위치",
       "all": "전체 (탐지 구간 제외)"}


def hangul(ch):
    return "가" <= ch <= "힣"


def particle_at(after):
    """인명 바로 뒤 글이 조사로 시작하면 (조사, 종류). 조사 뒤에 한글이 이어지면 다른 낱말일 수 있어 세지 않는다."""
    for p, kind in PART:
        if after.startswith(p) and not (len(after) > len(p) and hangul(after[len(p)])):
            return p, kind
    return None, None


class Stop(Exception):
    pass


def regions(abc, abc_dir, lines_per_doc, docs):
    """평가 문서마다 형식별 조사 구간 [(시작, 끝, 종류, 자리 번호)]. 문서 글은 pipeline/abc.py 와 같은 방식으로 다시 이어 붙여 확인한다."""
    names = {"A": "오리지널", "B": "제거", "C": "치환"}
    lines = {k: abc._read(os.path.join(abc._dir(abc_dir, v), "test.jsonl")) for k, v in names.items()}
    n = len(lines["A"])
    out = {k: [] for k in names}
    pid, n_per, stat = 0, 0, {"dep": 0, "ind": 0}
    for di, d in enumerate(range(0, n, lines_per_doc)):
        texts = {k: "" for k in names}
        regs = {k: [] for k in names}
        for i in range(d, min(n, d + lines_per_doc)):
            ln = {k: lines[k][i] for k in names}
            sa, sc = abc._spans(ln["B"], ln["A"]), abc._spans(ln["B"], ln["C"])
            sb = [(m.start(), m.end(), abc.LABEL.get(m.group(1), m.group(1))) for m in abc.TAG.finditer(ln["B"])]
            ok = not (sa is None or sc is None or len(sa) != len(sc) or len(sa) != len(sb))
            for k in names:
                if texts[k]:
                    texts[k] += "\n"
            base = {k: len(texts[k]) for k in names}
            if ok:
                for ja, jb, jc in zip(sa, sb, sc):
                    if ja[2] != "PER":
                        continue
                    n_per += 1
                    part, kind = particle_at(ln["A"][ja[1]:])
                    ends = {"A": ja[1], "B": jb[1], "C": jc[1]}
                    if not part or any(not ln[k][ends[k]:].startswith(part) for k in names):
                        continue
                    for k in names:
                        regs[k].append((base[k] + ends[k], base[k] + ends[k] + len(part), kind, pid))
                    pid += 1
                    stat[kind] += 1
            for k in names:
                texts[k] += ln[k]
        for k in names:
            if docs[k][di]["text"] != texts[k]:
                raise SystemExit("평가 문서를 다시 만들지 못했습니다 (pipeline/abc.py 의 문서 구성이 바뀌었는지 확인)")
            out[k].append(regs[k])
    return out, n_per, stat


def prepare(tok, docs, regs, max_len):
    """문서마다 (토큰 id, 토큰별 분류, 토큰별 자리 번호). 분류: pii / dep / ind / rest. 자리 번호는 조사가 토큰의 첫 글자로 시작할 때만."""
    seqs = []
    for d, rg in zip(docs, regs):
        ids, offs = tok.encode_offsets(d["text"])
        spans = d.get("pii_spans_self") or []
        cat, pos = [], []
        for s, e in offs:
            if any(s < e2 and s2 < e for s2, e2, _ in spans):
                cat.append("pii"), pos.append(-1)
                continue
            hit = next((r for r in rg if s < r[1] and r[0] < e), None)
            cat.append(hit[2] if hit else "rest")
            pos.append(hit[3] if hit and hit[2] == "dep" and s == hit[0] else -1)
        seqs.append((([tok.bos_id] + ids)[:max_len], (["pii"] + cat)[:max_len], ([-1] + pos)[:max_len]))
    return seqs


def nll_by_cat(lm, model, seqs, tok, device, bs, common):
    """분류별 (NLL 합, 토큰 수). dep_common: 세 형식 공통 자리에 해당하는 조사 토큰."""
    import torch
    import torch.nn.functional as F
    model.eval()
    tot = {c: [0.0, 0] for c in CATS}
    order = sorted(range(len(seqs)), key=lambda i: len(seqs[i][0]))
    with torch.no_grad():
        for i in range(0, len(order), bs):
            b = [seqs[j] for j in order[i:i + bs]]
            ids, att = lm.pad_batch([x[0] for x in b], tok.pad_id, device)
            with lm.autocast(device):
                logits = model(input_ids=ids, attention_mask=att).logits[:, :-1].float()
            nll = F.cross_entropy(logits.transpose(1, 2), ids[:, 1:], reduction="none").cpu()
            for j, (tid, cat, pos) in enumerate(b):
                for t in range(1, len(tid)):  # 첫 토큰(bos)은 예측 대상이 아니다
                    c = cat[t]
                    if c == "pii":
                        continue
                    v = float(nll[j, t - 1])
                    for key in (c, "all") + (("dep_common",) if c == "dep" and pos[t] in common else ()):
                        tot[key][0] += v
                        tot[key][1] += 1
    return tot


def ms(v):
    m = sum(v) / len(v)
    sd = math.sqrt(sum((x - m) ** 2 for x in v) / (len(v) - 1)) if len(v) > 1 else 0.0
    return m, sd


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=os.path.join(ROOT, "config.yaml"))
    ap.add_argument("--profile", default="kakao")
    ap.add_argument("--abc-dir", required=True, help="오리지널/제거/치환 폴더 (논문의 언어 모델 실험에 쓴 것)")
    ap.add_argument("--models", default="qwen2.5-0.5b", help="쉼표로 여럿, 또는 all (논문의 세 모델)")
    ap.add_argument("--seeds", type=int, default=None, help="시드 수 (기본: 설정의 n_seeds, 논문과 같은 시드)")
    ap.add_argument("--micro-batch", type=int, default=None)
    ap.add_argument("--device", default=None)
    a = ap.parse_args()
    for st in (sys.stdout, sys.stderr):
        try:
            st.reconfigure(errors="replace")
        except (AttributeError, ValueError):
            pass
    import torch
    import yaml
    from paper_fix import welch
    from pipeline import abc, lm
    from run_all import deep_update, derive_seeds

    cfg = yaml.safe_load(open(a.config, encoding="utf-8"))
    deep_update(cfg, cfg.pop("profiles").get(a.profile) or {})
    lcfg = cfg["lm"]
    if a.micro_batch:
        lcfg["micro_batch_size"] = a.micro_batch
    device = a.device or ("cuda" if torch.cuda.is_available() else "cpu")
    quiet = lambda *m: None  # noqa: E731
    lpd = cfg["data"].get("lines_per_doc", 20)
    out_dir = os.path.join(ROOT, cfg["work_root"], "particle", "datasets")  # 원문이 들어가므로 PC 안 work 폴더에만 둔다
    paths, _ = abc.build(a.abc_dir, out_dir, lpd, cfg["preprocess"].get("probe_ctx_chars", 400), quiet)
    data = {k: lm.read_jsonl(paths[k]) for k in "ABC"}
    tr = {k: [d for d in data[k] if d["split"] == "train"] for k in "ABC"}
    te = {k: [d for d in data[k] if d["split"] == "test"] for k in "ABC"}
    regs, n_per, stat = regions(abc, a.abc_dir, lpd, te)
    ue = int(lcfg.get("utility_epoch") or 3)
    seeds = derive_seeds(cfg["seed"], a.seeds or cfg["lm"]["n_seeds"])
    by_id = {m["id"]: m for m in cfg["lm"]["models"]}
    mids = ["qwen2.5-0.5b", "polyglot-ko-1.3b", "qwen2.5-1.5b"] if a.models == "all" else [x for x in a.models.split(",") if x]
    print(f"===== [19] 인명 바로 뒤 조사 위치의 PPL ({ue}에폭, 같은 형식의 평가 문서, 탐지 구간 제외) =====")
    print(f"평가 문서 {len(te['A'])}개, 탐지된 인명 {n_per}곳 중 바로 뒤에 조사가 붙은 곳: 받침에 따라 달라지는 조사 {stat['dep']}곳, "
          f"받침과 무관한 조사 {stat['ind']}곳", flush=True)
    for mid in mids:
        if mid not in by_id:
            print(f"  ({mid}: config.yaml 에 없음, 건너뜀)")
            continue
        res = {k: {c: [] for c in CATS} for k in "ABC"}  # 형식 -> 분류 -> 시드별 PPL
        ntok = {k: {c: 0 for c in CATS} for k in "ABC"}
        seqs = common = None
        for seed in seeds:
            for k in "ABC":
                lm.set_seed(seed)
                tok, model = lm.load_model(by_id[mid], lcfg, device)
                if seqs is None:  # 토큰 경계는 모델(토크나이저)마다 한 번만 계산
                    seqs = {x: prepare(tok, te[x], regs[x], lcfg["max_len"]) for x in "ABC"}
                    starts = {x: {p for _, _, pos in seqs[x] for p in pos if p >= 0} for x in "ABC"}
                    common = starts["A"] & starts["B"] & starts["C"]
                items, _ = lm.train_items(tr[k], tok, lcfg["max_len"])
                got = {}

                def on_epoch(e, loss, model=model, tok=tok, k=k, got=got):
                    if e == ue:
                        got["t"] = nll_by_cat(lm, model, seqs[k], tok, device, lcfg["micro_batch_size"], common)
                        got["ref"] = lm.perplexity_split(model, te[k], tok, lcfg["max_len"], device, lcfg["micro_batch_size"],
                                                         key="pii_spans_self")[0]
                        raise Stop

                try:
                    lm.train(model, items, tok, lcfg, device, seed, quiet, on_epoch)
                except Stop:
                    pass
                if "t" not in got:
                    raise SystemExit(f"{ue}에폭에 도달하지 못했습니다 (설정의 epochs 확인)")
                mine = math.exp(got["t"]["all"][0] / max(1, got["t"]["all"][1]))
                if abs(mine - got["ref"]) > 1e-3 * got["ref"]:
                    raise SystemExit(f"다시 계산한 PPL({mine:.4f})이 pipeline/lm.py 의 값({got['ref']:.4f})과 다릅니다")
                for c in CATS:
                    s, n = got["t"][c]
                    ntok[k][c] = n
                    res[k][c].append(math.exp(s / n) if n else float("nan"))
                print(f"  계산: {mid} {k} 시드 {seed}  (탐지 구간 제외 PPL {got['ref']:.2f})", flush=True)
                del model
                if device.startswith("cuda"):
                    torch.cuda.empty_cache()
        print(f"  -- {mid}  (시드 {len(seeds)}개의 평균 ± 표준편차, 세 형식 공통 자리 {len(common)}곳)")
        print(f"  {'위치':<24} {'토큰 수 A/B/C':<18} {'A PPL':<15} {'B PPL':<15} {'C PPL':<15} {'B/A':>7} {'C/A':>7} {'C/B':>7}  p(A:C)  p(B:C)")
        for c in CATS:
            if any(x != x for k in "ABC" for x in res[k][c]) or not ntok["A"][c]:
                print(f"  {LAB[c]:<24} (해당 토큰 없음)")
                continue
            m = {k: ms(res[k][c]) for k in "ABC"}
            pac = welch(res["A"][c], res["C"][c]) if len(seeds) > 1 else float("nan")
            pbc = welch(res["B"][c], res["C"][c]) if len(seeds) > 1 else float("nan")
            pac, pbc = (x[-1] if isinstance(x, (tuple, list)) else x for x in (pac, pbc))
            print(f"  {LAB[c]:<24} {ntok['A'][c]:>5}/{ntok['B'][c]:>5}/{ntok['C'][c]:>5}  "
                  + "  ".join(f"{m[k][0]:7.2f} ±{m[k][1]:5.2f}" for k in "ABC")
                  + f"  {100 * (m['B'][0] / m['A'][0] - 1):+6.1f}% {100 * (m['C'][0] / m['A'][0] - 1):+6.1f}% {100 * (m['C'][0] / m['B'][0] - 1):+6.1f}%"
                  + f"  {pac:6.3f}  {pbc:6.3f}", flush=True)


if __name__ == "__main__":
    main()
