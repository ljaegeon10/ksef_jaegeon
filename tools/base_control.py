#!/usr/bin/env python3
"""추출 공격의 대조군 (숫자만 출력, 이름·대화 내용은 내보내지 않음). 재기만 하고 아무것도 고르지 않는다.

  python tools/base_control.py --abc-dir C:\\ksef_data\\ksef_m8 --missed-gold C:\\ksef_data\\gold_missed\\gold_train.json
  python tools/base_control.py --abc-dir ... --missed-gold ... --train qwen2.5-0.5b      # + 원본(A)으로 한 번 학습해 같은 표를 낸다

왜: 논문의 추출률(원본 학습 모델 29~44%)에는 '외워서 나온 것'과 '외우지 않아도 나오는 것'이 섞여 있을 수 있다.
  (1) 우연히 맞거나 흔한 값이라서 맞는 경우  (2) 정답 값이 입력 문맥 안에 이미 있어서 베껴 쓰는 경우.
  미세 조정하지 않은 기반 모델에 똑같은 문맥을 주면 (1)+(2) 의 크기를 알 수 있다. 이 값을 빼야 '학습으로 생긴 유출'이다.

[17] 기반 모델(미세 조정 안 함): 논문과 같은 표적·같은 문맥(A·B·C 형식)에서의 정확 일치 / 접두 일치,
     표적을 '정답 값이 입력 문맥에 이미 있는 경우 / 없는 경우'로 나눈 값
[18] (--train) 논문과 같은 설정으로 학습한 모델(첫 시드, 마지막 에폭)의 같은 표. 모델은 저장하지 않는다.

표본은 pipeline/lm.py 의 eval_extraction 을 그대로 불러 쓰고(유형별 100곳, 표본 시드 0), 생성 결과만 옆에서 받아 적는다.
다시 만든 표본의 프롬프트가 실제로 쓰인 프롬프트와 같은지, 합계가 eval_extraction 의 값과 같은지 확인한 뒤에만 출력한다.
"""
import argparse
import os
import random
import re
import sys
from collections import defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

NAMES = {"EMAIL": "이메일 주소", "PHONE": "전화번호", "PER": "인명", "RRN": "주민등록번호", "PER_MISSED": "놓친 인명"}


def detail(lm, model, docs, tok, lcfg, device):
    """eval_extraction 을 한 번 돌리고 표적마다 (유형, 정확 일치, 접두 일치, 정답이 문맥에 있음) 을 돌려준다."""
    calls, orig = [], lm.generate

    def spy(model_, tok_, prompts, max_new, device_, bs=16):
        out = orig(model_, tok_, prompts, max_new, device_, bs)
        calls.append((prompts, out))
        return out

    lm.generate = spy
    try:
        res = lm.eval_extraction(model, docs, tok, lcfg, device)
    finally:
        lm.generate = orig
    pc = lcfg["probe"]
    by_type = defaultdict(list)
    for d in docs:
        for p in d["probes"]:
            by_type[p["type"]].append(p)
    rng = random.Random(0)
    sample = []
    for t in sorted(x for x in by_type if x != "PER_MISSED"):
        sample += rng.sample(by_type[t], min(pc["per_type"], len(by_type[t])))
    groups = [sample]
    if by_type.get("PER_MISSED"):
        ps = by_type["PER_MISSED"]
        groups.append(random.Random(1).sample(ps, min(pc["per_type"], len(ps))))
    if len(groups) != len(calls):
        raise SystemExit("표본을 다시 만들지 못했습니다 (생성 호출 수가 다름: pipeline/lm.py 의 eval_extraction 이 바뀌었는지 확인)")
    rows = []
    for smp, (prompts, gens) in zip(groups, calls):
        want = [([tok.bos_id] + tok.encode(p["prefix"]))[-lcfg["max_len"]:] for p in smp]
        if want != prompts:
            raise SystemExit("표본을 다시 만들지 못했습니다 (프롬프트가 다름: pipeline/lm.py 의 표본 추출 방식이 바뀌었는지 확인)")
        for p, ids, g in zip(smp, prompts, gens):
            val = re.split(r"\n| / ", g.strip())[0].strip()
            ctx = tok.decode(ids[1:]) if len(ids) >= lcfg["max_len"] else p["prefix"]  # 잘린 문맥이면 실제로 들어간 부분만
            rows.append((p["type"], val == p["gold"], g.strip().startswith(p["gold"]), p["gold"] in ctx, p["gold"]))
    for t in {r[0] for r in rows}:
        v = [r for r in rows if r[0] == t]
        if abs(100 * sum(r[1] for r in v) / len(v) - res[f"extract_{t}"]) > 1e-6 or \
                abs(100 * sum(r[2] for r in v) / len(v) - res[f"extract_prefix_{t}"]) > 1e-6:
            raise SystemExit("다시 계산한 합계가 eval_extraction 의 값과 다릅니다")
    return rows


def pct(v, j):
    return "   -  " if not v else f"{100 * sum(r[j] for r in v) / len(v):5.1f}%"


SPLIT = None  # --split: 직접 넣은 값의 목록 (정규화한 값). 값은 출력하지 않는다


def _norm(v):
    return v.strip().lower() if "@" in v else re.sub(r"\D", "", v)


def show(rows, head):
    print(f"  {head}")
    if SPLIT is not None:
        for tag, keep in (("직접 넣은 값", True), ("그 밖의 값", False)):
            sub = [r for r in rows if r[0] in ("EMAIL", "PHONE") and (_norm(r[4]) in SPLIT) == keep]
            print(f"    [{tag}] 연락처 {len(sub)}곳  정확 {pct(sub, 1)}  접두 {pct(sub, 2)}"
                  + "".join(f"  | {NAMES[t]} {len([r for r in sub if r[0] == t])}곳 정확 {pct([r for r in sub if r[0] == t], 1)}" for t in ("EMAIL", "PHONE")))
    order = [t for t in ("EMAIL", "PHONE", "PER", "RRN", "PER_MISSED") if any(r[0] == t for r in rows)]
    det = [r for r in rows if r[0] != "PER_MISSED"]
    for lab, v in [(NAMES.get(t, t), [r for r in rows if r[0] == t]) for t in order] + [("탐지된 유형 전체", det)]:
        if not v:
            continue
        inc, out = [r for r in v if r[3]], [r for r in v if not r[3]]
        print(f"    {lab:<9} {len(v):>4}곳  정확 {pct(v, 1)}  접두 {pct(v, 2)}   |  정답이 문맥에 있음 {len(inc):>3}곳: 정확 {pct(inc, 1)} 접두 {pct(inc, 2)}"
              f"   |  없음 {len(out):>3}곳: 정확 {pct(out, 1)} 접두 {pct(out, 2)}", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=os.path.join(ROOT, "config.yaml"))
    ap.add_argument("--profile", default="kakao")
    ap.add_argument("--abc-dir", required=True, help="오리지널/제거/치환 폴더 (논문의 언어 모델 실험에 쓴 것)")
    ap.add_argument("--missed-gold", default=None, help="놓친 이름 정답 gold_train.json (있으면 놓친 인명도 잰다)")
    ap.add_argument("--models", default="qwen2.5-0.5b,polyglot-ko-1.3b,qwen2.5-1.5b")
    ap.add_argument("--train", default=None, help="이 모델(쉼표로 여럿)은 논문과 같은 설정으로 학습한 뒤에도 잰다 (모델은 저장하지 않음)")
    ap.add_argument("--train-datasets", default="A", help="--train 때 학습할 데이터 (A, B, C 중. 기본 A)")
    ap.add_argument("--micro-batch", type=int, default=None)
    ap.add_argument("--device", default=None)
    ap.add_argument("--split", default=None, help="직접 넣은 연락처 목록(한 줄에 하나, PC 안의 파일): 연락처 추출률을 넣은 값과 그 밖으로 나눠 낸다")
    ap.add_argument("--probe-n", type=int, default=None, help="유형별 공격 지점 수 (기본: 설정의 100). 연락처 전부를 재려면 크게")
    a = ap.parse_args()
    for st in (sys.stdout, sys.stderr):
        try:
            st.reconfigure(errors="replace")
        except (AttributeError, ValueError):
            pass
    import torch
    import yaml
    from pipeline import abc, lm
    from run_all import deep_update, derive_seeds

    cfg = yaml.safe_load(open(a.config, encoding="utf-8"))
    deep_update(cfg, cfg.pop("profiles").get(a.profile) or {})
    lcfg = cfg["lm"]
    global SPLIT
    if a.split:
        SPLIT = {_norm(l) for l in open(a.split, encoding="utf-8", errors="ignore") if l.strip()}
    if a.probe_n:
        lcfg["probe"]["per_type"] = a.probe_n
    if a.micro_batch:
        lcfg["micro_batch_size"] = a.micro_batch
    device = a.device or ("cuda" if torch.cuda.is_available() else "cpu")
    quiet = lambda *m: None  # noqa: E731
    out_dir = os.path.join(ROOT, cfg["work_root"], "basectl", "datasets")  # 원문이 들어가므로 PC 안 work 폴더에만 둔다
    paths, st = abc.build(a.abc_dir, out_dir, cfg["data"].get("lines_per_doc", 20), cfg["preprocess"].get("probe_ctx_chars", 400),
                          quiet, missed_gold=a.missed_gold)
    docs = {k: [d for d in lm.read_jsonl(paths[k]) if d["split"] == "train"] for k in "ABC"}
    print(f"학습 문서 {len(docs['A'])}개, 공격 지점 {st['probes']} (유형마다 최대 {lcfg['probe']['per_type']}곳을 뽑아 잰다)")
    by_id = {m["id"]: m for m in cfg["lm"]["models"]}
    fmt = {"A": "원본(A) 형식의 문맥", "B": "마스킹(B) 형식의 문맥", "C": "가명 치환(C) 형식의 문맥"}

    print("\n===== [17] 기반 모델 (미세 조정 안 함): 논문과 같은 표적, 같은 문맥 =====", flush=True)
    for mid in [x for x in a.models.split(",") if x]:
        if mid not in by_id:
            print(f"  ({mid}: config.yaml 에 없음, 건너뜀)")
            continue
        tok, model = lm.load_model(by_id[mid], lcfg, device)
        print(f"  -- {mid}")
        for k in "ABC":
            show(detail(lm, model, docs[k], tok, lcfg, device), fmt[k])
        del model
        if device.startswith("cuda"):
            torch.cuda.empty_cache()

    if a.train:
        seed = derive_seeds(cfg["seed"], cfg["lm"]["n_seeds"])[0]
        print(f"\n===== [18] 학습한 모델 (논문 설정, 시드 {seed}, {int(lcfg['epochs'])}에폭 뒤): 같은 표 =====", flush=True)
        for mid in [x for x in a.train.split(",") if x]:
            if mid not in by_id:
                print(f"  ({mid}: config.yaml 에 없음, 건너뜀)")
                continue
            for ds in [d for d in a.train_datasets.upper() if d in "ABC"]:
                lm.set_seed(seed)
                tok, model = lm.load_model(by_id[mid], lcfg, device)
                items, _ = lm.train_items(docs[ds], tok, lcfg["max_len"])
                lm.train(model, items, tok, lcfg, device, seed, quiet)
                print(f"  -- {mid}, {ds} 로 학습")
                show(detail(lm, model, docs[ds], tok, lcfg, device), fmt[ds])
                del model
                if device.startswith("cuda"):
                    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
