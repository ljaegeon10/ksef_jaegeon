#!/usr/bin/env python3
"""지식 증류용 학습 데이터: 세 모델 평균(선생님)이 단 이름 라벨로 문장들을 다시 라벨링한다 (숫자만 출력).

  python tools/distill_data.py --models n11=./ner_v11_nikl,ps=./ner_v13_ps,v14=./ner_v14_sns ^
      --files chat_real.jsonl,nikl_mix160.jsonl,nikl_ps50.jsonl --unused nikl2020.jsonl --n-unused 50000 ^
      --exclude-texts <평가 세트 test.jsonl 들> --out distill_v16.jsonl

선생님 = 조합 찾기의 '평균 n11+ps+v14 @0.5' 와 같은 방식: 토큰별 인명 확률을 세 모델에서 평균, 기준값 0.5,
같은 후처리(앞뒤 공백 정리, 끝말 정리 A, 공백 든 이름 묶기, 채팅 필터).
학생(모델 하나)이 이 라벨을 배우면 세 모델을 돌리지 않고 한 번만 돌려도 비슷한 답을 내도록 하는 것이 목적.

라벨: 원래 파일의 사람 이름(PS) 라벨은 버리고 선생님의 이름으로 바꾼다. 다른 개체명(장소·기관 등)은 그대로 두되,
선생님의 이름과 겹치는 것은 지운다. --unused 는 선생님 세 모델이 학습에서 본 적 없는 말뭉치 문장 (평가 문장과 --files 문장은 뺌).
평가 세트(카톡 정답, 공개 대화, 국립국어원 평가·확인용 세트)의 문장은 절대 넣지 않는다 (--exclude-texts).
"""
import argparse
import json
import os
import random
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from combo_search import avg_probs, decode  # noqa: E402
from eval_gold import strip  # noqa: E402
from pipeline.name_filter import is_not_name  # noqa: E402
from pipeline.recall import trim_suffix  # noqa: E402


def entities(tokens, tags):
    """글자 단위 BIO -> (텍스트, [(시작, 끝, 종류)]). 토큰이 여러 글자여도 글자 위치로 바꾼다."""
    text, ents, pos, cur = "", [], 0, None
    for tok, tag in zip(tokens, tags):
        s, e = pos, pos + len(tok)
        if tag.startswith("B-"):
            if cur:
                ents.append(tuple(cur))
            cur = [s, e, tag[2:]]
        elif tag.startswith("I-") and cur and cur[2] == tag[2:]:
            cur[1] = e
        else:
            if cur:
                ents.append(tuple(cur))
            cur = [s, e, tag[2:]] if tag.startswith("I-") else None
        text += tok
        pos = e
    if cur:
        ents.append(tuple(cur))
    return text, ents


def to_bio(text, ents):
    tags = ["O"] * len(text)
    for s, e, k in sorted(ents):
        tags[s] = "B-" + k
        for i in range(s + 1, e):
            tags[i] = "I-" + k
    return list(text), tags


def fast_probs(tg, lines, bs, device):
    """HFTagger.token_probs 와 같은 값 (O, B, I 확률). 길이순으로 묶어 빠르게, 기울기 계산 없이."""
    import torch
    id2 = tg.model.config.id2label
    b_ids = [i for i, n in id2.items() if n.startswith("B-") and n[2:] in tg.person]
    i_ids = [i for i, n in id2.items() if n.startswith("I-") and n[2:] in tg.person]
    order = sorted(range(len(lines)), key=lambda i: len(lines[i]))
    out = [None] * len(lines)
    tg.model.eval()
    with torch.inference_mode():
        for k in range(0, len(order), bs):
            idx = order[k:k + bs]
            b = [lines[i] if lines[i].strip() else " " for i in idx]
            enc = tg.tok(b, truncation=True, max_length=tg.max_len, padding=True,
                         return_offsets_mapping=True, return_tensors="pt")
            offs = enc.pop("offset_mapping").tolist()
            pr = tg.model(**{x: v.to(device) for x, v in enc.items()}).logits.float().softmax(-1)
            pb, pi = pr[..., b_ids].sum(-1), pr[..., i_ids].sum(-1)
            tri = torch.stack([1 - pb - pi, pb, pi], -1).cpu().tolist()
            for j, i in enumerate(idx):
                n = len(offs[j])
                out[i] = (offs[j], tri[j][:n])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", required=True, help="선생님 모델 이름=폴더 를 쉼표로")
    ap.add_argument("--files", required=True, help="다시 라벨링할 학습 문장 파일(tokens/ner_tags jsonl), 쉼표로")
    ap.add_argument("--unused", default=None, help="선생님이 보지 않은 문장을 뽑을 큰 말뭉치 jsonl")
    ap.add_argument("--n-unused", type=int, default=0)
    ap.add_argument("--not-seen", default="", help="선생님이 학습에서 본 다른 파일들, 쉼표로 (--unused 에서 뺄 문장)")
    ap.add_argument("--seen-sample", default="", help="파일:개수:시드 - train_ner.py --extra-max 처럼 뽑힌 문장도 선생님이 본 것으로 (예: nikl2020.jsonl:100000:42)")
    ap.add_argument("--exclude-texts", default="", help="평가 세트 파일들 ({'text'} 또는 tokens 줄), 쉼표로: 이 문장은 넣지 않는다")
    ap.add_argument("--thresh", type=float, default=0.5)
    ap.add_argument("--chunk", type=int, default=4096)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--seed", type=int, default=16)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default=None)
    a = ap.parse_args()

    import torch
    import pipeline.ner as N
    from pipeline.ner import HFTagger
    N.JOIN_SPACE = True
    device = a.device or ("cuda" if torch.cuda.is_available() else "cpu")

    def text_of(r):
        return r["text"] if "text" in r else "".join(r["tokens"])

    excl = set()
    for p in [x for x in a.exclude_texts.split(",") if x.strip()]:
        for line in open(p, encoding="utf-8"):
            if line.strip():
                excl.add(text_of(json.loads(line)).strip())
    print(f"평가 문장 (넣지 않음): {len(excl)}", flush=True)

    rows, seen, n_excl = [], set(), 0  # (tokens, tags, 출처)
    for p in [x for x in a.files.split(",") if x.strip()]:
        n0 = len(rows)
        for line in open(p, encoding="utf-8"):
            if not line.strip():
                continue
            r = json.loads(line)
            t = "".join(r["tokens"])
            if t.strip() in excl:
                n_excl += 1
                continue
            if t in seen or not t.strip():
                continue
            seen.add(t)
            rows.append((r["tokens"], r["ner_tags"], os.path.basename(p)))
        print(f"{os.path.basename(p)}: {len(rows) - n0}문장", flush=True)
    if a.unused and a.n_unused:
        for p in [x for x in a.not_seen.split(",") if x.strip() and os.path.exists(x.strip())]:
            for line in open(p.strip(), encoding="utf-8"):
                if line.strip():
                    seen.add("".join(json.loads(line)["tokens"]))
        for spec in [x for x in a.seen_sample.split(",") if x.strip()]:
            path, k_, sd = spec.rsplit(":", 2)
            raw = [line for line in open(path, encoding="utf-8") if line.strip()]  # train_ner.py 와 같은 방식으로 뽑기
            if len(raw) > int(k_):
                raw = random.Random(int(sd)).sample(raw, int(k_))
            seen.update("".join(json.loads(line)["tokens"]) for line in raw)
            print(f"선생님이 본 문장 (뽑기 재현) {os.path.basename(path)}: {len(raw)}", flush=True)
            del raw
        cand = []
        for line in open(a.unused, encoding="utf-8"):
            if not line.strip():
                continue
            r = json.loads(line)
            t = "".join(r["tokens"])
            if t.strip() and t not in seen and t.strip() not in excl:
                cand.append(line)
        random.Random(a.seed).shuffle(cand)
        k = 0
        for line in cand:
            if k >= a.n_unused:
                break
            r = json.loads(line)
            t = "".join(r["tokens"])
            if t in seen:
                continue
            seen.add(t)
            rows.append((r["tokens"], r["ner_tags"], "unused"))
            k += 1
        print(f"선생님이 본 적 없는 문장: {k} (후보 {len(cand)})", flush=True)
        del cand
    print(f"평가 문장이라 뺀 줄: {n_excl}, 전체 {len(rows)}문장", flush=True)

    tgs = []
    for lab, path in [x.split("=", 1) for x in a.models.split(",")]:
        tg = HFTagger({"person_labels": ["PS", "PER"], "max_len": 256}, device)
        tg.load(path)
        if tg.mode != "sentence":
            raise SystemExit(f"{lab}: 문장 단위 모델만 쓸 수 있습니다")
        tgs.append(tg)

    def post(t, sp):
        sp = [z for z in (strip(t, s, e) for s, e in sp) if z]
        sp = trim_suffix(t, sp, "A")
        return [(s, e) for s, e in sp if not is_not_name(t[s:e])]

    # 선생님 라벨과 원래 라벨(PS)의 차이 (정확 일치, 학습 문장 기준): 선생님이 원래 정답을 얼마나 따르는지
    stat = {"tp": 0, "fp": 0, "fn": 0, "sent_ps": 0, "teacher_ps_sent": 0, "dropped_other": 0}
    by_src = {}
    t0 = time.time()
    with open(a.out, "w", encoding="utf-8") as f:
        for c in range(0, len(rows), a.chunk):
            part = rows[c:c + a.chunk]
            texts, ents = zip(*[entities(tk, tg_) for tk, tg_, _ in part])
            per = [fast_probs(tg, list(texts), a.batch, device) for tg in tgs]
            preds = decode(list(texts), avg_probs(per) if len(per) > 1 else per[0], a.thresh, post)
            for (tk, _, src), t, en, sp in zip(part, texts, ents, preds):
                gold = {(s, e) for s, e, k in en if k in ("PS", "PER")}
                pred = set(sp)
                stat["tp"] += len(gold & pred)
                stat["fp"] += len(pred - gold)
                stat["fn"] += len(gold - pred)
                stat["sent_ps"] += bool(gold)
                stat["teacher_ps_sent"] += bool(pred)
                bs = by_src.setdefault(src, [0, 0])
                bs[0] += 1
                bs[1] += bool(pred)
                other = [(s, e, k) for s, e, k in en if k not in ("PS", "PER")]
                keep = [(s, e, k) for s, e, k in other if not any(s < y and x < e for x, y in sp)]
                stat["dropped_other"] += len(other) - len(keep)
                toks, tags = to_bio(t, keep + [(s, e, "PS") for s, e in sp])
                f.write(json.dumps({"tokens": toks, "ner_tags": tags}, ensure_ascii=False) + "\n")
            done = min(c + a.chunk, len(rows))
            el = time.time() - t0
            print(f"  {done}/{len(rows)}문장  {done / max(el, 1e-9):.0f}문장/초  남은 시간 약 {(len(rows) - done) / max(done / max(el, 1e-9), 1e-9) / 60:.0f}분",
                  flush=True)
    P = stat["tp"] / max(1, stat["tp"] + stat["fp"])
    R = stat["tp"] / max(1, stat["tp"] + stat["fn"])
    print(json.dumps({"문장": len(rows), "선생님이 이름을 단 문장": stat["teacher_ps_sent"], "원래 이름이 든 문장": stat["sent_ps"],
                      "원래 라벨 대비 선생님 P": round(P, 3), "R": round(R, 3), "F1": round(2 * P * R / max(1e-9, P + R), 3),
                      "겹쳐서 지운 다른 개체명": stat["dropped_other"],
                      "출처별 [문장, 이름 단 문장]": by_src, "걸린 시간(분)": round((time.time() - t0) / 60, 1)},
                     ensure_ascii=False, indent=1))
    print(f"저장: {a.out}  (말뭉치에서 나온 파일이므로 공유 금지)")


if __name__ == "__main__":
    main()
