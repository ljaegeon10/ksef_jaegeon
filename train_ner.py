#!/usr/bin/env python3
"""KLUE-NER 로 인명 탐지 모델 파인튜닝 -> ./finetuned_ner (run_all.py 의 ner.pretrained_dir 기본값).

  pip install transformers torch datasets accelerate
  python train_ner.py                                   # klue/roberta-base, 글자 단위 입력 (기존 방식)
  python train_ner.py --model klue/roberta-large --mode sentence --epochs 10 --grad-accum 2
  python train_ner.py --eval-only LA2CA/detact_ner      # 기존 모델 평가만
  python train_ner.py --model klue/roberta-large --mode sentence --chat-aug 6000   # 채팅체 적응 (권장)

--mode
  char      각 글자를 하나의 word 로 넣는다 (기존 방식, KLUE 토큰이 글자 단위라 바로 맞음)
  sentence  문장을 통째로 토크나이즈하고 offset 으로 글자 라벨을 맞춘다 (사전학습 때와 같은 입력)
평가는 두 모드 모두 '공백을 뺀 글자 단위' BIO 로 바꿔 같은 기준(seqeval 기본 규칙)으로 계산하므로 서로 비교 가능하다.
최적 체크포인트는 인명(PS) F1 기준으로 고른다. 학습 후 PS 로짓에 bias 를 더해 recall-precision 변화를 함께 기록한다.
--chat-aug N: 채팅체 합성 문장 N 개(가상 이름 + 이름 아닌 채팅 표현)를 학습 데이터에 섞는다 (pipeline/chat_ner.py).
  별도 시드로 만든 채팅체 평가 문장(--chat-eval 개)으로 채팅 PS 정밀도·재현율도 따로 기록한다.
  체크포인트는 그대로 KLUE 검증 PS F1 로 고른다 (예전 모델과 같은 기준으로 비교 가능).
--kakao <make_abc 출력 폴더>: 검수한 이름 사전으로 만든 카톡 데이터(오리지널 + 제거)를 정답 라벨로 써서 실제 채팅도 학습한다.
  제거 데이터의 [NAME] 자리 = 사람 이름(PS). train 줄만 학습에 쓰고, test 줄은 학습에 넣지 않고 실제 카톡 평가(kakao_test)로 쓴다.
  --kakao-share: 전체 학습 데이터 중 카톡 줄의 비율 상한 (기본 0.2 = 일반 문장 80%). 이름 있는 줄을 먼저 넣고,
  이름 없는 줄을 --kakao-neg-ratio 배만큼 섞는다. 라벨은 '사전 + NER' 결과라 완전한 정답은 아니다(놓친 이름은 O 로 남음).
  --kakao-names <names.json>: 라벨을 사람이 검수한 이름 사전으로만 만든다 (권장, 노이즈 없는 라벨).
    사전의 '이름' 위치 = 이름, '아님' 이 들어 있는 줄 = 어려운 오답 예시(우선 사용),
    '애매' 가 있거나 사전에 없는 NER 판단이 섞인 줄은 학습에서 뺀다.
  --gold <gold.json>: tools/gold_label.py 로 사람이 단 정답으로 dev / test 점수를 따로 기록한다.
  이 모델은 실제 이름을 학습하므로 PC 밖으로 내보내지 말 것.
결과: <output>/ner_metrics.json, <output>/ksef_ner.json (run_all.py 가 읽는 입력 방식 정보)
"""
import argparse
import json
import os
import sys

import numpy as np
import torch
from datasets import Dataset, concatenate_datasets, load_dataset
from transformers import (AutoModelForTokenClassification, AutoTokenizer, DataCollatorForTokenClassification,
                          EarlyStoppingCallback, Trainer, TrainingArguments)

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="klue/roberta-base")
ap.add_argument("--output", default="./finetuned_ner")
ap.add_argument("--mode", choices=["char", "sentence"], default="char")
ap.add_argument("--epochs", type=float, default=5)
ap.add_argument("--lr", type=float, default=3e-5)
ap.add_argument("--batch", type=int, default=16)
ap.add_argument("--grad-accum", type=int, default=1)
ap.add_argument("--warmup", type=float, default=0.1)
ap.add_argument("--patience", type=int, default=2)
ap.add_argument("--seed", type=int, default=42)
ap.add_argument("--max-len", type=int, default=256)
ap.add_argument("--precision", default="auto", choices=["auto", "bf16", "fp16", "fp32"],
                help="계산 정밀도. auto = 그래픽카드에 맞춰 고름: 세대 8 이상(RTX 30·40·50, A100) bf16, "
                     "세대 7(V100, RTX 20) fp16, 그보다 오래된 것(P40, P100, GTX 10) fp32 (P40 은 fp16 이 매우 느림)")
ap.add_argument("--max-train", type=int, default=None, help="디버그용: 학습 문장 수 제한")
ap.add_argument("--max-eval", type=int, default=None, help="디버그용: 검증 문장 수 제한")
ap.add_argument("--eval-only", default=None, help="학습 없이 이 모델(경로/허브 id)을 평가")
ap.add_argument("--chat-aug", type=int, default=0, help="학습에 섞을 채팅체 합성 문장 수 (0 이면 KLUE 만)")
ap.add_argument("--contrast", type=int, default=0,
                help="'이름이 아닌 말' 대조 합성 문장 수 (pipeline/contrast_ner.py: 이름 겸용 단어의 대조 쌍, 지명, 브랜드)")
ap.add_argument("--extra-ner", default=None,
                help="외부 개체명 말뭉치 jsonl, 쉼표로 여러 개 (tools/ner_import.py 출력). 이름의 여집합 예시를 늘린다")
ap.add_argument("--extra-max", type=int, default=0, help="--extra-ner 파일마다 쓸 최대 문장 수 (0 = 전부)")
ap.add_argument("--chat-eval", type=int, default=1000, help="채팅체 합성 평가 문장 수")
ap.add_argument("--kakao", default=None, help="make_abc.py 출력 폴더 (오리지널/제거), 쉼표로 여러 개: 대화 데이터를 학습에 사용 "
                                          "(train 줄만 학습, 첫 폴더의 test 줄로 평가)")
ap.add_argument("--kakao-share", type=float, default=0.2, help="학습 데이터 중 카톡 줄 비율 상한")
ap.add_argument("--kakao-neg-ratio", type=float, default=1.0, help="이름 있는 줄 1개당 이름 없는 줄 수")
ap.add_argument("--kakao-names", default=None, help="검수한 이름 사전 names.json, --kakao 폴더마다 쉼표로: 사전만으로 라벨을 만든다")
ap.add_argument("--gold", default=None, help="사람이 단 카톡 정답 gold.json (tools/gold_label.py): dev/test 점수 기록")
ap.add_argument("--extra-labels", default=None,
                help="KLUE 6종에 더할 개체 종류, 쉼표로 (예: PC,PP = 가상 인물, 반려동물). --extra-ner 파일의 B-PC/I-PP 같은 표지를 그대로 배운다. "
                     "쓸 때 어떤 종류까지 '이름'으로 볼지 고를 수 있다 (모델 하나로 기준을 바꿈)")
a = ap.parse_args()

ds = load_dataset("klue/klue", "ner")
if a.max_train:
    ds["train"] = ds["train"].select(range(a.max_train))
if a.max_eval:
    ds["validation"] = ds["validation"].select(range(a.max_eval))
label_list = list(ds["train"].features["ner_tags"].feature.names)
if a.extra_labels:  # KLUE 라벨 뒤에 붙인다 (앞 번호는 그대로이므로 KLUE 문장의 표지는 바뀌지 않는다)
    from datasets import ClassLabel, Sequence
    label_list += [p + "-" + k.strip() for k in a.extra_labels.split(",") if k.strip() for p in ("B", "I")]
    _f = ds["train"].features.copy()
    _f["ner_tags"] = Sequence(ClassLabel(names=label_list))
    for _k in list(ds):
        ds[_k] = ds[_k].cast(_f)
    print(f"더한 개체 종류: {a.extra_labels} -> 라벨 {len(label_list)}개")
id2label, label2id = dict(enumerate(label_list)), {l: i for i, l in enumerate(label_list)}
O = label2id["O"]
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pipeline import chat_ner  # noqa: E402

feats = ds["train"].features
if a.chat_aug:  # 학습용과 평가용은 다른 시드 (같은 문장이 겹치지 않게)
    aug = Dataset.from_list(chat_ner.make(a.chat_aug, label2id, seed=a.seed), features=feats)
    ds["train"] = concatenate_datasets([ds["train"], aug]).shuffle(seed=a.seed)
if a.contrast:
    from pipeline import contrast_ner  # noqa: E402
    con = Dataset.from_list(contrast_ner.make_contrast(a.contrast, label2id, seed=a.seed), features=feats)
    ds["train"] = concatenate_datasets([ds["train"], con]).shuffle(seed=a.seed)
    print(f"대조 합성 문장 {a.contrast}개 추가")
extra_info = {}
for path in [x.strip() for x in (a.extra_ner or "").split(",") if x.strip()]:
    # 줄(문자열)을 먼저 뽑고 뽑힌 줄만 푼다: 66만 문장 말뭉치를 통째로 풀면 메모리를 수 GB 쓴다.
    # 같은 길이의 목록에서 같은 시드로 뽑으므로, 전부 풀고 뽑던 예전 방식과 같은 문장이 뽑힌다.
    raw = [line for line in open(path, encoding="utf-8") if line.strip()]
    n_all = len(raw)
    if a.extra_max and len(raw) > a.extra_max:
        import random as _r
        raw = _r.Random(a.seed).sample(raw, a.extra_max)
    rows = []
    for line in raw:
        r = json.loads(line)
        rows.append({"sentence": "".join(r["tokens"]), "tokens": r["tokens"],
                     "ner_tags": [label2id.get(t, O) for t in r["ner_tags"]]})
    del raw
    ds["train"] = concatenate_datasets([ds["train"], Dataset.from_list(rows, features=feats)]).shuffle(seed=a.seed)
    extra_info[os.path.basename(path)] = len(rows)
    print(f"외부 개체명 말뭉치 {os.path.basename(path)}: {n_all}문장 중 {len(rows)}문장 추가 "
          f"(이 중 사람 이름이 든 문장 {sum(label2id['B-PS'] in r['ner_tags'] for r in rows)})")
ds["chat"] = Dataset.from_list(chat_ner.make(a.chat_eval, label2id, seed=10_000 + a.seed), features=feats)
kakao_info = None
KAKAO_DIRS = [x.strip() for x in (a.kakao or "").split(",") if x.strip()]
if KAKAO_DIRS:
    import random
    import re
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "tools"))
    from kakao_convert import align
    from make_abc import find_dir, read
    from pipeline.pii import load_names, regex_spans
    name_files = [x.strip() for x in (a.kakao_names or "").split(",")] if a.kakao_names else []
    if name_files and len(name_files) != len(KAKAO_DIRS):
        ap.error("--kakao-names 는 --kakao 폴더 수와 같은 개수로 (쉼표로) 주세요")
    kakao_skipped = {"ambiguous": 0, "unreviewed": 0}
    rng = random.Random(a.seed)

    def kakao_rows(d, split, names_path=None):
        """한 데이터 폴더(make_abc 출력)의 줄 -> (이름 있는 줄, 어려운 오답 줄 + 나머지 이름 없는 줄)."""
        nd = load_names(names_path) if names_path else None
        if nd:
            exact = sorted((n for n in nd["names"] if len(n) >= 2), key=len, reverse=True)
            name_rx = re.compile("|".join(map(re.escape, exact))) if exact else None
            amb = nd["ambiguous"] | {n for n in nd["names"] if len(n) < 2}
            not_rx = (re.compile("|".join(map(re.escape, sorted(nd["not_names"], key=len, reverse=True))))
                      if nd["not_names"] else None)
        A = read(os.path.join(find_dir(d, "오리지널"), f"{split}.jsonl"))
        B = read(os.path.join(find_dir(d, "제거"), f"{split}.jsonl"))
        assert len(A) == len(B), f"{d} {split}: 오리지널 {len(A)}줄, 제거 {len(B)}줄"
        pos, neg, hard = [], [], []
        for x, y in zip(A, B):
            sp = align(x, y)
            if sp is None or not x.strip():
                continue
            if nd:  # 사전 라벨: 사전 이름 위치. 애매한 단어나 검수 안 된 NER 판단이 섞인 줄은 뺀다
                if any(m in x for m in amb):
                    kakao_skipped["ambiguous"] += 1
                    continue
                pii = regex_spans(x)
                hits = [(m.start(), m.end(), "PER") for m in name_rx.finditer(x)
                        if not any(m.start() < e and s < m.end() for s, e, _ in pii)] if name_rx else []
                if any(lab == "PER" and x[s0:e0].strip() not in nd["not_names"]  # '아님'으로 확인된 것은 검수된 오답
                       and not any(s0 < e and s < e0 for s, e, _ in hits) for s0, e0, lab in sp):
                    kakao_skipped["unreviewed"] += 1
                    continue
                sp = hits
            tags = [O] * len(x)
            for s0, e0, lab in sp:
                if lab != "PER":
                    continue
                k = 0
                for c in range(s0, e0):
                    if not x[c].isspace():
                        tags[c] = label2id["B-PS"] if k == 0 else label2id["I-PS"]
                        k += 1
            row = {"sentence": x, "tokens": list(x), "ner_tags": tags}
            if any(t != O for t in tags):
                pos.append(row)
            elif nd and not_rx and not_rx.search(x):
                hard.append(row)  # '아님'(감탄사·일반 단어)이 들어 있는 줄: 오탐을 줄이는 어려운 오답 예시
            else:
                neg.append(row)
        return pos, hard, neg

    pos, hard, neg, per_source = [], [], [], {}
    for k, d in enumerate(KAKAO_DIRS):
        p_, h_, n_ = kakao_rows(d, "train", name_files[k] if name_files else None)
        per_source[os.path.basename(d.rstrip("/\\"))] = {"name_lines": len(p_), "hard_negative_lines": len(h_), "other_lines": len(n_)}
        pos, hard, neg = pos + p_, hard + h_, neg + n_
    rng.shuffle(pos), rng.shuffle(hard), rng.shuffle(neg)
    neg = hard + neg  # 어려운 오답부터
    cap = int(len(ds["train"]) * a.kakao_share / max(1e-9, 1 - a.kakao_share))  # 일반 문장 대비 카톡 줄 상한
    n_pos = min(len(pos), int(cap / (1 + a.kakao_neg_ratio)) or 1)
    n_neg = min(len(neg), int(n_pos * a.kakao_neg_ratio), max(0, cap - n_pos))
    if not a.eval_only:
        add = Dataset.from_list(pos[:n_pos] + neg[:n_neg], features=feats)
        general = len(ds["train"])
        ds["train"] = concatenate_datasets([ds["train"], add]).shuffle(seed=a.seed)
        print(f"[카톡] 학습에 추가: 이름 있는 줄 {n_pos}/{len(pos)}, 이름 없는 줄 {n_neg}/{len(neg)} (그중 어려운 오답 {min(n_neg, len(hard))}) "
              f"-> 전체 {len(ds['train'])}줄 중 대화 {100 * (n_pos + n_neg) / len(ds['train']):.1f}% (일반·합성 {general}줄)")
        print(f"[카톡] 데이터별: {per_source}")
    tp, th, tn = kakao_rows(KAKAO_DIRS[0], "test")
    ds["kakao_test"] = Dataset.from_list(tp + th + tn, features=feats)
    kakao_info = {"labels": "names_dict" if name_files else "removed_data", "skipped_lines": kakao_skipped if name_files else None,
                  "sources": per_source, "train_name_lines": n_pos, "train_other_lines": n_neg, "available_name_lines": len(pos),
                  "share": a.kakao_share, "neg_ratio": a.kakao_neg_ratio, "test_lines": len(tp) + len(th) + len(tn),
                  "test_name_lines": len(tp)}
gold_info = None
if a.gold:
    import hashlib
    if not a.kakao:
        ap.error("--gold 는 --kakao (정답을 만들 때 쓴 정리본의 make_abc 출력) 와 함께 쓰세요")
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "tools"))
    from make_abc import find_dir, read
    T = read(os.path.join(find_dir(KAKAO_DIRS[0], "오리지널"), "test.jsonl"))
    gold_info = {}
    for part in ("dev", "test"):
        rows = []
        for r in json.load(open(a.gold, encoding="utf-8"))["lines"]:
            if not r["done"] or r["split"] != part:
                continue
            x = T[r["i"]]
            assert hashlib.sha1(x.encode("utf-8")).hexdigest()[:10] == r["h"], "정답 줄이 --kakao 의 test 와 다릅니다"
            tags = [O] * len(x)
            for s0, e0 in r["spans"]:
                for k, c in enumerate(range(s0, e0)):
                    tags[c] = label2id["B-PS"] if k == 0 else label2id["I-PS"]
            rows.append({"sentence": x, "tokens": list(x), "ner_tags": tags})
        ds["gold_" + part] = Dataset.from_list(rows, features=feats)
        gold_info[part] = {"lines": len(rows)}
src = a.eval_only or a.model
tok = AutoTokenizer.from_pretrained(src)


# ------------------------------------------------------------------ 입력 만들기
def encode(examples):
    if a.mode == "char":
        enc = tok(examples["tokens"], truncation=True, max_length=a.max_len, is_split_into_words=True)
        labels = []
        for i, tags in enumerate(examples["ner_tags"]):
            prev, ids = None, []
            for w in enc.word_ids(batch_index=i):
                ids.append(-100 if w is None or w == prev else tags[w])  # 첫 서브워드만
                prev = w
            labels.append(ids)
    else:
        texts = ["".join(t) for t in examples["tokens"]]
        enc = tok(texts, truncation=True, max_length=a.max_len, return_offsets_mapping=True)
        labels = []
        for i, tags in enumerate(examples["ner_tags"]):
            ids = []
            for s, e in enc["offset_mapping"][i]:
                if s == e:
                    ids.append(-100)
                    continue
                while s < e and texts[i][s].isspace():  # 토큰 앞 공백 건너뛰기
                    s += 1
                ids.append(tags[s] if s < e else -100)  # 토큰 첫 글자의 라벨
            labels.append(ids)
        enc.pop("offset_mapping")
    enc["labels"] = labels
    return enc


tokenized = ds.map(encode, batched=True, remove_columns=ds["train"].column_names)


# ------------------------------------------------------------------ 글자 단위 평가 (seqeval 기본 규칙 이식)
def _start(prev_tag, tag, prev_type, typ):
    return tag == "B" or (tag == "I" and (prev_tag == "O" or prev_type != typ))


def _end(prev_tag, tag, prev_type, typ):
    return prev_tag in ("B", "I") and (tag in ("B", "O") or prev_type != typ)


def entities(seq):
    out, start, ptag, ptype = [], None, "O", ""
    for i, lab in enumerate(list(seq) + ["O"]):
        tag, typ = (lab.split("-", 1) + [""])[:2] if lab != "O" else ("O", "")
        if _end(ptag, tag, ptype, typ):
            out.append((ptype, start, i - 1))
        if _start(ptag, tag, ptype, typ):
            start = i
        ptag, ptype = tag, typ
    return out


def scores(golds, preds):
    tp, np_, ng = {}, {}, {}
    for g, p in zip(golds, preds):
        ge, pe = set(entities(g)), set(entities(p))
        for t, *_ in ge:
            ng[t] = ng.get(t, 0) + 1
        for t, *_ in pe:
            np_[t] = np_.get(t, 0) + 1
        for t, *_ in ge & pe:
            tp[t] = tp.get(t, 0) + 1

    def prf(t_, p_, g_):
        pr, rc = (t_ / p_ if p_ else 0.0), (t_ / g_ if g_ else 0.0)
        return pr, rc, (2 * pr * rc / (pr + rc) if pr + rc else 0.0)

    res = {}
    for t in sorted(set(ng) | set(np_)):
        pr, rc, f = prf(tp.get(t, 0), np_.get(t, 0), ng.get(t, 0))
        res[t] = {"precision": pr, "recall": rc, "f1": f, "support": ng.get(t, 0)}
    pr, rc, f = prf(sum(tp.values()), sum(np_.values()), sum(ng.values()))
    res["overall"] = {"precision": pr, "recall": rc, "f1": f}
    return res


def char_sequences(pred_ids, split):
    """토큰 예측 -> (정답, 예측) 글자 라벨 시퀀스. 공백 글자는 양쪽에서 제외."""
    golds, preds = [], []
    for i, ex in enumerate(ds[split]):
        toks, tags = ex["tokens"], ex["ner_tags"]
        keep = [j for j, c in enumerate(toks) if not c.isspace()]
        char_pred = [O] * len(toks)
        if a.mode == "char":
            enc = tok(toks, truncation=True, max_length=a.max_len, is_split_into_words=True)
            prev = None
            for k, w in enumerate(enc.word_ids()):
                if w is not None and w != prev:
                    char_pred[w] = int(pred_ids[i][k])
                prev = w
        else:
            text = "".join(toks)
            enc = tok(text, truncation=True, max_length=a.max_len, return_offsets_mapping=True)
            for k, (s, e) in enumerate(enc["offset_mapping"]):
                if s == e:
                    continue
                lab = label_list[int(pred_ids[i][k])]
                first = True
                for c in range(s, e):
                    if text[c].isspace():
                        continue
                    if lab == "O":
                        char_pred[c] = O
                    else:  # 토큰 첫 글자는 예측 그대로, 나머지 글자는 같은 유형의 I-
                        char_pred[c] = label2id[lab] if first else label2id["I-" + lab.split("-", 1)[1]]
                    first = False
        golds.append([label_list[tags[j]] for j in keep])
        preds.append([label_list[char_pred[j]] for j in keep])
    return golds, preds


def evaluate_logits(logits, split, ps_bias=0.0):
    lg = logits.copy()
    if ps_bias:
        lg[..., [label2id["B-PS"], label2id["I-PS"]]] += ps_bias
    return scores(*char_sequences(lg.argmax(-1), split))


def compute_metrics(p):  # 학습 중 체크포인트 선택용 (토큰 단위, 빠름)
    logits, labels = p
    logits = logits[0] if isinstance(logits, tuple) else logits
    pred = logits.argmax(-1)
    g = [[label_list[l] for l in lab if l != -100] for lab in labels]
    q = [[label_list[x] for x, l in zip(pr, lab) if l != -100] for pr, lab in zip(pred, labels)]
    r = scores(g, q)
    return {"f1": r["overall"]["f1"], "ps_f1": r.get("PS", {}).get("f1", 0.0),
            "ps_recall": r.get("PS", {}).get("recall", 0.0)}


# ------------------------------------------------------------------ 학습 / 평가
def pick_precision(want):
    """-> 'bf16' / 'fp16' / 'fp32'. torch.cuda.is_bf16_supported() 는 V100 처럼 bf16 을 흉내만 내는 카드에도 True 를
    돌려줄 수 있어서, 그래픽카드 세대(compute capability)로 직접 고른다."""
    if not torch.cuda.is_available():
        return "fp32"
    names = {torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())}
    if len(names) > 1:  # Trainer 는 보이는 카드를 모두 묶어 쓴다: 느린 카드에 맞춰지고 정밀도도 섞인다
        raise SystemExit(f"서로 다른 그래픽카드가 함께 보입니다: {sorted(names)}. 카드 하나만 보이게 실행하세요 "
                         f"(리눅스: CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=<nvidia-smi 번호> python train_ner.py ...)")
    major = torch.cuda.get_device_capability(0)[0]
    if want != "auto":
        if want == "bf16" and major < 8:
            raise SystemExit("이 그래픽카드는 bf16 을 지원하지 않습니다 (세대 8 이상 필요). --precision fp16 또는 fp32 를 쓰세요")
        return want
    return "bf16" if major >= 8 else "fp16" if major == 7 else "fp32"


precision = pick_precision(a.precision)
bf16 = precision == "bf16"
# transformers 5.x 는 warmup_ratio 대신 warmup_steps 에 비율(<1)을 받는다
_warm = ({"warmup_ratio": a.warmup} if "warmup_ratio" in TrainingArguments.__dataclass_fields__
         else {"warmup_steps": a.warmup})
args = TrainingArguments(
    output_dir=a.output, learning_rate=a.lr, per_device_train_batch_size=a.batch, per_device_eval_batch_size=32,
    gradient_accumulation_steps=a.grad_accum, num_train_epochs=a.epochs, weight_decay=0.01, **_warm,
    lr_scheduler_type="linear", logging_steps=100, eval_strategy="epoch", save_strategy="epoch", save_total_limit=2,
    bf16=bf16, fp16=precision == "fp16", load_best_model_at_end=True,
    metric_for_best_model="ps_f1", greater_is_better=True, report_to="none", seed=a.seed)
model = AutoModelForTokenClassification.from_pretrained(
    src, **({} if a.eval_only else {"num_labels": len(label_list), "id2label": id2label, "label2id": label2id}))
assert [model.config.id2label[i] for i in range(len(label_list))] == label_list, "모델 라벨 순서가 KLUE 와 다름"
trainer = Trainer(model=model, args=args, train_dataset=tokenized["train"], eval_dataset=tokenized["validation"],
                  data_collator=DataCollatorForTokenClassification(tok), compute_metrics=compute_metrics,
                  callbacks=[EarlyStoppingCallback(early_stopping_patience=a.patience)])
if not a.eval_only:
    print(f"학습 시작: {a.model} mode={a.mode} epochs={a.epochs} lr={a.lr} batch={a.batch}x{a.grad_accum} 정밀도={precision}" + (f" 카드={torch.cuda.get_device_name(0)}" if torch.cuda.is_available() else ""))
    trainer.train()
    trainer.save_model(a.output)
    tok.save_pretrained(a.output)

logits = trainer.predict(tokenized["validation"]).predictions
logits = logits[0] if isinstance(logits, tuple) else logits
base = evaluate_logits(logits, "validation")
sweep = []
for b in (0.0, 0.5, 1.0, 1.5, 2.0, 3.0):
    ps = evaluate_logits(logits, "validation", b).get("PS", {})
    sweep.append({"ps_bias": b, **{k: round(ps.get(k, 0.0), 4) for k in ("precision", "recall", "f1")}})

ps = base.get("PS", {})
cl = trainer.predict(tokenized["chat"]).predictions
chat = evaluate_logits(cl[0] if isinstance(cl, tuple) else cl, "chat").get("PS", {})
if a.kakao:
    kl = trainer.predict(tokenized["kakao_test"]).predictions
    kk = evaluate_logits(kl[0] if isinstance(kl, tuple) else kl, "kakao_test").get("PS", {})
    kakao_info.update({"PS_precision": kk.get("precision", 0.0), "PS_recall": kk.get("recall", 0.0), "PS_f1": kk.get("f1", 0.0),
                       "PS_support": kk.get("support", 0)})
if gold_info:
    for part in ("dev", "test"):
        if gold_info[part]["lines"]:
            gl = trainer.predict(tokenized["gold_" + part]).predictions
            gg = evaluate_logits(gl[0] if isinstance(gl, tuple) else gl, "gold_" + part).get("PS", {})
            gold_info[part].update({"PS_precision": gg.get("precision", 0.0), "PS_recall": gg.get("recall", 0.0),
                                    "PS_f1": gg.get("f1", 0.0), "PS_support": gg.get("support", 0)})
m = {"model": src, "mode": a.mode, "compute_dtype": precision, "chat_aug": a.chat_aug, "contrast": a.contrast, "extra_ner": extra_info, "kakao": kakao_info, "gold": gold_info, "split": "klue validation", "n_sentences": len(ds["validation"]),
     "f1": base["overall"]["f1"], "precision": base["overall"]["precision"], "recall": base["overall"]["recall"],
     "PS_f1": ps.get("f1"), "PS_precision": ps.get("precision"), "PS_recall": ps.get("recall"),
     "PS_support": ps.get("support"), "per_type": base, "ps_bias_sweep": sweep,
     "chat_synthetic": {"n_sentences": len(ds["chat"]), "PS_precision": chat.get("precision", 0.0),
                        "PS_recall": chat.get("recall", 0.0), "PS_f1": chat.get("f1", 0.0)}}
out = a.output if not a.eval_only else os.path.join(a.output, "eval_" + src.replace("/", "_"))
os.makedirs(out, exist_ok=True)
json.dump(m, open(os.path.join(out, "ner_metrics.json"), "w"), indent=1, ensure_ascii=False)
json.dump({"input_mode": a.mode}, open(os.path.join(out, "ksef_ner.json"), "w"))

print(f"\n[글자 단위, KLUE 검증 {len(ds['validation'])}문장] 전체 F1 {m['f1']:.4f} | "
      f"PS P {m['PS_precision']:.4f} R {m['PS_recall']:.4f} F1 {m['PS_f1']:.4f} (정답 {m['PS_support']}개)")
c = m["chat_synthetic"]
print(f"[채팅체 합성 {c['n_sentences']}문장] PS P {c['PS_precision']:.4f} R {c['PS_recall']:.4f} F1 {c['PS_f1']:.4f} "
      "(학습에 섞은 생성기와 같은 방식이라 낙관적인 값)")
if kakao_info:
    print(f"[실제 카톡 test {kakao_info['test_lines']}줄, 학습에 안 쓴 줄] PS P {kakao_info['PS_precision']:.4f} "
          f"R {kakao_info['PS_recall']:.4f} F1 {kakao_info['PS_f1']:.4f} (정답 {kakao_info['PS_support']}개, 라벨 = 검수 사전 + NER)")
for part, v in (gold_info or {}).items():
    if v["lines"]:
        print(f"[사람 정답 카톡 {part} {v['lines']}줄] PS P {v['PS_precision']:.4f} R {v['PS_recall']:.4f} F1 {v['PS_f1']:.4f} "
              f"(정답 {v['PS_support']}개)" + ("  <- 설정 고를 때는 보지 말 것" if part == "test" else ""))
print("PS bias 를 더했을 때 (검증셋으로 고른 값이라 낙관적인 추정임):")
for s in sweep:
    print(f"  bias {s['ps_bias']:>3}: P {s['precision']:.4f}  R {s['recall']:.4f}  F1 {s['f1']:.4f}")
print(f"저장: {out}/ner_metrics.json")
