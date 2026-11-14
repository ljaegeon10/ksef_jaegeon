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
ap.add_argument("--max-train", type=int, default=None, help="디버그용: 학습 문장 수 제한")
ap.add_argument("--max-eval", type=int, default=None, help="디버그용: 검증 문장 수 제한")
ap.add_argument("--eval-only", default=None, help="학습 없이 이 모델(경로/허브 id)을 평가")
ap.add_argument("--chat-aug", type=int, default=0, help="학습에 섞을 채팅체 합성 문장 수 (0 이면 KLUE 만)")
ap.add_argument("--chat-eval", type=int, default=1000, help="채팅체 합성 평가 문장 수")
ap.add_argument("--kakao", default=None, help="make_abc.py 출력 폴더 (오리지널/제거): 실제 카톡을 학습·평가에 사용")
ap.add_argument("--kakao-share", type=float, default=0.2, help="학습 데이터 중 카톡 줄 비율 상한")
ap.add_argument("--kakao-neg-ratio", type=float, default=1.0, help="이름 있는 줄 1개당 이름 없는 줄 수")
a = ap.parse_args()

ds = load_dataset("klue/klue", "ner")
if a.max_train:
    ds["train"] = ds["train"].select(range(a.max_train))
if a.max_eval:
    ds["validation"] = ds["validation"].select(range(a.max_eval))
label_list = ds["train"].features["ner_tags"].feature.names
id2label, label2id = dict(enumerate(label_list)), {l: i for i, l in enumerate(label_list)}
O = label2id["O"]
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pipeline import chat_ner  # noqa: E402

feats = ds["train"].features
if a.chat_aug:  # 학습용과 평가용은 다른 시드 (같은 문장이 겹치지 않게)
    aug = Dataset.from_list(chat_ner.make(a.chat_aug, label2id, seed=a.seed), features=feats)
    ds["train"] = concatenate_datasets([ds["train"], aug]).shuffle(seed=a.seed)
ds["chat"] = Dataset.from_list(chat_ner.make(a.chat_eval, label2id, seed=10_000 + a.seed), features=feats)
kakao_info = None
if a.kakao:
    import random
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "tools"))
    from kakao_convert import align
    from make_abc import find_dir, read

    def kakao_rows(split):
        A = read(os.path.join(find_dir(a.kakao, "오리지널"), f"{split}.jsonl"))
        B = read(os.path.join(find_dir(a.kakao, "제거"), f"{split}.jsonl"))
        assert len(A) == len(B), f"{split}: 오리지널 {len(A)}줄, 제거 {len(B)}줄"
        pos, neg = [], []
        for x, y in zip(A, B):
            sp = align(x, y)
            if sp is None or not x.strip():
                continue
            tags = [O] * len(x)
            for s0, e0, lab in sp:
                if lab != "PER":
                    continue
                k = 0
                for c in range(s0, e0):
                    if not x[c].isspace():
                        tags[c] = label2id["B-PS"] if k == 0 else label2id["I-PS"]
                        k += 1
            (pos if any(t != O for t in tags) else neg).append({"sentence": x, "tokens": list(x), "ner_tags": tags})
        return pos, neg

    rng = random.Random(a.seed)
    pos, neg = kakao_rows("train")
    rng.shuffle(pos), rng.shuffle(neg)
    cap = int(len(ds["train"]) * a.kakao_share / max(1e-9, 1 - a.kakao_share))  # 일반 문장 대비 카톡 줄 상한
    n_pos = min(len(pos), int(cap / (1 + a.kakao_neg_ratio)) or 1)
    n_neg = min(len(neg), int(n_pos * a.kakao_neg_ratio), max(0, cap - n_pos))
    if not a.eval_only:
        add = Dataset.from_list(pos[:n_pos] + neg[:n_neg], features=feats)
        general = len(ds["train"])
        ds["train"] = concatenate_datasets([ds["train"], add]).shuffle(seed=a.seed)
        print(f"[카톡] 학습에 추가: 이름 있는 줄 {n_pos}/{len(pos)}, 이름 없는 줄 {n_neg}/{len(neg)} "
              f"-> 전체 {len(ds['train'])}줄 중 카톡 {100 * (n_pos + n_neg) / len(ds['train']):.1f}% (일반·합성 {general}줄)")
    tp, tn = kakao_rows("test")
    ds["kakao_test"] = Dataset.from_list(tp + tn, features=feats)
    kakao_info = {"train_name_lines": n_pos, "train_other_lines": n_neg, "available_name_lines": len(pos),
                  "share": a.kakao_share, "test_lines": len(tp) + len(tn), "test_name_lines": len(tp)}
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
bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
# transformers 5.x 는 warmup_ratio 대신 warmup_steps 에 비율(<1)을 받는다
_warm = ({"warmup_ratio": a.warmup} if "warmup_ratio" in TrainingArguments.__dataclass_fields__
         else {"warmup_steps": a.warmup})
args = TrainingArguments(
    output_dir=a.output, learning_rate=a.lr, per_device_train_batch_size=a.batch, per_device_eval_batch_size=32,
    gradient_accumulation_steps=a.grad_accum, num_train_epochs=a.epochs, weight_decay=0.01, **_warm,
    lr_scheduler_type="linear", logging_steps=100, eval_strategy="epoch", save_strategy="epoch", save_total_limit=2,
    bf16=bf16, fp16=torch.cuda.is_available() and not bf16, load_best_model_at_end=True,
    metric_for_best_model="ps_f1", greater_is_better=True, report_to="none", seed=a.seed)
model = AutoModelForTokenClassification.from_pretrained(
    src, **({} if a.eval_only else {"num_labels": len(label_list), "id2label": id2label, "label2id": label2id}))
assert [model.config.id2label[i] for i in range(len(label_list))] == label_list, "모델 라벨 순서가 KLUE 와 다름"
trainer = Trainer(model=model, args=args, train_dataset=tokenized["train"], eval_dataset=tokenized["validation"],
                  data_collator=DataCollatorForTokenClassification(tok), compute_metrics=compute_metrics,
                  callbacks=[EarlyStoppingCallback(early_stopping_patience=a.patience)])
if not a.eval_only:
    print(f"학습 시작: {a.model} mode={a.mode} epochs={a.epochs} lr={a.lr} batch={a.batch}x{a.grad_accum} bf16={bf16}")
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
m = {"model": src, "mode": a.mode, "chat_aug": a.chat_aug, "kakao": kakao_info, "split": "klue validation", "n_sentences": len(ds["validation"]),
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
print("PS bias 를 더했을 때 (검증셋으로 고른 값이라 낙관적인 추정임):")
for s in sweep:
    print(f"  bias {s['ps_bias']:>3}: P {s['precision']:.4f}  R {s['recall']:.4f}  F1 {s['f1']:.4f}")
print(f"저장: {out}/ner_metrics.json")
