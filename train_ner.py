#!/usr/bin/env python3
"""KLUE-NER 로 klue/roberta-base 파인튜닝 -> ./finetuned_ner (run_all.py 의 ner.pretrained_dir 기본값).

  pip install transformers torch datasets evaluate seqeval accelerate
  python train_ner.py

학습이 끝나면 검증 성능(전체 개체명 F1, 인명 PS 의 P/R/F1)을 finetuned_ner/ner_metrics.json 에 저장한다.
이 값이 논문 '마스킹(NER) 모델의 F1' 로 보고되는 실제 측정값이다.
"""
import json
import os

import evaluate
import numpy as np
import torch
from datasets import load_dataset
from transformers import (AutoModelForTokenClassification, AutoTokenizer, DataCollatorForTokenClassification,
                          EarlyStoppingCallback, Trainer, TrainingArguments)

model_name = "klue/roberta-base"
output_dir = "./finetuned_ner"

tokenizer = AutoTokenizer.from_pretrained(model_name)
dataset = load_dataset("klue/klue", "ner")
print("학습 데이터 수:", len(dataset["train"]), "검증 데이터 수:", len(dataset["validation"]))

label_list = dataset["train"].features["ner_tags"].feature.names
id2label = dict(enumerate(label_list))
label2id = {l: i for i, l in id2label.items()}
print("라벨:", label_list)


def tokenize_and_align_labels(examples):
    tokenized = tokenizer(examples["tokens"], truncation=True, max_length=256, is_split_into_words=True)
    aligned = []
    for i, labels in enumerate(examples["ner_tags"]):
        prev, ids = None, []
        for w in tokenized.word_ids(batch_index=i):
            ids.append(-100 if w is None or w == prev else labels[w])  # 첫 서브워드에만 라벨
            prev = w
        aligned.append(ids)
    tokenized["labels"] = aligned
    return tokenized


tokenized_dataset = dataset.map(tokenize_and_align_labels, batched=True, remove_columns=dataset["train"].column_names)
model = AutoModelForTokenClassification.from_pretrained(model_name, num_labels=len(label_list),
                                                        id2label=id2label, label2id=label2id)
metric = evaluate.load("seqeval")


def seqeval_results(eval_pred):
    logits, labels = eval_pred
    if isinstance(logits, tuple):
        logits = logits[0]
    pred = np.argmax(logits, axis=-1)
    preds = [[label_list[p] for p, l in zip(pr, lb) if l != -100] for pr, lb in zip(pred, labels)]
    refs = [[label_list[l] for p, l in zip(pr, lb) if l != -100] for pr, lb in zip(pred, labels)]
    return metric.compute(predictions=preds, references=refs)


def compute_metrics(eval_pred):
    r = seqeval_results(eval_pred)
    return {"precision": r["overall_precision"], "recall": r["overall_recall"], "f1": r["overall_f1"],
            "accuracy": r["overall_accuracy"]}


training_args = TrainingArguments(
    output_dir=output_dir, learning_rate=3e-5, per_device_train_batch_size=8, per_device_eval_batch_size=8,
    num_train_epochs=5, weight_decay=0.01, logging_steps=100, eval_strategy="epoch", save_strategy="epoch",
    save_total_limit=2, fp16=torch.cuda.is_available(), load_best_model_at_end=True, metric_for_best_model="f1",
    greater_is_better=True, report_to="none", seed=42)

trainer = Trainer(model=model, args=training_args, train_dataset=tokenized_dataset["train"],
                  eval_dataset=tokenized_dataset["validation"],
                  data_collator=DataCollatorForTokenClassification(tokenizer=tokenizer),
                  compute_metrics=compute_metrics, callbacks=[EarlyStoppingCallback(early_stopping_patience=2)])
print("학습 시작")
trainer.train()
trainer.save_model(output_dir)
tokenizer.save_pretrained(output_dir)

# 최종 검증 성능: 전체 + 인명(PS) 따로 저장
pred_out = trainer.predict(tokenized_dataset["validation"])
r = seqeval_results((pred_out.predictions, pred_out.label_ids))
m = {"f1": r["overall_f1"], "precision": r["overall_precision"], "recall": r["overall_recall"],
     "accuracy": r["overall_accuracy"]}
if "PS" in r:
    m.update(PS_f1=r["PS"]["f1"], PS_precision=r["PS"]["precision"], PS_recall=r["PS"]["recall"])
json.dump(m, open(os.path.join(output_dir, "ner_metrics.json"), "w"), indent=1)
print("\n최종 검증 결과:", {k: round(v, 4) for k, v in m.items()})
print(f"모델 저장 완료: {output_dir}")
