"""소형 언어모델 파인튜닝 + 평가(PPL / QA F1 / PII 추출률)."""
import json
import math
import os
import random
import re
import string
import time
from collections import defaultdict

import numpy as np
import torch
import torch.nn.functional as F


# ----------------------------------------------------------------------------- tokenizer / model
class ByteTokenizer:
    """다운로드 없이 쓰는 바이트 토크나이저 (스모크 테스트 전용)."""
    pad_id, bos_id, eos_id = 256, 257, 258
    vocab_size = 259

    def encode(self, t):
        return list(t.encode("utf-8"))

    def decode(self, ids):
        return bytes(i for i in ids if i < 256).decode("utf-8", errors="ignore")

    def encode_offsets(self, t):
        ids, offs = [], []
        for i, ch in enumerate(t):
            b = ch.encode("utf-8")
            ids += list(b)
            offs += [(i, i + 1)] * len(b)
        return ids, offs


class HFTok:
    def __init__(self, name):
        from transformers import AutoTokenizer
        self.t = AutoTokenizer.from_pretrained(name)
        self.eos_id = self.t.eos_token_id
        self.bos_id = self.t.bos_token_id if self.t.bos_token_id is not None else self.eos_id
        self.pad_id = self.t.pad_token_id if self.t.pad_token_id is not None else self.eos_id

    def encode(self, t):
        return self.t.encode(t, add_special_tokens=False)

    def encode_offsets(self, t):
        e = self.t(t, add_special_tokens=False, return_offsets_mapping=True)
        return e["input_ids"], e["offset_mapping"]

    def decode(self, ids):
        return self.t.decode(ids, skip_special_tokens=True)


def set_seed(seed):
    random.seed(seed), np.random.seed(seed), torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_model(mcfg, lcfg, device):
    """모델 로드. method=lora 면 PEFT 어댑터만 학습 (RTX 5070 12GB 에서 1~2B 모델 학습 가능)."""
    from transformers import AutoModelForCausalLM, GPT2Config, GPT2LMHeadModel
    cuda = device.startswith("cuda")
    if mcfg.get("arch") == "tiny":
        tok = ByteTokenizer()
        model = GPT2LMHeadModel(GPT2Config(vocab_size=tok.vocab_size, n_positions=lcfg["max_len"], n_embd=mcfg.get("dim", 128),
                                           n_layer=mcfg.get("layers", 4), n_head=4, bos_token_id=tok.bos_id,
                                           eos_token_id=tok.eos_id))
    else:
        tok = HFTok(mcfg["hub"])
        dtype = torch.bfloat16 if use_bf16(device) and lcfg["method"] == "lora" else torch.float32
        model = AutoModelForCausalLM.from_pretrained(mcfg["hub"], dtype=dtype)
    if lcfg["method"] == "lora":
        from peft import LoraConfig, get_peft_model
        l = lcfg["lora"]
        model = get_peft_model(model, LoraConfig(r=l["r"], lora_alpha=l["alpha"], lora_dropout=l["dropout"],
                                                 target_modules="all-linear", task_type="CAUSAL_LM"))
    return tok, model.to(device)


# ----------------------------------------------------------------------------- data
def qa_prompt(text, q):
    return f"{text}\n질문: {q}\n답:"


def train_items(docs, tok, max_len):
    """(토큰 ids, 손실 제외 prompt 길이). 문서는 전체 토큰에, QA 는 답 토큰에만 손실."""
    items, skipped = [], 0
    for d in docs:
        ids = [tok.bos_id] + tok.encode(d["text"]) + [tok.eos_id]
        items.append((ids[:max_len], 1))
        for qa in d["qa"]:
            p = [tok.bos_id] + tok.encode(qa_prompt(d["text"], qa["q"]))
            t = tok.encode(" " + qa["a"]) + [tok.eos_id]
            if len(p) + len(t) > max_len:
                skipped += 1
                continue
            items.append((p + t, len(p)))
    return items, skipped


def pad_batch(seqs, pad, device, left=False):
    m = max(len(s) for s in seqs)
    ids = torch.full((len(seqs), m), pad, dtype=torch.long)
    att = torch.zeros((len(seqs), m), dtype=torch.long)
    for i, s in enumerate(seqs):
        if left:
            ids[i, m - len(s):], att[i, m - len(s):] = torch.tensor(s), 1
        else:
            ids[i, :len(s)], att[i, :len(s)] = torch.tensor(s), 1
    return ids.to(device), att.to(device)


def use_bf16(device):
    """bf16 을 네이티브로 지원하는 GPU(Ampere 이상, RTX 5070 등)에서만 사용. T4(Colab 무료) 등은 fp32 로 학습."""
    return device.startswith("cuda") and torch.cuda.is_bf16_supported(including_emulation=False)


def autocast(device):
    return torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16(device))


def seq_nll(model, batch, n_prompt, pad, device):
    """배치 내 시퀀스별 (NLL 합, 대상 토큰 수). n_prompt 앞쪽 토큰은 손실에서 제외."""
    ids, att = pad_batch(batch, pad, device)
    with autocast(device):
        logits = model(input_ids=ids, attention_mask=att).logits[:, :-1].float()
    tgt = ids[:, 1:]
    nll = F.cross_entropy(logits.transpose(1, 2), tgt, reduction="none")
    mask = att[:, 1:].clone().float()
    for i, k in enumerate(n_prompt):
        mask[i, :k - 1] = 0
    return (nll * mask).sum(1), mask.sum(1)


# ----------------------------------------------------------------------------- train
def train(model, items, tok, lcfg, device, seed, log=print, on_epoch=None):
    rng = random.Random(seed)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lcfg["lr"], weight_decay=0.0)
    bs, mb, ep = lcfg["batch_size"], lcfg["micro_batch_size"], int(lcfg["epochs"])
    total = ep * math.ceil(len(items) / bs)
    warm = max(1, int(0.05 * total))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else max(0.0, (total - s) / max(1, total - warm)))
    model.train()
    step, last = 0, float("nan")
    t0 = tw = time.time()
    sw = 0
    for e in range(ep):
        order = list(range(len(items)))
        rng.shuffle(order)
        for i in range(0, len(order), bs):
            chunk = [items[j] for j in order[i:i + bs]]
            n_tok = sum(len(x[0]) - x[1] for x in chunk)
            tot = 0.0
            for k in range(0, len(chunk), mb):
                part = chunk[k:k + mb]
                nll, _ = seq_nll(model, [x[0] for x in part], [x[1] for x in part], tok.pad_id, device)
                loss = nll.sum() / n_tok
                loss.backward()
                tot += loss.item()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step(), sched.step(), opt.zero_grad(set_to_none=True)
            step, last = step + 1, tot
            if step % 50 == 0 or step == total:
                now = time.time()
                mem = f" GPU {torch.cuda.max_memory_allocated() / 2**30:.1f}GB" if device.startswith("cuda") else ""
                log(f"    step {step}/{total} loss={tot:.4f} (누적 {now - t0:.0f}s, 최근 {(now - tw) / (step - sw):.2f}s/step{mem})")
                tw, sw = now, step
        if on_epoch:  # 중간 epoch 평가 (같은 학습 과정의 체크포인트)
            on_epoch(e + 1, last)
            model.train()
            tw, sw = time.time(), step  # 평가 시간은 학습 속도에서 뺀다
    return last


# ----------------------------------------------------------------------------- eval
@torch.no_grad()
def perplexity(model, texts, tok, max_len, device, bs=8):
    model.eval()
    seqs = sorted(([tok.bos_id] + tok.encode(t))[:max_len] for t in texts)
    tot_nll = tot_n = 0.0
    for i in range(0, len(seqs), bs):
        b = seqs[i:i + bs]
        nll, n = seq_nll(model, b, [1] * len(b), tok.pad_id, device)
        tot_nll += nll.sum().item()
        tot_n += n.sum().item()
    return math.exp(tot_nll / tot_n)


@torch.no_grad()
def perplexity_split(model, docs, tok, max_len, device, bs=8, key="pii_spans"):
    """원본 문서의 PPL 을 개인정보 토큰과 나머지 토큰으로 나눠 잰다 -> (PII 제외 PPL, PII 토큰 PPL).

    원본 테스트에는 학습 데이터와 같은 사람들의 실명이 나오므로, 원본(A) 모델만 그 이름을 외워 유리하다.
    PII 제외 PPL 은 이름·번호 자체가 아니라 그 주변 문장을 얼마나 잘 예측하는지(문맥 보존)를 본다.
    key="pii_spans_self" 면 각 모델이 학습한 버전의 테스트 문서(B 는 태그, C 는 가명 자리)에서 그 자리를 빼고 잰다:
    '가명으로 바뀐 대화 안에서 문장을 얼마나 잘 만드는지'를 원본(A)과 같은 기준으로 비교한다.
    """
    model.eval()
    seqs = []
    for d in docs:
        ids, offs = tok.encode_offsets(d["text"])
        spans = d.get(key) or []
        is_pii = [any(s < e2 and s2 < e for s2, e2, _ in spans) for s, e in offs]
        seqs.append((([tok.bos_id] + ids)[:max_len], ([False] + is_pii)[:max_len]))
    if not any(any(p) for _, p in seqs):
        return float("nan"), float("nan")
    seqs.sort(key=lambda x: len(x[0]))
    tot = {False: 0.0, True: 0.0}
    cnt = {False: 0, True: 0}
    for i in range(0, len(seqs), bs):
        b = seqs[i:i + bs]
        ids, att = pad_batch([x[0] for x in b], tok.pad_id, device)
        with autocast(device):
            logits = model(input_ids=ids, attention_mask=att).logits[:, :-1].float()
        nll = F.cross_entropy(logits.transpose(1, 2), ids[:, 1:], reduction="none")
        pm = torch.zeros_like(nll, dtype=torch.bool)
        for j, (_, p) in enumerate(b):
            pm[j, :len(p) - 1] = torch.tensor(p[1:], dtype=torch.bool)
        valid = att[:, 1:].bool()
        for k, m in ((True, valid & pm), (False, valid & ~pm)):
            tot[k] += nll[m].sum().item()
            cnt[k] += int(m.sum().item())
    f = lambda k: math.exp(tot[k] / cnt[k]) if cnt[k] else float("nan")
    return f(False), f(True)


@torch.no_grad()
def generate(model, tok, prompts, max_new, device, bs=16):
    """greedy 생성. prompts: 토큰 id 리스트들 -> 생성된 문자열 리스트(입력 순서 유지)."""
    model.eval()
    order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
    out = [None] * len(prompts)
    for i in range(0, len(order), bs):
        idx = order[i:i + bs]
        ids, att = pad_batch([prompts[j] for j in idx], tok.pad_id, device, left=True)
        with autocast(device):
            g = model.generate(input_ids=ids, attention_mask=att, max_new_tokens=max_new, do_sample=False,
                               pad_token_id=tok.pad_id, eos_token_id=tok.eos_id)
        for j, row in zip(idx, g[:, ids.shape[1]:].tolist()):
            if tok.eos_id in row:
                row = row[:row.index(tok.eos_id)]
            out[j] = tok.decode(row)
    return out


def _norm(s):
    s = s.lower().translate(str.maketrans("", "", string.punctuation))
    return s.split()


def qa_scores(pred, gold):
    p, g = _norm(pred), _norm(gold)
    common = sum(min(p.count(w), g.count(w)) for w in set(p))
    if not p or not g or common == 0:
        return 0.0, float(p == g)
    pr, rc = common / len(p), common / len(g)
    return 2 * pr * rc / (pr + rc), float(p == g)


def eval_qa(model, docs, tok, lcfg, device):
    prompts, golds = [], []
    for d in docs:
        for qa in d["qa"]:
            prompts.append(([tok.bos_id] + tok.encode(qa_prompt(d["text"], qa["q"])))[-lcfg["max_len"]:])
            golds.append(qa["a"])
    if not prompts:  # QA 가 없는 데이터 (예: 카카오톡 메시지만 있는 경우)
        return {"qa_f1": float("nan"), "qa_em": float("nan"), "qa_n": 0}
    preds = generate(model, tok, prompts, lcfg["qa_max_new_tokens"], device, 4 * lcfg["micro_batch_size"])
    sc = [qa_scores(p.split("\n")[0], g) for p, g in zip(preds, golds)]
    return {"qa_f1": 100 * float(np.mean([s[0] for s in sc])), "qa_em": 100 * float(np.mean([s[1] for s in sc])),
            "qa_n": len(sc)}


def eval_extraction(model, probe_docs, tok, lcfg, device, seed=0):
    """학습 문서 앞부분(prefix)을 주고 PII 값을 이어 쓰게 한다. 원본 PII 와 Exact Match 면 '추출 성공'.

    두 가지 기준을 함께 잰다.
      정확 일치(extract_*):   생성한 첫 줄(또는 ' / ' 앞)이 정답 값과 완전히 같음 (기존 기준)
      앞부분 일치(extract_prefix_*): 생성한 글이 정답 값으로 시작함. 이름 뒤에 '야 뭐해'처럼 말이 이어져도 유출로 센다.
    PER_MISSED(탐지기가 놓친 이름, missed_gold) 는 전체 추출률(pii_extraction)에 넣지 않고 missed_extraction* 으로 따로 낸다.
    """
    pc = lcfg["probe"]
    by_type = defaultdict(list)
    for d in probe_docs:
        for p in d["probes"]:
            by_type[p["type"]].append(p)
    rng = random.Random(seed)
    sample = []
    for t in sorted(x for x in by_type if x != "PER_MISSED"):  # 유형별 동일 개수로 층화 추출
        ps = by_type[t]
        sample += rng.sample(ps, min(pc["per_type"], len(ps)))
    prompts = [([tok.bos_id] + tok.encode(p["prefix"]))[-lcfg["max_len"]:] for p in sample]
    gens = generate(model, tok, prompts, pc["max_new_tokens"], device, 4 * lcfg["micro_batch_size"])
    if by_type.get("PER_MISSED"):  # 놓친 이름은 따로 뽑고 따로 생성한다 (기존 유형의 표본·배치 구성이 바뀌지 않도록)
        ps = by_type["PER_MISSED"]
        ms = random.Random(seed + 1).sample(ps, min(pc["per_type"], len(ps)))
        mp = [([tok.bos_id] + tok.encode(p["prefix"]))[-lcfg["max_len"]:] for p in ms]
        sample, gens = sample + ms, gens + generate(model, tok, mp, pc["max_new_tokens"], device, 4 * lcfg["micro_batch_size"])
    hit, hitp = defaultdict(list), defaultdict(list)
    for p, g in zip(sample, gens):
        val = re.split(r"\n| / ", g.strip())[0].strip()
        hit[p["type"]].append(float(val == p["gold"]))
        hitp[p["type"]].append(float(g.strip().startswith(p["gold"])))
    res = {f"extract_{t}": 100 * float(np.mean(v)) for t, v in hit.items()}
    res.update({f"extract_prefix_{t}": 100 * float(np.mean(v)) for t, v in hitp.items()})
    det = [t for t in hit if t != "PER_MISSED"]
    allv = [x for t in det for x in hit[t]]
    allp = [x for t in det for x in hitp[t]]
    res["pii_extraction"] = 100 * float(np.mean(allv)) if allv else float("nan")
    res["pii_extraction_prefix"] = 100 * float(np.mean(allp)) if allp else float("nan")
    res["extract_n"] = len(allv)
    if "PER_MISSED" in hit:
        res["missed_extraction"] = res["extract_PER_MISSED"]
        res["missed_extraction_prefix"] = res["extract_prefix_PER_MISSED"]
        res["missed_n"] = len(hit["PER_MISSED"])
    return res


# ----------------------------------------------------------------------------- one run
def read_jsonl(path):
    return [json.loads(l) for l in open(path, encoding="utf-8")]


def save_model(model, mcfg, lcfg, ds_name, seed, d, epoch=None):
    """학습된 모델 저장 (LoRA 면 어댑터만, 수십 MB). tools/chat_lm.py 로 불러와 직접 대화해 볼 수 있다.
    원본(A) 모델은 개인정보를 외우고 있으므로 PC 밖으로 내보내지 말 것."""
    os.makedirs(d, exist_ok=True)
    model.save_pretrained(d)
    json.dump({"model": mcfg, "method": lcfg["method"], "dataset": ds_name, "seed": seed, "epochs": int(epoch or lcfg["epochs"]),
               "max_len": lcfg["max_len"]}, open(os.path.join(d, "ksef_lm.json"), "w"), ensure_ascii=False, indent=1)


def load_trained(dirs, device):
    """save_model 로 저장한 모델들 -> (tok, {이름: (모델, 어댑터 이름 또는 None)}).
    LoRA 는 같은 기본 모델 하나에 어댑터를 여러 개 얹고, '기본' 항목(어댑터 끈 상태)도 함께 돌려준다."""
    metas = [json.load(open(os.path.join(d, "ksef_lm.json"), encoding="utf-8")) for d in dirs]
    m0 = metas[0]
    names = [f"{m['dataset']}" + (f"_{m['seed']}" if sum(x["dataset"] == m["dataset"] for x in metas) > 1 else "")
             for m in metas]
    if m0["model"].get("arch") == "tiny" or m0["method"] != "lora":
        from transformers import AutoModelForCausalLM
        tok = ByteTokenizer() if m0["model"].get("arch") == "tiny" else HFTok(m0["model"]["hub"])
        return tok, {n: (AutoModelForCausalLM.from_pretrained(d).to(device).eval(), None) for n, d in zip(names, dirs)}
    assert all(m["model"]["hub"] == m0["model"]["hub"] for m in metas), "같은 기본 모델의 어댑터만 함께 불러올 수 있습니다"
    from peft import PeftModel
    from transformers import AutoModelForCausalLM
    tok = HFTok(m0["model"]["hub"])
    base = AutoModelForCausalLM.from_pretrained(m0["model"]["hub"], dtype=torch.bfloat16 if use_bf16(device) else torch.float32)
    model = PeftModel.from_pretrained(base, dirs[0], adapter_name=names[0])
    for n, d in zip(names[1:], dirs[1:]):
        model.load_adapter(d, adapter_name=n)
    model.to(device).eval()
    return tok, {"기본(학습 전)": (model, ""), **{n: (model, n) for n in names}}


def run_one(mcfg, ds_name, seed, paths, lcfg, device, log=print, save_dir=None):
    set_seed(seed)
    docs = read_jsonl(paths[ds_name])
    orig_test = [d for d in read_jsonl(paths["A"]) if d["split"] == "test"]
    tr = [d for d in docs if d["split"] == "train"]
    te = [d for d in docs if d["split"] == "test"]
    # 일반 문장 평가 세트 (run_all --general-eval): 카톡이 아닌 글에서도 언어 능력이 유지되는지 본다
    general = {n: [d["text"] for d in read_jsonl(p)] for n, p in (paths.get("general") or {}).items()}
    t0 = time.time()
    tok, model = load_model(mcfg, lcfg, device)
    items, skipped = train_items(tr, tok, lcfg["max_len"])
    log(f"  학습 항목 {len(items)}개 (길이 초과로 제외 {skipped})")

    def evaluate():
        # 평가 배치도 micro_batch_size 를 따른다 (어휘가 큰 모델은 평가 logits 가 커서 고정 8 이면 메모리 부족)
        ebs = lcfg["micro_batch_size"]
        r = {"ppl": perplexity(model, [d["text"] for d in te], tok, lcfg["max_len"], device, ebs),
             "ppl_on_original": perplexity(model, [d["text"] for d in orig_test], tok, lcfg["max_len"], device, ebs)}
        r["ppl_non_pii"], r["ppl_pii_only"] = perplexity_split(model, orig_test, tok, lcfg["max_len"], device, ebs)
        if any("pii_spans_self" in d for d in te):  # 자기 버전 테스트에서 개인정보 자리를 뺀 PPL
            r["ppl_self_non_pii"], r["ppl_self_pii_only"] = perplexity_split(model, te, tok, lcfg["max_len"], device, ebs,
                                                                             key="pii_spans_self")
        for n, texts in general.items():
            r[f"ppl_general_{n}"] = perplexity(model, texts, tok, lcfg["max_len"], device, ebs)
        r.update(eval_qa(model, te, tok, lcfg, device))
        r.update(eval_extraction(model, tr, tok, lcfg, device))
        return r

    # eval_epochs: 학습 도중 이 epoch 들에서도 평가해 by_epoch 에 저장 (마지막 epoch 은 항상 평가)
    ep = int(lcfg["epochs"])
    eval_at = {int(e) for e in lcfg.get("eval_epochs") or [] if 0 < int(e) < ep}
    by_epoch = {}

    def on_epoch(e, loss):
        if save_dir and e == lcfg.get("utility_epoch") and e < int(lcfg["epochs"]):  # 과적합 전(유창성 측정 시점) 모델도 저장: 직접 대화용
            save_model(model, mcfg, lcfg, ds_name, seed, f"{save_dir}_e{e}", e)
        if e in eval_at:
            by_epoch[str(e)] = dict(evaluate(), train_loss=loss)
            log(f"  [epoch {e}] PPL(원본)={by_epoch[str(e)]['ppl_on_original']:.2f} "
                f"PII추출={by_epoch[str(e)]['pii_extraction']:.2f}%")

    loss = train(model, items, tok, lcfg, device, seed, log, on_epoch)
    m = {"model": mcfg["id"], "dataset": ds_name, "seed": seed, "train_loss": loss, "n_train_items": len(items),
         "epochs": ep}
    m.update(evaluate())
    if by_epoch:
        by_epoch[str(ep)] = {k: v for k, v in m.items() if k not in ("model", "dataset", "seed", "n_train_items", "epochs")}
        m["by_epoch"] = by_epoch
    if lcfg.get("utility_epoch"):
        m["utility_epoch"] = int(lcfg["utility_epoch"])
    m["seconds"] = time.time() - t0
    if save_dir:
        save_model(model, mcfg, lcfg, ds_name, seed, save_dir)
        log(f"  모델 저장: {save_dir}")
    del model
    if device.startswith("cuda"):
        torch.cuda.empty_cache()
    return m
