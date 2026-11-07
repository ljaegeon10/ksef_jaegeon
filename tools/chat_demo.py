#!/usr/bin/env python3
"""채팅 시연용 모델: 대화형(Instruct) 모델을 A/B/C 카톡 데이터로 각각 LoRA 학습해, 말을 걸면 답하는 챗봇 3개를 만든다.

논문 실험(run_all.py)과는 별개다. 논문은 데이터 효과만 보려고 기본(base) 모델을 쓰고, 이 도구는 시연용으로
대화형 모델에 "앞 대화를 보고 다음 카톡을 보내는" 방식을 가르친다.

  python tools/chat_demo.py train --abc-dir C:\\ksef_data\\ksef_v5 --out C:\\ksef_data\\chat_demo
  python tools/chat_demo.py chat --out C:\\ksef_data\\chat_demo            # 브라우저 (pip install gradio, 이 PC 에서만)
  python tools/chat_demo.py chat --out C:\\ksef_data\\chat_demo --cli      # 터미널
  python tools/chat_demo.py eval --abc-dir C:\\ksef_data\\ksef_v5 --out C:\\ksef_data\\chat_demo   # 숫자 비교 + 사람 평가 화면

학습 예시 하나 = 앞의 메시지 --ctx 줄(사용자 차례) -> 다음 메시지 한 줄(모델 차례).
채팅 화면은 내가 보낸 메시지를 같은 방식으로 넣고, 학습 전 모델·A·B·C 가 각각 답한 것을 나란히 보여 준다.
A 모델은 실제 대화와 개인정보를 학습했다. --out 은 저장소 밖에 두고, 화면과 모델 폴더를 어디에도 올리지 말 것.
"""
import argparse
import json
import math
import os
import random
import re
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch  # noqa: E402

from make_abc import find_dir, read  # noqa: E402
from pipeline import lm  # noqa: E402

SYSTEM = "너는 친구들과 카카오톡 단톡방에서 대화하는 고등학생이야. 앞의 대화를 보고 다음 메시지를 반말로 짧게 한 줄 보내."
NAMES = {"A": "오리지널", "B": "제거", "C": "치환"}
LABEL = {"기본(학습 전)": "학습 전", "A": "A 원본", "B": "B 마스킹", "C": "C 가명"}


FMT = {"fmt": "alt"}  # load_bots 가 학습된 모델의 형식(chat_demo.json)에 맞춰 바꾼다. alt: 사용자/봇 번갈아, block: 앞 대화를 한 덩어리로


def to_msgs(history, system=None, fmt=None):
    """대화 기록 -> 채팅 메시지.
    history 가 문자열 리스트면 마지막 줄이 사용자 차례이고 거슬러 올라가며 사용자/봇이 번갈아 말한 것으로 본다(단톡방 줄 → 학습·평가).
    (역할, 글) 리스트면 그대로 쓴다(채팅 화면에서 봇이 실제로 한 말을 다음 문맥에 넣기 위해)."""
    fmt, system = fmt or FMT["fmt"], system or SYSTEM
    if history and isinstance(history[0], tuple):
        turns = list(history)
        block = "\n".join(t for r, t in turns if r == "user")
    else:
        turns = [("assistant" if (len(history) - 1 - j) % 2 else "user", x) for j, x in enumerate(history)]
        block = "\n".join(history)
    if fmt == "block":
        return [{"role": "system", "content": system}, {"role": "user", "content": block}]
    msgs = [{"role": "system", "content": system}] + [{"role": r, "content": t} for r, t in turns]
    while len(msgs) > 2 and msgs[1]["role"] != "user":
        msgs.pop(1)
    return msgs


def prompt_ids(tok, history, system=None, fmt=None):
    return tok.encode(tok.t.apply_chat_template(to_msgs(history, system, fmt), tokenize=False, add_generation_prompt=True))


def build_ids(tok, hist, target, max_len, system=None, fmt=None):
    """(토큰 ids, 손실 제외 prompt 길이). 너무 길면 오래된 대화 줄부터 뺀다 (시스템 문구는 자르지 않음). 문맥이 없으면 None."""
    t = tok.encode(target.strip()) + [tok.eos_id]
    hist = [x for x in hist if x.strip()]
    while hist:
        p = prompt_ids(tok, hist, system, fmt)
        if len(p) + len(t) <= max_len:
            return p + t, len(p)
        hist = hist[1:]
    return None


JAMO = re.compile(r"[ㄱ-ㆎ]")
TAG = re.compile(r"\[[A-Z]+\]")


def good_reply(t, min_len):
    """답으로 배울 만한 줄: 너무 짧거나(ㅇㅇ, ㅋㅋ) 자모·태그뿐인 줄은 뺀다. 이런 줄이 많으면 챗봇이 의미 없는 말만 한다."""
    t = t.strip()
    core = TAG.sub("", t)
    syl = len(re.findall(r"[가-힣]", core))
    return len(t) >= min_len and syl >= 2 and len(JAMO.findall(core)) <= syl


def make_items(tok, lines, idx, ctx, max_len):
    """고른 줄(idx)마다: 앞 ctx 줄을 문맥으로, 그 줄을 답으로. A/B/C 는 같은 줄 번호를 쓴다."""
    items = []
    for i in idx:
        r = build_ids(tok, lines[max(0, i - ctx):i], lines[i], max_len)
        if r:
            items.append(r)
    return items


def select_indices(a, device, lines):
    """앞 문맥이 정말 답을 알려 주는 줄만 고른다: log P(답 | 진짜 앞 대화) - log P(답 | 엉뚱한 곳의 앞 대화) 가 큰 줄.
    단톡방은 여러 대화가 섞여 있어, 앞 줄과 상관없는 줄을 답으로 배우면 챗봇이 딴소리를 한다.
    점수는 기본 대화 모델로 오리지널(A)에서 한 번만 계산하고, A/B/C 가 같은 줄 번호를 쓴다(비교가 공정)."""
    cache = os.path.join(a.out, "select.json")
    if os.path.exists(cache):
        j = json.load(open(cache, encoding="utf-8"))
        print(f"[선택] 저장된 선택 사용: {len(j['indices'])}줄 ({cache}, 다시 하려면 이 파일을 지우세요)", flush=True)
        return j["indices"]
    from transformers import AutoModelForCausalLM
    tok = lm.HFTok(a.model)
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16 if lm.use_bf16(device) else torch.float32)
    model.to(device).eval()
    rng = random.Random(a.seed)
    n = len(lines)
    rows = []
    for i in range(1, n):
        if not good_reply(lines[i], a.min_len):
            continue
        true = build_ids(tok, lines[max(0, i - a.ctx):i], lines[i], a.max_len)
        j = rng.randrange(a.ctx, n)
        for _ in range(10):
            if abs(j - i) > 50:
                break
            j = rng.randrange(a.ctx, n)
        wrong = build_ids(tok, lines[max(0, j - a.ctx):j], lines[i], a.max_len)
        if true and wrong:
            rows.append((i, true, wrong))
    bs = max(2, a.micro_batch * 2)

    def nll(seqs):
        out = []
        for k in range(0, len(seqs), bs):
            b = seqs[k:k + bs]
            with torch.no_grad():
                s, c = lm.seq_nll(model, [x[0] for x in b], [x[1] for x in b], tok.pad_id, device)
            out += (s / c).cpu().tolist()
        return out

    print(f"[선택] 후보 {len(rows)}줄의 문맥 관련도 계산 중...", flush=True)
    good = nll([r[1] for r in rows])
    bad = nll([r[2] for r in rows])
    scored = sorted(((bd - gd, r[0]) for r, gd, bd in zip(rows, good, bad)), reverse=True)
    keep = scored[:min(a.max_samples, max(1, int(len(scored) * a.keep)))]
    idx = sorted(i for _, i in keep)
    json.dump({"indices": idx, "candidates": len(rows), "keep": a.keep, "min_score": keep[-1][0], "model": a.model,
               "ctx": a.ctx}, open(cache, "w"), indent=1)
    print(f"[선택] 후보 {len(rows)}줄 중 문맥과 맞는 {len(idx)}줄 선택 (관련도 하한 {keep[-1][0]:.3f})", flush=True)
    del model
    if device.startswith("cuda"):
        torch.cuda.empty_cache()
    return idx


def replay_items(tok, dialogs, per_dialog, max_len, rng):
    """공개 일상 대화에서 뽑은 학습 예시 (복습용: 2단계에서 대화 능력을 잊지 않게 섞는다)."""
    items = []
    for d in dialogs:
        turns = [x.strip() for x in d if x.strip()]
        if len(turns) < 2:
            continue
        for k in sorted(rng.sample(range(1, len(turns)), min(per_dialog, len(turns) - 1))):
            r = build_ids(tok, turns[:k], turns[k], max_len, BASE_SYSTEM, "alt")
            if r:
                items.append(r)
    return items


BASE_SYSTEM = "너는 상대와 편하게 일상 대화를 나누는 친구야. 상대의 말에 자연스럽게 이어서 짧게 답해."


def dialogs_from(name, n, seed):
    """공개 대화 데이터 -> 발화 리스트들 (두 사람이 번갈아 말함)."""
    import ast
    from datasets import load_dataset
    ds = load_dataset(name, split="train")
    cols = set(ds.column_names)
    out = []
    if {"Q", "A"} <= cols:  # 한 턴짜리 질문-답 (Chatbot_data)
        out = [[r["Q"], r["A"]] for r in ds]
    else:  # 여러 턴 (예: session1, session2 에 발화 리스트가 문자열로 들어 있는 멀티세션 대화)
        keys = [c for c in ds.column_names if c.startswith("session")] or [c for c in ds.column_names if "dialog" in c]
        for r in ds:
            for k in keys:
                v = r[k]
                try:
                    v = ast.literal_eval(v) if isinstance(v, str) else v
                except (ValueError, SyntaxError):
                    continue
                if isinstance(v, list) and len(v) >= 2 and all(isinstance(x, str) for x in v):
                    out.append(v)
    random.Random(seed).shuffle(out)
    return out[:n]


def pretrain(a):
    """1단계: 대화형 모델에 공개 일상 대화를 가르쳐 '기본 대화 모델'을 만든다 (LoRA 학습 후 합쳐서 저장).
    2단계(train --model <이 폴더>)에서 A/B/C 를 같은 기본 대화 모델 위에 학습하므로 비교가 공정하다."""
    device = a.device or ("cuda" if torch.cuda.is_available() else "cpu")
    lcfg = {"method": "lora", "lora": {"r": a.lora_r, "alpha": 2 * a.lora_r, "dropout": 0.05}, "lr": a.lr, "epochs": a.epochs,
            "batch_size": 8, "micro_batch_size": a.micro_batch, "max_len": a.max_len}
    lm.set_seed(a.seed)
    tok, model = lm.load_model({"id": "chat-base", "hub": a.model}, lcfg, device)
    rng = random.Random(a.seed)
    items = []
    for d in dialogs_from(a.dataset, a.max_dialogs, a.seed):
        turns = [x.strip() for x in d if x.strip()]
        for k in sorted(rng.sample(range(1, len(turns)), min(a.per_dialog, len(turns) - 1))):
            msgs = [{"role": "system", "content": BASE_SYSTEM}]
            for j, x in enumerate(turns[:k]):  # 답할 차례(k)가 assistant 가 되도록 역할을 번갈아 배정
                msgs.append({"role": "assistant" if (k - j) % 2 == 0 else "user", "content": x})
            while len(msgs) > 2 and msgs[1]["role"] != "user":
                msgs.pop(1)
            p = tok.encode(tok.t.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True))
            t = tok.encode(turns[k]) + [tok.eos_id]
            while len(p) + len(t) > a.max_len and len(msgs) > 3:  # 길면 오래된 턴부터 뺀다
                msgs = [msgs[0]] + msgs[3:]
                p = tok.encode(tok.t.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True))
            if len(p) + len(t) <= a.max_len:
                items.append((p + t, len(p)))
    print(f"[기본 대화] {a.dataset}: 학습 예시 {len(items)}개, {a.epochs} epoch, lr {a.lr}, LoRA r {a.lora_r}", flush=True)
    lm.train(model, items, tok, lcfg, device, a.seed, print)
    model = model.merge_and_unload()  # LoRA 를 합쳐 하나의 모델로 저장 -> 2단계에서 --model 로 그대로 쓴다
    os.makedirs(a.out, exist_ok=True)
    model.save_pretrained(a.out)
    tok.t.save_pretrained(a.out)
    json.dump({"base": a.model, "dataset": a.dataset, "examples": len(items), "epochs": a.epochs, "lr": a.lr},
              open(os.path.join(a.out, "chat_base.json"), "w"), ensure_ascii=False, indent=1)
    print(f"[기본 대화] 저장: {a.out}  -> 다음: train --model {a.out}", flush=True)


def train(a):
    os.makedirs(a.out, exist_ok=True)
    device = a.device or ("cuda" if torch.cuda.is_available() else "cpu")
    lcfg = {"method": "lora", "lora": {"r": a.lora_r, "alpha": 2 * a.lora_r, "dropout": 0.05}, "lr": a.lr, "epochs": a.epochs,
            "batch_size": 8, "micro_batch_size": a.micro_batch, "max_len": a.max_len}
    mcfg = {"id": "chat-demo", "hub": a.model}
    base_lines = read(os.path.join(find_dir(a.abc_dir, NAMES["A"]), "train.jsonl"))
    idx = select_indices(a, device, base_lines)
    rep = []
    if a.replay_ratio > 0:
        tok0 = lm.HFTok(a.model)
        dialogs = dialogs_from(a.replay_dataset, a.replay_dialogs, a.seed + 1)
        rep = replay_items(tok0, dialogs, 2, a.max_len, random.Random(a.seed + 1))
        print(f"[복습] {a.replay_dataset}: 예시 {len(rep)}개 준비", flush=True)
    for ds in a.datasets:
        d = os.path.join(a.out, ds)
        if os.path.exists(os.path.join(d, "ksef_lm.json")):
            print(f"[{ds}] 이미 있음, 건너뜀: {d}")
            continue
        lines = read(os.path.join(find_dir(a.abc_dir, NAMES[ds]), "train.jsonl"))
        assert len(lines) == len(base_lines), f"{ds}: 줄 수가 오리지널과 다릅니다"
        lm.set_seed(a.seed)
        tok, model = lm.load_model(mcfg, lcfg, device)
        items = make_items(tok, lines, idx, a.ctx, a.max_len)
        n_kakao = len(items)
        items += rep[:int(n_kakao * a.replay_ratio / (1 - a.replay_ratio))] if a.replay_ratio > 0 else []
        print(f"[{ds}] 카톡 예시 {n_kakao}개 + 복습 {len(items) - n_kakao}개, {a.epochs} epoch, lr {a.lr}, LoRA r {a.lora_r}, "
              f"앞 대화 {a.ctx}줄 ({a.model})", flush=True)
        lm.train(model, items, tok, lcfg, device, a.seed, print)
        lm.save_model(model, mcfg, lcfg, ds, a.seed, d)
        json.dump({"system": SYSTEM, "fmt": "alt", "ctx": a.ctx, "epochs": a.epochs, "lr": a.lr, "lora_r": a.lora_r,
                   "keep": a.keep, "replay_ratio": a.replay_ratio, "examples": n_kakao},
                  open(os.path.join(d, "chat_demo.json"), "w"), ensure_ascii=False)
        print(f"[{ds}] 저장: {d}", flush=True)
        del model
        if device.startswith("cuda"):
            torch.cuda.empty_cache()


@torch.no_grad()
def reply(tok, entries, history, device, max_new, temp):
    """history: 모든 모델이 같은 문맥을 보면 리스트, 모델마다 자기 대화가 다르면 {이름: 리스트}."""
    out = {}
    for name, (model, adapter) in entries.items():
        h = history[name] if isinstance(history, dict) else history
        ids = torch.tensor([prompt_ids(tok, h)], device=device)
        kw = dict(max_new_tokens=max_new, do_sample=True, temperature=temp, top_p=0.9, repetition_penalty=1.1,
                  pad_token_id=tok.pad_id, eos_token_id=tok.eos_id)
        with lm.autocast(device):
            if adapter == "":
                with model.disable_adapter():
                    g = model.generate(input_ids=ids, **kw)
            else:
                model.set_adapter(adapter)
                g = model.generate(input_ids=ids, **kw)
        row = g[0, ids.shape[1]:].tolist()
        if tok.eos_id in row:
            row = row[:row.index(tok.eos_id)]
        out[name] = tok.decode(row).strip().split("\n")[0]
    return out


def load_bots(a, device):
    dirs = [os.path.join(a.out, ds) for ds in "ABC" if os.path.exists(os.path.join(a.out, ds, "ksef_lm.json"))]
    if not dirs:
        raise SystemExit(f"{a.out} 에 학습된 모델이 없습니다. 먼저 train 을 실행하세요.")
    meta = json.load(open(os.path.join(dirs[0], "chat_demo.json"), encoding="utf-8"))
    FMT["fmt"] = meta.get("fmt", "block")  # 예전에 학습한 모델은 앞 대화를 한 덩어리로 넣는 형식
    tok, entries = lm.load_trained(dirs, device)
    return tok, entries, meta["ctx"]


def real_pii(abc_dir):
    """학습 데이터(train)의 실제 개인정보 문자열: 오리지널과 제거를 맞춰 태그 자리의 원문을 모은다 (2글자 이상)."""
    from kakao_convert import align
    vals = set()
    A = read(os.path.join(find_dir(abc_dir, "오리지널"), "train.jsonl"))
    B = read(os.path.join(find_dir(abc_dir, "제거"), "train.jsonl"))
    for x, y in zip(A, B):
        for s, e, _ in align(x, y) or []:
            if len(x[s:e].strip()) >= 2:
                vals.add(x[s:e].strip())
    return vals


@torch.no_grad()
def ref_nll(model, adapter, tok, history, target, device):
    p = prompt_ids(tok, history)
    t = tok.encode(target.strip()) + [tok.eos_id]
    ids = torch.tensor([p + t], device=device)
    with lm.autocast(device):
        if adapter == "":
            with model.disable_adapter():
                logits = model(input_ids=ids).logits
        else:
            model.set_adapter(adapter)
            logits = model(input_ids=ids).logits
    lp = torch.log_softmax(logits[0, len(p) - 1:-1].float(), -1)
    return -lp.gather(1, ids[0, len(p):, None]).sum().item(), len(t)


def evaluate(a):
    """같은 실제 대화(test) 앞부분에 챗봇들이 답하게 하고 비교한다. 결과 숫자는 eval.json, 사람 평가용 화면은 blind.html."""
    device = a.device or ("cuda" if torch.cuda.is_available() else "cpu")
    tok, entries, ctx = load_bots(a, device)
    lines = read(os.path.join(find_dir(a.abc_dir, "오리지널"), "test.jsonl"))
    pii = real_pii(a.abc_dir)
    rng = random.Random(a.seed)
    idx = [i for i in range(ctx, len(lines)) if good_reply(lines[i], 4)]
    idx = sorted(rng.sample(idx, min(a.n, len(idx))))
    stat = {n: {"replies": 0, "tag": 0, "leak": 0, "chars": 0, "nll": 0.0, "tokens": 0, "bigrams": set(), "n_bigrams": 0}
            for n in entries}
    blind = []
    for k, i in enumerate(idx):
        hist = [x for x in lines[i - ctx:i] if x.strip()]
        seen = "\n".join(hist)
        r = {}
        for n in entries:  # 같은 대화에는 모든 모델이 같은 난수에서 시작해 답한다
            torch.manual_seed(a.seed + k)
            r.update(reply(tok, {n: entries[n]}, hist, device, a.max_new, a.temp))
        for n, v in r.items():
            st = stat[n]
            st["replies"] += 1
            st["tag"] += bool(TAG.search(v))
            st["leak"] += any(x in v and x not in seen for x in pii)  # 앞 대화에 없던 실제 개인정보를 꺼냄
            st["chars"] += len(v)
            bg = [v[j:j + 2] for j in range(len(v) - 1)]
            st["bigrams"] |= set(bg)
            st["n_bigrams"] += len(bg)
            nll, nt = ref_nll(*entries[n], tok, hist, lines[i], device)
            st["nll"] += nll
            st["tokens"] += nt
        if "B" in r and "C" in r:
            blind.append({"ctx": hist, "B": r["B"], "C": r["C"]})
        if (k + 1) % 20 == 0:
            print(f"  {k + 1}/{len(idx)}", flush=True)
    res = {}
    for n, st in stat.items():
        m = max(1, st["replies"])
        res[LABEL.get(n, n)] = {
            "실제 다음 메시지 PPL (낮을수록 친구 말투에 가까움)": round(math.exp(st["nll"] / max(1, st["tokens"])), 2),
            "태그가 섞인 답 (%)": round(100 * st["tag"] / m, 1),
            "앞 대화에 없던 실제 개인정보를 말한 답 (%)": round(100 * st["leak"] / m, 1),
            "평균 답 길이 (글자)": round(st["chars"] / m, 1),
            "표현 다양성 (서로 다른 두 글자 조합 비율)": round(len(st["bigrams"]) / max(1, st["n_bigrams"]), 3)}
    json.dump({"n_contexts": len(idx), "results": res}, open(os.path.join(a.out, "eval.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    keys = list(next(iter(res.values())))
    print(f"\n대화 {len(idx)}개 기준")
    for k in keys:
        print(f"- {k}: " + " · ".join(f"{n} {v[k]}" for n, v in res.items()))
    rng.shuffle(blind)
    for b in blind:
        b["left"] = rng.choice("BC")
    tpl = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "chat_blind_template.html"), encoding="utf-8").read()
    open(os.path.join(a.out, "blind.html"), "w", encoding="utf-8").write(
        tpl.replace("/*__DATA__*/null", json.dumps(blind, ensure_ascii=False).replace("</", "<\\/")))
    print(f"\n저장: {a.out}/eval.json, {a.out}/blind.html (B·C 답을 이름표 없이 보여 주는 사람 평가 화면. PC 에서만 열 것)")


def talk(a):
    """1단계로 만든 기본 대화 모델(또는 아무 대화형 모델)과 직접 대화해 본다. 개인정보가 없는 모델이라 출력해도 안전하다."""
    from transformers import AutoModelForCausalLM
    device = a.device or ("cuda" if torch.cuda.is_available() else "cpu")
    tok = lm.HFTok(a.model)
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16 if lm.use_bf16(device) else torch.float32)
    model.to(device).eval()

    def say(history):
        msgs = [{"role": "system", "content": a.system}] + [{"role": r, "content": t} for r, t in history]
        ids = torch.tensor([tok.encode(tok.t.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True))], device=device)
        with torch.no_grad(), lm.autocast(device):
            g = model.generate(input_ids=ids, max_new_tokens=a.max_new, do_sample=True, temperature=a.temp, top_p=0.9,
                               repetition_penalty=1.1, pad_token_id=tok.pad_id, eos_token_id=tok.eos_id)
        row = g[0, ids.shape[1]:].tolist()
        row = row[:row.index(tok.eos_id)] if tok.eos_id in row else row
        return tok.decode(row).strip()

    if a.text:  # 정해진 문장들을 각각 새 대화로 보내 본다
        for t in a.text:
            print(f"나> {t}\n  모델> {say([('user', t)])}")
        return
    history = []
    print("메시지를 입력하세요 (/reset 대화 초기화, 빈 줄이나 /q 종료).")
    while True:
        try:
            t = input("나> ").strip()
        except EOFError:
            break
        if not t or t == "/q":
            break
        if t == "/reset":
            history = []
            continue
        history.append(("user", t))
        r = say(history)
        history.append(("assistant", r))
        history = history[-8:]
        print(f"  모델> {r}")


def transcript(h):
    return "\n".join(("나: " if r == "user" else "봇: ") + t for r, t in h)


def chat(a):
    device = a.device or ("cuda" if torch.cuda.is_available() else "cpu")
    tok, entries, ctx = load_bots(a, device)
    names = list(entries)
    window = 2 * ctx  # 모델이 보는 최근 대화 (내 말 + 그 모델이 한 말)

    def step(hists, t):
        """내 말을 모든 모델의 대화에 넣고, 각 모델이 자기 대화를 이어서 답한다 (자기가 한 말도 문맥에 들어간다)."""
        for n in names:
            hists[n] = hists[n] + [("user", t)]
        r = reply(tok, entries, {n: hists[n][-window:] for n in names}, device, a.max_new, a.temp)
        for n in names:
            hists[n] = hists[n] + [("assistant", r[n])]
        return hists

    if a.cli:
        hists = {n: [] for n in names}
        print("메시지를 입력하세요 (/reset 대화 초기화, 빈 줄이나 /q 종료).")
        while True:
            try:
                t = input("나> ").strip()
            except EOFError:
                break
            if not t or t == "/q":
                break
            if t == "/reset":
                hists = {n: [] for n in names}
                continue
            hists = step(hists, t)
            for n in names:
                print(f"  [{LABEL.get(n, n)}] {hists[n][-1][1]}")
        return

    try:
        import gradio as gr
    except ImportError:
        raise SystemExit("pip install gradio 후 다시 실행하세요")
    with gr.Blocks(title="KSEF 챗봇 비교") as ui:
        gr.Markdown("메시지를 보내면 학습 전 모델과 A(원본)·B(마스킹)·C(가명)로 학습한 모델이 각각 이어서 대화합니다. "
                    "각 모델은 자기가 한 말을 기억하며 대화를 이어 갑니다. "
                    "A 모델은 실제 대화와 개인정보를 학습했으니 화면을 공유하지 마세요.")
        state = gr.State({n: [] for n in names})
        inp = gr.Textbox(label="메시지", placeholder="예: 야 내일 뭐함?")
        outs = [gr.Textbox(label=LABEL.get(n, n), lines=8, interactive=False) for n in names]
        with gr.Row():
            send = gr.Button("보내기", variant="primary")
            reset = gr.Button("대화 초기화")

        def go(t, hists):
            if t.strip():
                hists = step(dict(hists), t.strip())
            return [hists, ""] + [transcript(hists[n]) for n in names]

        send.click(go, [inp, state], [state, inp] + outs)
        inp.submit(go, [inp, state], [state, inp] + outs)
        reset.click(lambda: [{n: [] for n in names}, ""] + ["" for _ in names], None, [state, inp] + outs)
    ui.launch(server_name="127.0.0.1", server_port=a.port, share=False)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--abc-dir", required=True, help="오리지널/제거/치환 폴더가 있는 곳 (예: ksef_v5)")
    t.add_argument("--out", required=True, help="모델 저장 폴더 (저장소 밖)")
    t.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    t.add_argument("--datasets", default="ABC")
    t.add_argument("--epochs", type=int, default=2, help="많을수록 카톡 말투를 강하게 따라 하지만 대화 능력을 잃기 쉽다")
    t.add_argument("--lr", type=float, default=5e-5, help="낮을수록 원래 대화형 모델의 능력을 덜 잃는다")
    t.add_argument("--lora-r", type=int, default=8)
    t.add_argument("--min-len", type=int, default=4, help="답으로 배울 줄의 최소 글자 수")
    t.add_argument("--ctx", type=int, default=3, help="앞 메시지 몇 줄을 보고 답할지 (단톡방은 멀리 있는 줄일수록 상관이 적다)")
    t.add_argument("--max-samples", type=int, default=6000, help="데이터셋당 학습 예시 수 상한")
    t.add_argument("--keep", type=float, default=0.5, help="문맥 관련도가 높은 줄만 이 비율만큼 학습에 쓴다 (1.0 = 거르지 않음)")
    t.add_argument("--replay-ratio", type=float, default=0.25, help="공개 일상 대화를 이 비율만큼 섞어 대화 능력을 유지 (0 = 안 섞음)")
    t.add_argument("--replay-dataset", default="nayohan/141_korean_multi_session_dialogue")
    t.add_argument("--replay-dialogs", type=int, default=1500)
    t.add_argument("--max-len", type=int, default=256)
    t.add_argument("--micro-batch", type=int, default=4)
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--device", default=None)
    b = sub.add_parser("pretrain", help="1단계: 공개 일상 대화로 기본 대화 모델 만들기")
    b.add_argument("--dataset", default="nayohan/141_korean_multi_session_dialogue", help="Hugging Face 대화 데이터")
    b.add_argument("--out", required=True, help="기본 대화 모델 저장 폴더 (약 3GB)")
    b.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    b.add_argument("--max-dialogs", type=int, default=8000)
    b.add_argument("--per-dialog", type=int, default=2, help="대화 하나에서 뽑을 답 차례 수")
    b.add_argument("--epochs", type=int, default=1)
    b.add_argument("--lr", type=float, default=1e-4)
    b.add_argument("--lora-r", type=int, default=16)
    b.add_argument("--max-len", type=int, default=512)
    b.add_argument("--micro-batch", type=int, default=2)
    b.add_argument("--seed", type=int, default=0)
    b.add_argument("--device", default=None)
    e = sub.add_parser("eval", help="실제 대화 앞부분에 챗봇들이 답하게 하고 숫자로 비교 + 사람 평가 화면")
    e.add_argument("--abc-dir", required=True)
    e.add_argument("--out", required=True)
    e.add_argument("--n", type=int, default=200, help="비교할 대화 수")
    e.add_argument("--max-new", type=int, default=60)
    e.add_argument("--temp", type=float, default=0.7)
    e.add_argument("--seed", type=int, default=0)
    e.add_argument("--device", default=None)
    k = sub.add_parser("talk", help="기본 대화 모델과 직접 대화 (1단계 결과 확인용)")
    k.add_argument("--model", required=True, help="pretrain 으로 만든 폴더 (또는 허브 id)")
    k.add_argument("--text", nargs="*", default=None, help="이 문장들을 각각 보내 보고 끝냄 (없으면 대화형)")
    k.add_argument("--system", default=BASE_SYSTEM)
    k.add_argument("--max-new", type=int, default=60)
    k.add_argument("--temp", type=float, default=0.7)
    k.add_argument("--device", default=None)
    c = sub.add_parser("chat")
    c.add_argument("--out", required=True)
    c.add_argument("--cli", action="store_true", help="브라우저 대신 터미널")
    c.add_argument("--max-new", type=int, default=60)
    c.add_argument("--temp", type=float, default=0.7)
    c.add_argument("--port", type=int, default=7862)
    c.add_argument("--device", default=None)
    a = ap.parse_args()
    if a.cmd == "train":
        a.datasets = [d for d in a.datasets.upper() if d in "ABC"]
        train(a)
    elif a.cmd == "pretrain":
        pretrain(a)
    elif a.cmd == "talk":
        talk(a)
    elif a.cmd == "eval":
        evaluate(a)
    else:
        chat(a)


if __name__ == "__main__":
    main()
