#!/usr/bin/env python3
"""채팅 시연용 모델: 대화형(Instruct) 모델을 A/B/C 카톡 데이터로 각각 LoRA 학습해, 말을 걸면 답하는 챗봇 3개를 만든다.

논문 실험(run_all.py)과는 별개다. 논문은 데이터 효과만 보려고 기본(base) 모델을 쓰고, 이 도구는 시연용으로
대화형 모델에 "앞 대화를 보고 다음 카톡을 보내는" 방식을 가르친다.

  python tools/chat_demo.py train --abc-dir C:\\ksef_data\\ksef_v5 --out C:\\ksef_data\\chat_demo
  python tools/chat_demo.py chat --out C:\\ksef_data\\chat_demo            # 브라우저 (pip install gradio, 이 PC 에서만)
  python tools/chat_demo.py chat --out C:\\ksef_data\\chat_demo --cli      # 터미널

학습 예시 하나 = 앞의 메시지 --ctx 줄(사용자 차례) -> 다음 메시지 한 줄(모델 차례).
채팅 화면은 내가 보낸 메시지를 같은 방식으로 넣고, 학습 전 모델·A·B·C 가 각각 답한 것을 나란히 보여 준다.
A 모델은 실제 대화와 개인정보를 학습했다. --out 은 저장소 밖에 두고, 화면과 모델 폴더를 어디에도 올리지 말 것.
"""
import argparse
import json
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


def prompt_ids(tok, history):
    msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": "\n".join(history)}]
    return tok.encode(tok.t.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True))


JAMO = re.compile(r"[ㄱ-ㆎ]")
TAG = re.compile(r"\[[A-Z]+\]")


def good_reply(t, min_len):
    """답으로 배울 만한 줄: 너무 짧거나(ㅇㅇ, ㅋㅋ) 자모·태그뿐인 줄은 뺀다. 이런 줄이 많으면 챗봇이 의미 없는 말만 한다."""
    t = t.strip()
    core = TAG.sub("", t)
    syl = len(re.findall(r"[가-힣]", core))
    return len(t) >= min_len and syl >= 2 and len(JAMO.findall(core)) <= syl


def make_items(tok, lines, ctx, max_len, n, seed, min_len=4):
    rng = random.Random(seed)
    idx = [i for i in range(1, len(lines)) if good_reply(lines[i], min_len)]
    rng.shuffle(idx)
    items = []
    for i in idx[:n]:
        t = tok.encode(lines[i].strip()) + [tok.eos_id]
        hist = [x for x in lines[max(0, i - ctx):i] if x.strip()]
        p = prompt_ids(tok, hist)
        while len(p) + len(t) > max_len and len(hist) > 1:  # 길면 앞 대화를 줄인다 (시스템 문구는 자르지 않음)
            hist = hist[1:]
            p = prompt_ids(tok, hist)
        if len(p) + len(t) <= max_len:
            items.append((p + t, len(p)))
    return items, len(idx)


def train(a):
    device = a.device or ("cuda" if torch.cuda.is_available() else "cpu")
    lcfg = {"method": "lora", "lora": {"r": a.lora_r, "alpha": 2 * a.lora_r, "dropout": 0.05}, "lr": a.lr, "epochs": a.epochs,
            "batch_size": 8, "micro_batch_size": a.micro_batch, "max_len": a.max_len}
    mcfg = {"id": "chat-demo", "hub": a.model}
    for ds in a.datasets:
        d = os.path.join(a.out, ds)
        if os.path.exists(os.path.join(d, "ksef_lm.json")):
            print(f"[{ds}] 이미 있음, 건너뜀: {d}")
            continue
        lines = read(os.path.join(find_dir(a.abc_dir, NAMES[ds]), "train.jsonl"))
        lm.set_seed(a.seed)
        tok, model = lm.load_model(mcfg, lcfg, device)
        items, usable = make_items(tok, lines, a.ctx, a.max_len, a.max_samples, a.seed, a.min_len)
        print(f"[{ds}] 답으로 쓸 만한 줄 {usable}개 중 학습 예시 {len(items)}개, {a.epochs} epoch, lr {a.lr}, LoRA r {a.lora_r} ({a.model})",
              flush=True)
        lm.train(model, items, tok, lcfg, device, a.seed, print)
        lm.save_model(model, mcfg, lcfg, ds, a.seed, d)
        json.dump({"system": SYSTEM, "ctx": a.ctx, "epochs": a.epochs, "lr": a.lr, "lora_r": a.lora_r, "min_len": a.min_len,
                   "examples": len(items)}, open(os.path.join(d, "chat_demo.json"), "w"), ensure_ascii=False)
        print(f"[{ds}] 저장: {d}", flush=True)
        del model
        if device.startswith("cuda"):
            torch.cuda.empty_cache()


@torch.no_grad()
def reply(tok, entries, history, device, max_new, temp):
    ids = torch.tensor([prompt_ids(tok, history)], device=device)
    out = {}
    for name, (model, adapter) in entries.items():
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


def chat(a):
    device = a.device or ("cuda" if torch.cuda.is_available() else "cpu")
    dirs = [os.path.join(a.out, ds) for ds in "ABC" if os.path.exists(os.path.join(a.out, ds, "ksef_lm.json"))]
    if not dirs:
        raise SystemExit(f"{a.out} 에 학습된 모델이 없습니다. 먼저 train 을 실행하세요.")
    ctx = json.load(open(os.path.join(dirs[0], "chat_demo.json"), encoding="utf-8"))["ctx"]
    tok, entries = lm.load_trained(dirs, device)
    names = list(entries)

    if a.cli:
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
            history = (history + [t])[-ctx:]
            for n, v in reply(tok, entries, history, device, a.max_new, a.temp).items():
                print(f"  [{LABEL.get(n, n)}] {v}")
        return

    try:
        import gradio as gr
    except ImportError:
        raise SystemExit("pip install gradio 후 다시 실행하세요")
    with gr.Blocks(title="KSEF 챗봇 비교") as ui:
        gr.Markdown("메시지를 보내면 학습 전 모델과 A(원본)·B(마스킹)·C(가명)로 학습한 모델이 각각 답합니다. "
                    "A 모델은 실제 대화와 개인정보를 학습했으니 화면을 공유하지 마세요.")
        state = gr.State([])
        log = gr.Textbox(label="지금까지 보낸 메시지", lines=4, interactive=False)
        inp = gr.Textbox(label="메시지", placeholder="예: 야 내일 뭐함?")
        outs = [gr.Textbox(label=LABEL.get(n, n)) for n in names]
        with gr.Row():
            send = gr.Button("보내기", variant="primary")
            reset = gr.Button("대화 초기화")

        def go(t, hist):
            hist = (hist + [t.strip()])[-ctx:] if t.strip() else hist
            r = reply(tok, entries, hist, device, a.max_new, a.temp) if hist else {n: "" for n in names}
            return [hist, "\n".join(hist), ""] + [r[n] for n in names]

        send.click(go, [inp, state], [state, log, inp] + outs)
        inp.submit(go, [inp, state], [state, log, inp] + outs)
        reset.click(lambda: [[], ""] + ["" for _ in names], None, [state, log] + outs)
    ui.launch(server_name="127.0.0.1", server_port=a.port, share=False)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--abc-dir", required=True, help="오리지널/제거/치환 폴더가 있는 곳 (예: ksef_v5)")
    t.add_argument("--out", required=True, help="모델 저장 폴더 (저장소 밖)")
    t.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    t.add_argument("--datasets", default="ABC")
    t.add_argument("--epochs", type=int, default=1, help="많을수록 카톡 말투를 강하게 따라 하지만 대화 능력을 잃기 쉽다")
    t.add_argument("--lr", type=float, default=5e-5, help="낮을수록 원래 대화형 모델의 능력을 덜 잃는다")
    t.add_argument("--lora-r", type=int, default=8)
    t.add_argument("--min-len", type=int, default=4, help="답으로 배울 줄의 최소 글자 수")
    t.add_argument("--ctx", type=int, default=6, help="앞 메시지 몇 줄을 보고 답할지")
    t.add_argument("--max-samples", type=int, default=6000, help="데이터셋당 학습 예시 수")
    t.add_argument("--max-len", type=int, default=256)
    t.add_argument("--micro-batch", type=int, default=4)
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--device", default=None)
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
    else:
        chat(a)


if __name__ == "__main__":
    main()
