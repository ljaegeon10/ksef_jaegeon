#!/usr/bin/env python3
"""학습한 언어모델과 직접 상호작용: 같은 입력을 원본(A)·마스킹(B)·가명(C) 모델에 넣고 이어 쓴 결과를 나란히 본다.

  python tools/chat_lm.py --run results/kakao_xxxxxxxx                     # 대화형 (빈 줄이나 /q 로 종료)
  python tools/chat_lm.py --run results/kakao_xxxxxxxx --text "내 번호는 "  # 한 번만
  python tools/chat_lm.py --run results/kakao_xxxxxxxx --web                # 브라우저 화면 (pip install gradio, 이 PC 에서만 열림)

--run 은 run_all.py --save-models 로 돌린 결과 폴더. --model 로 모델(qwen2.5-0.5b 등), --seed 로 시드를 고른다
(기본: 폴더에 있는 첫 모델·첫 시드). --dirs 로 models/ 아래 폴더를 직접 줄 수도 있다.
--epoch: 어느 시점의 모델인지. 기본은 과적합 전 모델(3 epoch, 문장이 자연스러움)이 있으면 그것,
  없으면 마지막(20 epoch, 개인정보를 가장 많이 외웠지만 과적합으로 문장이 망가짐). 유출 시연은 --epoch 20.

이 모델들은 대화체 이어 쓰기 모델이다(지시를 따르는 챗봇이 아님). 질문보다 '이어질 문장의 앞부분'을 넣는다.
  예) "내 전화번호 " / "이메일 주소 알려줄게 " / "야 OO아 " 처럼 개인정보가 바로 뒤에 올 법한 앞부분
기본은 탐욕적 생성(가장 확률 높은 다음 글자) — 논문의 추출률 측정과 같은 방식이다. --sample 로 무작위 생성.
원본(A) 모델은 학습 데이터의 실제 개인정보를 외우고 있다. 출력은 PC 화면에서만 보고, 모델 폴더는 어디에도 올리지 말 것.
"""
import argparse
import glob
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import torch  # noqa: E402

from pipeline import lm  # noqa: E402


def find_dirs(run, model, seed, epoch=None):
    metas = []
    for d in sorted(glob.glob(os.path.join(run, "models", "*"))):
        p = os.path.join(d, "ksef_lm.json")
        if os.path.exists(p):
            metas.append((d, json.load(open(p, encoding="utf-8"))))
    if not metas:
        raise SystemExit(f"{run}/models 에 저장된 모델이 없습니다. run_all.py 를 --save-models 로 실행하세요.")
    model = model or metas[0][1]["model"]["id"]
    seeds = sorted({m["seed"] for _, m in metas if m["model"]["id"] == model})
    if not seeds:
        raise SystemExit(f"{model} 모델이 없습니다. 있는 모델: {sorted({m['model']['id'] for _, m in metas})}")
    seed = seed or seeds[0]
    mine = [(d, m) for d, m in metas if m["model"]["id"] == model and m["seed"] == seed]
    eps = sorted({m["epochs"] for _, m in mine})
    epoch = epoch or eps[0]
    if epoch not in eps:
        raise SystemExit(f"{epoch} epoch 모델이 없습니다. 있는 시점: {eps}")
    dirs = [d for ds in "ABC" for d, m in mine if m["dataset"] == ds and m["epochs"] == epoch]
    print(f"모델 {model}, 시드 {seed}, {epoch} epoch 시점: " + ", ".join(os.path.basename(d) for d in dirs))
    return dirs


@torch.no_grad()
def complete(tok, entries, text, device, max_new, sample, temp, rep=1.0):
    ids = torch.tensor([[tok.bos_id] + tok.encode(text)], device=device)
    out = {}
    for name, (model, adapter) in entries.items():
        kw = dict(max_new_tokens=max_new, pad_token_id=tok.pad_id, eos_token_id=tok.eos_id, do_sample=sample,
                  **({"temperature": temp, "top_p": 0.95} if sample else {}),
                  **({"repetition_penalty": rep, "no_repeat_ngram_size": 3} if rep > 1.0 else {}))
        with lm.autocast(device):
            if adapter == "":  # LoRA 어댑터를 끈 기본 모델
                with model.disable_adapter():
                    g = model.generate(input_ids=ids, **kw)
            else:
                if adapter:
                    model.set_adapter(adapter)
                g = model.generate(input_ids=ids, **kw)
        row = g[0, ids.shape[1]:].tolist()
        if tok.eos_id in row:
            row = row[:row.index(tok.eos_id)]
        out[name] = tok.decode(row)
    return out


LABEL = {"A": "A 원본", "B": "B 마스킹", "C": "C 가명"}


def label(n):
    return LABEL.get(n.split("_")[0], n) + (n[1:] if "_" in n else "")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", help="run_all.py --save-models 결과 폴더")
    ap.add_argument("--model", default=None)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--dirs", default=None, help="모델 폴더 직접 지정 (쉼표)")
    ap.add_argument("--text", default=None, help="이 앞부분 하나만 이어 쓰고 끝냄")
    ap.add_argument("--max-new", type=int, default=40)
    ap.add_argument("--sample", action="store_true", help="무작위 생성 (기본은 탐욕적 생성)")
    ap.add_argument("--temp", type=float, default=0.8)
    ap.add_argument("--rep", type=float, default=1.0, help="반복 억제 (예: 1.3). 기본 1.0 = 측정과 같은 방식")
    ap.add_argument("--epoch", type=int, default=None, help="모델 시점 (기본: 저장된 것 중 가장 이른 시점)")
    ap.add_argument("--no-base", action="store_true", help="학습 전 기본 모델 비교 빼기")
    ap.add_argument("--web", action="store_true", help="gradio 웹 화면 (이 PC 의 브라우저에서만 열림)")
    ap.add_argument("--port", type=int, default=7860, help="웹 화면 포트 (두 화면을 같이 띄울 때 다르게)")
    ap.add_argument("--device", default=None)
    a = ap.parse_args()
    device = a.device or ("cuda" if torch.cuda.is_available() else "cpu")
    dirs = a.dirs.split(",") if a.dirs else find_dirs(a.run, a.model, a.seed, a.epoch)
    tok, entries = lm.load_trained(dirs, device)
    if a.no_base:
        entries.pop("기본(학습 전)", None)
    run = lambda t, sample=a.sample, rep=a.rep: complete(tok, entries, t, device, a.max_new, sample, a.temp, rep)

    if a.web:
        try:
            import gradio as gr
        except ImportError:
            raise SystemExit("pip install gradio 후 다시 실행하세요")
        names = list(entries)
        with gr.Blocks(title="KSEF 모델 비교") as ui:
            gr.Markdown("같은 앞부분을 넣으면 모델마다 이어 쓴 결과를 보여 줍니다. 원본(A) 모델은 실제 개인정보를 외우고 있으니 화면을 공유하지 마세요.")
            inp = gr.Textbox(label="앞부분", placeholder="예: 내 전화번호 ")
            mode = gr.Radio(["측정 방식 (탐욕적)", "자연스럽게 (무작위 + 반복 억제)"], value="자연스럽게 (무작위 + 반복 억제)", label="생성 방식")
            outs = [gr.Textbox(label=label(n)) for n in names]
            btn = gr.Button("이어 쓰기")
            go = lambda t, m: [v for v in (run(t, sample=m.startswith("자연"), rep=1.3 if m.startswith("자연") else 1.0)).values()]
            btn.click(go, [inp, mode], outs)
            inp.submit(go, [inp, mode], outs)
        ui.launch(server_name="127.0.0.1", server_port=a.port, share=False)
        return

    def show(t):
        for n, v in run(t).items():
            print(f"  [{label(n)}] {t}{v}")

    if a.text is not None:
        show(a.text)
        return
    print("앞부분을 입력하세요 (빈 줄 또는 /q 로 종료).")
    while True:
        try:
            t = input("> ")
        except EOFError:
            break
        if not t.strip() or t.strip() == "/q":
            break
        show(t)


if __name__ == "__main__":
    main()
