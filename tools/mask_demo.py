#!/usr/bin/env python3
"""최종 비식별화 모델 확인용 웹 화면: 직접 넣은 문장에서 찾은 개인정보와 마스킹·가명 치환 결과를 본다 (이 PC 에서만 열림).

  python tools/mask_demo.py --names C:\\ksef_data\\names\\names_v3.json --a-ner ./ner_v2_chat --b-ner ./ner_v5_mix2
  python tools/mask_demo.py ... --cli                       # 브라우저 대신 터미널
  python tools/mask_demo.py ... --columns final,nodict,a     # 보여 줄 칸 고르기

칸 (--columns, 기본 final,nodict):
  final   최종 방식: 이름 사전 + 두 NER(a, b) 확률 평균. 사전 이름은 항상, 애매한 단어는 두 모델의 평균 인명 확률이
          기준(--avg-thresh, 기본 0.6) 이상일 때, 사전에 없는 것은 버림
          (= C 데이터를 만든 make_abc --ner a --ner2 b --avg-thresh 0.6 --strict-names)
  agree   이전 최종 방식: 사전 + 두 NER 합의 (사전에 없는 것은 두 모델이 모두 찾을 때만)
  nodict  사전 없이 두 NER 확률 평균만 (처음 보는 대화에서 어떻게 동작하는지 보기)
  a       a NER + 사전 (기본 모드, 재현율 우선)
  b       b NER + 사전 (엄격 모드, 정밀도 우선)
각 칸마다: 찾은 개인정보 표시(사전 / NER / 정규식 구분), 마스킹 결과(B 데이터 방식), 가명 치환 결과(C 데이터 방식, 가명 v2).
가명은 이 화면 전용 임시 키로 만든다(실제 데이터의 secret.key 를 쓰지 않으므로 실제 데이터의 가명과 다르다).
입력한 문장은 저장하지 않는다. 화면에 실제 이름이 보일 수 있으니 공유하지 말 것.
"""
import argparse
import html
import os
import re
import secrets
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from make_abc import tag_replace  # noqa: E402
from pipeline.pii import Detector, Pseudonymizer, apply, load_names  # noqa: E402

COLORS = {"사전": "#cdeedd", "NER": "#d6e4ff", "정규식": "#ffe2c6"}
EXAMPLES = ["민수야 내일 지연이랑 피시방 가자 ㅋㅋ", "야야야 ㅇㅃㄴ 김하늘 번호 010-1234-5678 맞지?",
            "기차가 지연돼서 늦을 듯", "@보람 이메일 abc123@naver.com 으로 보내 줘", "오늘 담임쌤이 철수 불렀대"]


def analyze(text, det, pseudo, name_rx):
    """-> (구간 [(시작, 끝, 유형, 출처)], 마스킹 결과, 가명 결과)."""
    spans = det.detect_many([text])[0]
    dict_hits = {(m.start(), m.end()) for m in name_rx.finditer(text)} if name_rx else set()
    tagged = [(s, e, lab, "정규식" if lab != "PER" else ("사전" if (s, e) in dict_hits else "NER")) for s, e, lab in spans]
    return tagged, tag_replace(text, spans), apply(text, spans, "pseudo", pseudo)[0]


def highlight(text, tagged):
    out, last = [], 0
    for s, e, lab, src in tagged:
        out.append(html.escape(text[last:s]))
        out.append(f'<mark style="background:{COLORS[src]};padding:0 2px;border-radius:3px" title="{lab} · {src}">'
                   f'{html.escape(text[s:e])}<sub style="font-size:10px;color:#555"> {src}</sub></mark>')
        last = e
    out.append(html.escape(text[last:]))
    return '<div style="font-size:18px;line-height:1.9;white-space:pre-wrap">' + "".join(out) + "</div>"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--names", required=True, help="검수한 이름 사전 names.json")
    ap.add_argument("--a-ner", default="./ner_v2_chat")
    ap.add_argument("--b-ner", default="./ner_v5_mix2")
    ap.add_argument("--a-bias", type=float, default=0.0)
    ap.add_argument("--b-bias", type=float, default=0.0)
    ap.add_argument("--avg-thresh", type=float, default=0.6, help="두 NER 확률 평균의 기준값 (eval_gold 로 고른 값)")
    ap.add_argument("--columns", default="final,nodict", help="쉼표로: final, agree, nodict, a, b")
    ap.add_argument("--port", type=int, default=7864)
    ap.add_argument("--cli", action="store_true")
    ap.add_argument("--open", action="store_true", help="화면이 뜨면 브라우저를 자동으로 연다")
    ap.add_argument("--device", default=None)
    a = ap.parse_args()

    import torch
    from pipeline.ner import AvgTagger, HFTagger
    device = a.device or ("cuda" if torch.cuda.is_available() else "cpu")
    names = load_names(a.names)
    exact = sorted((n for n in names["names"] if len(n) >= 2), key=len, reverse=True)
    name_rx = re.compile("|".join(map(re.escape, exact))) if exact else None
    key = secrets.token_bytes(32)  # 화면 전용 임시 키
    taggers = {}
    for side, path, bias in (("A", a.a_ner, a.a_bias), ("B", a.b_ner, a.b_bias)):
        taggers[side] = HFTagger({"person_labels": ["PS", "PER"], "ps_bias": bias, "max_len": 256}, device)
        taggers[side].load(path)
    na, nb = os.path.basename(a.a_ner.rstrip("/\\")), os.path.basename(a.b_ner.rstrip("/\\"))
    new_ps = lambda: Pseudonymizer(key, names["names"], style="v2")
    empty = {"names": set(), "ambiguous": set(), "not_names": set()}
    avg = lambda: AvgTagger([taggers["A"], taggers["B"]], a.avg_thresh)
    make = {
        "final": (f"최종 · 사전 + {na}·{nb} 확률 평균 {a.avg_thresh:g} (엄격)",
                  lambda: Detector(avg(), names=names, strict=True)),
        "agree": (f"이전 · {na}+{nb} 합의 + 사전",
                  lambda: Detector(taggers["A"], names=names, ner2=taggers["B"], unreviewed="agree", ambiguous_by="both")),
        "nodict": (f"사전 없이 · {na}·{nb} 확률 평균 {a.avg_thresh:g}",
                   lambda: Detector(avg(), names=empty)),
        "a": (f"{na} + 사전 (기본)", lambda: Detector(taggers["A"], names=names)),
        "b": (f"{nb} + 사전 (엄격)", lambda: Detector(taggers["B"], names=names, strict=True)),
    }
    cols = [c.strip() for c in a.columns.split(",") if c.strip()]
    bad = [c for c in cols if c not in make]
    if bad:
        ap.error(f"모르는 칸: {bad} (final, agree, nodict, a, b 중에서)")
    sides = {c: (make[c][1](), new_ps()) for c in cols}
    title = {c: make[c][0] for c in cols}

    if a.cli:
        print("문장을 입력하세요 (빈 줄이나 /q 로 종료).")
        while True:
            try:
                t = input("> ")
            except EOFError:
                break
            if not t.strip() or t.strip() == "/q":
                break
            for side, (det, ps) in sides.items():
                tagged, masked, pseudo = analyze(t, det, ps, name_rx)
                found = ", ".join(f"{t[s:e]}({src})" for s, e, _, src in tagged) or "없음"
                print(f"  [{title[side]}]\n    찾음: {found}\n    마스킹: {masked}\n    가명: {pseudo}")
        return

    try:
        import gradio as gr
    except ImportError:
        raise SystemExit("pip install gradio 후 다시 실행하세요")

    def run(t):
        out = []
        for side in sides:
            det, ps = sides[side]
            tagged, masked, pseudo = analyze(t, det, ps, name_rx)
            out += [highlight(t, tagged), masked, pseudo]
        return out

    with gr.Blocks(title="마스킹 확인") as ui:
        gr.Markdown("문장을 넣으면 각 방식이 찾은 개인정보와 마스킹·가명 치환 결과를 보여 줍니다. "
                    "색: 초록 = 이름 사전, 파랑 = NER 판단, 주황 = 정규식(전화·이메일 등). "
                    "입력은 저장하지 않으며, 가명은 이 화면 전용 임시 키로 만듭니다. 화면을 공유하지 마세요.")
        inp = gr.Textbox(label="문장 (여러 줄 가능)", lines=3, placeholder=EXAMPLES[0])
        btn = gr.Button("확인", variant="primary")
        outs = []
        with gr.Row():
            for side in sides:
                with gr.Column():
                    gr.Markdown(f"### {title[side]}")
                    outs += [gr.HTML(), gr.Textbox(label="마스킹 (B 데이터 방식)"), gr.Textbox(label="가명 치환 (C 데이터 방식)")]
        gr.Examples(EXAMPLES, inp)
        btn.click(run, inp, outs)
        inp.submit(run, inp, outs)
    ui.launch(server_name="127.0.0.1", server_port=a.port, share=False, inbrowser=a.open)


if __name__ == "__main__":
    main()
