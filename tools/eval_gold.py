#!/usr/bin/env python3
"""사람이 단 카톡 정답(gold.json)으로 이름 탐지를 공정하게 평가한다.

  python tools/eval_gold.py --src C:\\ksef_data\\ksef_clean --gold C:\\ksef_data\\gold\\gold.json \\
      --ner v2=./ner_v2_chat,old=C:\\경로\\checkpoint-XXXX --names C:\\ksef_data\\names\\names.json --split dev

각 NER 마다 세 가지를 잰다.
  NER 단독        모델 출력 그대로
  NER + 필터      채팅체 오탐 규칙(ㅇㅃㄴ, 야야야 …)을 거친 것
  NER + 사전      실제 파이프라인 (검수한 이름 사전 + NER + 필터, make_abc.py --names 와 같음)
  NER + 사전(엄격) 사전에 없는(검수 안 된) NER 판단은 버림 (make_abc.py --names --strict-names 와 같음)
--ner 의 경로는 모델 폴더면 되고, Hugging Face 캐시 폴더(models--소유자--이름/snapshots/<해시>)도 된다.
점수: 이름 구간이 정답과 정확히 같을 때만 맞음(정확), 겹치기만 해도 맞음(겹침) 두 가지.
--split dev 로 설정(ps_bias 등)을 고르고, test 는 마지막에 한 번만 잴 것. --sweep 은 dev 에서만 쓸 것.
--avg v2+v5 --avg-thresh 0.3,0.4,0.5 : 두 모델의 인명 확률 평균으로 판단하는 방식 (기준값은 dev 에서 고름).
--verify Qwen/Qwen2.5-7B-Instruct --verify-4bit : NER 후보를 로컬 LLM 이 다시 판단하는 2단계 방식 (사전 없이, 처음 보는 대화용).
  --verify-diag : LLM 이 진짜 이름과 오탐에 준 점수 분포, 버린 진짜 이름의 꼴을 숫자로 본다.
  --verify-style base,balanced / --verify-context 2,6 / --verify-keep off,0.95,0.9 : 질문 방식, 앞 문맥 줄 수, 'NER 이 확신하는
    후보는 LLM 에 맡기지 않기'를 격자로 비교 (dev/all 에서만). --pick-recall 0.886 : 재현율이 그 이상인 행 중 F1 최고를 규칙으로 고름.
출력에는 숫자만 나오고 이름·대화는 나오지 않는다.
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gold_label import line_hash  # noqa: E402
from make_abc import find_dir, read  # noqa: E402
from pipeline.name_filter import is_not_name  # noqa: E402
from pipeline.pii import Detector, load_names, promote_ambiguous  # noqa: E402


def strip(t, s, e):
    x = t[s:e]
    if not x.strip():
        return None
    s += len(x) - len(x.lstrip())
    return s, s + len(x.strip())


WEIGHTS = None  # --strata-abc: 줄마다 '이 줄이 대표하는 전체 데이터의 줄 수' (층별 표본 보정)


def score(gold, pred):
    """gold, pred: 줄마다 (시작, 끝) 리스트. 정확 일치와 겹침 일치 P/R/F1.
    WEIGHTS 가 있으면 전체 데이터 기준 추정치(wP, wR, wF1)도 함께 낸다."""
    def f(pr, rc):
        return 2 * pr * rc / (pr + rc) if pr + rc else 0.0

    def count(ws):
        tp = ng = npd = otp_p = otp_g = 0.0
        for g, p, w in zip(gold, pred, ws):
            g, p = set(map(tuple, g)), set(map(tuple, p))
            ng += w * len(g)
            npd += w * len(p)
            tp += w * len(g & p)
            otp_p += w * sum(any(s < y and x < e for x, y in g) for s, e in p)
            otp_g += w * sum(any(s < y and x < e for x, y in p) for s, e in g)
        return tp, ng, npd, otp_p, otp_g

    tp, ng, npd, otp_p, otp_g = count([1] * len(gold))
    P, Rc = tp / max(1, npd), tp / max(1, ng)
    oP, oR = otp_p / max(1, npd), otp_g / max(1, ng)
    r = {"P": P, "R": Rc, "F1": f(P, Rc), "P_overlap": oP, "R_overlap": oR, "F1_overlap": f(oP, oR),
         "gold": int(ng), "pred": int(npd)}
    if WEIGHTS is not None:
        tp, ng, npd, _, _ = count(WEIGHTS)
        wP, wR = tp / max(1e-9, npd), tp / max(1e-9, ng)
        r.update({"wP": wP, "wR": wR, "wF1": f(wP, wR)})
    return r


def analyze(lines, gold, pred, nd):
    """틀린 곳을 원인별로 나눈다 -> (원인별 개수, [(원인, 줄, 시작, 끝)])."""
    from collections import Counter
    cats, items = Counter(), []
    for t, g, p in zip(lines, gold, pred):
        g, p = set(map(tuple, g)), set(map(tuple, p))
        for s, e in sorted(p - g):
            x = t[s:e]
            if any(s < y and x0 < e for x0, y in g):
                c = "오탐: 이름 범위가 어긋남"
            elif x in nd["names"]:
                c = "오탐: 사전 이름인데 이 문장에서는 이름이 아님"
            elif x in nd["ambiguous"]:
                c = "오탐: 애매 단어를 NER 이 이름으로 봄"
            else:
                c = "오탐: 사전에 없는 것을 NER 이 이름으로 봄"
            cats[c] += 1
            items.append((c, t, s, e))
        for s, e in sorted(g - p):
            x = t[s:e]
            if any(s < y and x0 < e for x0, y in p):
                c = "놓침: 이름 범위가 어긋남"
            elif x in nd["not_names"]:
                c = "놓침: 사전에서 '아님'으로 분류된 이름"
            elif x in nd["ambiguous"]:
                c = "놓침: 애매 단어인데 NER 이 안 잡음"
            elif x in nd["names"]:
                c = "놓침: 사전 이름인데 안 잡힘"
            else:
                c = "놓침: 사전에 없고 NER 도 놓침 (또는 한 모델만 찾음)"
            cats[c] += 1
            items.append((c, t, s, e))
    return cats, items


def write_errors(path, items, title):
    import html as H
    by = {}
    for c, t, s, e in items:
        by.setdefault(c, []).append(f"<li>{H.escape(t[:s])}<mark>{H.escape(t[s:e])}</mark>{H.escape(t[e:])}</li>")
    body = "".join(f"<h2>{H.escape(c)} ({len(v)})</h2><ul>{''.join(v)}</ul>" for c, v in sorted(by.items()))
    open(path, "w", encoding="utf-8").write(
        f"<!doctype html><meta charset=utf-8><title>틀린 곳</title><style>body{{font:16px/1.7 sans-serif;max-width:900px;"
        f"margin:auto;padding:16px}}mark{{background:#ffd9a8}}h2{{font-size:18px}}</style><h1>{H.escape(title)}</h1>"
        f"<p>주황 = 틀린 자리. 실제 대화가 보이니 PC 에서만 볼 것.</p>{body}")


PARTICLES_AFTER = ("이가", "이는", "이랑", "이를", "이도", "이한테", "이의", "이네", "한테", "에게", "가", "는", "은", "를", "을",
                   "랑", "도", "의", "이", "와", "과", "만", "네", "께")
TITLES_AFTER = ("언니", "오빠", "누나", "형", "쌤", "선생님", "선배", "후배", "씨", "님", "군", "양", "이모", "삼촌")


def name_shape(t, s, e):
    """정답 이름 하나의 꼴 -> (길이, 뒤에 붙는 말, 문장 안 위치). 이름 글자는 쓰지 않는다."""
    n = e - s
    length = "1글자" if n == 1 else "2글자" if n == 2 else "3글자" if n == 3 else "4글자 이상"
    rest = t[e:]
    r0 = rest.lstrip()
    hangul = lambda ch: "가" <= ch <= "힣"
    if rest[:1] in ("아", "야") and not (len(rest) > 1 and hangul(rest[1])):
        after = "부르는 말 (아/야)"
    elif any(r0.startswith(x) for x in TITLES_AFTER):
        after = "호칭 (언니·씨·님 등)"
    elif any(rest.startswith(x) and not (len(rest) > len(x) and hangul(rest[len(x)])) for x in PARTICLES_AFTER):
        after = "조사 (가·는·랑·한테 등)"
    elif not r0 or not hangul(rest[:1]):
        after = "뒤에 아무것도 없음 (공백·문장 끝·기호)"
    else:
        after = "그 밖의 글자가 바로 붙음"
    pos = "문장 처음" if not t[:s].strip() else "문장 끝" if not r0.strip(" .!?~ㅋㅎㅠㅜ") else "문장 중간"
    return length, after, pos


def print_breakdown(lines, gold, preds):
    """놓친 이름이 어떤 꼴인지: 꼴마다 (정답 수, 모델별 재현율 정확/겹침). 숫자만 출력."""
    from collections import defaultdict
    labels = list(preds)
    for axis, title in ((0, "이름 길이"), (1, "뒤에 붙는 말"), (2, "문장 안 위치")):
        tot = defaultdict(int)
        hit = {lab: defaultdict(lambda: [0, 0]) for lab in labels}
        for k, (t, g) in enumerate(zip(lines, gold)):
            for s, e in g:
                c = name_shape(t, s, e)[axis]
                tot[c] += 1
                for lab in labels:
                    p = preds[lab][k]
                    hit[lab][c][0] += (s, e) in set(map(tuple, p))
                    hit[lab][c][1] += any(s < y and x < e for x, y in p)
        w = max(len(c) for c in tot)
        print(f"\n[재현율: {title}별]  각 칸 = 정확 / 겹침")
        print(f"{'':<{w}}  {'정답 수':>6}  " + "  ".join(f"{lab[:26]:>26}" for lab in labels))
        for c in sorted(tot, key=lambda z: -tot[z]):
            cells = "  ".join(f"{hit[lab][c][0] / tot[c]:>12.3f} /{hit[lab][c][1] / tot[c]:>6.3f}      " for lab in labels)
            print(f"{c:<{w}}  {tot[c]:>6}  {cells}")


def span_conf(offs, pr, s, e):
    """후보 [s, e) 의 NER 확신 = 겹치는 토큰들의 평균 인명 확률 (B + I)."""
    v = [pb + pi for (s0, e0), (_, pb, pi) in zip(offs, pr) if s0 < e and s < e0]
    return sum(v) / len(v) if v else 0.0


def _hist(vals, edges):
    out = [0] * (len(edges) - 1)
    for x in vals:
        for b in range(len(edges) - 1):
            if x < edges[b + 1] or b == len(edges) - 2:
                out[b] += 1
                break
    return out


def print_verify_diag(lines, gold_sets, raw, sc, conf, t_min, title):
    """검증기가 무엇을 버리는지 숫자로만 본다 (이름·문장은 출력하지 않음).
    '진짜 이름' = 정답과 정확히 일치하는 후보, '오탐' = 그 밖의 후보."""
    from collections import defaultdict
    items = [((k, s, e), (s, e) in gold_sets[k]) for k, sp in enumerate(raw) for s, e in sp]
    tp = [key for key, ok in items if ok]
    fp = [key for key, ok in items if not ok]
    print(f"\n[검증 진단] {title}: 후보 {len(items)}개 = 진짜 이름 {len(tp)} + 오탐 {len(fp)}")
    def table(name, edges, rows_):
        print(f"  {name:<34}" + "".join(f"{f'{edges[b]:g}~{min(edges[b + 1], 1):g}':>11}" for b in range(len(edges) - 1)))
        for lab, vals in rows_:
            print(f"    {f'{lab} ({len(vals)}개)':<32}" + "".join(f"{n:>11}" for n in _hist(vals, edges)))

    table("LLM 점수 분포", [0, 0.001, 0.01, 0.05, 0.1, 0.3, 0.5, 0.7, 0.9, 1.01],
          [("진짜 이름", [sc[k] for k in tp]), ("오탐", [sc[k] for k in fp])])
    if conf is not None:
        lo_tp, lo_fp = [k for k in tp if sc[k] < t_min], [k for k in fp if sc[k] < t_min]
        table("NER 확신 분포", [0, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99, 1.01],
              [("진짜 이름", [conf[k] for k in tp]), ("오탐", [conf[k] for k in fp]),
               (f"LLM 점수 {t_min:g} 미만 진짜 이름", [conf[k] for k in lo_tp]),
               (f"LLM 점수 {t_min:g} 미만 오탐", [conf[k] for k in lo_fp])])
    for axis, name in ((0, "이름 길이"), (1, "뒤에 붙는 말"), (2, "문장 안 위치")):
        tot, rej = defaultdict(int), defaultdict(int)
        for k, s, e in tp:
            c = name_shape(lines[k], s, e)[axis]
            tot[c] += 1
            rej[c] += sc[(k, s, e)] < t_min
        print(f"  LLM 이 버린 진짜 이름 (점수 {t_min:g} 미만), {name}별: " +
              ", ".join(f"{c} {rej[c]}/{tot[c]}" for c in sorted(tot, key=lambda z: -tot[z])))


REVIEW_FP = [("fp_real", "진짜 오탐 (이름이 아님)"), ("fp_gold_missing", "정답에서 빠진 이름 (정답 누락)"),
             ("fp_boundary", "이름은 맞는데 범위만 다름"), ("unsure", "모르겠음")]
REVIEW_FN = [("fn_real", "진짜 놓침 (이름이 맞음)"), ("fn_gold_wrong", "정답이 틀림 (이름이 아님)"),
             ("fn_boundary", "이름은 맞는데 범위만 다름"), ("unsure", "모르겠음")]


def write_review(path, lines, rows, gold, pred, title, context=2, lines_all=None):
    """틀린 곳마다 사람이 원인을 고르는 화면. 저장하면 review.json (줄 번호·위치·고른 원인)이 내려받아진다.
    실제 대화가 들어 있으므로 PC 에서만 열 것."""
    import html as H
    items = []
    for k, (t, g, p) in enumerate(zip(lines, gold, pred)):
        g, p = set(map(tuple, g)), set(map(tuple, p))
        for kind, spans in (("fp", sorted(p - g)), ("fn", sorted(g - p))):
            for s0, e0 in spans:
                ctx = lines_all[max(0, rows[k]["i"] - context):rows[k]["i"]] if lines_all else []
                items.append({"kind": kind, "i": rows[k]["i"], "h": rows[k]["h"], "s": s0, "e": e0,
                              "pre": t[:s0], "word": t[s0:e0], "post": t[e0:], "ctx": ctx})
    blocks = []
    for n, it in enumerate(items):
        opts = REVIEW_FP if it["kind"] == "fp" else REVIEW_FN
        head = "모델이 이름이라고 함 (정답에는 없음)" if it["kind"] == "fp" else "정답은 이름인데 모델이 놓침"
        ctx = "".join(f"<div class=ctx>{H.escape(c)}</div>" for c in it["ctx"] if c.strip())
        btn = "".join(f"<label><input type=radio name=q{n} value={v}> {H.escape(lab)}</label>" for v, lab in opts)
        blocks.append(f"<div class='it {it['kind']}'><div class=kd>{n + 1}. {head}</div>{ctx}<div class=ln>{H.escape(it['pre'])}"
                      f"<mark>{H.escape(it['word'])}</mark>{H.escape(it['post'])}</div><div class=op>{btn}</div></div>")
    meta = [{k: it[k] for k in ("kind", "i", "h", "s", "e")} for it in items]
    import json as J
    # 같은 내용을 검토 페이지(아티팩트)에서 여는 데이터 파일. 페이지는 이 파일을 브라우저 안에서만 읽는다.
    n_gold = sum(len(g) for g in gold)
    data_path = os.path.splitext(path)[0] + ".data.json"
    J.dump({"title": title, "n_gold": n_gold, "n_pred": sum(len(p) for p in pred), "items": items},
           open(data_path, "w", encoding="utf-8"), ensure_ascii=False)
    open(path, "w", encoding="utf-8").write(f"""<!doctype html><meta charset=utf-8><title>틀린 곳 검토</title>
<style>body{{font:16px/1.6 sans-serif;max-width:900px;margin:auto;padding:16px}}mark{{background:#ffd9a8;padding:0 2px}}
.it{{border:1px solid #ccc;border-radius:8px;padding:10px;margin:10px 0}}.fp .kd{{color:#b45309}}.fn .kd{{color:#1d4ed8}}
.kd{{font-weight:bold}}.ctx{{color:#888;font-size:14px}}.ln{{font-size:18px;margin:4px 0}}.op label{{display:inline-block;margin-right:14px}}
#bar{{position:sticky;top:0;background:#fff;padding:8px 0;border-bottom:1px solid #ddd}}</style>
<div id=bar><b>{H.escape(title)}</b> · 틀린 곳 {len(items)}개 · <span id=done>0</span>개 고름 · <button onclick=save()>저장 (review.json)</button></div>
<p>정답 세트를 달 때와 같은 규칙으로 판단: 사람 이름(별명·연예인·외국인 포함)만 이름, 조사·호칭은 범위에서 뺌. 회색 줄은 바로 앞 대화.
실제 대화가 보이니 PC 에서만 볼 것.</p>{''.join(blocks)}
<script>const M={J.dumps(meta)};
document.addEventListener('change',()=>{{document.getElementById('done').textContent=document.querySelectorAll('input:checked').length}});
function save(){{const out=M.map((m,n)=>{{const c=document.querySelector('input[name=q'+n+']:checked');return Object.assign({{}},m,{{cat:c?c.value:null}})}});
const b=new Blob([JSON.stringify({{title:{J.dumps(title)},items:out}})],{{type:'application/json'}});const a=document.createElement('a');
a.href=URL.createObjectURL(b);a.download='review.json';a.click()}}</script>""")
    return len(items)


def summarize_review(path, gold_rows):
    """review.json -> 원인별 개수와, 정답 세트를 고쳤을 때의 P/R/F1 추정 (숫자만)."""
    from collections import Counter
    d = json.load(open(path, encoding="utf-8"))
    it = d["items"]
    c = Counter((x["kind"], x["cat"]) for x in it)
    n_fp, n_fn = sum(x["kind"] == "fp" for x in it), sum(x["kind"] == "fn" for x in it)
    n_gold = sum(len(r["spans"]) for r in gold_rows)
    tp = n_gold - n_fn
    pred = tp + n_fp
    print(f"\n[검토 요약] {d.get('title', '')}: 오탐 {n_fp}, 놓침 {n_fn}, 정답 이름 {n_gold}, 아직 안 고른 것 {c[('fp', None)] + c[('fn', None)]}")
    for kind, opts in (("fp", REVIEW_FP), ("fn", REVIEW_FN)):
        print("  " + ", ".join(f"{lab} {c[(kind, v)]}" for v, lab in opts))
    f1 = lambda P, R: 2 * P * R / (P + R) if P + R else 0.0
    P, R = tp / max(1, pred), tp / max(1, n_gold)
    # 정답을 고치면: 정답 누락(모델이 맞음) -> 맞힌 것 +1, 정답 +1 / 정답이 틀림 -> 정답 -1 (놓친 것 -1)
    tp2 = tp + c[("fp", "fp_gold_missing")]
    gold2 = n_gold + c[("fp", "fp_gold_missing")] - c[("fn", "fn_gold_wrong")]
    P2, R2 = tp2 / max(1, pred), tp2 / max(1, gold2)
    print(f"  지금 정답 기준       P {P:.3f} R {R:.3f} F1 {f1(P, R):.3f}")
    print(f"  정답 세트를 고치면   P {P2:.3f} R {R2:.3f} F1 {f1(P2, R2):.3f}  (범위 차이는 표의 '겹침' 점수를 볼 것)")


# 이름 뒤에 붙어 함께 잡히기 쉬운 말 (정답 규칙에서는 이름 범위에 넣지 않음). 긴 것부터 맞춘다.
TRIM_SETS = {
    "A": ["이한테", "이랑", "이가", "이는", "이를", "이도", "이의", "이네", "이야", "이"],       # '이' 로 시작하는 것만
    "B": ["이한테", "이랑", "이가", "이는", "이를", "이도", "이의", "이네", "이야", "이",
          "한테", "에게", "랑", "가", "는", "를", "도", "의"],                                  # A + 조사
    "C": ["이한테", "이랑", "이가", "이는", "이를", "이도", "이의", "이네", "이야", "이",
          "한테", "에게", "랑", "가", "는", "를", "도", "의", "아", "야"],                      # B + 부르는 말(아/야)
}


def trim_suffix(t, spans, kind):
    """예측한 이름 끝에 붙은 '이'·조사를 떼어 낸다. 떼고 남은 이름이 2글자 이상일 때만 (민아·준이 같은 짧은 이름 보호)."""
    out = []
    for s0, e0 in spans:
        x = t[s0:e0]
        for suf in TRIM_SETS[kind]:
            if x.endswith(suf) and len(x) - len(suf) >= 2:
                e0 -= len(suf)
                break
        out.append((s0, e0))
    return out


BOUNDARY_SUFFIX = sorted(set(TRIM_SETS["C"]) | {"씨", "님", "은", "을", "아", "야", "형", "누나", "언니", "오빠", "쌤"}, key=len, reverse=True)


def print_boundary(lines, gold, preds):
    """겹치지만 정확히 같지 않은 예측이 어떻게 어긋났는지 (숫자만, 덧붙은 말은 조사·호칭 목록에 있을 때만 보여 줌)."""
    from collections import Counter
    print("\n[범위 어긋남] 정답과 겹치지만 정확히 같지 않은 예측")
    for lab, pred in preds.items():
        kinds, sufs = Counter(), Counter()
        for t, g, p in zip(lines, gold, pred):
            gs = set(map(tuple, g))
            for s0, e0 in p:
                if (s0, e0) in gs:
                    continue
                ov = [(x, y) for x, y in gs if x < e0 and s0 < y]
                if not ov:
                    continue
                x, y = ov[0]
                if s0 == x and e0 > y:
                    extra = t[y:e0]
                    kinds["뒤에 더 붙임"] += 1
                    sufs[extra if extra in BOUNDARY_SUFFIX else f"목록에 없는 {len(extra)}글자"] += 1
                elif e0 == y and s0 < x:
                    kinds["앞에 더 붙임"] += 1
                elif x <= s0 and e0 <= y:
                    kinds["짧게 잡음 (이름 일부만)"] += 1
                else:
                    kinds["그 밖"] += 1
        if kinds:
            print(f"  {lab}: " + ", ".join(f"{k} {v}" for k, v in kinds.most_common()) +
                  ("  | 뒤에 붙은 말: " + ", ".join(f"'{k}' {v}" for k, v in sufs.most_common(10)) if sufs else ""))


def print_bootstrap(gold, preds, ref, n_boot=2000, seed=0):
    """줄을 복원 추출로 다시 뽑아(같은 줄을 모든 모델에 똑같이) F1 의 95% 구간과, 기준 모델과의 F1 차이의 95% 구간을 낸다.
    두 모델을 같은 줄로 비교하므로(짝지은 비교) 따로 잰 구간보다 차이를 더 민감하게 본다. 숫자만 출력."""
    import random
    keys = list(preds)
    rk = next((k for k in keys if ref in k), None)
    if rk is None:
        print(f"\n[부트스트랩] --bootstrap-ref '{ref}' 가 들어간 행이 없습니다: 건너뜀")
        return
    per = {}
    for k in keys:  # 줄마다 (맞힘, 정답 수, 예측 수)
        per[k] = [(len(set(map(tuple, g)) & set(map(tuple, p))), len(g), len(p)) for g, p in zip(gold, preds[k])]

    def f1(rows, idx):
        tp = sum(rows[i][0] for i in idx)
        ng = sum(rows[i][1] for i in idx)
        npd = sum(rows[i][2] for i in idx)
        P, R = tp / max(1, npd), tp / max(1, ng)
        return 2 * P * R / (P + R) if P + R else 0.0

    rng = random.Random(seed)
    n = len(gold)
    samples = [[rng.randrange(n) for _ in range(n)] for _ in range(n_boot)]
    q = lambda v: (v[int(0.025 * len(v))], v[int(0.975 * len(v)) - 1])
    print(f"\n[부트스트랩 {n_boot}회, 줄 {n}개] F1 의 95% 구간 / '{rk}' 와의 F1 차이 (구간에 0 이 없으면 차이가 우연이 아님)")
    base = [f1(per[rk], idx) for idx in samples]
    w = max(len(k) for k in keys)
    for k in keys:
        v = [f1(per[k], idx) for idx in samples]
        lo, hi = q(sorted(v))
        d = sorted(x - y for x, y in zip(v, base))
        dlo, dhi = q(d)
        win = sum(x > 0 for x in d) / len(d)
        tag = "" if k == rk else f"   차이 {f1(per[k], range(n)) - f1(per[rk], range(n)):+.3f} [{dlo:+.3f}, {dhi:+.3f}]  더 높을 확률 {win:.2f}"
        print(f"  {k:<{w}}  F1 {f1(per[k], range(n)):.3f} [{lo:.3f}, {hi:.3f}]{tag}")


HUB_PERSON = {"private_person", "NAME", "PS_NAME", "PS", "PER", "PERSON"}


class HubTagger:
    """허깅페이스에 공개된 토큰 분류 모델을 그대로 불러 사람 이름 구간만 뽑는다 (비교 기준용).
    표지 꼴이 달라도 되게 한다: B-/I-(BIO), B-/I-/E-/S-(BIOES), 접두사 없는 꼴. 사람 이름 표지는 HUB_PERSON 또는 --hub-ner 에 적은 것."""

    def __init__(self, repo, device, person=None, max_len=256):
        import torch
        from transformers import AutoModelForTokenClassification, AutoTokenizer
        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(repo)
        self.model = AutoModelForTokenClassification.from_pretrained(repo).to(device).eval()
        self.device, self.max_len = device, max_len
        self.person = set(person) if person else HUB_PERSON
        self.id2 = {int(k): v for k, v in self.model.config.id2label.items()}
        if not any(self._split(v)[1] in self.person for v in self.id2.values()):
            raise SystemExit(f"{repo}: 사람 이름 표지를 찾지 못했습니다. 표지 목록: {sorted(set(self.id2.values()))[:40]}")

    @staticmethod
    def _split(name):
        if len(name) > 2 and name[1] == "-" and name[0] in "BIES":
            return name[0], name[2:]
        return "", name

    def predict(self, lines):
        out = []
        with self.torch.no_grad():
            for i in range(0, len(lines), 32):
                b = [t if t.strip() else " " for t in lines[i:i + 32]]
                enc = self.tok(b, truncation=True, max_length=self.max_len, padding=True, return_offsets_mapping=True,
                               return_tensors="pt")
                offs = enc.pop("offset_mapping").tolist()
                ids = self.model(**{k: v.to(self.device) for k, v in enc.items()}).logits.argmax(-1).tolist()
                for j, t in enumerate(b):
                    spans, cur = [], None
                    for (s0, e0), lab in zip(offs[j], ids[j]):
                        if e0 <= s0:
                            continue
                        pre, kind = self._split(self.id2[lab])
                        if kind in self.person:
                            if cur is None or pre in ("B", "S") or s0 - cur[1] > 1:
                                if cur:
                                    spans.append(tuple(cur))
                                cur = [s0, e0]
                            else:
                                cur[1] = e0
                            if pre in ("E", "S"):
                                spans.append(tuple(cur))
                                cur = None
                        elif cur:
                            spans.append(tuple(cur))
                            cur = None
                    if cur:
                        spans.append(tuple(cur))
                    out.append(spans if lines[i + j].strip() else [])
        return out


def print_fp_breakdown(lines, gold, preds):
    """예측한 이름의 꼴별 정밀도 (정확 일치 / 예측 수). 이름 글자는 출력하지 않는다."""
    from collections import defaultdict
    labels = list(preds)
    for axis, title in ((0, "예측 길이"), (1, "뒤에 붙는 말"), (2, "문장 안 위치")):
        tot = {lab: defaultdict(int) for lab in labels}
        hit = {lab: defaultdict(int) for lab in labels}
        cats = set()
        for lab in labels:
            for t, g, p in zip(lines, gold, preds[lab]):
                gs = set(map(tuple, g))
                for s0, e0 in p:
                    c = name_shape(t, s0, e0)[axis]
                    cats.add(c)
                    tot[lab][c] += 1
                    hit[lab][c] += (s0, e0) in gs
        print(f"\n[정밀도: {title}별]  각 칸 = 정밀도 (예측 수)")
        w = max(len(c) for c in cats) if cats else 4
        print(f"{'':<{w}}  " + "  ".join(f"{lab[:22]:>22}" for lab in labels))
        for c in sorted(cats, key=lambda z: -sum(tot[l][z] for l in labels)):
            print(f"{c:<{w}}  " + "  ".join(
                f"{(hit[l][c] / tot[l][c] if tot[l][c] else float('nan')):>15.3f} ({tot[l][c]:>4})" for l in labels))


def auto_name_list(corpus, cp, k_min, r_min):
    """대화 전체에서 모델이 k_min 번 이상, 그리고 그 말이 나온 횟수 중 r_min 이상의 비율로 이름이라고 본 2~4글자 문자열."""
    from collections import Counter
    hg = lambda ch: "가" <= ch <= "힣"
    c_pred = Counter(t[s:e] for t, sp in zip(corpus, cp) for s, e in sp if 2 <= e - s <= 4)
    c_all = Counter()
    for t in corpus:
        for n in (2, 3, 4):
            for i in range(len(t) - n + 1):
                w = t[i:i + n]
                if w in c_pred and (i == 0 or not hg(t[i - 1])):
                    c_all[w] += 1
    return {w for w, c in c_pred.items() if c >= k_min and c / max(1, c_all[w], c) >= r_min}


def apply_name_list(lines, preds, names):
    """목록의 말이 '말의 처음'에 나오고 아직 이름으로 잡히지 않은 자리를 이름으로 더한다 -> (결과, 더한 수)."""
    hg = lambda ch: "가" <= ch <= "힣"
    out, added = [], 0
    for t, sp in zip(lines, preds):
        sp = list(sp)
        for n in (4, 3, 2):
            for i in range(len(t) - n + 1):
                if t[i:i + n] in names and (i == 0 or not hg(t[i - 1])) and not any(i < e and s < i + n for s, e in sp):
                    sp.append((i, i + n))
                    added += 1
        out.append(sorted(sp))
    return out, added


class Fixed:
    """이미 계산한 NER 결과를 Detector 에 넘기기 위한 껍데기."""
    def __init__(self, spans):
        self.spans = spans

    def predict(self, lines):
        return self.spans


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--gold", required=True)
    ap.add_argument("--ner", required=True, help="이름=경로 를 쉼표로 (예: v2=./ner_v2_chat,old=C:\\...\\checkpoint-3000)")
    ap.add_argument("--names", default=None, help="검수한 이름 사전 (있으면 'NER + 사전' 도 잰다)")
    ap.add_argument("--split", default="dev", choices=["dev", "test", "all"])
    ap.add_argument("--ps-bias", type=float, default=0.0)
    ap.add_argument("--sweep", action="store_true", help="dev/all 에서 ps_bias 를 -2 ~ +2 로 바꿔 가며 잰다 (양수 = 이름을 더 잡음: 재현율↑)")
    ap.add_argument("--breakdown", action="store_true",
                    help="놓친 이름의 꼴을 숫자로 본다: 이름 길이 / 뒤에 붙는 말 / 문장 안 위치별 재현율 (이름 자체는 출력하지 않음)")
    ap.add_argument("--pair", default=None, help="두 NER 을 합친 방식도 잰다: 주모델+보조모델 (예: v4+v2, --ner 의 이름으로). "
                                                 "합집합 = 둘 중 하나라도 찾으면, 합의 = 검수 안 된 것은 둘 다 찾을 때만")
    ap.add_argument("--cands", default=None, help="name_candidates.py 의 candidates.json (--auto-amb 용)")
    ap.add_argument("--auto-amb", default=None,
                    help="쉼표로 기준값: 사전 이름 중 NER 이 이름이라고 본 비율이 기준 미만이면 '애매'로 옮겨서 잰다 (예: 0.3,0.5,0.7)")
    ap.add_argument("--grid", action="store_true",
                    help="--pair 첫 조합으로 '애매 단어 기준'(둘 중 하나/둘 다/첫 모델/둘째 모델) × '사전에 없는 것'(합의/버림)을 모두 잰다 (dev 전용)")
    ap.add_argument("--amb-by", default="either", choices=["either", "both", "first", "second"],
                    help="--pair 합의 방식에서 '애매' 단어를 지우는 조건 (--errors 분석에도 쓰임)")
    ap.add_argument("--errors", default=None, help="틀린 곳을 원인별로 모은 html 경로 (--pair 첫 조합의 합의 방식 기준)")
    ap.add_argument("--fp-to-not-names", default=None,
                    help="'오탐: 사전에 없는 것을 NER 이 이름으로 봄' 으로 분류된 문자열을 사전의 '아님'에 추가한 새 names.json 경로. "
                         "이름이 아닌 것을 사람이 확인한 뒤에만 쓸 것 (dev 전용, 원본 사전은 덮어쓰지 않음)")
    ap.add_argument("--expect", type=int, default=None,
                    help="--fp-to-not-names 와 함께: 그 원인의 오탐 개수가 이 값일 때만 진행 (사람이 확인한 개수와 같은지 검사)")
    ap.add_argument("--strata-abc", default=None,
                    help="정답 달기 화면을 만들 때 쓴 --abc 폴더. 정답 표본은 '이름이 미리 잡힌 줄'을 일부러 많이 뽑았으므로, "
                         "그 비율을 되돌려 전체 데이터 기준 정밀도·재현율을 추정한다 (가중 열)")
    ap.add_argument("--avg", default=None,
                    help="두 NER 의 인명 확률을 평균 내는 방식도 잰다: x+y (--ner 의 이름, 같은 기반 모델의 문장 단위 모델)")
    ap.add_argument("--avg-thresh", default="0.5",
                    help="--avg 의 기준값(평균 인명 확률이 이 이상이면 이름), 쉼표로 여러 개는 dev/all 에서만 (예: 0.3,0.4,0.5,0.6,0.7)")
    ap.add_argument("--verify", default=None,
                    help="2단계 검증에 쓸 지시형 LLM (허브 id 또는 폴더, 예: Qwen/Qwen2.5-7B-Instruct). NER 후보를 "
                         "'사람 이름인가'로 다시 판단해 오탐을 거른다 (pipeline/verifier.py). 사전 없이 NER 후보에만 적용한 행을 추가한다")
    ap.add_argument("--verify-thresh", default="0.5", help="검증 점수가 이 이상이면 이름으로 인정, 쉼표로 여러 개는 dev/all 에서만")
    ap.add_argument("--verify-4bit", action="store_true", help="검증 모델을 4비트로 올린다 (7B 급을 12GB GPU 에 올릴 때, bitsandbytes 필요)")
    ap.add_argument("--verify-context", default="2", help="검증할 때 보여 줄 앞의 대화 줄 수, 쉼표로 여러 개는 dev/all 에서만 (예: 2,6)")
    ap.add_argument("--verify-shots", type=int, default=None, help="검증 질문 앞에 넣을 예시 수 (0 = 예시 없이, 기본 = 그 방식의 예시 전부)")
    ap.add_argument("--verify-style", default="base",
                    help="질문 방식: base(예시 8개, '아니오'가 많음) / balanced(예시 12개, 예·아니오 같은 수). 쉼표로 여러 개는 dev/all 에서만")
    ap.add_argument("--verify-keep", default="off",
                    help="NER 확신(--avg 후보의 평균 인명 확률)이 이 이상인 후보는 LLM 이 '아니오'라고 해도 이름으로 둔다 (LLM 은 애매한 "
                         "후보만 거른다). off = 쓰지 않음. 쉼표로 여러 개는 dev/all 에서만 (예: off,0.95,0.9,0.8)")
    ap.add_argument("--verify-cands", default=None,
                    help="이 글자가 라벨에 들어간 후보에만 검증 행을 만든다, 쉼표로 여러 개 (예: 평균). 기본 = 모든 후보")
    ap.add_argument("--verify-diag", action="store_true",
                    help="검증 진단을 숫자로 본다: 진짜 이름/오탐 후보의 LLM 점수·NER 확신 분포, LLM 이 버린 진짜 이름의 꼴")
    ap.add_argument("--pick-recall", type=float, default=None,
                    help="검증 행 중에서 규칙으로 하나를 고른다: 재현율이 이 값 이상인 행 가운데 F1 최고 (차이 0.01 이하면 재현율↑, "
                         "정밀도↑ 순), 없으면 재현율 최고. dev/all 에서만")
    ap.add_argument("--boundary", action="store_true",
                    help="범위가 어긋난 예측을 어긋난 꼴별로 세고, 이름 끝의 '이'·조사를 떼는 정리 규칙(A/B/C)을 적용한 점수도 잰다")
    ap.add_argument("--trim", default=None, choices=sorted(TRIM_SETS),
                    help="모든 NER 결과(사전·평균·검증 앞 단계 포함)에 끝말 정리 규칙을 먼저 적용한다 (--boundary 로 고른 규칙)")
    ap.add_argument("--propagate", default=None,
                    help="대화 안 전파: 이 --ner 모델로 대화 전체(오리지널의 train+test 줄)를 먼저 훑어, 자주 그리고 일관되게 이름으로 "
                         "잡힌 문자열을 모아 '자동 이름 목록'을 만든 뒤, 그 문자열이 나온 다른 자리(모델이 놓친 곳)도 이름으로 본다. "
                         "사람의 검수나 정답 없이 대화 자체만 쓴다")
    ap.add_argument("--prop-count", default="2,3,5", help="자동 목록에 넣을 최소 탐지 횟수, 쉼표로 여러 개는 dev/all 에서만")
    ap.add_argument("--prop-ratio", default="0.3,0.5,0.7",
                    help="자동 목록에 넣을 최소 비율 (그 문자열이 나온 횟수 중 모델이 이름으로 잡은 비율: 일반 단어 겸용을 거른다)")
    ap.add_argument("--cascade", default=None,
                    help="검토식 두 모델: 제안+검토 (예: ps+n11). 재현율이 높은 '제안' 모델이 찾은 이름마다, 정밀도가 높은 '검토' 모델이 "
                         "그 자리에 준 인명 확률이 --cascade-thresh 이상일 때만 남긴다. 제안 모델이 아주 확신하면(--cascade-keep 이상) "
                         "검토와 관계없이 남긴다. '검토 + 검토 모델 단독' 행은 검토 모델이 찾은 이름도 모두 더한 것")
    ap.add_argument("--cascade-thresh", default="0.01,0.05,0.1,0.2,0.3,0.5", help="쉼표로 여러 개는 dev/all 에서만")
    ap.add_argument("--cascade-keep", default="off,0.99,0.95", help="제안 모델 확신 하한 (off = 쓰지 않음), 쉼표로 여러 개는 dev/all 에서만")
    ap.add_argument("--fp-breakdown", action="store_true",
                    help="예측한 이름의 꼴(길이·뒤에 붙는 말·위치)별 정밀도를 숫자로 본다: 어떤 꼴에서 오탐이 나는지")
    ap.add_argument("--join-space", action="store_true",
                    help="우리 NER 결과에서 공백을 사이에 둔 이름 조각(B·I 표지)을 한 이름으로 묶는다 ('도널드 트럼프'). "
                         "공개 모델(--hub-ner)은 원래 이렇게 묶으므로, 뉴스처럼 띄어 쓴 외국 이름이 많은 자료에서 공정하게 비교할 때 쓴다")
    ap.add_argument("--prop-spec", default=None,
                    help="여러 모델로 대화 안 전파 목록을 만든다: 모델:횟수:비율 을 쉼표로 (예: ps:3:0.5,n11:3:0.3). "
                         "--prop-onto 로 고른 결과 행마다, 각 목록과 두 목록 합친 것을 적용한 행을 더한다 (조합 실험)")
    ap.add_argument("--prop-onto", default=None,
                    help="--prop-spec 의 목록을 적용할 결과 행: 행 이름에 들어 있는 글자를 쉼표로 (예: 'NER + 필터,→')")
    ap.add_argument("--union", default=None,
                    help="여러 모델이 찾은 이름을 합친다 (재현율 우선): a+b 를 쉼표로 여러 개 (예: ps+n11,ps+v2+vm). 이름은 --ner 와 "
                         "--hub-ner 의 이름. 앞에 적은 모델의 구간을 먼저 두고, 뒤 모델은 겹치지 않는 구간만 더한다")
    ap.add_argument("--hub-ner", default=None,
                    help="공개 모델과 비교: 이름=허브id 를 쉼표로 (예: e5=Prakani-Harness/korean-pii-e5-base). 사람 이름 표지가 "
                         "특이하면 이름=허브id:표지1+표지2. 우리 모델과 같은 정답·같은 후처리(--trim)로 잰다")
    ap.add_argument("--lexicon", default=None,
                    help="대화방과 상관없는 이름 목록 (tools/make_generic_names.py). 목록의 이름이 나온 자리 중 --lexicon-model 의 "
                         "인명 확률이 --lexicon-thresh 이상이고 NER 이 아직 안 잡은 곳을 이름으로 더한다 (재현율 보강)")
    ap.add_argument("--lexicon-model", default=None, help="--lexicon 에 쓸 --ner 이름 (예: n)")
    ap.add_argument("--lexicon-thresh", default="0.05,0.1,0.2,0.3", help="쉼표로 여러 개는 dev/all 에서만")
    ap.add_argument("--bootstrap", type=int, default=0,
                    help="이 횟수만큼 줄을 다시 뽑아 F1 의 95%% 구간과, --bootstrap-ref 행과의 F1 차이 구간을 낸다 (예: 2000)")
    ap.add_argument("--bootstrap-ref", default="NER + 필터", help="차이를 잴 기준 행 이름에 들어 있는 글자 (첫 번째로 맞는 행)")
    ap.add_argument("--review", default=None,
                    help="이 --ner 이름의 'NER + 필터' 결과에서 틀린 곳을 모두 모아 사람이 원인을 고르는 화면을 만든다 (dev/all 에서만)")
    ap.add_argument("--review-html", default="review.html", help="--review 화면 경로 (실제 대화가 들어 있음, PC 에서만)")
    ap.add_argument("--review-summary", default=None, help="검토 화면에서 저장한 review.json: 원인별 개수와 정답을 고친 점수를 출력")
    ap.add_argument("--device", default=None)
    ap.add_argument("--out", default=None, help="결과 json 경로")
    a = ap.parse_args()
    lex_th = [float(x) for x in a.lexicon_thresh.split(",")]
    if a.lexicon and (not a.lexicon_model or a.lexicon_model not in [x.split("=", 1)[0] for x in a.ner.split(",")]):
        ap.error("--lexicon 에는 --ner 에 있는 --lexicon-model 이름이 필요합니다")
    if a.lexicon and len(lex_th) > 1 and a.split == "test":
        ap.error("--lexicon-thresh 여러 개 비교는 dev(또는 all)에서만 쓰세요")
    if (a.review or a.review_summary) and a.split == "test":
        ap.error("--review 는 dev 또는 all 에서만 쓰세요 (새 평가 세트의 틀린 곳을 보면 그 세트를 다시 쓸 수 없게 됨)")
    if a.grid and a.split != "dev":
        ap.error("--grid 는 --split dev 에서만 쓰세요")
    avg_th = [float(x) for x in a.avg_thresh.split(",")]
    if a.avg and len(avg_th) > 1 and a.split == "test":
        ap.error("--avg-thresh 여러 개 비교는 dev(또는 이미 조정에 쓴 정답 전체 all)에서만 쓰세요")
    ver_th = [float(x) for x in a.verify_thresh.split(",")]
    if a.verify and len(ver_th) > 1 and a.split == "test":
        ap.error("--verify-thresh 여러 개 비교는 dev(또는 all)에서만 쓰세요")
    if a.sweep and a.split == "test":
        ap.error("--sweep 은 dev 또는 all(이미 조정용으로 돌린 정답)에서만 쓰세요 (test 로 설정을 고르면 점수가 부풀려짐)")
    ver_styles = a.verify_style.split(",")
    ver_ctx = [int(x) for x in a.verify_context.split(",")]
    ver_keep = [None if x.strip().lower() == "off" else float(x) for x in a.verify_keep.split(",")]
    ver_grid = len(ver_styles) * len(ver_ctx) * len(ver_keep) > 1
    if a.verify and a.split == "test" and (ver_grid or a.pick_recall is not None):
        ap.error("--verify-style / --verify-context / --verify-keep 여러 개 비교와 --pick-recall 은 dev(또는 all)에서만 쓰세요")

    import torch
    from pipeline.ner import HFTagger
    if a.join_space:
        import pipeline.ner as _ner
        _ner.JOIN_SPACE = True
        print("(우리 NER 결과에서 공백을 사이에 둔 이름 조각을 한 이름으로 묶음)")
    device = a.device or ("cuda" if torch.cuda.is_available() else "cpu")
    g = json.load(open(a.gold, encoding="utf-8"))
    src_split = (g.get("meta") or {}).get("from_split") or "test"  # gold_label.py --from-split train 으로 만든 정답은 train 줄 번호
    lines_all = read(os.path.join(find_dir(a.src, "오리지널"), src_split + ".jsonl"))
    if src_split != "test":
        print(f"(이 정답은 {src_split} 줄에서 뽑은 것: 카톡 train 줄로 학습한 M3·M4 와 이름 사전의 점수는 참고용)")
    rows = [r for r in g["lines"] if r["done"] and (a.split == "all" or r["split"] == a.split)]
    bad = [r for r in rows if r["i"] >= len(lines_all) or line_hash(lines_all[r["i"]]) != r["h"]]
    if bad:
        raise SystemExit(f"정답 {len(bad)}줄이 --src 의 test 와 맞지 않습니다. 정답을 만들 때 쓴 정리본을 주세요.")
    lines = [lines_all[r["i"]] for r in rows]
    gold = [[tuple(s) for s in r["spans"]] for r in rows]
    names = load_names(a.names) if a.names else None
    print(f"정답 {len(rows)}줄 ({a.split}), 정답 이름 {sum(map(len, gold))}개")
    if a.strata_abc:
        global WEIGHTS
        from kakao_convert import align
        A2 = read(os.path.join(find_dir(a.strata_abc, "오리지널"), "test.jsonl"))
        B2 = read(os.path.join(find_dir(a.strata_abc, "제거"), "test.jsonl"))
        if A2 != lines_all:
            raise SystemExit("--strata-abc 의 오리지널 test 가 --src 와 다릅니다")
        pos = [any(lab == "PER" for *_, lab in (align(x, y) or [])) and x.strip() != "" for x, y in zip(A2, B2)]
        N = {True: sum(pos), False: sum(1 for t, p in zip(A2, pos) if not p and len(t.strip()) >= 2)}
        n = {True: sum(pos[r["i"]] for r in rows), False: sum(not pos[r["i"]] for r in rows)}
        WEIGHTS = [N[pos[r["i"]]] / max(1, n[pos[r["i"]]]) for r in rows]
        print(f"층별 보정: 전체에서 이름이 미리 잡힌 줄 {N[True]} / 안 잡힌 줄 {N[False]}, "
              f"표본에서 각각 {n[True]} / {n[False]}줄 -> 한 줄이 각각 {N[True] / max(1, n[True]):.1f} / {N[False] / max(1, n[False]):.1f}줄을 대표")
    variants = [("", names)]
    if a.auto_amb:
        th = [float(x) for x in a.auto_amb.split(",")]
        if len(th) > 1 and a.split != "dev":
            ap.error("--auto-amb 기준값 여러 개 비교는 --split dev 에서만 (test 에는 고른 값 하나만)")
        if not (a.cands and names):
            ap.error("--auto-amb 에는 --cands 와 --names 가 필요합니다")
        for t in th:
            nv, k = promote_ambiguous(names, a.cands, t)
            variants.append((f" [자동 애매 <{t} · {k}개]", nv))

    res, raws, keep_taggers, extra_raws, preds_for_breakdown, confs = {}, {}, {}, {}, {}, {}
    filts, cascade_probs, spec_corpus = {}, {}, {}
    avg_pairs = [q.strip().split("+") for q in a.avg.split(",")] if a.avg else []  # 여러 쌍 가능: v2+m4,v2+n
    if any(len(q) != 2 for q in avg_pairs):
        ap.error("--avg 는 x+y 꼴, 여러 쌍은 쉼표로 (예: v2+m4,v2+n)")
    avg_pair = avg_pairs[0] if avg_pairs else []
    for item in a.ner.split(","):
        label, path = item.split("=", 1) if "=" in item else (os.path.basename(item.rstrip("/\\")), item)
        ner = HFTagger({"person_labels": ["PS", "PER"], "ps_bias": a.ps_bias, "max_len": 256}, device)
        ner.load(path)
        for b in ([-2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0] if a.sweep else [a.ps_bias]):  # 음수 = 이름을 덜 잡음(정밀도↑)
            ner.ps_bias = b
            raw = [[x for x in (strip(t, s, e) for s, e in sp) if x] for t, sp in zip(lines, ner.predict(lines))]
            if a.trim:
                raw = [trim_suffix(t, sp, a.trim) for t, sp in zip(lines, raw)]
            filt = [[(s, e) for s, e in sp if not is_not_name(t[s:e])] for t, sp in zip(lines, raw)]
            raws[label] = raw
            filts[label] = filt
            key = f"{label} ({ner.mode}" + (f", bias {b:+.1f})" if a.sweep or b else ")")
            if a.lexicon and label == a.lexicon_model and not a.sweep:
                lex_rows = (key, filt, ner.token_probs(lines))
            if a.cascade and label in a.cascade.split("+") and not a.sweep:
                cascade_probs[label] = ner.token_probs(lines)
            if a.prop_spec and label in [x.split(":")[0] for x in a.prop_spec.split(",")] and not a.sweep:
                tr = os.path.join(find_dir(a.src, "오리지널"), ("test" if src_split == "train" else "train") + ".jsonl")
                corpus_ = lines_all + (read(tr) if os.path.exists(tr) else [])
                cp_ = [[x for x in (strip(t, s, e) for s, e in sp) if x] for t, sp in zip(corpus_, ner.predict(corpus_))]
                if a.trim:
                    cp_ = [trim_suffix(t, sp, a.trim) for t, sp in zip(corpus_, cp_)]
                spec_corpus[label] = (corpus_, [[(s, e) for s, e in sp if not is_not_name(t[s:e])] for t, sp in zip(corpus_, cp_)])
            if a.propagate and label == a.propagate and not a.sweep:
                tr = os.path.join(find_dir(a.src, "오리지널"), ("test" if src_split == "train" else "train") + ".jsonl")
                corpus = lines_all + (read(tr) if os.path.exists(tr) else [])
                cp = [[x for x in (strip(t, s, e) for s, e in sp) if x] for t, sp in zip(corpus, ner.predict(corpus))]
                if a.trim:
                    cp = [trim_suffix(t, sp, a.trim) for t, sp in zip(corpus, cp)]
                cp = [[(s, e) for s, e in sp if not is_not_name(t[s:e])] for t, sp in zip(corpus, cp)]
                prop_rows = (key, filt, corpus, cp)
            res[f"{key} NER 단독"] = score(gold, raw)
            res[f"{key} NER + 필터"] = score(gold, filt)
            preds_for_breakdown[f"{key} NER + 필터"] = filt
            if names:
                det = Detector(Fixed(raw), names=names)
                pipe = [[(s, e) for s, e, lab in sp if lab == "PER"] for sp in det.detect_many(lines)]
                res[f"{key} NER + 사전"] = score(gold, pipe)
                det = Detector(Fixed(raw), names=names, strict=True)
                pipe = [[(s, e) for s, e, lab in sp if lab == "PER"] for sp in det.detect_many(lines)]
                res[f"{key} NER + 사전(엄격)"] = score(gold, pipe)
        if any(label in q for q in avg_pairs):
            ner.ps_bias = 0.0
            keep_taggers[label] = ner
        del ner
        if device.startswith("cuda"):
            torch.cuda.empty_cache()

    for item in (a.hub_ner.split(",") if a.hub_ner else []):
        label, repo = item.split("=", 1)
        repo, _, plabs = repo.partition(":")
        hub = HubTagger(repo, device, plabs.split("+") if plabs else None)
        raw = [[x for x in (strip(t, s, e) for s, e in sp) if x] for t, sp in zip(lines, hub.predict(lines))]
        if a.trim:
            raw = [trim_suffix(t, sp, a.trim) for t, sp in zip(lines, raw)]
        filt = [[(s, e) for s, e in sp if not is_not_name(t[s:e])] for t, sp in zip(lines, raw)]
        res[f"{label} (공개 모델) NER 단독"] = score(gold, raw)
        res[f"{label} (공개 모델) NER + 필터"] = score(gold, filt)
        preds_for_breakdown[f"{label} (공개 모델) NER + 필터"] = filt
        filts[label] = filt
        del hub
        if device.startswith("cuda"):
            torch.cuda.empty_cache()

    analysis, verify_grid = None, {}
    if a.avg:
        from pipeline.ner import AvgTagger
        avgs = []
        for x, y in avg_pairs:
            if x not in keep_taggers or y not in keep_taggers:
                ap.error("--avg 의 두 이름은 --ner 에 있어야 합니다")
            avg = AvgTagger([keep_taggers[x], keep_taggers[y]])
            avgs.append(avg)
            for t in avg_th:
                avg.thresh = t
                raw = [[z for z in (strip(tx, s, e) for s, e in sp) if z] for tx, sp in zip(lines, avg.predict(lines))]
                if a.trim:
                    raw = [trim_suffix(tx, sp, a.trim) for tx, sp in zip(lines, raw)]
                key = f"{x}·{y} 확률 평균 (기준 {t:.2f})"
                extra_raws[key] = raw
                confs[key] = {(k, s, e): span_conf(offs, pr, s, e)
                              for k, (sp, (offs, pr)) in enumerate(zip(raw, avg.probs(lines))) for s, e in sp}
                preds_for_breakdown[f"{key} NER 단독"] = raw
                res[f"{key} NER 단독"] = score(gold, raw)
                if names:
                    for strict, title in ((False, "사전"), (True, "사전(엄격)")):
                        det = Detector(Fixed(raw), names=names, strict=strict)
                        pipe = [[(s, e) for s, e, lab in sp if lab == "PER"] for sp in det.detect_many(lines)]
                        res[f"{key} + {title}"] = score(gold, pipe)
                        if not strict and len(avg_th) == 1:
                            analysis = (f"{key} + 사전", pipe, names)
    if a.pair and names and not a.sweep:
        for n_pr, pr in enumerate(a.pair.split(",")):
            x, y = pr.split("+")
            for tag, nv in variants:
                for mode, title in (("keep", "합집합"), ("agree", "합의")):
                    if tag and mode == "keep":
                        continue
                    det = Detector(Fixed(raws[x]), names=nv, ner2=Fixed(raws[y]), unreviewed=mode,
                                   ambiguous_by=a.amb_by if mode == "agree" else "either")
                    pipe = [[(s, e) for s, e, lab in sp if lab == "PER"] for sp in det.detect_many(lines)]
                    amb_tag = f" (애매: {a.amb_by})" if mode == "agree" and a.amb_by != "either" else ""
                    res[f"{x}+{y} 두 모델 {title} + 사전{tag}{amb_tag}"] = score(gold, pipe)
                    if n_pr == 0 and mode == "agree" and not (a.avg and len(avg_th) == 1):
                        analysis = (f"{x}+{y} 합의 + 사전{tag}", pipe, nv)  # 마지막 변형(자동 애매 기준값)을 분석
        if a.grid:
            x, y = a.pair.split(",")[0].split("+")
            kor = {"either": "둘 중 하나", "both": "둘 다", "first": x, "second": y}
            for amb in ("either", "both", "first", "second"):
                for mode, title in (("agree", "사전에 없는 것은 합의"), ("drop", "사전에 없는 것은 버림")):
                    det = Detector(Fixed(raws[x]), names=names, ner2=Fixed(raws[y]), unreviewed=mode, ambiguous_by=amb)
                    pipe = [[(s, e) for s, e, lab in sp if lab == "PER"] for sp in det.detect_many(lines)]
                    res[f"[격자] 애매 단어는 {kor[amb]} 확인 · {title}"] = score(gold, pipe)
            for tag, nv in variants[1:]:  # 자동 애매 처리 × 더 정확한 둘째 모델이 확인 (첫 비교는 '둘 중 하나' 기준이라 효과가 가려졌음)
                for mode, title in (("agree", "사전에 없는 것은 합의"), ("drop", "사전에 없는 것은 버림")):
                    det = Detector(Fixed(raws[x]), names=nv, ner2=Fixed(raws[y]), unreviewed=mode, ambiguous_by="second")
                    pipe = [[(s, e) for s, e, lab in sp if lab == "PER"] for sp in det.detect_many(lines)]
                    res[f"[격자] 애매 단어는 {y} 확인 · {title}{tag}"] = score(gold, pipe)
    elif names and len(variants) > 1 and not a.sweep:
        for label, raw in raws.items():
            for tag, nv in variants[1:]:
                det = Detector(Fixed(raw), names=nv)
                pipe = [[(s, e) for s, e, lab in sp if lab == "PER"] for sp in det.detect_many(lines)]
                res[f"{label} NER + 사전{tag}"] = score(gold, pipe)

    if a.verify and not a.sweep:
        # 2단계: NER 후보(사전 없이)를 로컬 LLM 이 다시 판단한다. 같은 후보는 한 번만 묻고 점수를 재사용한다.
        from pipeline.verifier import LLMVerifier
        cands = dict(raws)
        cands.update(extra_raws)
        # 규칙 필터(자모·반복·불용어)로 뻔한 것은 먼저 버린다: LLM 에는 애매한 후보만 묻는다
        cands = {lab: [[(s, e) for s, e in sp if not is_not_name(t[s:e])] for t, sp in zip(lines, raw)] for lab, raw in cands.items()}
        raws_f = {z: cands[z] for z in raws}
        pr = (a.pair.split(",")[0].split("+") if a.pair else avg_pair)
        if len(pr) == 2 and all(z in raws for z in pr):  # 두 모델 합집합: 후보를 가장 많이 모은 뒤 검증에 맡긴다
            x, y = pr
            cands[f"{x}+{y} 합집합"] = [sorted(set(u) | {sp for sp in v if not any(sp[0] < e and s < sp[1] for s, e in u)})
                                       for u, v in zip(raws_f[x], raws_f[y])]
        keep_taggers.clear()
        for avg in (avgs if a.avg else []):
            avg.taggers = []  # 확률은 이미 계산해 두었다: NER 모델을 내려 LLM 에 GPU 메모리를 준다
        if device.startswith("cuda"):
            torch.cuda.empty_cache()
        if a.verify_cands:
            want = [w.strip() for w in a.verify_cands.split(",") if w.strip()]
            cands = {lab: raw for lab, raw in cands.items() if any(w in lab for w in want)}
            if not cands:
                ap.error(f"--verify-cands 에 맞는 후보가 없습니다: {a.verify_cands}")
        todo = sorted({(k, s, e) for raw in cands.values() for k, sp in enumerate(raw) for s, e in sp})
        ver = LLMVerifier(a.verify, device, four_bit=a.verify_4bit, n_shots=a.verify_shots, style=ver_styles[0])
        gold_sets = [set(g) for g in gold]
        grid = {}  # 행 이름 -> (점수, 다시 돌릴 때 쓸 옵션)
        for style in ver_styles:
            ver.set_style(style)
            for nc in ver_ctx:
                ctx = [lines_all[max(0, r["i"] - nc):r["i"]] for r in rows]
                sc = dict(zip(todo, ver.score([(lines[k], s, e, ctx[k]) for k, s, e in todo])))
                print(f"LLM 검증: 후보 {len(todo)}개를 {a.verify} 로 판단 (질문 방식 {style}, 앞 문맥 {nc}줄, 예시 {len(ver.shots)}개, "
                      f"길어서 앞이 잘린 질문 {ver.truncated}개)")
                tag = f" [{style}, 문맥 {nc}]" if ver_grid else ""
                for label, raw in cands.items():
                    conf = confs.get(label)
                    cells = {}
                    for h in ver_keep:
                        if h is not None and conf is None:
                            continue  # NER 확신은 확률 평균 후보에서만 계산한다
                        for t in ver_th:
                            kept = [[(s, e) for s, e in sp if sc[(k, s, e)] >= t or (h is not None and conf[(k, s, e)] >= h)]
                                    for k, sp in enumerate(raw)]
                            v = score(gold, kept)
                            name = f"{label} 후보 + LLM 검증 ({t:.2f})" + (f" · 확신 {h:.2f} 이상은 유지" if h is not None else "") + tag
                            opts = (f"--verify-style {style} --verify-context {nc} --verify-thresh {t:g} "
                                    f"--verify-keep {'off' if h is None else format(h, 'g')}")
                            grid[name] = (v, opts)
                            cells[(t, h)] = v
                            if not ver_grid:
                                res[name] = v
                    if ver_grid:
                        hs = [h for h in ver_keep if any(k[1] == h for k in cells)]
                        print(f"\n[LLM 검증 격자] 후보 = {label} · 질문 방식 {style} · 앞 문맥 {nc}줄   (칸 = 정확 P / R / F1)")
                        print(f"{'검증 기준':<8}" + "".join(f"{('유지 없음' if h is None else f'확신 {h:.2f}↑ 유지'):>22}" for h in hs))
                        for t in ver_th:
                            print(f"{t:<10.3f}" + "".join(
                                f"{cells[(t, h)]['P']:>10.3f}/{cells[(t, h)]['R']:.3f}/{cells[(t, h)]['F1']:.3f}" for h in hs))
                    if a.verify_diag:
                        print_verify_diag(lines, gold_sets, raw, sc, conf, min(ver_th), f"{label} · {style} · 문맥 {nc}줄")
        del ver
        if a.pick_recall is not None and grid:
            # 화면에 보이는 소수 셋째 자리로 비교한다 (0.886 은 155/175 = 0.8857 을 반올림한 값이라, 그대로 비교하면 같은 값이 탈락한다)
            ok = [(n, v, o) for n, (v, o) in grid.items() if round(v["R"], 3) >= a.pick_recall]
            if ok:
                best = max(v["F1"] for _, v, _ in ok)
                near = [x for x in ok if x[1]["F1"] >= best - 0.01]
                n, v, o = max(near, key=lambda x: (x[1]["R"], x[1]["P"]))  # 완전히 같으면 먼저 나온(더 단순한) 설정
                why = f"재현율 {a.pick_recall} 이상인 {len(ok)}개 행 중 F1 최고 {best:.3f} (차이 0.01 이하 {len(near)}개 중 재현율·정밀도 순)"
            else:
                n, v, o = max(((n, v, o) for n, (v, o) in grid.items()), key=lambda x: (x[1]["R"], x[1]["F1"]))
                why = f"재현율 {a.pick_recall} 이상인 행이 없어 재현율이 가장 높은 행"
            print(f"\n[규칙으로 고른 행] {n}\n  정확 P {v['P']:.3f} / R {v['R']:.3f} / F1 {v['F1']:.3f} (예측 {v['pred']}개) : {why}"
                  f"\n  같은 설정으로 다시 잴 때: {o}")
        verify_grid = {n: v for n, (v, _) in grid.items()}

    if a.propagate:
        from collections import Counter
        if a.propagate not in raws:
            ap.error("--propagate 의 이름은 --ner 에 있어야 합니다")
        key, filt, corpus, cp = prop_rows
        hg = lambda ch: "가" <= ch <= "힣"
        c_pred = Counter(t[s:e] for t, sp in zip(corpus, cp) for s, e in sp if 2 <= e - s <= 4)
        c_all = Counter()
        for t in corpus:  # 후보 문자열이 '말의 처음'(앞이 문장 처음이거나 한글이 아님)에 나온 횟수
            for n in (2, 3, 4):
                for i in range(len(t) - n + 1):
                    w = t[i:i + n]
                    if w in c_pred and (i == 0 or not hg(t[i - 1])):
                        c_all[w] += 1
        pc = [int(x) for x in a.prop_count.split(",")]
        pr_ = [float(x) for x in a.prop_ratio.split(",")]
        if len(pc) * len(pr_) > 1 and a.split == "test":
            ap.error("--prop-count / --prop-ratio 여러 개 비교는 dev(또는 all)에서만 쓰세요")
        print(f"\n[대화 안 전파] 대화 전체 {len(corpus)}줄에서 {a.propagate} 가 이름으로 잡은 서로 다른 문자열 {len(c_pred)}개")
        for k_min in pc:
            for r_min in pr_:
                auto = {w for w, c in c_pred.items() if c >= k_min and c / max(1, c_all[w], c) >= r_min}
                out, added = [], 0
                for t, sp in zip(lines, filt):
                    sp = list(sp)
                    for n in (4, 3, 2):
                        for i in range(len(t) - n + 1):
                            if t[i:i + n] in auto and (i == 0 or not hg(t[i - 1])) and not any(i < e and s < i + n for s, e in sp):
                                sp.append((i, i + n))
                                added += 1
                    out.append(sorted(sp))
                name = f"{key} NER + 필터 + 대화 안 전파 (횟수 {k_min}+, 비율 {r_min:.1f}+)"
                res[name] = score(gold, out)
                preds_for_breakdown[f"{key} + 전파 ({k_min}, {r_min:.1f})"] = out
                print(f"  횟수 {k_min}+ · 비율 {r_min:.1f}+ : 자동 목록 {len(auto)}개, 이 정답 세트에 더한 자리 {added}곳")
    if a.cascade:
        prop, rev = [x.strip() for x in a.cascade.split("+")]
        if prop not in cascade_probs or rev not in cascade_probs:
            ap.error("--cascade 의 두 이름은 --ner 에 있어야 합니다 (문장 단위 모델)")
        c_th = [float(x) for x in a.cascade_thresh.split(",")]
        c_keep = [None if x.strip().lower() == "off" else float(x) for x in a.cascade_keep.split(",")]
        if len(c_th) * len(c_keep) > 1 and a.split == "test":
            ap.error("--cascade-thresh / --cascade-keep 여러 개 비교는 dev(또는 all)에서만 쓰세요")
        rows = []  # 줄마다 [(s, e, 제안 확신, 검토 확신)]
        for k, (t, sp) in enumerate(zip(lines, filts[prop])):
            (po, pp), (ro, rp) = cascade_probs[prop][k], cascade_probs[rev][k]
            rows.append([(s0, e0, span_conf(po, pp, s0, e0), span_conf(ro, rp, s0, e0)) for s0, e0 in sp])
        for kp in c_keep:
            for th in c_th:
                kept = [[(s0, e0) for s0, e0, cp, cr in r if cr >= th or (kp is not None and cp >= kp)] for r in rows]
                both = [sorted(set(x) | {y for y in fr if not any(y[0] < e and s0 < y[1] for s0, e in x)})
                        for x, fr in zip(kept, filts[rev])]
                tag = f"검토 {rev} ≥ {th:.2f}" + (f", {prop} ≥ {kp:.2f} 이면 유지" if kp is not None else "")
                res[f"{prop} 제안 → {tag}"] = score(gold, kept)
                res[f"{prop} 제안 → {tag} + {rev} 단독"] = score(gold, both)
                preds_for_breakdown[f"{prop}→{rev} {th:.2f}" + (f" 유지{kp:.2f}" if kp is not None else "")] = kept
                preds_for_breakdown[f"{prop}→{rev} {th:.2f}" + (f" 유지{kp:.2f}" if kp is not None else "") + f" +{rev}"] = both
        n_fp = sum(1 for r, g in zip(rows, gold) for s0, e0, _, _ in r if (s0, e0) not in set(map(tuple, g)))
        print(f"\n[검토식] {prop} 가 제안한 이름 {sum(map(len, rows))}개 (그중 정답과 정확히 다른 것 {n_fp}개)를 {rev} 가 검토")
    if a.prop_spec:
        lists = {}
        for spec in a.prop_spec.split(","):
            lab, k_min, r_min = spec.split(":")
            if lab not in spec_corpus:
                ap.error(f"--prop-spec: {lab} 는 --ner 에 없는 이름입니다")
            corpus_, cp_ = spec_corpus[lab]
            lists[f"{lab}({k_min}+,{float(r_min):.1f}+)"] = auto_name_list(corpus_, cp_, int(k_min), float(r_min))
        if len(lists) > 1:
            lists[" ∪ ".join(lists)] = set().union(*lists.values())
        onto = [x.strip() for x in (a.prop_onto or "NER + 필터").split(",") if x.strip()]
        bases = [(k, v) for k, v in list(preds_for_breakdown.items()) if any(o in k for o in onto) and "전파" not in k]
        print(f"\n[조합: 대화 안 전파] 목록 " + ", ".join(f"{k} {len(v)}개" for k, v in lists.items()) + f" -> 적용할 행 {len(bases)}개")
        for bk, bv in bases:
            for lk, lv in lists.items():
                out, added = apply_name_list(lines, bv, lv)
                name = f"{bk} + 전파 {lk}"
                res[name] = score(gold, out)
                preds_for_breakdown[name] = out
    if a.union:
        from collections import Counter
        for combo in a.union.split(","):
            labs = [x.strip() for x in combo.split("+")]
            miss = [x for x in labs if x not in filts]
            if miss:
                ap.error(f"--union: {miss} 는 --ner / --hub-ner 에 없는 이름입니다")
            out = []
            for k in range(len(lines)):
                sp = list(filts[labs[0]][k])
                for lab in labs[1:]:
                    sp += [(x, y) for x, y in filts[lab][k] if not any(x < e and s0 < y for s0, e in sp)]
                out.append(sorted(sp))
            key = " ∪ ".join(labs) + " 합집합"
            res[key] = score(gold, out)
            preds_for_breakdown[key] = out
        # 어느 모델도 찾지 못한 이름: 합쳐도 넘을 수 없는 한계
        allp = [set().union(*[set(map(tuple, f[k])) for f in filts.values()]) for k in range(len(lines))]
        left, tot = Counter(), 0
        for t, g, ps_ in zip(lines, gold, allp):
            for s0, e0 in g:
                if not any(x < e0 and s0 < y for x, y in ps_):
                    tot += 1
                    left[name_shape(t, s0, e0)[0]] += 1
        n_gold = sum(map(len, gold))
        print(f"\n[합집합의 한계] 모델 {len(filts)}개({', '.join(filts)}) 중 어느 것도 겹치게조차 찾지 못한 이름: {tot}개 / {n_gold}개 "
              f"-> 겹침 기준 재현율 상한 {(n_gold - tot) / max(1, n_gold):.3f}  ({', '.join(f'{k} {v}' for k, v in left.most_common())})")
    if a.lexicon:
        lex = set(json.load(open(a.lexicon, encoding="utf-8"))["names"])
        key, filt, probs = lex_rows
        hits = []  # 줄마다 목록 이름이 나온 자리 (앞이 문장 처음이거나 한글이 아닐 때만: '김지수'의 '지수'는 이름 전체가 따로 잡힘)
        for t in lines:
            h = []
            for n in (3, 2):
                for i in range(len(t) - n + 1):
                    if t[i:i + n] in lex and (i == 0 or not ("가" <= t[i - 1] <= "힣")) \
                            and not any(x < i + n and i < y for x, y in h):
                        h.append((i, i + n))
            hits.append(h)
        n_hits = sum(map(len, hits))
        for th in lex_th:
            out = []
            for t, sp, h, (offs, pr) in zip(lines, filt, hits, probs):
                add = [(x, y) for x, y in h if not any(x < e and s < y for s, e in sp) and span_conf(offs, pr, x, y) >= th]
                out.append(sorted(sp + add))
            res[f"{key} NER + 필터 + 이름 목록 (확률 {th:.2f} 이상)"] = score(gold, out)
            preds_for_breakdown[f"{key} + 이름 목록 ({th:.2f})"] = out
        print(f"\n이름 목록 {len(lex)}개, 이 정답 세트에서 목록 이름이 나온 자리 {n_hits}곳")
    if a.trim:
        print(f"\n(모든 NER 결과에 끝말 정리 {a.trim} 를 적용한 점수)")
    if a.boundary:
        print_boundary(lines, gold, preds_for_breakdown)
        for lab, pred in ([] if a.trim else list(preds_for_breakdown.items())):
            for kind in TRIM_SETS:
                res[f"{lab} + 끝말 정리 {kind}"] = score(gold, [trim_suffix(t, p, kind) for t, p in zip(lines, pred)])
    if a.breakdown:
        print_breakdown(lines, gold, preds_for_breakdown)
    if a.fp_breakdown:
        print_fp_breakdown(lines, gold, preds_for_breakdown)
    if a.bootstrap:
        print_bootstrap(gold, preds_for_breakdown, a.bootstrap_ref, a.bootstrap)
    if a.review:
        key = next((k for k in preds_for_breakdown if k.startswith(f"{a.review} (") and k.endswith("NER + 필터")), None)
        if key is None:
            ap.error(f"--review {a.review}: --ner 에 그 이름이 없습니다")
        n = write_review(a.review_html, lines, rows, gold, preds_for_breakdown[key], f"{key} · {a.split}", lines_all=lines_all)
        print(f"검토 화면: {a.review_html} (틀린 곳 {n}개, 실제 대화가 들어 있음, PC 에서만 볼 것)")
        print(f"검토 데이터: {os.path.splitext(a.review_html)[0]}.data.json (검토 페이지에서 '파일 열기'로 엶, 저장소나 채팅에 올리지 말 것)")
    if a.review_summary:
        summarize_review(a.review_summary, rows)

    w = max(len(k) for k in res)
    wh = f"  |  {'가중 P':>7} {'R':>6} {'F1':>6}" if WEIGHTS is not None else ""
    print(f"\n{'':<{w}}  {'정확 P':>7} {'R':>6} {'F1':>6}  |  {'겹침 P':>7} {'R':>6} {'F1':>6}  | 예측 수{wh}")
    for k, v in res.items():
        wv = f"  |  {v['wP']:>7.3f} {v['wR']:>6.3f} {v['wF1']:>6.3f}" if "wP" in v else ""
        print(f"{k:<{w}}  {v['P']:>7.3f} {v['R']:>6.3f} {v['F1']:>6.3f}  |  {v['P_overlap']:>7.3f} {v['R_overlap']:>6.3f} "
              f"{v['F1_overlap']:>6.3f}  | {v['pred']:>5}{wv}")
    if (a.errors or a.fp_to_not_names) and analysis:
        title, pipe, nv = analysis
        cats, items = analyze(lines, gold, pipe, nv)
        print(f"\n틀린 곳 원인 ({title}, {a.split})")
        for c, n in sorted(cats.items(), key=lambda z: (z[0][:2], -z[1])):
            print(f"  {c}: {n}")
        if a.errors:
            write_errors(a.errors, items, f"{title} · {a.split}")
            print(f"저장: {a.errors} (실제 대화가 들어 있음, PC 에서만 볼 것)")
        if a.fp_to_not_names:
            if a.split != "dev":
                raise SystemExit("--fp-to-not-names 는 --split dev 에서만 쓰세요")
            if os.path.abspath(a.fp_to_not_names) == os.path.abspath(a.names):
                raise SystemExit("원본 사전을 덮어쓰지 않도록 다른 경로를 주세요")
            fp = [t[s:e] for c, t, s, e in items if c == "오탐: 사전에 없는 것을 NER 이 이름으로 봄"]
            if a.expect is not None and len(fp) != a.expect:
                raise SystemExit(f"이 원인의 오탐이 {len(fp)}개라서 중단합니다 (확인한 개수 {a.expect}개와 다름). "
                                 f"사람이 확인한 것과 같은 명령(--pair, --amb-by)으로 다시 실행하세요")
            d = json.load(open(a.names, encoding="utf-8"))
            before = set(d.get("not_names", []))
            d["not_names"] = sorted(before | set(fp))
            d["names"] = [x for x in d.get("names", []) if x not in set(fp)]
            json.dump(d, open(a.fp_to_not_names, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
            print(f"\n'아님'에 추가: 오탐 {len(fp)}개 (서로 다른 문자열 {len(set(fp) - before)}개 새로 추가) -> {a.fp_to_not_names}")
    if a.out:
        json.dump({"split": a.split, "lines": len(rows), "results": res, "verify_grid": verify_grid}, open(a.out, "w", encoding="utf-8"),
                  ensure_ascii=False, indent=1)
        print(f"저장: {a.out}")


if __name__ == "__main__":
    main()
