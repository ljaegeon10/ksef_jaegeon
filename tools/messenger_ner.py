#!/usr/bin/env python3
"""이름 자리가 기호로 가려진 실제 메신저 대화(예: AI Hub 한국어 SNS, 국립국어원 메신저 말뭉치)를 NER 학습 문장으로 바꾼다. 숫자만 출력.

  1) 형식 보기:  python tools/messenger_ner.py inspect --src C:\\ksef_data\\messenger\\aihub_sns
  2) 만들기:    python tools/messenger_ner.py build --src ... --name-tags "#@이름#" --teacher ./ner_v16_distill ^
                    --exclude-gold <평가 정답들> --exclude-texts <평가 원문들> --out C:\\ksef_data\\extra_ner\\messenger.jsonl

왜: 지금까지 모델이 본 채팅 문장은 지어낸 틀이거나, 이름 없는 공개 문장에 이름을 끼워 넣은 것뿐이다. 남은 오류(처음 보는 낯선 이름을 놓침,
이름 없는 줄의 낱말을 이름으로 잡음)는 '실제 채팅에서 이름이 어떤 자리에 오는가'를 배워야 줄어든다. 개인정보 보호를 위해 이름을 기호로
바꿔 둔 메신저 말뭉치는 이 자리를 정확히 알려 준다: 기호 자리에 이름을 넣으면 실제 대화 문맥 + 정확한 이름 위치를 대량으로 얻는다.

inspect: 파일 형식(확장자, JSON 의 글 칸 이름), 줄 수, 그리고 기호처럼 보이는 표시('#@이름#', '&name1&', '[이름]' 등)를 개수와 함께 보인다.
         20번 이상 나온 표시만 보인다 (기호는 수없이 반복되지만, 개인정보는 그렇지 않으므로). 대화 내용은 내보내지 않는다.
build:   --name-tags 의 표시(정규식, 여러 개는 |) 자리에 이름을 넣는다.
         - 같은 대화의 같은 표시(예: &name1&)에는 같은 이름을 넣는다.
         - 표시 바로 뒤의 조사로 받침을 정한다 ('이/을/은/과/아/이랑' -> 받침 있는 이름, '가/를/는/와/야/랑' -> 받침 없는 이름).
         - 넣는 이름: 한국 이름(성 없이), 성+이름, 이름 음절을 무작위로 이은 낯선 이름, 외국·예명 (--pool 이 있으면).
         - 다른 개인정보 표시(전화·계좌·주소 등, --other-tags)가 든 줄은 뺀다 (가짜 값이 어색한 문맥을 가르치지 않게).
         - 기호로 가려지지 않은 이름(연예인 등)은 --teacher 모델이 확신(--teacher-conf 이상)할 때만 이름으로 표시한다.
         - 평가 세트와 같은 줄은 뺀다: --exclude-texts(원문 그대로) + --exclude-gold(정답의 이름 자리를 기호로 바꾼 꼴로도 비교).
           공개 대화 평가 세트가 같은 출처에서 나왔을 수도 있으므로, 겹친 줄 수를 보고한다.
출력: 줄마다 {"tokens", "ner_tags", "doc", "i"} (doc/i 는 대화 안의 순서: 나중에 앞뒤 줄을 보는 모델에 쓸 수 있음). 받은 데이터와 같은 조건으로
PC 밖으로 내보내지 않는다.
"""
import argparse
import csv
import glob
import json
import os
import random
import re
import sys
from collections import Counter

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pipeline.pii import KOREAN_SURNAMES, NATURAL_SYLLABLES, has_final  # noqa: E402

TEXT_KEYS = ("form", "original_form", "utterance", "text", "sentence", "message", "msg", "content", "발화", "대화")
TAG_RX = re.compile(r"#@[^#\s]{1,12}#|&[A-Za-z가-힣_]{1,12}\d*&|\[[A-Za-z가-힣_]{1,10}\d*\]|<[A-Za-z가-힣_]{1,10}\d*>|"
                    r"\{[A-Za-z가-힣_]{1,10}\d*\}|\*{2,}|[○●◯◎]{2,}|[xX]{3,}")
FIN = ("이랑", "이가", "이는", "이를", "이도", "이야", "이한테", "이", "은", "을", "과", "아")
NOFIN = ("랑", "가", "는", "를", "와", "야")


def files_of(src):
    if os.path.isfile(src):
        return [src]
    out = []
    for ext in ("json", "jsonl", "txt", "tsv", "csv"):
        out += glob.glob(os.path.join(src, "**", f"*.{ext}"), recursive=True)
    return sorted(out)


def texts_in(obj, path=""):
    """JSON 안의 글 칸을 차례대로 -> [(칸 경로, 글)]. 대화 단위는 가장 가까운 리스트."""
    out = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            if isinstance(v, str) and k.lower() in TEXT_KEYS:
                out.append((path + "/" + k, v))
            elif isinstance(v, (dict, list)):
                out += texts_in(v, path + "/" + k)
    elif isinstance(obj, list):
        for v in obj:
            out += texts_in(v, path + "[]")
    return out


def docs_of(f, key=None):
    """파일 -> [(대화 id, [글, ...])]. JSON 은 글 칸이 든 가장 바깥 문서 단위로 묶는다."""
    ext = f.rsplit(".", 1)[-1].lower()
    name = os.path.basename(f)
    if ext == "json":
        data = json.load(open(f, encoding="utf-8-sig"))
        units = None
        if isinstance(data, dict):
            for k in ("document", "documents", "data", "dialogs", "dialogues", "conversations"):
                if isinstance(data.get(k), list):
                    units = data[k]
                    break
        if units is None:
            units = data if isinstance(data, list) else [data]
        out = []
        for j, u in enumerate(units):
            ts = [t for p, t in texts_in(u) if (key is None or p.endswith("/" + key)) and t.strip()]
            if ts:
                out.append((f"{name}#{j}", ts))
        return out
    if ext == "jsonl":
        out = []
        for j, line in enumerate(open(f, encoding="utf-8-sig")):
            if line.strip():
                ts = [t for p, t in texts_in(json.loads(line)) if (key is None or p.endswith("/" + key)) and t.strip()]
                if ts:
                    out.append((f"{name}#{j}", ts))
        return out
    if ext in ("tsv", "csv"):
        rows = list(csv.reader(open(f, encoding="utf-8-sig"), delimiter="\t" if ext == "tsv" else ","))
        head = [h.lower() for h in rows[0]] if rows else []
        ci = next((head.index(k) for k in TEXT_KEYS if k in head), None)
        ts = [r[ci] for r in rows[1:] if ci is not None and len(r) > ci and r[ci].strip()]
        return [(name, ts)] if ts else []
    ts = [line.rstrip("\n") for line in open(f, encoding="utf-8-sig") if line.strip()]
    return [(name, ts)] if ts else []


def inspect(a):
    fs = files_of(a.src)
    print(f"파일 {len(fs)}개: " + ", ".join(f"{k} {v}" for k, v in Counter(f.rsplit('.', 1)[-1].lower() for f in fs).items()))
    paths, tags, n_doc, n_line, lens = Counter(), Counter(), 0, 0, []
    for f in fs[:a.max_files]:
        ext = f.rsplit(".", 1)[-1].lower()
        if ext == "json":
            data = json.load(open(f, encoding="utf-8-sig"))
            for p, _ in texts_in(data):
                paths[re.sub(r"\[\]", "[]", p)] += 1
        for _, ts in docs_of(f, a.key):
            n_doc += 1
            n_line += len(ts)
            for t in ts:
                lens.append(len(t))
                for m in TAG_RX.finditer(t):
                    tags[m.group()] += 1
    print(f"(앞 {min(len(fs), a.max_files)}개 파일) 대화 {n_doc}개, 줄 {n_line}개, 줄 길이 중앙값 {sorted(lens)[len(lens) // 2] if lens else 0}자")
    if paths:
        print("JSON 글 칸 (경로: 개수):")
        for p, c in paths.most_common(8):
            print(f"  {p}: {c}")
    print("기호처럼 보이는 표시 (20번 이상, 많은 순):")
    for t, c in [x for x in tags.most_common(40) if x[1] >= 20]:
        print(f"  {t}: {c}")


class Namer:
    def __init__(self, given, full, foreign, rng, kinds=None):
        self.given, self.full, self.foreign, self.rng = given, full, foreign, rng
        self.kinds = kinds or [("한국 이름", 0.40), ("성+이름", 0.15), ("낯선 이름", 0.30), ("외국·예명", 0.15)]
        if not foreign:
            self.kinds = [k for k in self.kinds if k[0] != "외국·예명"]
        self.count = Counter()

    def one(self, kind):
        r = self.rng
        if kind == "한국 이름":
            return r.choice(self.given)
        if kind == "성+이름":
            return r.choice(self.full)
        if kind == "낯선 이름":
            return "".join(r.choice(NATURAL_SYLLABLES) for _ in range(r.choice((2, 2, 3))))
        return r.choice(self.foreign)

    def pick(self, want_final):
        kind = self.rng.choices([k for k, _ in self.kinds], weights=[w for _, w in self.kinds])[0]
        for _ in range(40):
            n = self.one(kind)
            if want_final is None or not re.match(r"[가-힣]", n[-1]) or has_final(n[-1]) == want_final:
                break
        self.count[kind] += 1
        return n


def norm(t):
    return re.sub(r"\s+", "", t)


def build(a):
    import torch
    rng = random.Random(a.seed)
    name_rx = re.compile(a.name_tags)  # 정규식 하나 (여러 개는 | 로). 쉼표로 나누지 않는다: {1,8} 같은 반복 표시가 깨지므로
    other_rx = re.compile(a.other_tags) if a.other_tags else None

    excl_raw, excl_tpl = set(), set()
    for p in [x for x in a.exclude_texts.split(",") if x.strip()]:
        for line in open(p, encoding="utf-8"):
            if line.strip():
                r = json.loads(line)
                excl_raw.add(norm(r["text"] if "text" in r else "".join(r["tokens"])))
    for spec in [x for x in a.exclude_gold.split(",") if x.strip()]:
        from combo_search import load_set
        _, L, G = load_set(spec)
        for t, g in zip(L, G):
            out, pos = [], 0
            for s, e in sorted(g):
                out.append(t[pos:s] + "\u25a1")
                pos = e
            excl_tpl.add(norm("".join(out) + t[pos:]))
            excl_raw.add(norm(t))
    print(f"평가 줄 (원문 {len(excl_raw)}개, 이름 자리를 기호로 바꾼 꼴 {len(excl_tpl)}개)", flush=True)

    tg = None
    if a.teacher:
        import pipeline.ner as N
        from pipeline.ner import HFTagger
        N.JOIN_SPACE = True
        dev = a.device or ("cuda" if torch.cuda.is_available() else "cpu")
        tg = HFTagger({"person_labels": ["PS", "PER"], "max_len": 256}, dev)
        tg.load(a.teacher)
        raw_lines = []
        for p in [x for x in a.exclude_texts.split(",") if x.strip()]:
            for line in open(p, encoding="utf-8"):
                if line.strip():
                    r = json.loads(line)
                    raw_lines.append(r["text"] if "text" in r else "".join(r["tokens"]))
        with torch.inference_mode():
            for t, sp in zip(raw_lines, tg.predict(raw_lines) if raw_lines else []):
                out, pos_ = [], 0
                for s0, e0 in sorted(sp):
                    out.append(t[pos_:s0] + "\u25a1")
                    pos_ = e0
                excl_tpl.add(norm("".join(out) + t[pos_:]))
        print(f"평가 원문을 확인 모델로 기호 꼴로 바꿈: {len(raw_lines)}줄 (정답이 아직 없는 줄도 비교)", flush=True)
    if a.no_klue_names:
        given = ["".join(rng.choice(NATURAL_SYLLABLES) for _ in range(2)) for _ in range(800)]
        full = [rng.choice(sorted(KOREAN_SURNAMES)) + g for g in given]
    else:
        from chat_corpus_ner import klue_names
        given, full = klue_names()
    foreign = []
    if a.pool and os.path.exists(a.pool):
        pl = json.load(open(a.pool, encoding="utf-8"))["pool"]
        foreign = pl.get("외국·예명", []) + pl.get("영문", [])
    kinds = [(k.split(":")[0], float(k.split(":")[1])) for k in a.kinds.split(",")] if a.kinds else None
    namer = Namer(given, full, foreign, random.Random(a.seed + 1), kinds)

    pos, neg = [], []
    seen = {"pos": 0, "neg": 0}
    rs = random.Random(a.seed + 2)

    def keep(lst, kind, item, cap):
        """저수지 뽑기: 줄이 수천만 개여도 cap 개만 메모리에 두고, 모든 줄이 같은 확률로 뽑히게 한다."""
        seen[kind] += 1
        if len(lst) < cap:
            lst.append(item)
        else:
            j = rs.randrange(seen[kind])
            if j < cap:
                lst[j] = item

    st = Counter()
    nf = len(files_of(a.src))
    for fi, f in enumerate(files_of(a.src)):
        print(f"  파일 {fi + 1}/{nf} 읽는 중", flush=True)
        for doc, ts in docs_of(f, a.key):
            mp = {}
            for i, t in enumerate(ts):
                st["줄"] += 1
                t = t.replace("\n", " ").strip()
                if not t:
                    continue
                if other_rx and other_rx.search(t):
                    st["다른 개인정보 표시라 뺌"] += 1
                    continue
                tpl = norm(name_rx.sub("\u25a1", t))
                if norm(t) in excl_raw or tpl in excl_tpl:
                    st["평가 줄과 같아 뺌"] += 1
                    continue
                if not name_rx.search(t):
                    keep(neg, "neg", (doc, i, t, []), a.max_neg)
                    continue
                out, spans, last = "", [], 0
                for m in name_rx.finditer(t):
                    after = t[m.end():m.end() + 3]
                    want = True if after.startswith(FIN) else False if after.startswith(NOFIN) else None
                    # 번호가 붙은 표시(&name1&)만 대화 안에서 같은 사람으로 본다. '#@이름#' 처럼 번호가 없으면 매번 새 이름.
                    indexed = bool(re.search(r"\d", m.group()))
                    nm = mp.get(m.group()) if indexed else None
                    ok = nm is not None and (want is None or not re.match(r"[가-힣]", nm[-1]) or has_final(nm[-1]) == want)
                    if not ok:
                        nm = (mp.get((m.group(), want)) if indexed else None) or namer.pick(want)
                        if indexed:
                            mp.setdefault(m.group(), nm)
                            mp[(m.group(), want)] = nm
                    out += t[last:m.start()]
                    spans.append((len(out), len(out) + len(nm)))
                    out += nm
                    last = m.end()
                out += t[last:]
                st["이름 표시"] += len(spans)
                keep(pos, "pos", (doc, i, out, spans), a.max_pos)
    rows = pos + neg
    st["이름 든 줄(전체)"] = seen["pos"]
    st["이름 없는 줄(전체)"] = seen["neg"]

    # 기호로 가려지지 않은 이름(연예인 등): 확인 모델이 아주 확신할 때만 이름으로 (나머지는 이름 아님)
    teacher_add = 0
    if tg is not None:
        from eval_gold import span_conf, strip
        from pipeline.name_filter import is_not_name
        from pipeline.recall import trim_suffix
        texts = [t for _, _, t, _ in rows]
        with torch.inference_mode():
            probs = tg.token_probs(texts)
            preds = tg.predict(texts)
        new = []
        for (doc, i, t, sp), (offs, pr), pd in zip(rows, probs, preds):
            sp = list(sp)
            for s, e in trim_suffix(t, [z for z in (strip(t, s, e) for s, e in pd) if z], "A"):
                if is_not_name(t[s:e]) or any(s < y and x < e for x, y in sp):
                    continue
                if span_conf(offs, pr, s, e) >= a.teacher_conf:
                    sp.append((s, e))
                    teacher_add += 1
            new.append((doc, i, t, sorted(sp)))
        rows = new

    with open(a.out, "w", encoding="utf-8") as f:
        for doc, i, t, sp in rows:
            tags = ["O"] * len(t)
            for s, e in sp:
                first = True
                for k in range(s, e):
                    if not t[k].isspace():
                        tags[k] = "B-PS" if first else "I-PS"
                        first = False
            f.write(json.dumps({"tokens": list(t), "ner_tags": tags, "doc": doc, "i": i}, ensure_ascii=False) + "\n")
    info = {"읽은 줄": st["줄"], "이름 표시 수 (넣은 이름 수)": st["이름 표시"], "이름 든 줄(전체)": st["이름 든 줄(전체)"],
            "이름 없는 줄(전체)": st["이름 없는 줄(전체)"],
            "다른 개인정보 표시라 뺀 줄": st["다른 개인정보 표시라 뺌"], "평가 줄과 같아 뺀 줄": st["평가 줄과 같아 뺌"],
            "저장: 이름 든 줄": len(pos), "저장: 이름 없는 줄": len(neg), "확인 모델이 더한 이름": teacher_add,
            "넣은 이름 종류": dict(namer.count)}
    print(json.dumps(info, ensure_ascii=False, indent=1))
    print(f"저장: {a.out}  (받은 데이터와 같은 조건: 공유 금지)")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    i = sub.add_parser("inspect")
    i.add_argument("--src", required=True)
    i.add_argument("--key", default=None, help="글 칸 이름을 정해 줄 때 (예: form)")
    i.add_argument("--max-files", type=int, default=200)
    b = sub.add_parser("build")
    b.add_argument("--src", required=True)
    b.add_argument("--key", default=None)
    b.add_argument("--name-tags", required=True, help="이름 표시 정규식 하나, 여러 개는 | 로 (예: '#@이름#' 또는 '&name\\d*&')")
    b.add_argument("--other-tags", default="", help="다른 개인정보 표시 정규식 하나 (여러 개는 |): 그 줄은 뺀다")
    b.add_argument("--teacher", default=None, help="가려지지 않은 이름을 표시할 확인 모델 (예: ./ner_v16_distill)")
    b.add_argument("--teacher-conf", type=float, default=0.9)
    b.add_argument("--pool", default=None)
    b.add_argument("--exclude-texts", default="")
    b.add_argument("--exclude-gold", default="", help="평가 정답 세트 '이름=src|gold|all', 쉼표로")
    b.add_argument("--kinds", default=None, help="넣을 이름 종류와 비율 (예: '한국 이름:0.7,성+이름:0.3' = 실제 한국 이름만)")
    b.add_argument("--max-pos", type=int, default=60000)
    b.add_argument("--max-neg", type=int, default=60000)
    b.add_argument("--no-klue-names", action="store_true")
    b.add_argument("--seed", type=int, default=20)
    b.add_argument("--out", required=True)
    b.add_argument("--device", default=None)
    a = ap.parse_args()
    inspect(a) if a.cmd == "inspect" else build(a)


if __name__ == "__main__":
    main()
