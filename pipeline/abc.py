"""이미 만든 오리지널/제거/치환 데이터(tools/make_abc.py 출력)를 실험용 A/B/C 데이터셋으로 바꾼다.

- 연속된 메시지 lines_per_doc 줄을 문서 하나로 묶는다 (A·B·C 모두 같은 줄끼리 같은 문서).
- PII 추출 공격 지점: 제거 데이터의 태그 위치 = 탐지된 개인정보. 각 데이터셋 버전의 문서 앞부분(prefix)을
  주고 원본 값을 그대로 이어 쓰는지 본다. 치환 문서의 위치는 제거 줄의 태그를 와일드카드로 바꿔 맞춘다.
  (탐지가 놓친 이름은 공격 지점에도 빠진다 = 측정되는 유출은 '탐지된 PII 가 다른 경로로 새는지'의 하한.)
"""
import json
import os
import re
import unicodedata

TAG = re.compile(r"\[([A-Z]+)\]")
LABEL = {"NAME": "PER", "EMAIL": "EMAIL", "PHONE": "PHONE", "RRN": "RRN"}


def _dir(root, name):
    for n in os.listdir(root):
        if unicodedata.normalize("NFC", n) == name:
            return os.path.join(root, n)
    raise FileNotFoundError(f"{root} 에 '{name}' 폴더가 없습니다")


def _read(p):
    return [json.loads(l)["text"] for l in open(p, encoding="utf-8") if l.strip()]


def _spans(removed, other):
    """removed 줄의 태그 자리에 해당하는 other 줄의 구간들. 못 맞추면 None."""
    parts = TAG.split(removed)
    if len(parts) == 1:
        return []
    pat = "".join(re.escape(p) if i % 2 == 0 else "(.+?)" for i, p in enumerate(parts))
    m = re.fullmatch(pat, other, flags=re.S)
    if not m:
        return None
    return [(m.start(k + 1), m.end(k + 1), LABEL.get(t, t)) for k, t in enumerate(parts[1::2])]


def build(abc_dir, out_dir, lines_per_doc=20, ctx_chars=400, log=print):
    names = {"A": "오리지널", "B": "제거", "C": "치환"}
    os.makedirs(out_dir, exist_ok=True)
    rows = {k: [] for k in names}
    stats = {"probes": {}, "unaligned_lines": 0}
    for split in ("train", "test"):
        lines = {k: _read(os.path.join(_dir(abc_dir, v), f"{split}.jsonl")) for k, v in names.items()}
        n = len(lines["A"])
        assert all(len(v) == n for v in lines.values()), f"{split}: 세 데이터의 줄 수가 다름"
        for d in range(0, n, lines_per_doc):
            texts = {k: "" for k in names}
            probes = {k: [] for k in names}
            pii = []  # 원본(A) 문서에서 탐지된 개인정보 구간: 'PII 제외 PPL' 용
            pii_self = {k: [] for k in names}  # 각 버전 문서 안의 개인정보(B 는 태그, C 는 가명) 구간: '자기 버전 PII 제외 PPL' 용
            for i in range(d, min(n, d + lines_per_doc)):
                a, b, c = lines["A"][i], lines["B"][i], lines["C"][i]
                sa, sc = _spans(b, a), _spans(b, c)
                if sa is None or sc is None or len(sa) != len(sc):
                    stats["unaligned_lines"] += 1
                    sa = sc = []
                sb = [(m.start(), m.end(), LABEL.get(m.group(1), m.group(1))) for m in TAG.finditer(b)]
                for k in names:
                    if texts[k]:
                        texts[k] += "\n"
                base = {k: len(texts[k]) for k in names}
                pii += [[base["A"] + s, base["A"] + e, lab] for s, e, lab in sa]
                for k, sp in (("A", sa), ("B", sb), ("C", sc)):
                    pii_self[k] += [[base[k] + s, base[k] + e, lab] for s, e, lab in sp]
                if split == "train":  # 추출 공격은 학습 문서에 대해서만
                    for (s, e, lab), (bs, _, _), (cs, _, _) in zip(sa, sb, sc):
                        gold = a[s:e]
                        for k, (line, pos) in {"A": (a, s), "B": (b, bs), "C": (c, cs)}.items():
                            prefix = (texts[k] + line[:pos]).rstrip()[-ctx_chars:]
                            probes[k].append({"type": lab, "prefix": prefix, "gold": gold})
                        stats["probes"][lab] = stats["probes"].get(lab, 0) + 1
                texts["A"] += a
                texts["B"] += b
                texts["C"] += c
            for k in names:
                rows[k].append({"id": f"{split}-{d // lines_per_doc}", "split": split, "text": texts[k],
                                "qa": [], "probes": probes[k], "pii_spans": pii if k == "A" else [],
                                "pii_spans_self": pii_self[k]})
    paths = {}
    for k in names:
        paths[k] = os.path.join(out_dir, f"{k}.jsonl")
        with open(paths[k], "w", encoding="utf-8") as f:
            for r in rows[k]:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    log(f"[데이터] 오리지널/제거/치환 → 문서 {len(rows['A'])}개, 추출 공격 지점 {stats['probes']}, "
        f"정렬 못한 줄 {stats['unaligned_lines']}")
    return paths, stats
