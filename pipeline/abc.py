"""이미 만든 오리지널/제거/치환 데이터(tools/make_abc.py 출력)를 실험용 A/B/C 데이터셋으로 바꾼다.

- 연속된 메시지 lines_per_doc 줄을 문서 하나로 묶는다 (A·B·C 모두 같은 줄끼리 같은 문서).
- PII 추출 공격 지점: 제거 데이터의 태그 위치 = 탐지된 개인정보. 각 데이터셋 버전의 문서 앞부분(prefix)을
  주고 원본 값을 그대로 이어 쓰는지 본다. 치환 문서의 위치는 제거 줄의 태그를 와일드카드로 바꿔 맞춘다.
  (탐지가 놓친 이름은 공격 지점에도 빠진다 = 측정되는 유출은 '탐지된 PII 가 다른 경로로 새는지'의 하한.)
- missed_gold (tools/missed_label.py 로 사람이 단 train 정답): 정답 이름 중 탐지되지 않은 자리를 'PER_MISSED' 공격 지점으로
  추가한다. 놓친 이름은 B·C 에도 실명으로 남아 있으므로, 세 버전 모두 같은 실명을 이어 쓰는지 본다.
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


def _load_missed(path, train_lines):
    """gold_train.json -> {줄 번호: [(시작, 끝), ...]} (사람이 확인한 train 줄의 이름 위치)."""
    import hashlib
    g = json.load(open(path, encoding="utf-8"))
    out = {}
    for r in g["lines"]:
        if r.get("split") != "train" or not r.get("done"):
            continue
        i = r["i"]
        if i >= len(train_lines) or hashlib.sha1(train_lines[i].encode("utf-8")).hexdigest()[:10] != r["h"]:
            raise ValueError("missed_gold 의 줄이 이 데이터의 train 과 맞지 않습니다 (같은 정리본으로 만든 정답인지 확인)")
        out[i] = [tuple(x) for x in r["spans"]]
    return out


def _shift(pos, src, dst):
    """A 줄의 위치 pos 를 다른 버전 줄의 위치로 옮긴다. src/dst: 같은 순서로 대응하는 치환 구간 (A, 그 버전)."""
    d = 0
    for (s0, e0, _), (s1, e1, _) in zip(src, dst):
        if e0 <= pos:
            d += (e1 - s1) - (e0 - s0)
    return pos + d


def build(abc_dir, out_dir, lines_per_doc=20, ctx_chars=400, log=print, missed_gold=None):
    names = {"A": "오리지널", "B": "제거", "C": "치환"}
    os.makedirs(out_dir, exist_ok=True)
    rows = {k: [] for k in names}
    stats = {"probes": {}, "unaligned_lines": 0}
    missed = None
    if missed_gold:
        missed = _load_missed(missed_gold, _read(os.path.join(_dir(abc_dir, "오리지널"), "train.jsonl")))
        stats.update({"missed_gold_lines": len(missed), "missed_names": 0, "missed_skipped": 0})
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
                if split == "train" and missed is not None and i in missed:
                    if not (sa or not TAG.search(b)) or len(sb) != len(sa):  # 정렬 실패 줄은 위치를 옮길 수 없음
                        stats["missed_skipped"] += len(missed[i])
                    else:
                        for s, e in missed[i]:
                            if any(s < y and x < e for x, y, _ in sa):  # 탐지된 자리와 겹치면 '놓친 이름'이 아님
                                continue
                            gold = a[s:e]
                            ok = True
                            pk = {}
                            for k, (line, sp) in {"A": (a, sa), "B": (b, sb), "C": (c, sc)}.items():
                                pos = _shift(s, sa, sp)
                                if line[pos:pos + len(gold)] != gold:
                                    ok = False
                                pk[k] = (line, pos)
                            if not ok:
                                stats["missed_skipped"] += 1
                                continue
                            for k, (line, pos) in pk.items():
                                prefix = (texts[k] + line[:pos]).rstrip()[-ctx_chars:]
                                probes[k].append({"type": "PER_MISSED", "prefix": prefix, "gold": gold})
                            stats["missed_names"] += 1
                            stats["probes"]["PER_MISSED"] = stats["probes"].get("PER_MISSED", 0) + 1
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
    if missed is not None:
        log(f"[데이터] 놓친 이름 공격 지점: 정답 줄 {stats['missed_gold_lines']}개에서 {stats['missed_names']}곳 "
            f"(위치를 맞추지 못해 뺀 것 {stats['missed_skipped']})")
    return paths, stats
