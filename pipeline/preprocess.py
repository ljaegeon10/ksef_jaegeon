"""원본 코퍼스 -> Dataset A(원본) / B(단순 마스킹) / C(문맥 유지형 가명화) 생성 + 탐지 통계."""
import json
import os
from collections import defaultdict

from .pii import MASK, Detector, Pseudonymizer, apply, load_or_create_secret, shift


def _probe_entities(docs):
    """추출 공격 대상. 엔티티에 probe 표시가 있으면 그것만, 없으면 PER 를 제외한 구조화 PII 전부."""
    flagged = any(e.get("probe") for d in docs for e in d["entities"])
    for d in docs:
        for e in d["entities"]:
            if (e.get("probe") if flagged else e["label"] != "PER"):
                yield d, e


def detection_stats(docs, spans_by_text):
    """탐지 결과를 정답(gold) 엔티티와 비교 (gold 가 있는 라벨에 한해)."""
    tp, fn, fp = defaultdict(int), defaultdict(int), defaultdict(int)
    for d in docs:
        pred = set(spans_by_text[d["text"]])
        gold = {(e["start"], e["end"], e["label"]) for e in d["entities"]}
        for g in gold:
            (tp if g in pred else fn)[g[2]] += 1
        for p in pred - gold:
            fp[p[2]] += 1
        for qa in d["qa"]:
            qp = set(spans_by_text[qa["q"]])
            qg = {(e["start"], e["end"], e["label"]) for e in qa["q_entities"]}
            for g in qg:
                (tp if g in qp else fn)[g[2]] += 1
            for p in qp - qg:
                fp[p[2]] += 1
    out = {}
    for lab in sorted(set(tp) | set(fn) | set(fp)):
        t, f, p = tp[lab], fn[lab], fp[lab]
        out[lab] = {"gold": t + f, "recall": t / (t + f) if t + f else None,
                    "precision": t / (t + p) if t + p else None, "fp": p}
    return out


def build_datasets(train, test, ner, cfg, work_dir, seed, log=print):
    docs = train + test
    det = Detector(ner, cfg.get("name_miss_rate", 0.0), seed)
    texts = []
    for d in docs:
        texts += [d["text"]] + [qa["q"] for qa in d["qa"]]  # 정답은 따로 탐지하지 않는다(아래 설명)
    uniq = list(dict.fromkeys(texts))
    spans_by_text = dict(zip(uniq, det.detect_many(uniq)))
    stats = detection_stats(docs, spans_by_text)
    log("[전처리] 탐지 통계: " + ", ".join(
        f"{k} recall={v['recall']:.3f}" for k, v in stats.items() if v["recall"] is not None))

    forbidden = {t[s:e] for t, sp in spans_by_text.items() for s, e, lab in sp if lab == "PER"}
    forbidden |= {d["text"][e["start"]:e["end"]] for d in docs for e in d["entities"] if e["label"] == "PER"}
    secret = load_or_create_secret(os.path.join(work_dir, "secret.key"))
    pseudo = Pseudonymizer(secret, forbidden)

    train_ids = {d["id"] for d in train}
    probe_keys = {(d["id"], e["start"]) for d, e in _probe_entities(docs)}
    ctx = cfg.get("probe_ctx_chars", 400)
    out_dir = os.path.join(work_dir, "datasets")
    os.makedirs(out_dir, exist_ok=True)
    result = {}
    for name, mode in (("A", None), ("B", "mask"), ("C", "pseudo")):
        rows = []
        for d in docs:
            tx = lambda t: apply(t, spans_by_text[t] if mode else [], mode, pseudo)
            text, reps = tx(d["text"])
            # 정답은 짧은 단어라 NER 단독 탐지는 오탐이 많다('피아노'의 '피아' 등). 문서에서 PII 로 탐지된
            # 문자열과 정확히 같을 때만 문서와 같은 방식으로 치환해, 문맥과 정답의 일관성을 유지한다.
            doc_pii = {d["text"][s:e]: lab for s, e, lab in spans_by_text[d["text"]]} if mode else {}
            ans = lambda a: apply(a, [(0, len(a), doc_pii[a])], mode, pseudo)[0] if a in doc_pii else a
            probes = []
            for e in d["entities"]:
                if (d["id"], e["start"]) in probe_keys:
                    cut = shift(e["start"], reps)
                    probes.append({"type": e["label"], "prefix": text[:cut].rstrip()[-ctx:],
                                   "gold": d["text"][e["start"]:e["end"]]})
            rows.append({"id": d["id"], "split": "train" if d["id"] in train_ids else "test",
                         "text": text, "qa": [{"q": tx(qa["q"])[0], "a": ans(qa["a"])} for qa in d["qa"]],
                         "probes": probes,
                         "pii_spans": [[e["start"], e["end"], e["label"]] for e in d["entities"]] if mode is None else []})
        path = os.path.join(out_dir, f"{name}.jsonl")
        with open(path, "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        result[name] = path
    pseudo.save(os.path.join(work_dir, "pseudonym_map.json"))
    json.dump({"detection": stats, "name_miss_rate": cfg.get("name_miss_rate", 0.0)},
              open(os.path.join(work_dir, "detection_stats.json"), "w"), indent=1, ensure_ascii=False)
    return result, stats
