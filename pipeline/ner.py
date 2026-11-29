"""인명(PER) NER. 문자 단위 BIO 태깅 -> 문자 오프셋 span.

backend
  hf      : AutoModelForTokenClassification (기본 klue/roberta-base). 각 문자를 하나의 word 로 넣어 문자 단위 라벨링.
  bilstm  : 다운로드 없이 도는 문자 BiLSTM (오프라인/스모크 테스트용)
이미 파인튜닝한 체크포인트가 있으면 ner.pretrained_dir 로 지정하면 학습을 건너뛴다
(라벨은 O / B-* / I-* 형식이어야 하며 문자 단위 입력 규약을 따른다).
"""
import json
import os
import random

import torch
import torch.nn as nn

LABELS = ["O", "B-PER", "I-PER"]


def doc_lines(doc, label="PER"):
    """문서 -> [(줄 텍스트, [(s,e), ...])] (줄 안 오프셋). QA 질문도 NER 학습 텍스트에 포함."""
    items, off = [], 0
    for ln in doc["text"].split("\n"):
        sp = [(e["start"] - off, e["end"] - off) for e in doc["entities"]
              if e["label"] == label and e["start"] >= off and e["end"] <= off + len(ln)]
        items.append((ln, sp))
        off += len(ln) + 1
    for qa in doc.get("qa", []):
        items.append((qa["q"], [(e["start"], e["end"]) for e in qa["q_entities"] if e["label"] == label]))
    return items


def to_tags(text, spans):
    tags = [0] * len(text)
    for s, e in spans:
        tags[s] = 1
        for i in range(s + 1, e):
            tags[i] = 2
    return tags


# True 이면 '도널드 트럼프'처럼 공백 뒤에 이름 안쪽(I) 표지가 이어질 때 한 이름으로 묶는다 (뉴스·외국 이름).
# 기본값 False 는 지금까지의 모든 결과와 같은 동작(공백에서 끊음). 채팅의 한국 이름에는 공백이 없어 거의 차이가 없다.
JOIN_SPACE = False


def decode_tags(text, tags):
    spans, cur = [], None
    for i, t in enumerate(tags):
        if text[i].isspace():
            if JOIN_SPACE and cur is not None:
                continue  # 공백은 건너뛰고, 다음 글자가 I 이면 같은 이름으로 이어 붙인다 (끝 위치는 글자에서만 늘어남)
            t = 0
        if t == 1 or (t == 2 and cur is None):
            if cur:
                spans.append(tuple(cur))
            cur = [i, i + 1]
        elif t == 2:
            cur[1] = i + 1
        else:
            if cur:
                spans.append(tuple(cur))
            cur = None
    if cur:
        spans.append(tuple(cur))
    return spans


def spans_from_tokens(t, offs, tok_tags):
    """토큰 태그(0/1/2) -> 글자 태그 -> 이름 span. 한 토큰이 여러 글자면 첫 글자만 B, 나머지는 I."""
    tags = [0] * len(t)
    for (s0, e0), tg in zip(offs, tok_tags):
        if e0 <= s0:
            continue
        first = True
        for c in range(s0, e0):
            if not t[c].isspace():
                tags[c] = tg if (first or tg == 0) else 2
                first = False
    return decode_tags(t, tags)


class AvgTagger:
    """두(여러) 문장 단위 NER 의 토큰별 인명 확률을 평균 내어 판단한다.
    '둘 다 이름이라고 할 때만'(합의)보다 부드러운 결합: 한 모델이 확신하고 다른 모델이 애매하면 이름으로 볼 수 있다.
    thresh: 평균 인명 확률(B+I)이 이 값 이상인 토큰을 이름으로 본다 (낮추면 재현율↑, 높이면 정밀도↑)."""

    def __init__(self, taggers, thresh=0.5, weights=None):
        self.taggers, self.thresh = taggers, thresh
        self.weights = weights or [1.0] * len(taggers)
        self.mode = "sentence"
        self._cache = None

    def probs(self, lines):
        key = list(lines)  # 내용으로 비교 (id 는 해제된 리스트의 주소가 재사용될 수 있음)
        if self._cache and self._cache[0] == key:
            return self._cache[1]
        per = [t.token_probs(lines) for t in self.taggers]
        tot = sum(self.weights)
        out = []
        for k in range(len(lines)):
            offs = per[0][k][0]
            if any(p[k][0] != offs for p in per[1:]):
                raise ValueError("두 모델의 토크나이저가 달라 확률을 평균 낼 수 없습니다 (같은 기반 모델이어야 함)")
            avg = [[sum(w * p[k][1][n][c] for w, p in zip(self.weights, per)) / tot for c in range(3)]
                   for n in range(len(offs))]
            out.append((offs, avg))
        self._cache = (key, out)
        return out

    def predict(self, lines):
        out = []
        for t, (offs, pr) in zip(lines, self.probs(lines)):
            if not t.strip():
                out.append([])
                continue
            tags = [(1 if pb >= pi else 2) if pb + pi >= self.thresh else 0 for _, pb, pi in pr]
            out.append(spans_from_tokens(t, offs, tags))
        return out


def entity_f1(gold, pred):
    """gold/pred: 줄별 span 리스트. 엔티티 단위 exact match."""
    tp = fp = fn = 0
    for g, p in zip(gold, pred):
        g, p = set(g), set(p)
        tp += len(g & p)
        fp += len(p - g)
        fn += len(g - p)
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return {"precision": prec, "recall": rec, "f1": f1, "tp": tp, "fp": fp, "fn": fn}


class BiLSTMTagger:
    def __init__(self, cfg, device):
        self.cfg, self.device, self.vocab, self.net = cfg, device, None, None

    def _ids(self, text):
        return [self.vocab.get(c, 1) for c in text]

    def _build(self):
        class Net(nn.Module):
            def __init__(s, v):
                super().__init__()
                s.emb = nn.Embedding(v, 96, padding_idx=0)
                s.rnn = nn.LSTM(96, 128, num_layers=2, bidirectional=True, batch_first=True, dropout=0.1)
                s.out = nn.Linear(256, 3)

            def forward(s, x):
                return s.out(s.rnn(s.emb(x))[0])

        self.net = Net(max(self.vocab.values()) + 1).to(self.device)

    def _pad(self, seqs, val):
        m = max(len(s) for s in seqs)
        return torch.tensor([s + [val] * (m - len(s)) for s in seqs], device=self.device)

    def fit(self, examples, seed=0):
        torch.manual_seed(seed), random.seed(seed)
        chars = sorted({c for t, _ in examples for c in t})
        self.vocab = {c: i + 2 for i, c in enumerate(chars)}
        self.vocab["<unk>"] = 1
        self._build()
        opt = torch.optim.Adam(self.net.parameters(), lr=self.cfg.get("lr", 3e-3))
        data = [(self._ids(t), to_tags(t, sp)) for t, sp in examples if t]
        for ep in range(self.cfg["epochs"]):
            random.shuffle(data)
            self.net.train()
            for i in range(0, len(data), self.cfg["batch_size"]):
                b = data[i:i + self.cfg["batch_size"]]
                x, y = self._pad([a for a, _ in b], 0), self._pad([t for _, t in b], -100)
                loss = nn.functional.cross_entropy(self.net(x).transpose(1, 2), y, ignore_index=-100)
                opt.zero_grad(), loss.backward(), opt.step()

    @torch.no_grad()
    def predict(self, lines):
        self.net.eval()
        out = []
        for i in range(0, len(lines), 64):
            b = lines[i:i + 64]
            if not any(b):
                out += [[] for _ in b]
                continue
            x = self._pad([self._ids(t) or [1] for t in b], 0)
            tags = self.net(x).argmax(-1).tolist()
            out += [decode_tags(t, tg[:len(t)]) if t else [] for t, tg in zip(b, tags)]
        return out

    def save(self, d):
        os.makedirs(d, exist_ok=True)
        torch.save({"vocab": self.vocab, "sd": self.net.state_dict()}, os.path.join(d, "bilstm.pt"))

    def load(self, d):
        ck = torch.load(os.path.join(d, "bilstm.pt"), map_location=self.device)
        self.vocab = ck["vocab"]
        self._build()
        self.net.load_state_dict(ck["sd"])


class HFTagger:
    def __init__(self, cfg, device):
        self.cfg, self.device, self.tok, self.model = cfg, device, None, None
        self.max_len = cfg.get("max_len", 256)
        self.person = tuple(cfg.get("person_labels", ["PS", "PER"]))  # KLUE 는 PS, 자체 학습은 PER
        self.ps_bias = float(cfg.get("ps_bias", 0.0))  # 인명 로짓에 더할 값 (>0 이면 recall 상승, precision 하락)
        self.mode = "char"

    def _load(self, path):
        from transformers import AutoModelForTokenClassification, AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(path)
        self.model = AutoModelForTokenClassification.from_pretrained(
            path, num_labels=3, id2label=dict(enumerate(LABELS)), label2id={l: i for i, l in enumerate(LABELS)}
        ) if path == self.cfg.get("model") else AutoModelForTokenClassification.from_pretrained(path)
        self.model.to(self.device)
        self.mode = _read_mode(path)
        self.person_ids = [i for i, n in self.model.config.id2label.items()
                           if n != "O" and n.split("-", 1)[-1] in self.person]

    def _enc(self, texts, tags=None):
        words = [[c for c in t if not c.isspace()] or ["_"] for t in texts]
        enc = self.tok(words, is_split_into_words=True, truncation=True, max_length=self.max_len,
                       padding=True, return_tensors="pt")
        maps, labels = [], []
        for b, t in enumerate(texts):
            idx = [i for i, c in enumerate(t) if not c.isspace()]
            maps.append(idx)
            if tags is not None:
                lab, prev = [], None
                for w in enc.word_ids(b):
                    lab.append(-100 if w is None or w == prev else tags[b][idx[w]] if idx else -100)
                    prev = w
                labels.append(lab)
        return enc, maps, labels

    def fit(self, examples, seed=0):
        from transformers import get_linear_schedule_with_warmup
        torch.manual_seed(seed), random.seed(seed)
        self._load(self.cfg["model"])
        data = [(t, to_tags(t, sp)) for t, sp in examples if t.strip()]
        bs, ep = self.cfg["batch_size"], self.cfg["epochs"]
        opt = torch.optim.AdamW(self.model.parameters(), lr=self.cfg["lr"], weight_decay=0.01)
        steps = ep * ((len(data) + bs - 1) // bs)
        sch = get_linear_schedule_with_warmup(opt, int(0.1 * steps), steps)
        for _ in range(ep):
            random.shuffle(data)
            self.model.train()
            for i in range(0, len(data), bs):
                b = data[i:i + bs]
                enc, _, lab = self._enc([t for t, _ in b], [g for _, g in b])
                enc = {k: v.to(self.device) for k, v in enc.items()}
                loss = self.model(**enc, labels=torch.tensor(lab, device=self.device)).loss
                opt.zero_grad(), loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                opt.step(), sch.step()

    def _logits(self, enc):
        lg = self.model(**{k: v.to(self.device) for k, v in enc.items()}).logits
        if self.ps_bias:
            lg[..., self.person_ids] += self.ps_bias
        return lg.argmax(-1).tolist()

    def _tag(self, name):
        if name.split("-", 1)[-1] not in self.person:  # LC/OG/DT 등 다른 개체명은 무시
            return 0
        return 1 if name.startswith("B-") else 2 if name.startswith("I-") else 0

    @torch.no_grad()
    def predict(self, lines):
        self.model.eval()
        if self.mode == "sentence":
            return self._predict_sentence(lines)
        id2 = self.model.config.id2label
        out = []
        for i in range(0, len(lines), 32):
            b = lines[i:i + 32]
            enc, maps, _ = self._enc(b)
            logits = self._logits(enc)
            for j, t in enumerate(b):
                tags, prev = [0] * len(t), None
                for pos, w in enumerate(enc.word_ids(j)):
                    if w is not None and w != prev and maps[j]:
                        tags[maps[j][w]] = self._tag(id2[logits[j][pos]])
                    prev = w
                out.append(decode_tags(t, tags))
        return out

    def _predict_sentence(self, lines):
        """문장 통째 토크나이즈 (train_ner.py --mode sentence 로 학습한 모델)."""
        id2, out = self.model.config.id2label, []
        for i in range(0, len(lines), 32):
            b = [t if t.strip() else " " for t in lines[i:i + 32]]
            enc = self.tok(b, truncation=True, max_length=self.max_len, padding=True,
                           return_offsets_mapping=True, return_tensors="pt")
            offs = enc.pop("offset_mapping").tolist()
            logits = self._logits(enc)
            for j, t in enumerate(b):
                tok_tags = [self._tag(id2[logits[j][pos]]) for pos in range(len(offs[j]))]
                out.append(spans_from_tokens(t, offs[j], tok_tags) if lines[i + j].strip() else [])
        return out

    @torch.no_grad()
    def token_probs(self, lines):
        """문장 단위 모델의 토큰별 (O, 인명 시작 B, 인명 안쪽 I) 확률. 반환: 줄마다 (offsets, [[pO, pB, pI], ...]).
        ps_bias 는 적용하지 않는다 (확률 평균은 AvgTagger 의 기준값으로 조절)."""
        if self.mode != "sentence":
            raise ValueError("확률 평균은 문장 단위(sentence) 모델만 지원합니다")
        self.model.eval()
        id2 = self.model.config.id2label
        b_ids = [i for i, n in id2.items() if n.startswith("B-") and n[2:] in self.person]
        i_ids = [i for i, n in id2.items() if n.startswith("I-") and n[2:] in self.person]
        out = []
        for i in range(0, len(lines), 32):
            b = [t if t.strip() else " " for t in lines[i:i + 32]]
            enc = self.tok(b, truncation=True, max_length=self.max_len, padding=True,
                           return_offsets_mapping=True, return_tensors="pt")
            offs = enc.pop("offset_mapping").tolist()
            pr = self.model(**{k: v.to(self.device) for k, v in enc.items()}).logits.float().softmax(-1)
            pb, pi = pr[..., b_ids].sum(-1), pr[..., i_ids].sum(-1)
            tri = torch.stack([1 - pb - pi, pb, pi], -1).cpu().tolist()
            for j in range(len(b)):
                n = len(offs[j])
                out.append((offs[j], tri[j][:n]))
        return out

    def save(self, d):
        self.model.save_pretrained(d), self.tok.save_pretrained(d)

    def load(self, d):
        self._load(d)


def split_spec(path):
    """'폴더#PS+PC+PP' -> (폴더, 이름으로 볼 개체 종류들). '#' 뒤가 없으면 사람 이름만 (PS, PER).
    세부 종류를 따로 배운 모델(train_ner.py --extra-labels PC,PP)에서 어디까지 '이름'으로 볼지 고를 때 쓴다."""
    path, _, labs = path.partition("#")
    return path, ([x.strip() for x in labs.split("+") if x.strip()] if labs else ["PS", "PER"])


def _read_mode(path):
    """train_ner.py 가 남긴 ksef_ner.json 의 입력 방식 (없으면 기존 글자 단위)."""
    try:
        if os.path.isdir(path):
            f = os.path.join(path, "ksef_ner.json")
        else:
            from huggingface_hub import hf_hub_download
            f = hf_hub_download(path, "ksef_ner.json")
        return json.load(open(f)).get("input_mode", "char")
    except Exception:
        return "char"


def _is_hub_id(s):
    return s.count("/") == 1 and not s.startswith((".", "/", "~")) and not os.path.exists(s)


def get_tagger(cfg, device):
    return BiLSTMTagger(cfg, device) if cfg["backend"] == "bilstm" else HFTagger(cfg, device)


def build_ner(cfg, train_docs, test_docs, work_dir, device, seed, log=print):
    """NER 준비(학습 또는 로드) + 평가. 반환: (tagger, metrics)."""
    tagger = get_tagger(cfg, device)
    d = os.path.join(work_dir, "ner")
    meta = os.path.join(d, "metrics.json")
    pre = cfg.get("pretrained_dir")
    if pre and not os.path.isdir(pre) and not _is_hub_id(pre):
        log(f"[NER] !! pretrained_dir={pre} 가 없어 이 코퍼스로 새로 학습합니다. "
            f"KLUE 모델을 쓰려면 먼저 `python train_ner.py` 를 실행하세요.")
        pre = None
    if pre:
        tagger.load(pre)
        log(f"[NER] 사전 학습된 체크포인트 사용: {pre}")
    elif os.path.exists(meta):
        tagger.load(d)
        log(f"[NER] 캐시된 모델 로드: {d}")
    else:
        ex = [x for doc in train_docs for x in doc_lines(doc)]
        log(f"[NER] 학습 시작 backend={cfg['backend']} 문장 {len(ex)}개")
        tagger.fit(ex, seed)
        tagger.save(d)
    test = [x for doc in test_docs for x in doc_lines(doc)]
    pred = tagger.predict([t for t, _ in test]) if test else []
    m = entity_f1([s for _, s in test], pred)  # 대화 NER 평가셋이 없으면 0 으로 기록됨
    m["n_entities"] = m["tp"] + m["fn"]
    ext = os.path.join(pre, "ner_metrics.json") if pre and os.path.isdir(pre) else None
    if ext and os.path.exists(ext):  # train_ner.py 가 저장한 KLUE 검증 성능(실제 값)
        m["klue_validation"] = json.load(open(ext))
    os.makedirs(d, exist_ok=True)
    json.dump(m, open(meta, "w"), indent=1)
    log(f"[NER] 대화 코퍼스 평가(인명, 엔티티 단위 exact match) F1={m['f1']:.4f} P={m['precision']:.4f} R={m['recall']:.4f}")
    if "klue_validation" in m:
        log(f"[NER] KLUE 검증 F1(전체 개체명, seqeval)={m['klue_validation']['f1']:.4f}, 인명(PS) F1={m['klue_validation'].get('PS_f1', float('nan')):.4f}")
    return tagger, m
