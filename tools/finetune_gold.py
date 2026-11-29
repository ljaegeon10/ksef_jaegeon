#!/usr/bin/env python3
"""사람이 단 정답 줄로 모델을 조금 더 학습시킨다 (정답 미세 조정) + 문맥은 그대로 두고 이름만 바꿔 끼운 문장으로 늘린다. 숫자만 출력.

  python tools/finetune_gold.py --base ./ner_v16_distill --room "카톡400=src|gold.json|all,..." --pub "공개대화=src|gold.json|all,..." ^
      --replay C:\\ksef_data\\extra_ner\\distill_v16.jsonl --pool C:\\ksef_data\\names\\name_pool.json --pick-out pick_ft.txt

왜 (지금까지와 다른 점)
  지금까지의 모든 모델은 말뭉치(뉴스·SNS)와 '내가 지어낸 틀'에 이름을 넣은 문장으로만 배웠다. 실제 대화에 사람이 단 정답은
  평가에만 쓰고 학습에는 한 번도 쓰지 않았다. 그런데 남은 놓침은 '말뭉치에 없는 낯선 이름'이고, 이것은 실제 대화의 문맥으로만
  알아볼 수 있다 (조합·기준값·전파·틀 넣기로는 되찾지 못했다). 그래서 실제 대화 문맥 + 사람의 판단 기준을 직접 가르친다.

방법
  plain      정답 줄 그대로 미세 조정
  swap       정답 줄 + '이름 바꿔 끼우기': 이름 자리에 다른 이름(한국 이름, 성+이름, 이름 음절을 무작위로 이은 낯선 이름,
             흔한 음절을 무작위로 이은 별명 같은 말, 외국·예명)을 넣은 문장을 이름 든 줄마다 K 개 더 만든다.
             받침 유무가 같은 이름만 넣어 뒤의 조사(이/가, 아/야)가 그대로 맞는다. 문맥은 진짜 대화, 이름만 낯설다
             -> '아는 이름이라서'가 아니라 '이 자리가 이름 자리라서' 찾도록 배운다.
  swaponly   바꿔 끼운 문장만 쓴다 (원래 이름은 학습에 넣지 않음: 모델이 대화방 사람들의 실제 이름을 외우지 않는다)
  모든 설정에 --replay 문장(원래 학습 문장)을 정답 문장 수의 --replay-x 배만큼 섞어, 뉴스·문서에서 배운 것을 잊지 않게 한다.
  정답에는 사람 이름만 있으므로, 원래 모델이 장소·기관 등으로 보는 토큰은 손실에서 뺀다 (다른 개체명을 '없음'으로 다시 가르치지 않음).

재는 법 (모두 미리 정함, 학습에 쓴 줄과 재는 줄은 겹치지 않는다)
  A  우리 대화방 정답으로만 학습 -> 공개 대화에서 잼 (한 번도 안 본 대화로 옮겨 가는지)
  B  공개 대화 정답을 3묶음으로 나눠, 두 묶음(+우리 대화방)으로 학습하고 남은 한 묶음에서 잼. 세 번 돌려 합침 (같은 출처의 정답이 조금 있을 때)
  C  우리 대화방의 마지막 세트를 빼고 학습 -> 그 세트에서 잼 (같은 대화방의 새 대화)
  지킴  A 의 모델을 뉴스·문서 세트에서 잼 (원래 잘하던 글이 나빠지지 않는지)
고르는 규칙: 지킴 세트마다 F1 이 원래 모델보다 0.01 넘게 떨어지지 않는 설정 중, (A 합친 F1 + B 합친 F1) / 2 가 가장 높은 것.
--final 설정이름: 그 설정으로 (1) 우리 대화방만 (2) 우리 대화방 + 공개 대화 로 학습해 --test 세트에서 한 번 재고, --save 폴더에 저장한다.
학습된 모델은 실제 대화의 이름을 볼 수 있으므로(swaponly 제외) PC 밖으로 내보내지 않는다.
"""
import argparse
import json
import os
import random
import re
import sys
import time
from collections import Counter

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from combo_search import load_set  # noqa: E402
from err_cats import bootstrap  # noqa: E402
from eval_gold import score, strip  # noqa: E402
from pipeline.name_filter import is_not_name  # noqa: E402
from pipeline.pii import KOREAN_SURNAMES, NATURAL_SYLLABLES, has_final  # noqa: E402
from pipeline.recall import trim_suffix  # noqa: E402

HG = re.compile(r"[가-힣]")


class Namer:
    """이름 바꿔 끼우기에 쓸 이름을 낸다 (받침 유무를 맞춤)."""

    def __init__(self, given, full, foreign, common_syl, rng):
        self.given, self.full, self.foreign, self.syl, self.rng = given, full, foreign, common_syl, rng
        self.kinds = [("한국 이름", 0.28), ("성+이름", 0.14), ("낯선 이름", 0.30), ("별명 같은 말", 0.12), ("외국·예명", 0.16)]
        if not foreign:
            self.kinds = [(k, w) for k, w in self.kinds if k != "외국·예명"]
        self.count = Counter()

    def _one(self, kind):
        r = self.rng
        if kind == "한국 이름":
            return r.choice(self.given)
        if kind == "성+이름":
            return r.choice(self.full)
        if kind == "낯선 이름":
            return "".join(r.choice(NATURAL_SYLLABLES) for _ in range(r.choice((2, 2, 2, 3))))
        if kind == "별명 같은 말":
            return "".join(r.choice(self.syl) for _ in range(r.choice((2, 2, 3))))
        return r.choice(self.foreign)

    def pick(self, old):
        kind = self.rng.choices([k for k, _ in self.kinds], weights=[w for _, w in self.kinds])[0]
        last = old.strip()[-1:] or "가"
        want = has_final(last) if HG.match(last) else None
        new = self._one(kind)
        for _ in range(30):
            if new != old and (want is None or not HG.match(new[-1]) or has_final(new[-1]) == want):
                break
            new = self._one(kind)
        self.count[kind] += 1
        return new


def swap_names(text, spans, namer):
    """이름 자리를 다른 이름으로 바꾼 (새 글, 새 구간). 같은 줄의 같은 이름은 같은 이름으로."""
    mp, out, new_spans, pos = {}, [], [], 0
    for s, e in sorted(spans):
        old = text[s:e]
        if old not in mp:
            mp[old] = namer.pick(old)
        out.append(text[pos:s])
        start = sum(map(len, out))
        out.append(mp[old])
        new_spans.append((start, start + len(mp[old])))
        pos = e
    out.append(text[pos:])
    return "".join(out), new_spans


def char_tags(text, spans):
    tags = ["O"] * len(text)
    for s, e in spans:
        first = True
        for i in range(s, e):
            if not text[i].isspace():
                tags[i] = "B-PS" if first else "I-PS"
                first = False
    return tags


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--room", required=True, help="우리 대화방 정답 세트들 '이름=src|gold|all', 쉼표로 (마지막 것이 C 의 재는 세트)")
    ap.add_argument("--pub", required=True, help="공개 대화 정답 세트들")
    ap.add_argument("--guard", default="", help="지킬 세트들 (뉴스·문서 등)")
    ap.add_argument("--test", default="", help="--final 에서 한 번만 잴 세트들")
    ap.add_argument("--replay", default=None, help="원래 학습 문장 jsonl (tokens/ner_tags)")
    ap.add_argument("--replay-x", type=float, default=2.0)
    ap.add_argument("--pool", default=None, help="make_name_pool.py 출력 (외국·예명 이름, 없어도 됨)")
    ap.add_argument("--configs", default="plain,swap,swaponly")
    ap.add_argument("--swap-k", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--folds", type=int, default=3)
    ap.add_argument("--seed", type=int, default=19)
    ap.add_argument("--final", default=None)
    ap.add_argument("--save", default=None, help="--final 모델을 저장할 폴더 앞부분 (뒤에 _room, _all 이 붙음)")
    ap.add_argument("--curve", default=None, help="설정이름: A 를 우리 대화방 정답 줄 수를 바꿔 가며 (200,400,800,전부) 잰다")
    ap.add_argument("--no-klue-names", action="store_true")
    ap.add_argument("--pick-out", default=None)
    ap.add_argument("--device", default=None)
    a = ap.parse_args()

    import torch
    import pipeline.ner as N
    from pipeline.ner import HFTagger
    N.JOIN_SPACE = True
    device = a.device or ("cuda" if torch.cuda.is_available() else "cpu")
    rng = random.Random(a.seed)

    def sets_of(spec):
        out = []
        for x in [x for x in spec.split(",") if x.strip()]:
            try:
                out.append(load_set(x))
            except (SystemExit, FileNotFoundError) as e:  # 없는 세트, 원문과 안 맞는 세트는 건너뜀
                print(f"건너뜀: {x.split('=', 1)[0]} ({e})")
        return out

    room, pub, guard, test = sets_of(a.room), sets_of(a.pub), sets_of(a.guard), sets_of(a.test)

    tg = HFTagger({"person_labels": ["PS", "PER"], "max_len": 256}, device)
    tg.load(a.base)
    if tg.mode != "sentence":
        raise SystemExit("문장 단위 모델만 됩니다")
    l2i = tg.model.config.label2id
    O = l2i["O"]
    base_state = {k: v.detach().cpu().clone() for k, v in tg.model.state_dict().items()}

    def post(t, sp):
        sp = [z for z in (strip(t, s, e) for s, e in sp) if z]
        sp = trim_suffix(t, sp, "A")
        return [(s, e) for s, e in sp if not is_not_name(t[s:e])]

    def predict(L):
        with torch.inference_mode():
            return [post(t, sp) for t, sp in zip(L, tg.predict(L))]

    # 원래 모델이 사람이 아닌 개체로 보는 토큰 (정답 줄에서 손실에서 뺄 자리)
    def other_mask(texts):
        out = {}
        tg.model.eval()
        id2 = tg.model.config.id2label
        with torch.inference_mode():
            for i in range(0, len(texts), 64):
                b = texts[i:i + 64]
                enc = tg.tok(b, truncation=True, max_length=tg.max_len, padding=True, return_tensors="pt")
                lg = tg.model(**{k: v.to(device) for k, v in enc.items()}).logits.argmax(-1).tolist()
                for t, row in zip(b, lg):
                    out[t] = {j for j, x in enumerate(row) if id2[x] != "O" and id2[x].split("-", 1)[-1] not in ("PS", "PER")}
        return out

    replay = []
    if a.replay:
        raw = [line for line in open(a.replay, encoding="utf-8") if line.strip()]
        rng2 = random.Random(a.seed + 1)
        rng2.shuffle(raw)
        for line in raw[:60000]:
            r = json.loads(line)
            replay.append(("".join(r["tokens"]), r["ner_tags"]))
        del raw
    syl = [c for c, _ in Counter(ch for t, _ in replay[:20000] for ch in t if HG.match(ch)).most_common(400)] or list(NATURAL_SYLLABLES)
    if a.no_klue_names:
        given = ["".join(rng.choice(NATURAL_SYLLABLES) for _ in range(2)) for _ in range(500)]
        full = [rng.choice(sorted(KOREAN_SURNAMES)) + g for g in given]
    else:
        from chat_corpus_ner import klue_names
        given, full = klue_names()
    foreign = []
    if a.pool and os.path.exists(a.pool):
        pl = json.load(open(a.pool, encoding="utf-8"))["pool"]
        foreign = pl.get("외국·예명", []) + pl.get("영문", []) + pl.get("띄어쓴", [])
    print(json.dumps({"되새김 문장": len(replay), "이름 목록": {"한국 이름": len(given), "성+이름": len(full), "외국·예명": len(foreign)}}, ensure_ascii=False), flush=True)

    def build(rows, cfg, exclude):
        """rows: [(글, 정답 구간)] -> 학습 예시 [(글, 글자 표지, 정답 줄인지)]. exclude: 재는 줄의 글 (학습에서 뺌)."""
        namer = Namer(given, full, foreign, syl, random.Random(a.seed + 2))
        ex, n_named = [], 0
        for t, sp in rows:
            if t in exclude or not t.strip():
                continue
            if sp:
                n_named += 1
                if cfg != "swaponly":
                    ex.append((t, char_tags(t, sp), True))
                if cfg in ("swap", "swaponly"):
                    for _ in range(a.swap_k):
                        nt, nsp = swap_names(t, sp, namer)
                        ex.append((nt, char_tags(nt, nsp), True))
            else:
                ex.append((t, char_tags(t, sp), True))
        n_gold = len(ex)
        rp = [r for r in replay if r[0] not in exclude][:int(n_gold * a.replay_x)]
        ex += [(t, tags, False) for t, tags in rp]
        return ex, {"정답 줄": sum(1 for t, _ in rows if t not in exclude), "이름 든 줄": n_named, "학습 예시": n_gold, "되새김": len(rp),
                    "바꿔 끼운 이름": dict(namer.count)}

    def finetune(ex):
        tg.model.load_state_dict(base_state)
        mask = other_mask([t for t, _, g in ex if g])
        tg.model.train()
        opt = torch.optim.AdamW(tg.model.parameters(), lr=a.lr, weight_decay=0.01)
        steps = a.epochs * ((len(ex) + a.batch - 1) // a.batch)
        from transformers import get_linear_schedule_with_warmup
        sch = get_linear_schedule_with_warmup(opt, int(0.1 * steps), steps)
        r = random.Random(a.seed + 3)
        use_amp = device.startswith("cuda")
        for _ in range(a.epochs):
            order = list(range(len(ex)))
            r.shuffle(order)
            for i in range(0, len(order), a.batch):
                b = [ex[j] for j in order[i:i + a.batch]]
                texts = [t for t, _, _ in b]
                enc = tg.tok(texts, truncation=True, max_length=tg.max_len, padding=True, return_offsets_mapping=True, return_tensors="pt")
                offs = enc.pop("offset_mapping").tolist()
                labels = []
                for (t, tags, is_gold), row in zip(b, offs):
                    m = mask.get(t, ()) if is_gold else ()
                    ids = []
                    for j, (s, e) in enumerate(row):
                        if s == e:
                            ids.append(-100)
                            continue
                        while s < e and t[s].isspace():
                            s += 1
                        if s >= e:
                            ids.append(-100)
                            continue
                        lab = l2i.get(tags[s], O)
                        ids.append(-100 if (lab == O and j in m) else lab)
                    labels.append(ids)
                enc = {k: v.to(device) for k, v in enc.items()}
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                    loss = tg.model(**enc, labels=torch.tensor(labels, device=device)).loss
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(tg.model.parameters(), 1.0)
                opt.step()
                sch.step()
        tg.model.eval()

    def rows_of(sets):
        return [(t, sp) for _, L, G in sets for t, sp in zip(L, G)]

    def fmt(r):
        return f"{r['P']:.3f}/{r['R']:.3f}/{r['F1']:.3f}"

    def diff(G, p0, p1):
        d, lo, hi, win = bootstrap(G, {"기준": p0, "새": p1}, 1000)[1]["새"]
        return f"{d:+.3f} [{lo:+.3f}, {hi:+.3f}]"

    base_pred = {name: predict(L) for name, L, _ in room + pub + guard + test}
    pubL = [t for _, L, _ in pub for t in L]
    pubG = [g for _, _, G in pub for g in G]
    pub0 = [p for name, _, _ in pub for p in base_pred[name]]
    t_all = time.time()

    # ---- 최종: 고른 설정 하나로 두 모델을 만들어 새 세트에서 한 번 ----
    if a.final:
        for tag, train_sets in (("room", room), ("all", room + pub)):
            excl = {t for _, L, _ in test for t in L}
            ex, info = build(rows_of(train_sets), a.final, excl)
            finetune(ex)
            title = "우리 대화방 정답만으로 학습 (공개 대화는 한 번도 안 봄)" if tag == "room" else "우리 대화방 + 공개 대화 정답으로 학습"
            print(f"\n[최종 {a.final}: {title}] {json.dumps(info, ensure_ascii=False)}")
            for name, L, G in test + guard:
                p = predict(L)
                print(f"  {name:<14} 기준 {fmt(score(G, base_pred[name]))}  ->  {fmt(score(G, p))}   F1 차이 {diff(G, base_pred[name], p)}")
            if a.save:
                d = f"{a.save}_{tag}"
                os.makedirs(d, exist_ok=True)
                tg.model.save_pretrained(d)
                tg.tok.save_pretrained(d)
                json.dump({"input_mode": "sentence"}, open(os.path.join(d, "ksef_ner.json"), "w"))
                print(f"  저장: {d}  (실제 대화 이름으로 학습한 모델: 공유 금지)")
        return

    # ---- 정답 줄 수에 따른 변화 (A) ----
    if a.curve:
        rr = rows_of(room)
        random.Random(a.seed + 4).shuffle(rr)
        print(f"\n[정답 줄 수에 따른 변화: {a.curve}, 우리 대화방 정답으로 학습 -> 공개 대화]  칸 = P/R/F1")
        print(f"  {'정답 줄':>8}  {'합친 공개 대화':>20}  기준과의 F1 차이 [95% 구간]")
        print(f"  {0:>8}  {fmt(score(pubG, pub0)):>20}")
        for n in [x for x in (100, 200, 400, 800) if x < len(rr)] + [len(rr)]:
            ex, _ = build(rr[:n], a.curve, set(pubL))
            finetune(ex)
            p = predict(pubL)
            print(f"  {n:>8}  {fmt(score(pubG, p)):>20}  {diff(pubG, pub0, p)}", flush=True)
        return

    cfgs = [c.strip() for c in a.configs.split(",") if c.strip()]
    res = {c: {} for c in cfgs}
    print(f"\n[기준 = 원래 모델] 합친 공개 대화 {fmt(score(pubG, pub0))}  " + "  ".join(f"{n} {fmt(score(G, base_pred[n]))}" for n, _, G in pub + room[-1:]))
    for c in cfgs:
        # A
        ex, info = build(rows_of(room), c, set(pubL))
        finetune(ex)
        pA = predict(pubL)
        res[c]["A"] = score(pubG, pA)
        k = 0
        per = []
        for name, L, G in pub:
            per.append(f"{name} {fmt(score(G, pA[k:k + len(L)]))}")
            k += len(L)
        print(f"\n[{c}] {json.dumps(info, ensure_ascii=False)}")
        print(f"  A 우리 대화방 -> 공개 대화      합친 {fmt(res[c]['A'])}  F1 차이 {diff(pubG, pub0, pA)}   " + "  ".join(per), flush=True)
        g_ok, g_txt = True, []
        for name, L, G in guard:
            r0, r1 = score(G, base_pred[name]), score(G, predict(L))
            g_ok = g_ok and r1["F1"] >= r0["F1"] - 0.01
            g_txt.append(f"{name} {r0['F1']:.3f}->{r1['F1']:.3f}")
        res[c]["guard"] = g_ok
        if guard:
            print(f"  지킴 (F1 원래 -> 새)            " + "  ".join(g_txt) + ("" if g_ok else "   <- 0.01 넘게 떨어짐"), flush=True)
        # B
        idx = list(range(len(pubL)))
        random.Random(a.seed + 5).shuffle(idx)
        pB = [None] * len(pubL)
        for f in range(a.folds):
            held = set(idx[f::a.folds])
            tr = [(pubL[i], pubG[i]) for i in idx if i not in held]
            ex, _ = build(rows_of(room) + tr, c, {pubL[i] for i in held})
            finetune(ex)
            hl = sorted(held)
            for i, p in zip(hl, predict([pubL[i] for i in hl])):
                pB[i] = p
        res[c]["B"] = score(pubG, pB)
        print(f"  B 공개 대화 {a.folds}묶음 번갈아         합친 {fmt(res[c]['B'])}  F1 차이 {diff(pubG, pub0, pB)}", flush=True)
        # C
        if len(room) > 1:
            name, L, G = room[-1]
            ex, _ = build(rows_of(room[:-1] + pub), c, set(L))
            finetune(ex)
            pC = predict(L)
            res[c]["C"] = score(G, pC)
            print(f"  C 같은 대화방의 새 대화 ({name})  {fmt(res[c]['C'])}  F1 차이 {diff(G, base_pred[name], pC)}", flush=True)
    ok = [c for c in cfgs if res[c]["guard"]]
    print(f"\n[고르기] 규칙: 지킴 통과한 설정 중 (A 합친 F1 + B 합친 F1) / 2 가 가장 높은 것.  걸린 시간 {(time.time() - t_all) / 60:.0f}분")
    for c in cfgs:
        print(f"  {c:<9} A {res[c]['A']['F1']:.3f}  B {res[c]['B']['F1']:.3f}  평균 {(res[c]['A']['F1'] + res[c]['B']['F1']) / 2:.3f}  지킴 {'O' if res[c]['guard'] else '-'}")
    b0 = score(pubG, pub0)["F1"]
    pick = max(ok, key=lambda c: res[c]["A"]["F1"] + res[c]["B"]["F1"]) if ok else None
    if pick and (res[pick]["A"]["F1"] + res[pick]["B"]["F1"]) / 2 <= b0:
        print(f"  가장 높은 설정({pick})도 원래 모델({b0:.3f})보다 높지 않습니다 -> 채택 없음")
        pick = None
    print(f"[고른 설정] {pick or '(없음)'}")
    if a.pick_out:
        open(a.pick_out, "w", encoding="utf-8").write(pick or "")


if __name__ == "__main__":
    main()
