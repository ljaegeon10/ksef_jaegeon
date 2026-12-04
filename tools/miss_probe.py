#!/usr/bin/env python3
"""최종 구성이 놓친 이름을 종류별로 센다 + 재현율을 올릴 두 방법을 미리 재 본다 (숫자만 출력, 이름·글은 내보내지 않음).

  python tools/miss_probe.py --model ./ner_v16_distill --sets "R1=src|gold.json|all,R2=...,P1=..." ^
      --ctx-sets R1,R2 --speakers C:\\...\\KakaoTalk_내보내기.txt --out eval_miss_probe.json

왜: 재현율을 더 올리려면 '무엇을, 왜 놓치는지'를 먼저 알아야 한다. 놓친 이름마다 아래를 센다.
  [1] 어느 단계에서 빠졌나   모델 확률이 기준 미만 / 후처리가 지움 / 걸러내기가 지움 / 경계가 어긋남
  [2] 모델 확률              이름의 모든 토큰 중 가장 낮은 인명 확률 (기준을 낮추면 잡히는지)
  [3] 전파가 왜 안 됐나      대화 전체에 몇 번 나오는지, 모델이 그중 몇 번을 이름으로 잡았는지
  [4] 이름의 꼴              길이, 성+이름, 뒤에 붙은 말 (err_cats 와 같은 기준)
  [8] 경계가 어긋난 이름   예측이 정답보다 긴지(이름을 모두 덮음) 짧은지(일부가 드러남), 붙거나 빠진 글자의 종류 (낱말 종류만 셈)
  [9] 비식별화 기준 재현율  정확 일치가 아니어도 이름의 모든 글자가 가려지면 유출되지 않는다. 그 비율과, 가린 구간 중 정답과
                          겹치는 비율(겹침 정밀도)을 함께 낸다.
  [5] 참여자 이름인가        (--speakers) 대화 내보내기 파일의 '보낸 사람' 이름 또는 그 이름에서 성을 뗀 것과 같은지
미리 재 보는 두 방법 (둘 다 학습 없음, 사람 검수 없음)
  [6] 참여자 이름 씨앗   (--speakers) 보낸 사람 이름(+성 뗀 이름)을 전파 목록에 처음부터 넣는다.
                          '이름 꼴만' = 성+이름 3글자 또는 이름 2글자로 보이는 것만 / '모두' = 한글 2~4글자면 모두.
                          '보호' = 씨앗은 걸러내기 목록에서 뺀다.
  [7] 앞 발화 문맥       (--ctx-sets, 줄 순서가 원래 대화 순서인 세트만) 앞의 K 개 발화를 함께 넣고 지금 발화의 토큰만 읽는다.
                          '이어 붙임' = 한 문장처럼 띄어 붙임 / '쌍 입력' = [앞 발화들] [SEP] [지금 발화].
                          train 과 test 의 경계는 넘지 않는다. 모델을 다시 학습하지 않은 값이라 '적어도 이만큼'으로 읽는다.
주의: 고르기에 쓰는 개발용 세트(R1, R2, P1)에만 쓴다. 확인용 세트(R3, P2, P3)에는 쓰지 않는다 (들여다보면 확인용이 아니게 됨).
--speakers: 카카오톡 내보내기 파일(.txt/.csv)이나 그것이 든 폴더, 이름을 한 줄에 하나씩 적은 파일, 또는 이름 목록 json.
  여러 개는 세미콜론으로. 읽은 이름은 화면·로그·json 어디에도 남기지 않고 수만 센다.
"""
import argparse
import csv
import json
import os
import re
import sys
from collections import Counter

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from combo_search import decode  # noqa: E402
from err_cats import HONOR, JOSA, NS, ORDER, count as kind_count  # noqa: E402
from eval_gold import strip  # noqa: E402
from make_abc import read  # noqa: E402
from pipeline.name_filter import is_not_name  # noqa: E402
from pipeline.pii import KOREAN_SURNAMES  # noqa: E402
from pipeline.recall import _hg, apply_name_list, auto_name_list, drop_names, rare_name_list, trim_suffix  # noqa: E402
from room_lab import load  # noqa: E402

PC_TXT = re.compile(r"^\[(.+?)\] \[(?:오전|오후) \d{1,2}:\d{2}\] ")
MOBILE_TXT = re.compile(r"^\d{4}(?:년 \d{1,2}월 \d{1,2}일|\. \d{1,2}\. \d{1,2}\.) (?:오전|오후) \d{1,2}:\d{2}, (.+?) : ")
HANGUL_RUN = re.compile(r"(?<![가-힣])[가-힣]{2,4}(?![가-힣])")
BUCKETS = [(0.8, "0.8 이상"), (0.5, "0.5~0.8"), (0.2, "0.2~0.5"), (0.05, "0.05~0.2"), (-1.0, "0.05 미만")]


def post(t, sp):
    sp = [z for z in (strip(t, s, e) for s, e in sp) if z]
    sp = trim_suffix(t, sp, "A")
    return [(s, e) for s, e in sp if not is_not_name(t[s:e])]


def read_text(path):
    raw = open(path, "rb").read()
    for enc in ("utf-8-sig", "cp949", "utf-16"):
        try:
            return raw.decode(enc)
        except UnicodeError:
            pass
    return raw.decode("utf-8", errors="replace")


def senders_of(path):
    """파일 하나에서 보낸 사람 이름을 모은다 -> (이름 집합, 읽은 방식)."""
    if path.lower().endswith(".json"):
        j = json.load(open(path, encoding="utf-8"))
        return {str(x) for x in (j if isinstance(j, list) else j.keys())}, "json 목록"
    text = read_text(path)
    lines = text.splitlines()
    if path.lower().endswith(".csv") and lines:
        rows = list(csv.reader(lines))
        head = [h.strip().lower() for h in rows[0]]
        col = next((i for i, h in enumerate(head) if h in ("user", "보낸 사람", "보낸사람", "이름", "name")), None)
        if col is not None:
            return {r[col].strip() for r in rows[1:] if len(r) > col and r[col].strip()}, "csv 내보내기"
    out = set()
    for ln in lines:
        m = PC_TXT.match(ln) or MOBILE_TXT.match(ln)
        if m:
            out.add(m.group(1).strip())
    if out:
        return out, "txt 내보내기"
    if len(lines) <= 500:  # 이름을 한 줄에 하나씩 적은 파일
        return {ln.strip() for ln in lines if ln.strip()}, "한 줄에 하나"
    return set(), "형식을 알 수 없음"


def load_speakers(spec):
    names, how = set(), Counter()
    for p in [x for x in spec.split(";") if x]:
        files = [p]
        if os.path.isdir(p):
            files = [os.path.join(r, f) for r, _, fs in os.walk(p) for f in fs if f.lower().endswith((".txt", ".csv", ".json"))]
        for f in files:
            got, kind = senders_of(f)
            names |= got
            how[kind] += 1
    return names, how


def seed_forms(senders):
    """보낸 사람 이름 -> (이름 꼴만, 모두). 성+이름 3글자면 성을 뗀 이름도 넣는다."""
    shaped, every = set(), set()
    for s in senders:
        for w in HANGUL_RUN.findall(s):
            every.add(w)
            if len(w) == 3 and w[0] in KOREAN_SURNAMES:
                every.add(w[1:])
                if all(c in NS for c in w[1:]):
                    shaped |= {w, w[1:]}
            elif len(w) == 2 and all(c in NS for c in w):
                shaped.add(w)
    return shaped, every


def after_kind(x):
    """정답 뒤에 더 붙어 잡힌 글자 x 의 종류."""
    x = x.lstrip()
    if x[:1] in ("아", "야"):
        return "뒤에 아·야가 붙음"
    if x[:1] == "이" and (x[1:2] == "" or x[1:2] in "가는랑한도만와의나야"):
        return "뒤에 이+조사가 붙음"
    if x.startswith(HONOR):
        return "뒤에 호칭이 붙음"
    if x.startswith(JOSA):
        return "뒤에 조사가 붙음"
    return "뒤에 다른 한글이 붙음" if _hg(x[:1]) else "뒤에 한글 아닌 글자가 붙음"


def boundary_kind(t, s, e, pred, gold):
    """경계가 어긋난 정답 (s, e) -> (종류, 이름 글자가 모두 가려졌는가)."""
    ov = [(x, y) for x, y in pred if x < e and s < y]
    covered = all(t[c].isspace() or any(x <= c < y for x, y in pred) for c in range(s, e))
    if len(ov) >= 2:
        return "여러 조각으로 나뉘어 잡힘", covered
    x, y = ov[0]
    if x <= s and y >= e:
        if any((a, b) != (s, e) and a < y and x < b for a, b in gold):
            return "옆의 다른 이름과 하나로 묶임", covered
        if x < s and y > e:
            return "앞뒤에 모두 글자가 붙음", covered
        return (after_kind(t[e:y]) if y > e else "앞에 글자가 붙음"), covered
    if x >= s and y <= e:
        core = t[s:e]
        if len(core) == 3 and core[0] in KOREAN_SURNAMES and (x, y) == (s + 1, e):
            return "성이 빠짐 (이름만 잡음)", covered
        if x == s:
            return "뒤 글자가 빠짐", covered
        return ("앞 글자가 빠짐" if y == e else "가운데만 잡음"), covered
    return "한쪽은 길고 한쪽은 짧음", covered


def cover(L, G, fin, base):
    """비식별화 기준: 이름의 모든 글자가 가려진 정답 비율, 가린 구간 중 정답과 겹치는 비율. 출력도 한다."""
    cov_g = cov_p = n_p = 0
    for t, g, p in zip(L, G, fin):
        p = list(map(tuple, p))
        for s, e in map(tuple, g):
            cov_g += all(t[c].isspace() or any(x <= c < y for x, y in p) for c in range(s, e))
        n_p += len(p)
        cov_p += sum(any(a < y and x < b for a, b in map(tuple, g)) for x, y in p)
    cov = {"정확 일치 재현율": base["R"], "비식별화 기준 재현율": cov_g / max(1, base["정답"]),
           "정확 일치 정밀도": base["P"], "겹침 정밀도": cov_p / max(1, n_p),
           "모두 가려진 이름": cov_g, "정답 이름": base["정답"]}
    print("  [9] 비식별화 기준 (이름의 모든 글자가 가려지면 맞힘)")
    print(f"    재현율  정확 일치 {cov['정확 일치 재현율']:.3f} -> 모두 가려짐 {cov['비식별화 기준 재현율']:.3f} "
          f"({cov_g}/{base['정답']})")
    print(f"    정밀도  정확 일치 {cov['정확 일치 정밀도']:.3f} -> 정답과 겹침 {cov['겹침 정밀도']:.3f}")
    return cov


def room(corpus, P, prop, drop, seeds=frozenset(), protect=False):
    names = auto_name_list(corpus, P, prop[0], prop[1]) | set(seeds)
    out = apply_name_list(corpus, P, names)[0]
    rare = rare_name_list(corpus, P, drop[0], drop[1])
    return out, drop_names(corpus, out, rare - set(seeds) if protect else rare)[0]


def ctx_probs(tg, corpus, n_train, base, k, mode, max_chars=200):
    """앞 k 개 발화를 문맥으로 넣은 토큰별 확률. 문맥이 없는 줄은 base(문맥 없는 확률)를 그대로 쓴다."""
    import torch
    b_ids = [i for i, n in tg.model.config.id2label.items() if n.startswith("B-") and n[2:] in tg.person]
    i_ids = [i for i, n in tg.model.config.id2label.items() if n.startswith("I-") and n[2:] in tg.person]
    out, todo = list(base), []
    for i, cur in enumerate(corpus):
        lo = max(i - k, 0 if i < n_train else n_train)
        prev = [t for t in corpus[lo:i] if t.strip()]
        while prev and len(" ".join(prev)) + 1 + len(cur) > max_chars:
            prev = prev[1:]
        if prev and cur.strip():
            todo.append((i, " ".join(prev), cur))
    for b in range(0, len(todo), 32):
        part = todo[b:b + 32]
        if mode == "join":
            enc = tg.tok([p + " " + c for _, p, c in part], truncation=True, max_length=tg.max_len, padding=True,
                         return_offsets_mapping=True, return_token_type_ids=False, return_tensors="pt")
        else:
            enc = tg.tok([p for _, p, _ in part], [c for _, _, c in part], truncation="only_first", max_length=tg.max_len,
                         padding=True, return_offsets_mapping=True, return_token_type_ids=False, return_tensors="pt")
        offs = enc.pop("offset_mapping").tolist()
        pr = tg.model(**{kk: v.to(tg.device) for kk, v in enc.items()}).logits.float().softmax(-1)
        pb, pi = pr[..., b_ids].sum(-1), pr[..., i_ids].sum(-1)
        tri = torch.stack([1 - pb - pi, pb, pi], -1).cpu().tolist()
        for j, (i, p, c) in enumerate(part):
            if mode == "join":
                shift = len(p) + 1
                keep = [(q, s - shift, e - shift) for q, (s, e) in enumerate(offs[j]) if e > s and s >= shift]
            else:
                seq = enc.sequence_ids(j)
                keep = [(q, s, e) for q, (s, e) in enumerate(offs[j]) if seq[q] == 1 and e > s]
            out[i] = ([(s, e) for _, s, e in keep], [tri[j][q] for q, _, _ in keep])
    return out


def tally(G, base, new):
    """정확 일치로 센 수와, 기준(base) 대비 달라진 수."""
    c = Counter()
    for g, b, n in zip(G, base, new):
        g, b, n = set(map(tuple, g)), set(map(tuple, b)), set(map(tuple, n))
        c["정답"] += len(g)
        c["맞힘"] += len(g & n)
        c["헛잡음"] += len(n - g)
        c["되찾음"] += len((g & n) - b)
        c["잃음"] += len((g & b) - n)
        c["새 헛잡음"] += len((n - g) - b)
        c["없어진 헛잡음"] += len((b - g) - n)
    tp, fp, ng = c["맞힘"], c["헛잡음"], c["정답"]
    p, r = tp / max(1, tp + fp), tp / max(1, ng)
    c["P"], c["R"], c["F1"] = p, r, (2 * p * r / (p + r) if p + r else 0.0)
    return dict(c)


def show(rows, w):
    print(f"    {'구성':<{w}}      P      R     F1   맞힘  헛잡음   되찾음  잃음  새 헛잡음  없어진 헛잡음")
    for k, c in rows.items():
        print(f"    {k:<{w}}  {c['P']:.3f}  {c['R']:.3f}  {c['F1']:.3f}  {c['맞힘']:>5} {c['헛잡음']:>6}   {c['되찾음']:>5} {c['잃음']:>5} "
              f"{c['새 헛잡음']:>9} {c['없어진 헛잡음']:>12}")


def table(title, c, order=None, total=None):
    print(f"  {title}")
    n = total if total is not None else sum(c.values())
    for k in (order or [k for k, _ in c.most_common()]):
        if c.get(k):
            print(f"    {k:<44} {c[k]:>4}  ({c[k] / max(1, n):.0%})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--sets", required=True, help="개발용 세트만: 이름=src|gold.json|split 을 쉼표로")
    ap.add_argument("--thresh", type=float, default=0.8)
    ap.add_argument("--prop", default="3:0.5")
    ap.add_argument("--drop", default="5:0.3")
    ap.add_argument("--speakers", default=None)
    ap.add_argument("--speaker-sets", default=None, help="참여자 이름을 적용할 세트 (없으면 --ctx-sets 와 같음)")
    ap.add_argument("--ctx-sets", default="", help="줄 순서가 원래 대화 순서인 세트 이름들, 쉼표로")
    ap.add_argument("--ctx", default="2,5", help="문맥으로 넣을 앞 발화 수들")
    ap.add_argument("--out", default=None)
    ap.add_argument("--cover-only", action="store_true",
                    help="[9] 비식별화 기준만 낸다 (확인용 세트에 쓸 때: 놓친 이름을 들여다보지 않음)")
    ap.add_argument("--device", default=None)
    a = ap.parse_args()
    prop = (int(a.prop.split(":")[0]), float(a.prop.split(":")[1]))
    drop = (int(a.drop.split(":")[0]), float(a.drop.split(":")[1]))
    ctx_sets = {x for x in a.ctx_sets.split(",") if x}
    spk_sets = {x for x in (a.speaker_sets or a.ctx_sets).split(",") if x}

    import torch
    import pipeline.ner as N
    from pipeline.ner import HFTagger, split_spec
    N.JOIN_SPACE = True
    device = a.device or ("cuda" if torch.cuda.is_available() else "cpu")
    sets = [load(x) for x in a.sets.split(",")]
    print(f"최종 구성: 기준값 {a.thresh}, 전파 {prop}, 걸러내기 {drop}, 끝말 정리 A, 공백 묶기, 채팅 낱말 거르기", flush=True)

    shaped, every = set(), set()
    if a.speakers:
        senders, how = load_speakers(a.speakers)
        shaped, every = seed_forms(senders)
        print(f"보낸 사람 {len(senders)}명 (읽은 방식: {dict(how)}) -> 씨앗 '이름 꼴만' {len(shaped)}개, '모두' {len(every)}개", flush=True)
        if not senders:
            print("  (보낸 사람 이름을 하나도 읽지 못했습니다. 파일 형식을 확인하세요)")

    path, person = split_spec(a.model)
    tg = HFTagger({"person_labels": person, "max_len": 256}, device)
    tg.load(path)
    cache = {}  # 원문 묶음 -> 계산 결과
    out = {}
    for name, d, corpus, idx, G in sets:
        if d not in cache:
            with torch.inference_mode():
                probs = tg.token_probs(corpus)
            P1 = decode(corpus, probs, a.thresh, post)
            P2, P3 = room(corpus, P1, prop, drop)
            fp = os.path.join(d, "train.jsonl")
            cache[d] = dict(probs=probs, P1=P1, P2=P2, P3=P3, c_pred=Counter(t[s:e] for t, sp in zip(corpus, P1) for s, e in sp),
                            auto=auto_name_list(corpus, P1, prop[0], prop[1]),
                            n_train=len(read(fp)) if os.path.exists(fp) else 0, ctx={})
        C = cache[d]
        L = [corpus[i] for i in idx]
        fin = [C["P3"][i] for i in idx]
        base = tally(G, fin, fin)
        print(f"\n===== {name}: 줄 {len(L)}개, 정답 이름 {base['정답']}개 =====")
        print(f"  최종 구성  P {base['P']:.3f}  R {base['R']:.3f}  F1 {base['F1']:.3f}   맞힘 {base['맞힘']}  놓침 {base['정답'] - base['맞힘']}  "
              f"헛잡음 {base['헛잡음']}")
        if a.cover_only:
            out[name] = {"최종": base, "비식별화 기준": cover(L, G, fin, base)}
            continue

        # 놓친 이름마다: 빠진 단계, 모델 확률, 전파가 안 된 까닭, 참여자 이름 여부
        stage, bucket, whyprop, spk = Counter(), Counter(), Counter(), Counter()
        missed = []
        bkind = Counter()
        for i, t, g in zip(idx, L, G):
            p3, p2 = set(map(tuple, C["P3"][i])), set(map(tuple, C["P2"][i]))
            offs, pr = C["probs"][i]
            for s, e in map(tuple, g):
                if (s, e) in p3:
                    continue
                ps = [pb + pi for (x, y), (_, pb, pi) in zip(offs, pr) if y > x and x < e and s < y]
                pmin = min(ps) if ps else 0.0
                if (s, e) in p2:
                    st = "걸러내기가 지움"
                elif any(x < e and s < y for x, y in p3):
                    st = "경계가 어긋남 (일부만 잡거나 더 길게 잡음)"
                elif pmin >= a.thresh:
                    st = "후처리가 지움 (끝말 정리·채팅 낱말 거르기)"
                else:
                    st = "모델 확률이 기준 미만 (완전히 놓침)"
                    bucket[next(lab for lo, lab in BUCKETS if pmin >= lo)] += 1
                stage[st] += 1
                missed.append((t, s, e))
                if st.startswith("경계"):
                    bkind[boundary_kind(t, s, e, p3, set(map(tuple, g)))] += 1
        uniq = {t[s:e] for t, s, e in missed}
        c_all = Counter()
        for t in corpus:
            for w in uniq:
                j = t.find(w)
                while j >= 0:
                    if j == 0 or not _hg(t[j - 1]):
                        c_all[w] += 1
                    j = t.find(w, j + 1)
        for t, s, e in missed:
            w = t[s:e]
            cp = C["c_pred"][w]
            if not 2 <= len(w) <= 4:
                why = "길이가 2~4글자가 아님 (전파 대상이 아님)"
            elif s > 0 and _hg(t[s - 1]):
                why = "낱말 처음이 아님 (앞에 한글이 붙어 있음)"
            elif c_all[w] <= 1:
                why = "대화 전체에 1번만 나옴"
            elif c_all[w] == 2:
                why = "대화 전체에 2번 나옴"
            elif cp == 0:
                why = "3번 이상 나오는데 모델이 한 번도 이름으로 안 잡음"
            elif cp < prop[0]:
                why = f"3번 이상 나오는데 모델이 잡은 횟수가 1~{prop[0] - 1}번"
            elif w not in C["auto"]:
                why = f"모델이 {prop[0]}번 이상 잡았지만 잡은 비율이 {prop[1]} 미만"
            else:
                why = "전파 목록에 있었음 (겹침·걸러내기 등 다른 까닭)"
            whyprop[why] += 1
            core = "".join(w.split())
            spk["이름 꼴 씨앗과 같음" if core in shaped else "그 밖의 보낸 사람 이름과 같음" if core in every else "참여자 이름 아님"] += 1
        table("[1] 놓친 이름이 빠진 단계", stage)
        table("[2] 완전히 놓친 이름의 모델 확률 (이름의 토큰 중 가장 낮은 값)", bucket, [lab for _, lab in BUCKETS])
        table("[3] 놓친 이름에 전파가 안 된 까닭", whyprop)
        fn, _, allg = kind_count(L, G, fin)
        print("  [4] 놓친 이름의 꼴 (놓친 수 / 그 꼴의 정답 수 = 놓친 비율)")
        for k in ORDER:
            if fn.get(k) and k in allg:
                print(f"    {k:<28} {fn[k]:>4} / {allg[k]:<4} = {fn[k] / allg[k]:.2f}")
        print("  [8] 경계가 어긋난 이름 (종류 / 이름 글자가 모두 가려졌는가)")
        for (k, cv), n in sorted(bkind.items(), key=lambda z: -z[1]):
            print(f"    {k:<30} {'모두 가려짐' if cv else '일부 드러남':<8} {n:>4}")
        cov = cover(L, G, fin, base)
        res = {"최종": base, "경계": {f"{k} / {'모두 가려짐' if c else '일부 드러남'}": n for (k, c), n in bkind.items()},
               "비식별화 기준": cov, "빠진 단계": dict(stage), "모델 확률": dict(bucket), "전파 안 된 까닭": dict(whyprop),
               "꼴": {k: [fn[k], allg[k]] for k in ORDER if fn.get(k) and k in allg}}

        if a.speakers and name in spk_sets:
            n_g = Counter()
            for t, g in zip(L, G):
                for s, e in g:
                    core = "".join(t[s:e].split())
                    n_g["이름 꼴 씨앗과 같음" if core in shaped else "그 밖의 보낸 사람 이름과 같음" if core in every else "참여자 이름 아님"] += 1
            print("  [5] 참여자 이름인가 (놓친 수 / 정답 수)")
            for k in ("이름 꼴 씨앗과 같음", "그 밖의 보낸 사람 이름과 같음", "참여자 이름 아님"):
                print(f"    {k:<28} {spk[k]:>4} / {n_g[k]:<4}")
            rows = {"최종 구성 (기준)": base}
            for lab, seeds in (("이름 꼴만", shaped), ("모두", every)):
                for prot in (False, True):
                    new = room(corpus, C["P1"], prop, drop, seeds, prot)[1]
                    rows[f"씨앗 {lab}{' + 보호' if prot else ''}"] = tally(G, fin, [new[i] for i in idx])
            print("  [6] 참여자 이름을 전파 목록의 씨앗으로 넣으면")
            show(rows, max(len(k) for k in rows))
            res["참여자"] = {"놓친 수": dict(spk), "정답 수": dict(n_g)}
            res["씨앗"] = rows

        if name in ctx_sets:
            rows = {"최종 구성 (기준)": base}
            for mode, lab in (("join", "이어 붙임"), ("pair", "쌍 입력")):
                for k in [int(x) for x in a.ctx.split(",") if x]:
                    key = (mode, k)
                    if key not in C["ctx"]:
                        with torch.inference_mode():
                            pc = ctx_probs(tg, corpus, C["n_train"], C["probs"], k, mode)
                        C["ctx"][key] = room(corpus, decode(corpus, pc, a.thresh, post), prop, drop)[1]
                    rows[f"앞 {k}개 발화 {lab}"] = tally(G, fin, [C["ctx"][key][i] for i in idx])
            print("  [7] 앞 발화를 문맥으로 넣으면 (다시 학습하지 않은 값)")
            show(rows, max(len(k) for k in rows))
            res["문맥"] = rows
        out[name] = res
    if a.out:
        json.dump(out, open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        print(f"\n저장: {a.out}")


if __name__ == "__main__":
    main()
