#!/usr/bin/env python3
"""외국 이름·영문 이름·예명(아이돌 등)·유명인 이름과 '조사가 바로 붙은 이름'을 채팅 문장에 넣어 NER 학습 문장을 만든다.

  python tools/celeb_chat_ner.py --base C:\\ksef_data\\extra_ner\\chat_real.jsonl --pool C:\\ksef_data\\names\\name_pool.json ^
      --n 30000 --out C:\\ksef_data\\extra_ner\\celeb_chat.jsonl

왜: 새 공개 대화에서 모든 모델이 함께 놓친 이름은 2글자 이름, 한국식이 아닌 이름(외국 이름·예명), 조사가 바로 붙은 이름이었다.
기존 채팅 학습 문장(chat_real)은 한국 이름 + 외국 이름 58개만 넣었고, 받침 있는 이름에는 '이가·이는·이랑' 꼴만 붙였다
('지민은', '지민을', '지민과' 같은 꼴이 없었다).

바탕 문장: chat_real 의 이름 없는 문장 (채팅 말투, 공개 자료). 이름 목록: make_name_pool.py 의 목록 + KLUE 의 한국 이름(성 없이).
넣는 꼴 (고루 섞음)
  일반     chat_corpus_ner 와 같은 자리·꼴 (부르는 말, 주어, 대상, 문장 끝)
  조사 바로 이름 뒤에 은/는, 이/가, 을/를, 과/와, 의, 도, 만, 한테, 이랑/랑 이 바로 붙는 꼴 ('지민은 왜', '카리나를 봤는데')
  유명인   연예·운동 이야기 꼴 ('{이름} 무대 봤어?', '{이름} 신곡', '요즘 {이름}에 빠짐') - 외국·예명·영문·띄어쓴·유명인·무작위 외국식 이름에만
무작위 외국식: 목록에 없는 일본식·영어식 이름을 무작위로 만들어 넣는다 (예: 처음 보는 해외 가수). 이름을 외우지 않고 문맥으로 알아보게 하려는 것.
이름 글자만 PS 로 표시한다 (조사·호칭 제외, 정답 세트 규칙과 같음).
"""
import argparse
import json
import os
import random
import re
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from chat_corpus_ner import FOREIGN, INFORMAL_POST, INFORMAL_PRE, POLITE, POLITE_POST, POLITE_PRE, _pick, tagged  # noqa: E402
from pipeline.pii import has_final  # noqa: E402

# 받침 있음 / 없음
DIRECT = {"에": ("에", "에"), "은": ("은", "는"), "이": ("이", "가"), "을": ("을", "를"), "과": ("과", "와"), "의": ("의", "의"), "도": ("도", "도"),
          "만": ("만", "만"), "한테": ("한테", "한테"), "랑": ("이랑", "랑"), "에게": ("에게", "에게")}
DIRECT_PRE = [("{N}{은} 왜 ", 6), ("{N}{이} 그러는데 ", 6), ("나 {N}{을} 봤는데 ", 5), ("{N}{과} 같이 ", 4), ("{N}{의} ", 4),
              ("{N}{도} ", 4), ("{N}{만} ", 3), ("{N}{한테} ", 4), ("{N}{랑} ", 4), ("어제 {N}{이} ", 5), ("근데 {N}{은} ", 5),
              ("{N}{에게} ", 2), ("요즘 {N}{을} ", 3)]
DIRECT_POST = [(" {N}{은}?", 5), (" {N}{도} 그래", 3), (" {N}{이} 그랬음", 4), (" {N}{을} 좋아해", 4), (" {N}{의} 생각", 2),
               (" {N}{한테} 물어봐", 3), (" {N}{랑} 같이", 3)]
CELEB_PRE = [("{N} 신곡 ", 5), ("{N} 노래 들어봤어? ", 4), ("요즘 {N}에 빠짐 ", 3), ("{N} 라이브 ", 3), ("{N} 내한 ", 2),
             ("{N} 무대 봤어? ", 6), ("{N} 컴백 언제야 ", 5), ("어제 {N} 직캠 ", 4), ("{N} 노래 ", 5), ("나 {N} 팬이잖아 ", 4),
             ("{N} 진짜 ", 6), ("{N}{은} 왜 이렇게 ", 5), ("{N} 콘서트 ", 3), ("{N} 나오는 드라마 ", 3), ("{N} 인스타 ", 4),
             ("{N} 경기 ", 3), ("{N}{이} 이번에 ", 5), ("{N} 영상 ", 4), ("최애 {N} ", 3), ("{N} 생일 ", 3)]
CELEB_POST = [(" {N} 노래 추천", 3), (" {N} 신곡 나옴", 3), (" 요즘 {N}에 빠짐", 2), (" {N} 최고", 4), (" ({N})", 2), (" {N} 덕질 중", 3), (" {N}{랑} 똑같다", 3), (" {N} 닮음", 3), (" #{N}", 2),
              (" {N} 생각남", 3), (" {N} 짤", 2)]
KR_JOSA = {"S": ("이가", "가"), "T": ("이는", "는"), "R": ("이랑", "랑"), "D": ("이도", "도"), "H": ("이한테", "한테")}
PLAIN_JOSA = {"S": ("이", "가"), "T": ("은", "는"), "R": ("이랑", "랑"), "D": ("도", "도"), "H": ("한테", "한테")}


# 목록에 없는 외국식 이름 (일본식·영어식 음절을 무작위로 이어 붙임): '아도' 처럼 처음 보는 해외 가수 이름도
# 이름을 외워서가 아니라 앞뒤 말('신곡', '무대', '노래')로 알아보게 한다.
JP = "아 이 우 에 오 카 키 쿠 케 코 사 시 스 세 소 타 치 츠 테 토 나 니 누 네 노 하 히 후 헤 호 마 미 무 메 모 야 유 요 라 리 루 레 로 와 도 고 기 구 게 지 즈 제 조 다 데 바 비 부 베 보 렌 린 란 신 진 겐 텐 짱".split()
EN = "잭 슨 엘 라 에 이 든 미 아 올 리 비 소 피 레 오 노 카 일 데 지 니 벨 로 즈 마 크 루 시 테 일 러 브 앤 디 제 임 스 켈 빈 해 리 그 레 이 스 샤 론 빌 리 아 일 리 쉬".split()


def random_foreign(rng):
    sy, lo, hi = (JP, 2, 4) if rng.random() < 0.5 else (EN, 2, 4)
    return "".join(rng.choice(sy) for _ in range(rng.randint(lo, hi)))


def render(tpl, name, korean_given, rng):
    """틀 -> (이름 앞, 이름 뒤). 한국 이름(성 없이)은 '이가·이는' 꼴, 그 밖의 이름은 조사가 바로 붙는 꼴. 영문 이름은 받침을 무작위로."""
    last = name.rstrip()[-1]
    fin = has_final(last) if re.match(r"[가-힣]", last) else rng.random() < 0.5
    out = tpl.replace("{V}", ("아" if fin else "야") if (korean_given or (re.fullmatch(r"[가-힣]{1,3}", name) and rng.random() < 0.5)) else "")
    for k, (wf, wo) in (KR_JOSA if korean_given else PLAIN_JOSA).items():
        out = out.replace("{" + k + "}", wf if fin else wo)
    for k, (wf, wo) in DIRECT.items():
        out = out.replace("{" + k + "}", wf if fin else wo)
    return out.split("{N}", 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True, help="chat_real.jsonl (이름 없는 문장만 바탕으로 쓴다)")
    ap.add_argument("--pool", required=True, help="make_name_pool.py 출력")
    ap.add_argument("--n", type=int, default=30000, help="만들 문장 수")
    ap.add_argument("--pos-ratio", type=float, default=0.7)
    ap.add_argument("--no-klue-names", action="store_true")
    ap.add_argument("--seed", type=int, default=17)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rng = random.Random(a.seed)

    base = []
    for line in open(a.base, encoding="utf-8"):
        if line.strip():
            r = json.loads(line)
            if all(t == "O" for t in r["ner_tags"]):
                base.append("".join(r["tokens"]).strip())
    base = sorted({b for b in base if b})
    pool = json.load(open(a.pool, encoding="utf-8"))["pool"]
    if a.no_klue_names:
        given = FOREIGN
    else:
        from chat_corpus_ner import klue_names
        given = klue_names()[0]
    groups = [("외국·예명", pool.get("외국·예명", []) + FOREIGN, 0.23), ("무작위 외국식", ["(무작위)"], 0.10), ("영문", pool.get("영문", []), 0.12),
              ("띄어쓴", pool.get("띄어쓴", []), 0.08), ("유명인", pool.get("유명인", []), 0.15), ("한국 이름", given, 0.32)]
    groups = [g for g in groups if g[1]]
    print(json.dumps({"바탕 문장": len(base), "이름 목록": {k: len(v) for k, v, _ in groups}}, ensure_ascii=False))

    cnt = {"이름 없음": 0}
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as f:
        for _ in range(a.n):
            s = rng.choice(base)
            if rng.random() >= a.pos_ratio:
                cnt["이름 없음"] += 1
                toks, tags = tagged([(s, False)])
            else:
                g, names, _ = rng.choices(groups, weights=[w for _, _, w in groups])[0]
                name = random_foreign(rng) if g == "무작위 외국식" else rng.choice(names)
                korean_given = g == "한국 이름"
                informal = not POLITE.search(s)
                r = rng.random()
                if g != "한국 이름" and r < 0.4:
                    tpls, kind = (CELEB_PRE, CELEB_POST), "유명인 꼴"
                elif r < 0.75:
                    tpls, kind = (DIRECT_PRE, DIRECT_POST), "조사 바로"
                else:
                    tpls, kind = ((INFORMAL_PRE, INFORMAL_POST) if informal else (POLITE_PRE, POLITE_POST)), "일반"
                front = rng.random() < 0.65
                pre, post = render(_pick(rng, tpls[0] if front else tpls[1]), name, korean_given, rng)
                parts = [(pre, False), (name, True), (post + s, False)] if front else [(s.rstrip() + pre, False), (name, True), (post, False)]
                toks, tags = tagged(parts)
                cnt[f"{g} / {kind}"] = cnt.get(f"{g} / {kind}", 0) + 1
            f.write(json.dumps({"tokens": toks, "ner_tags": tags}, ensure_ascii=False) + "\n")
    print(json.dumps(dict(sorted(cnt.items())), ensure_ascii=False, indent=1))
    print(f"저장: {a.out}  (말뭉치에서 나온 이름 목록을 썼으므로 공유 금지)")


if __name__ == "__main__":
    main()
