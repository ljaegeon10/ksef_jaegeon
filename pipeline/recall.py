"""재현율 우선 최종 설정에 쓰는 후처리 (평가 도구 eval_gold.py 와 데이터 생성 make_abc.py 가 같이 쓴다).

  끝말 정리   예측한 이름 끝의 '이'(·조사)를 뗀다: '하은이는' -> '하은'
  대화 안 전파 대화방 전체에서 모델이 여러 번, 일관되게 이름이라고 본 말을 목록으로 만들고, 그 말이 나온 다른 자리
              (모델이 놓친 곳)도 이름으로 본다. 사람 검수나 정답 없이 대화 자체만 쓴다.
"""
from collections import Counter

# 이름 뒤에 붙어 함께 잡히기 쉬운 말 (정답 규칙에서는 이름 범위에 넣지 않음). 긴 것부터 맞춘다.
TRIM_SETS = {
    "A": ["이한테", "이랑", "이가", "이는", "이를", "이도", "이의", "이네", "이야", "이"],       # '이' 로 시작하는 것만
    "B": ["이한테", "이랑", "이가", "이는", "이를", "이도", "이의", "이네", "이야", "이",
          "한테", "에게", "랑", "가", "는", "를", "도", "의"],                                  # A + 조사
    "C": ["이한테", "이랑", "이가", "이는", "이를", "이도", "이의", "이네", "이야", "이",
          "한테", "에게", "랑", "가", "는", "를", "도", "의", "아", "야"],                      # B + 부르는 말(아/야)
}

_hg = lambda ch: "가" <= ch <= "힣"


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


def auto_name_list(corpus, cp, k_min, r_min):
    """대화 전체에서 모델이 k_min 번 이상, 그리고 그 말이 나온 횟수 중 r_min 이상의 비율로 이름이라고 본 2~4글자 문자열."""
    c_pred = Counter(t[s:e] for t, sp in zip(corpus, cp) for s, e in sp if 2 <= e - s <= 4)
    c_all = Counter()
    for t in corpus:
        for n in (2, 3, 4):
            for i in range(len(t) - n + 1):
                w = t[i:i + n]
                if w in c_pred and (i == 0 or not _hg(t[i - 1])):
                    c_all[w] += 1
    return {w for w, c in c_pred.items() if c >= k_min and c / max(1, c_all[w], c) >= r_min}


def apply_name_list(lines, preds, names):
    """목록의 말이 '말의 처음'에 나오고 아직 이름으로 잡히지 않은 자리를 이름으로 더한다 -> (결과, 더한 수)."""
    out, added = [], 0
    for t, sp in zip(lines, preds):
        sp = list(sp)
        for n in (4, 3, 2):
            for i in range(len(t) - n + 1):
                if t[i:i + n] in names and (i == 0 or not _hg(t[i - 1])) and not any(i < e and s < i + n for s, e in sp):
                    sp.append((i, i + n))
                    added += 1
        out.append(sorted(sp))
    return out, added


def union(*preds):
    """여러 모델의 결과를 줄마다 합친다. 앞 모델의 구간을 먼저 두고, 뒤 모델은 겹치지 않는 구간만 더한다."""
    out = []
    for rows in zip(*preds):
        sp = list(rows[0])
        for other in rows[1:]:
            sp += [(x, y) for x, y in other if not any(x < e and s < y for s, e in sp)]
        out.append(sorted(sp))
    return out


def rare_name_list(corpus, cp, min_seen, max_ratio):
    """대화 안 걸러내기: 대화 전체에서 min_seen 번 이상 나왔는데 모델이 이름이라고 본 비율이 max_ratio 미만인 문자열.
    '대박', '하늘'처럼 대부분 일반 단어로 쓰이는데 가끔 이름으로 잘못 잡히는 말을 찾는다 (사람 검수의 '아님' 목록을 자동으로)."""
    c_pred = Counter(t[s:e] for t, sp in zip(corpus, cp) for s, e in sp if 1 <= e - s <= 4)
    c_all = Counter()
    for t in corpus:
        for n in (1, 2, 3, 4):
            for i in range(len(t) - n + 1):
                w = t[i:i + n]
                if w in c_pred and (i == 0 or not _hg(t[i - 1])):
                    c_all[w] += 1
    return {w for w, c in c_pred.items() if c_all[w] >= min_seen and c / max(1, c_all[w]) < max_ratio}


def drop_names(lines, preds, rare):
    """목록에 있는 문자열로 잡힌 구간을 버린다 -> (결과, 버린 수)."""
    out, dropped = [], 0
    for t, sp in zip(lines, preds):
        keep = [(s, e) for s, e in sp if t[s:e] not in rare]
        dropped += len(sp) - len(keep)
        out.append(keep)
    return out, dropped
