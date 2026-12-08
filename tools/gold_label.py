#!/usr/bin/env python3
"""카톡 정답 세트 만들기: test 줄 일부에 사람이 직접 이름 위치를 표시한다 (NER·사전 성능을 공정하게 재는 기준).

  python tools/gold_label.py --src C:\\ksef_data\\ksef_clean --abc C:\\ksef_data\\ksef_v5 --out C:\\ksef_data\\gold

출력 (<out>, 저장소 밖에 둘 것):
  gold_label.html  브라우저로 열어 줄마다 이름을 고치고 '확인' -> '저장' 으로 gold.json 다운로드
현재 파이프라인(이름 사전 + NER)이 찾은 이름을 미리 칠해 두므로, 틀린 것만 고치면 된다.
  - 칠해진 이름이 틀렸으면 클릭해서 지운다
  - 놓친 이름은 마우스로 글자를 드래그해 고른 뒤 '이름 추가' (또는 a 키)
줄마다 dev(조정용) / test(최종 평가용) 가 무작위로 정해진다. test 는 설정을 고르는 데 쓰지 말 것.
gold.json 에는 줄 번호·글자 위치·줄 확인용 해시만 들어가고 대화 원문은 들어가지 않는다. html 에는 원문이 있으니 PC 에서만 볼 것.

새 평가 세트 (이미 여러 번 본 정답과 겹치지 않게):
  python tools/gold_label.py --src C:\\ksef_data\\ksef_clean --abc C:\\ksef_data\\ksef_v5 --out C:\\ksef_data\\gold2 \\
      --exclude C:\\ksef_data\\gold\\gold.json --all-test --n 300 --seed 1
  -> 기존 gold.json 의 줄은 빼고 새로 뽑으며, 모두 '최종 평가용(test)' 으로 둔다. 기존 정답은 이제 조정용(--split all)으로 쓴다.
"""
import argparse
import hashlib
import json
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from kakao_convert import align  # noqa: E402
from make_abc import find_dir, read  # noqa: E402


def line_hash(t):
    return hashlib.sha1(t.encode("utf-8")).hexdigest()[:10]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="정리된 원본 (오리지널 폴더가 있는 곳, 예: ksef_clean)")
    ap.add_argument("--abc", required=True, help="현재 파이프라인 결과 (make_abc 출력, 예: ksef_v5) - 미리 칠할 이름")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=400, help="정답을 달 줄 수")
    ap.add_argument("--name-ratio", type=float, default=0.6, help="이 중 현재 이름이 잡힌 줄의 비율 (나머지는 이름 없는 줄)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--revise", default=None,
                    help="이미 단 gold.json 을 다시 보는 모드: 정답과 --abc 파이프라인이 다른 줄만 '미확인'으로 두고 나머지는 확인된 상태로 연다. "
                         "저장하면 전체 줄이 들어간 새 gold.json 이 나온다 (같은 줄·같은 dev/test)")
    ap.add_argument("--exclude", default=None, help="이미 정답을 단 gold.json (쉼표로 여러 개): 그 줄들은 뽑지 않는다")
    ap.add_argument("--all-test", action="store_true", help="뽑은 줄을 모두 최종 평가용(test)으로 둔다 (새 평가 세트용)")
    ap.add_argument("--blank", action="store_true",
                    help="미리 칠하지 않는다: 층(이름이 잡힌 줄/안 잡힌 줄)은 --abc 로 나누어 뽑되, 화면에는 아무것도 칠하지 않아 "
                         "사람이 도구의 예측을 보지 않고 정답을 단다 (미리 칠한 화면에 끌려 이름을 놓치는지 확인용)")
    ap.add_argument("--from-split", default="test", choices=["test", "train"],
                    help="줄을 뽑을 파일. test 의 이름 든 줄을 다 쓰면 train 에서 뽑는다 (사전 없는 모델 n11·ps 는 카톡을 학습하지 않았으므로 "
                         "공정하다. 다만 M3·M4 는 train 줄로 학습했고 이름 사전도 train 줄에서 만들었으므로 그 모델들의 점수는 참고용)")
    a = ap.parse_args()

    fn = a.from_split + ".jsonl"
    A = read(os.path.join(find_dir(a.src, "오리지널"), fn))
    A2 = read(os.path.join(find_dir(a.abc, "오리지널"), fn))
    B = read(os.path.join(find_dir(a.abc, "제거"), fn))
    if A != A2:
        raise SystemExit(f"--src 와 --abc 의 오리지널 {a.from_split} 가 다릅니다. 같은 정리본으로 만든 결과를 주세요.")
    pre = []
    for x, y in zip(A, B):
        sp = align(x, y) or []
        pre.append([[s, e] for s, e, lab in sp if lab == "PER"])
    if a.revise:
        g = json.load(open(a.revise, encoding="utf-8"))
        rows = []
        for r in g["lines"]:
            if r["i"] >= len(A) or line_hash(A[r["i"]]) != r["h"]:
                raise SystemExit("--revise 의 정답 줄이 --src 의 test 와 맞지 않습니다")
            t, gs, ps = A[r["i"]], sorted(map(tuple, r["spans"])), sorted(map(tuple, pre[r["i"]]))
            rows.append({"i": r["i"], "h": r["h"], "text": t, "pre": [list(x) for x in gs], "split": r["split"],
                         "done0": r["done"] and gs == ps, "hint": ", ".join(t[s:e] for s, e in ps) if gs != ps else ""})
        os.makedirs(a.out, exist_ok=True)
        tpl = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "gold_label_template.html"), encoding="utf-8").read()
        data = json.dumps({"seed": a.seed, "mode": "revise", "rows": rows}, ensure_ascii=False).replace("</", "<\\/")
        out = os.path.join(a.out, "gold_revise.html")
        open(out, "w", encoding="utf-8").write(tpl.replace("/*__DATA__*/null", data))
        n = sum(not r["done0"] for r in rows)
        print(f"다시 볼 줄 {n}개 / 전체 {len(rows)}줄 (정답과 파이프라인이 다른 줄)")
        print(f"저장: {out}  <- '미확인' 줄만 고치고 '저장' (새 gold.json). 이 폴더는 어디에도 올리지 말 것")
        return
    rng = random.Random(a.seed)
    used = set()
    for path in (a.exclude or "").split(","):
        if path.strip():
            g = json.load(open(path.strip(), encoding="utf-8"))
            if ((g.get("meta") or {}).get("from_split") or "test") != a.from_split:
                continue  # 다른 파일(test/train)의 줄 번호라 겹치지 않는다
            used |= {r["i"] for r in g["lines"]}
    pos = [i for i, t in enumerate(A) if pre[i] and t.strip() and i not in used]
    neg = [i for i, t in enumerate(A) if not pre[i] and len(t.strip()) >= 2 and i not in used]
    if used:
        print(f"기존 정답 줄 {len(used)}개 제외 -> 뽑을 수 있는 줄: 이름이 잡힌 줄 {len(pos)}, 없는 줄 {len(neg)}")
    n_pos = min(len(pos), int(a.n * a.name_ratio))
    pick = rng.sample(pos, n_pos) + rng.sample(neg, min(len(neg), a.n - n_pos))
    rng.shuffle(pick)
    rows = [{"i": i, "h": line_hash(A[i]), "text": A[i], "pre": [] if a.blank else pre[i], "split": "test" if a.all_test else ("dev" if k % 2 == 0 else "test")}
            for k, i in enumerate(pick)]
    os.makedirs(a.out, exist_ok=True)
    tpl = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "gold_label_template.html"), encoding="utf-8").read()
    data = json.dumps({"seed": a.seed, "rows": rows, **({"meta": {"from_split": "train"}, "filename": "gold.json"}
                                                         if a.from_split == "train" else {})},
                      ensure_ascii=False).replace("</", "<\\/")
    out = os.path.join(a.out, "gold_label.html")
    open(out, "w", encoding="utf-8").write(tpl.replace("/*__DATA__*/null", data))
    print(f"줄 {len(rows)}개 (현재 이름이 잡힌 줄 {n_pos}, 없는 줄 {len(rows) - n_pos}, "
          f"{'모두 최종 평가용(test)' if a.all_test else 'dev/test 반반'})")
    print(f"저장: {out}  <- 브라우저로 열어 정답을 달고 '저장' (gold.json). 이 폴더는 어디에도 올리지 말 것")


if __name__ == "__main__":
    main()
