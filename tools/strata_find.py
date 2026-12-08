#!/usr/bin/env python3
"""정답 세트를 뽑을 때 쓴 --abc 폴더를 '재현'으로 찾는다 (추측하지 않는다). 숫자와 폴더 이름만 출력한다.

gold_label.py 는 줄을 이렇게 뽑았다:
  pos = --abc 결과에서 이름이 미리 잡힌 줄, neg = 안 잡힌 줄(2자 이상), --exclude 의 줄은 둘 다에서 뺌
  rng = Random(seed); pick = rng.sample(pos, int(n * ratio)) + rng.sample(neg, n - 그 수)
gold.json 에는 seed 와 줄 번호가 남아 있으므로, 후보 폴더·n·ratio·exclude 를 바꿔 가며 같은 줄 집합이 다시 나오는지 본다.
정답 파일의 줄이 다시 뽑힌 집합에 모두 들어 있고 개수가 맞으면 '재현됨'. 하나만 재현되면 그 폴더가 층별 보정에 쓸 폴더다.

  python tools/strata_find.py --sets "R1=C:\\ksef_data\\ksef_clean|C:\\ksef_data\\gold\\gold.json,..." --root C:\\ksef_data
"""
import argparse
import glob
import hashlib
import itertools
import json
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from kakao_convert import align  # noqa: E402
from make_abc import find_dir, read  # noqa: E402


def line_hash(t):
    return hashlib.sha1(t.encode("utf-8")).hexdigest()[:10]


def abc_dirs(root):
    out = []
    for d in sorted(glob.glob(os.path.join(root, "*"))):
        try:
            find_dir(d, "오리지널"), find_dir(d, "제거")
            out.append(d)
        except (FileNotFoundError, NotADirectoryError, OSError):
            pass
    return out


def pre_flags(abc, fn, A):
    try:
        A2 = read(os.path.join(find_dir(abc, "오리지널"), fn))
        B = read(os.path.join(find_dir(abc, "제거"), fn))
    except (FileNotFoundError, OSError):
        return None
    if A2 != A or len(B) != len(A):
        return None
    return [any(lab == "PER" for *_, lab in (align(x, y) or [])) for x, y in zip(A, B)]


def same_source(g, A):
    """이 정답 파일이 같은 원문(같은 파일)의 줄 번호인가 (해시로 확인)."""
    rows = g.get("lines") or []
    return bool(rows) and all(r["i"] < len(A) and line_hash(A[r["i"]]) == r["h"] for r in rows)


def draw(A, pre, used, seed, n, ratio):
    pos = [i for i, t in enumerate(A) if pre[i] and t.strip() and i not in used]
    neg = [i for i, t in enumerate(A) if not pre[i] and len(t.strip()) >= 2 and i not in used]
    rng = random.Random(seed)
    n_pos = min(len(pos), int(n * ratio))
    return set(rng.sample(pos, n_pos) + rng.sample(neg, min(len(neg), n - n_pos))), n_pos


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sets", required=True, help="이름=원문폴더|gold.json 을 쉼표로")
    ap.add_argument("--root", default=r"C:\ksef_data", help="후보 --abc 폴더와 다른 정답 파일을 찾을 곳")
    ap.add_argument("--max-exclude", type=int, default=3, help="--exclude 로 함께 줬을 수 있는 정답 파일 수의 상한")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    cands = abc_dirs(a.root)
    pool = sorted(set(glob.glob(os.path.join(a.root, "gold*", "gold.json")) + glob.glob(os.path.join(a.root, "ext_gold*", "gold.json"))))
    print(f"후보 --abc 폴더 {len(cands)}개, 정답 파일 {len(pool)}개")
    result = {}
    for spec in a.sets.split(","):
        name, rest = spec.split("=", 1)
        src, gpath = rest.split("|")[:2]
        g = json.load(open(gpath, encoding="utf-8"))
        seed = g.get("seed")
        fs = (g.get("meta") or {}).get("from_split") or "test"
        fn = fs + ".jsonl"
        A = read(os.path.join(find_dir(src, "오리지널"), fn))
        gi = {r["i"] for r in g["lines"]}
        print(f"\n===== {name}: 정답 줄 {len(gi)}개, seed {seed}, 뽑은 파일 {fs} =====")
        if seed is None or not same_source(g, A):
            print("  seed 가 없거나 원문과 맞지 않아 재현할 수 없음")
            result[name] = {"found": []}
            continue
        others = []
        for p in pool:
            if os.path.abspath(p) == os.path.abspath(gpath):
                continue
            o = json.load(open(p, encoding="utf-8"))
            if ((o.get("meta") or {}).get("from_split") or "test") == fs and same_source(o, A):
                others.append((os.path.basename(os.path.dirname(p)), {r["i"] for r in o["lines"]}))
        ns = sorted({len(gi), 300, 400, 500} | {((len(gi) + 99) // 100) * 100})
        found = []
        for abc in cands:
            pre = pre_flags(abc, fn, A)
            if pre is None:
                continue
            k_pos = sum(pre[i] for i in gi)
            for k in range(0, min(a.max_exclude, len(others)) + 1):
                for combo in itertools.combinations(others, k):
                    used = set().union(*[s for _, s in combo]) if combo else set()
                    if used & gi:
                        continue
                    for n in ns:
                        if n < len(gi):
                            continue
                        for ratio in (0.6, 0.5, 0.4, 0.7):
                            pick, n_pos = draw(A, pre, used, seed, n, ratio)
                            if gi <= pick and len(pick) == n:
                                hit = {"abc": os.path.basename(abc), "n": n, "ratio": ratio, "_pre": tuple(pre),
                                       "exclude": [c for c, _ in combo], "pos_in_gold": k_pos, "n_pos": n_pos}
                                found.append(hit)
                                print(f"  재현됨: --abc {hit['abc']}  --n {n}  --name-ratio {ratio}  "
                                      f"--exclude {hit['exclude'] or '없음'}  (이름이 미리 잡힌 줄 {k_pos} / 정답 줄 {len(gi)})")
        if not found:
            print("  재현되는 조합 없음 (후보 폴더·n·ratio·exclude 범위 밖이거나 gold_label.py 로 뽑지 않은 세트)")
        elif len({f["abc"] for f in found}) > 1:
            if len({f["_pre"] for f in found}) == 1:
                print("  여러 폴더에서 재현되었지만 이름이 미리 잡힌 줄이 모두 같음 -> 어느 것을 써도 보정 결과가 같음")
            else:
                print("  주의: 여러 폴더에서 재현되고 미리 잡힌 줄도 달라 하나로 정할 수 없음")
        for f in found:
            f.pop("_pre")
        result[name] = {"found": found}
    if a.out:
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        json.dump(result, open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        print(f"\n저장: {a.out}")


if __name__ == "__main__":
    main()
