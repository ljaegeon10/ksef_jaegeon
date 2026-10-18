#!/usr/bin/env python3
"""두 '제거' 데이터의 [NAME] 위치를 비교해 차이가 어디서 나는지 분류한다 (예전 NER vs 새 NER).

  python tools/compare_removed.py --orig C:\\ksef_data\\ksef --old C:\\ksef_data\\ksef --new C:\\ksef_data\\ksef_v2

분류 (예전 기준 각 이름 위치):
  exact     : 새 결과와 위치가 완전히 같음
  boundary  : 겹치지만 경계가 다름 (예: '민수야' vs '민수') -> 같은 이름을 찾은 것
  old_only  : 새 결과에는 겹치는 위치가 없음 -> 새 NER 이 놓쳤거나, 예전 NER 의 오탐
새 기준으로 겹치는 예전 위치가 없는 것 = new_only (새로 찾은 이름 또는 새 NER 의 오탐)

화면에는 개수와 길이 패턴만 출력한다. 실제 사례는 --samples 파일(로컬)에만 쓴다. 이 파일은 공유 금지.
"""
import argparse
import collections
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from kakao_convert import align, find_dir, read  # noqa: E402


def names(orig_line, removed_line):
    sp = align(orig_line, removed_line)
    return None if sp is None else [(s, e) for s, e, lab in sp if lab == "PER"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--orig", required=True, help="오리지널 폴더가 있는 상위 폴더")
    ap.add_argument("--old", required=True, help="예전 제거 폴더가 있는 상위 폴더")
    ap.add_argument("--new", required=True, help="새 제거 폴더가 있는 상위 폴더")
    ap.add_argument("--samples", default="compare_samples.tsv", help="사례를 쓸 로컬 파일 (공유 금지)")
    ap.add_argument("--max-samples", type=int, default=200)
    a = ap.parse_args()

    cnt = collections.Counter()
    shape = collections.Counter()   # boundary 의 길이 관계
    lens = {"old_only": collections.Counter(), "new_only": collections.Counter()}
    samples = collections.defaultdict(list)
    for split in ("train", "test"):
        A = read(os.path.join(find_dir(a.orig, "오리지널"), f"{split}.jsonl"))
        O = read(os.path.join(find_dir(a.old, "제거"), f"{split}.jsonl"))
        N = read(os.path.join(find_dir(a.new, "제거"), f"{split}.jsonl"))
        for t, o, n in zip(A, O, N):
            so, sn = names(t, o), names(t, n)
            if so is None or sn is None:
                cnt["unaligned_lines"] += 1
                continue
            for s, e in so:
                ov = [(x, y) for x, y in sn if x < e and s < y]
                if (s, e) in sn:
                    cnt["exact"] += 1
                elif ov:
                    cnt["boundary"] += 1
                    x, y = ov[0]
                    shape["new_shorter" if (y - x) < (e - s) else "new_longer" if (y - x) > (e - s) else "shifted"] += 1
                    if len(samples["boundary"]) < a.max_samples:
                        samples["boundary"].append((t, t[s:e], t[x:y]))
                else:
                    cnt["old_only"] += 1
                    lens["old_only"][e - s] += 1
                    if len(samples["old_only"]) < a.max_samples:
                        samples["old_only"].append((t, t[s:e], ""))
            for x, y in sn:
                if not any(s < y and x < e for s, e in so):
                    cnt["new_only"] += 1
                    lens["new_only"][y - x] += 1
                    if len(samples["new_only"]) < a.max_samples:
                        samples["new_only"].append((t, "", t[x:y]))

    total_old = cnt["exact"] + cnt["boundary"] + cnt["old_only"]
    res = {"old_names": total_old, **{k: cnt[k] for k in ("exact", "boundary", "old_only", "new_only", "unaligned_lines")},
           "same_name_found_ratio": round((cnt["exact"] + cnt["boundary"]) / max(1, total_old), 4),
           "boundary_shape": dict(shape),
           "length_of_old_only": dict(sorted(lens["old_only"].items())),
           "length_of_new_only": dict(sorted(lens["new_only"].items()))}
    print(json.dumps(res, ensure_ascii=False, indent=1))
    with open(a.samples, "w", encoding="utf-8") as f:
        f.write("유형\t원문\t예전\t새\n")
        for k, rows in samples.items():
            for t, old, new in rows:
                f.write(f"{k}\t{t.replace(chr(9), ' ').replace(chr(10), ' / ')}\t{old}\t{new}\n")
    print(f"사례(최대 {a.max_samples}개씩): {a.samples}  <- 실제 이름 포함, 공유 금지")


if __name__ == "__main__":
    main()
