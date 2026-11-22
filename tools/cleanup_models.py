#!/usr/bin/env python3
"""NER 모델 폴더에서 쓰지 않는 파일을 지워 디스크를 비운다.

  python tools/cleanup_models.py                       # 목록과 크기만 보여 준다 (아무것도 지우지 않음)
  python tools/cleanup_models.py --checkpoints --yes   # 학습 중간 저장본(checkpoint-*)만 지운다
  python tools/cleanup_models.py --remove ner_v8_recall,ner_v6_contrast --yes   # 모델 폴더를 통째로 지운다

왜 큰가: train_ner.py 는 모델 폴더마다 최종 모델(약 1.3GB) 말고도 학습 중간 저장본을 2개 남긴다. 중간 저장본에는 학습을
이어 가기 위한 정보(옵티마이저 상태)까지 들어 있어 하나에 약 4GB 다. 탐지·평가는 최종 모델만 쓰므로 중간 저장본은 지워도 된다.

안전 장치
  - --yes 가 없으면 지우지 않고 무엇을 지울지만 보여 준다.
  - --root 바로 아래의 'ner_' 로 시작하는 폴더만 건드린다 (데이터, 결과, 사전, 정답은 건드리지 않음).
  - 최종 모델이 없는 폴더(학습이 중간에 멈춘 것)의 중간 저장본은 --checkpoints 로 지우지 않는다. 통째로 지우려면 --remove.
  - 지금 쓰는 모델(KEEP)은 --remove 로 지울 수 없다.
지운 것은 휴지통으로 가지 않고 바로 사라진다.
"""
import argparse
import os
import shutil

KEEP = {"ner_v2_chat", "ner_v5_mix2", "ner_v7_chatreal"}  # 최종 파이프라인(M2, M4)과 처음 보는 대화용(r)
WEIGHTS = ("model.safetensors", "pytorch_model.bin")


def size(path):
    total = 0
    for d, _, files in os.walk(path):
        for f in files:
            try:
                total += os.path.getsize(os.path.join(d, f))
            except OSError:
                pass
    return total


def gb(n):
    return f"{n / 1024 ** 3:6.2f}GB"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=".", help="모델 폴더들이 있는 곳 (기본: 지금 폴더)")
    ap.add_argument("--checkpoints", action="store_true", help="최종 모델이 있는 폴더의 checkpoint-* 를 지운다")
    ap.add_argument("--remove", default="", help="통째로 지울 모델 폴더 이름, 쉼표로 여러 개")
    ap.add_argument("--yes", action="store_true", help="실제로 지운다 (없으면 보여 주기만)")
    a = ap.parse_args()
    root = os.path.abspath(a.root)
    models = sorted(d for d in os.listdir(root) if d.startswith("ner_") and os.path.isdir(os.path.join(root, d)))
    remove = [x.strip().rstrip("/\\") for x in a.remove.split(",") if x.strip()]
    for x in remove:
        if x in KEEP:
            ap.error(f"{x} 는 지금 쓰는 모델이라 지울 수 없습니다")
        if x not in models:
            ap.error(f"{x} 는 {root} 바로 아래의 'ner_' 모델 폴더가 아닙니다")

    todo, freed, total = [], 0, 0
    print(f"{root}\n{'모델 폴더':<28} {'전체':>9} {'최종 모델':>9} {'중간 저장본':>12}   할 일")
    for m in models:
        p = os.path.join(root, m)
        cks = sorted(d for d in os.listdir(p) if d.startswith("checkpoint-") and os.path.isdir(os.path.join(p, d)))
        ck_size = sum(size(os.path.join(p, c)) for c in cks)
        all_size = size(p)
        total += all_size
        final = any(os.path.exists(os.path.join(p, w)) for w in WEIGHTS)
        if m in remove:
            act = "폴더 통째로 지움"
            todo.append(p)
            freed += all_size
        elif a.checkpoints and cks and final:
            act = f"중간 저장본 {len(cks)}개 지움"
            todo += [os.path.join(p, c) for c in cks]
            freed += ck_size
        elif a.checkpoints and cks:
            act = "최종 모델이 없어 그대로 둠 (지우려면 --remove)"
        else:
            act = "그대로 둠" + (" (지금 쓰는 모델)" if m in KEEP else "")
        print(f"{m:<28} {gb(all_size):>9} {gb(all_size - ck_size) if final else '   없음':>9} {gb(ck_size):>9} ({len(cks)}개)   {act}")
    print(f"\n모델 폴더 합계 {gb(total).strip()}, 지울 것 {len(todo)}개 = {gb(freed).strip()}")
    if not todo:
        print("지울 것을 고르지 않았습니다. --checkpoints 또는 --remove 를 주세요.")
        return
    if not a.yes:
        print("아직 지우지 않았습니다. 같은 명령에 --yes 를 붙이면 지웁니다.")
        return
    for p in todo:
        shutil.rmtree(p)
    print(f"지웠습니다: {len(todo)}개, 약 {gb(freed).strip()} 비움")


if __name__ == "__main__":
    main()
