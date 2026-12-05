# -*- coding: utf-8 -*-
"""명령줄에서 쓰기 (pip 설치 뒤 kodeid, 설치하지 않으면 python -m pipeline.cli).

  kodeid info   m8.kodeid                          모델 파일의 설정·배포 조건·설명서
  kodeid mask   m8.kodeid chat.txt -o out.txt      개인정보를 [NAME] [PHONE] [EMAIL] [RRN] 으로
  kodeid pseudo m8.kodeid chat.txt -o out.txt --key-file my.key   가명으로 (같은 키면 늘 같은 가명)

입력은 한 줄에 발화 하나인 글 파일이고, 파일 하나를 대화 하나로 본다 (대화 단위 판단이 파일 안에서 이루어진다).
화면에는 개수만 나온다. 키 파일이 없으면 새로 만든다: 이 파일이 있어야 같은 가명을 다시 만들 수 있으니 따로 보관한다.
"""
import argparse
import json
import os
import secrets
import sys
from collections import Counter


def main(argv=None):
    ap = argparse.ArgumentParser(prog="kodeid", description="한국어 대화 비식별화 (인터넷 없이, CPU 만으로)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("info", help="모델 파일 정보")
    p.add_argument("model")
    for c in ("mask", "pseudo"):
        p = sub.add_parser(c, help="기호로 바꾸기" if c == "mask" else "가명으로 바꾸기")
        p.add_argument("model", help="모델 파일(.kodeid) 또는 모델 폴더")
        p.add_argument("input", help="한 줄에 발화 하나인 글 파일 (UTF-8)")
        p.add_argument("-o", "--out", required=True)
        p.add_argument("--quantize", action="store_true", help="8비트 양자화 (작은 기기용, 더 빠름)")
        p.add_argument("--threads", type=int)
        p.add_argument("--device", default="cpu")
        if c == "pseudo":
            p.add_argument("--key-file", required=True, help="가명을 만드는 비밀 키 파일 (없으면 새로 만든다)")
    a = ap.parse_args(argv)

    if a.cmd == "info":
        from .bundle import read_card, read_manifest
        man = read_manifest(a.model)
        print(json.dumps({k: v for k, v in man.items() if k != "files"}, ensure_ascii=False, indent=1))
        print("\n" + read_card(a.model))
        return 0

    from .deid_api import Deidentifier
    kw = {"device": a.device, "quantize": a.quantize, "threads": a.threads}
    d = Deidentifier(a.model, **kw) if os.path.isdir(a.model) else Deidentifier.from_file(a.model, **kw)
    lines = open(a.input, encoding="utf-8").read().split("\n")
    if a.cmd == "mask":
        out = d.mask(lines)
    else:
        if not os.path.exists(a.key_file):
            open(a.key_file, "wb").write(secrets.token_bytes(32))
            print(f"새 키 파일을 만들었습니다: {a.key_file} (따로 보관하세요)", file=sys.stderr)
        out = d.pseudonymize(lines, open(a.key_file, "rb").read())
    open(a.out, "w", encoding="utf-8").write("\n".join(out))
    n = Counter(lab for sp in d.find(lines) for _, _, lab in sp) if a.cmd == "mask" else None
    print(f"{len(lines)}줄 처리 -> {a.out}" + (f" | 탐지 {dict(n)}" if n is not None else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
