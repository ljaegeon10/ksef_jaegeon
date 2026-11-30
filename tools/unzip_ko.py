#!/usr/bin/env python3
"""AI Hub 에서 받은 압축 파일을 풀어 준다 (조각 파일 합치기 + 한글 파일 이름 깨짐 고치기). 파일 이름과 크기만 출력.

  python tools/unzip_ko.py --find "%USERPROFILE%\\Downloads" --name TL1 --out C:\\ksef_data\\messenger\\aihub_online
  python tools/unzip_ko.py --zip "<압축 파일 경로>" --out ...   (이름에 [ ] 가 든 파일은 경로를 그대로 준다)

  1. --find 폴더(하위 폴더 포함)에서 '<이름>.zip' 또는 '<이름>.zip.part0, part1, ...' 을 찾는다.
  2. 조각이면 번호 순서대로 이어 붙여 <out>/_합친_<이름>.zip 을 만든다 (원래 파일은 건드리지 않음).
  3. 압축이 온전한지 확인하고(testzip), --out 에 푼다. 윈도우에서 만든 압축의 한글 이름(cp949)이 깨지지 않게 고친다.
  4. 안에 든 압축(zip)이 있으면 그것도 그 자리에 푼다 (한 번만).
"""
import argparse
import glob
import os
import re
import shutil
import zipfile


def fix_name(info):
    if info.flag_bits & 0x800:  # 이미 UTF-8
        return info.filename
    try:
        return info.filename.encode("cp437").decode("cp949")
    except (UnicodeEncodeError, UnicodeDecodeError):
        return info.filename


def extract(zp, out):
    with zipfile.ZipFile(zp) as z:
        bad = z.testzip()
        if bad:
            raise SystemExit(f"압축이 깨졌습니다 (첫 문제 파일: {bad}). 다시 받아 주세요.")
        n = 0
        for info in z.infolist():
            name = fix_name(info)
            dst = os.path.join(out, *[p for p in name.replace("\\", "/").split("/") if p not in ("", "..")])
            if info.is_dir():
                os.makedirs(dst, exist_ok=True)
                continue
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            with z.open(info) as src, open(dst, "wb") as f:
                shutil.copyfileobj(src, f)
            n += 1
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--find", default=None)
    ap.add_argument("--name", default=None, help="파일 이름 앞부분 (예: TL1)")
    ap.add_argument("--zip", default=None, help="압축 파일 경로를 그대로 (여러 개는 | 로 구분). 이름에 [ ] 가 있어도 됨")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    if a.zip:
        total = 0
        for zp in [os.path.expandvars(x.strip()) for x in a.zip.split("|") if x.strip()]:
            if not os.path.isfile(zp):
                raise SystemExit(f"파일이 없습니다: {zp}")
            print(f"압축 파일: {os.path.basename(zp)}  {os.path.getsize(zp) / 2**20:.1f} MB")
            sub = os.path.join(a.out, os.path.splitext(os.path.basename(zp))[0])  # 압축마다 따로 (같은 이름 파일이 덮어쓰이지 않게)
            total += extract(zp, sub)
        print(f"풀었습니다: 파일 {total}개 -> {a.out}")
        return report(a.out)
    if not (a.find and a.name):
        raise SystemExit("--zip 또는 --find 와 --name 을 주세요")
    root = os.path.expandvars(os.path.expanduser(a.find))
    pat = glob.escape(a.name)  # 이름 속 [ ] 를 글자 그대로
    whole = glob.glob(os.path.join(glob.escape(root), "**", f"{pat}.zip"), recursive=True)
    parts = glob.glob(os.path.join(glob.escape(root), "**", f"{pat}.zip.part*"), recursive=True)
    if parts:
        parts.sort(key=lambda p: int(re.search(r"part(\d+)$", p).group(1)) if re.search(r"part(\d+)$", p) else 0)
        print("조각 파일:")
        for p in parts:
            print(f"  {os.path.basename(p)}  {os.path.getsize(p) / 2**20:.1f} MB")
        zp = os.path.join(a.out, f"_합친_{a.name}.zip")
        with open(zp, "wb") as f:
            for p in parts:
                with open(p, "rb") as src:
                    shutil.copyfileobj(src, f)
        print(f"합친 파일: {zp}  {os.path.getsize(zp) / 2**20:.1f} MB")
    elif whole:
        zp = whole[0]
        print(f"압축 파일: {zp}  {os.path.getsize(zp) / 2**20:.1f} MB")
    else:
        raise SystemExit(f"{root} 안에서 {a.name}.zip 또는 {a.name}.zip.part* 를 찾지 못했습니다")
    if os.path.getsize(zp) == 0:
        raise SystemExit("파일 크기가 0 입니다 (합치기 실패)")
    n = extract(zp, a.out)
    print(f"풀었습니다: 파일 {n}개 -> {a.out}")
    report(a.out)


def report(out):
    inner = [p for p in glob.glob(os.path.join(glob.escape(out), "**", "*.zip"), recursive=True) if not os.path.basename(p).startswith("_합친_")]
    for p in inner:
        m = extract(p, os.path.splitext(p)[0])
        print(f"  안의 압축 {os.path.basename(p)}: 파일 {m}개")
    exts = {}
    for _, _, fs in os.walk(out):
        for f in fs:
            e = f.rsplit(".", 1)[-1].lower() if "." in f else "(없음)"
            exts[e] = exts.get(e, 0) + 1
    print("푼 파일 종류: " + ", ".join(f"{k} {v}" for k, v in sorted(exts.items(), key=lambda x: -x[1])))


if __name__ == "__main__":
    main()
