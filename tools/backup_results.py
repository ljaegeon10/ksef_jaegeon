#!/usr/bin/env python3
"""숫자만 들어 있는 결과 파일을 백업 폴더(예: iCloud Drive)로 복사한다. 원본은 지우거나 바꾸지 않는다.

복사하는 것: 아래 PATTERNS 에 맞는 결과 파일(지표 json, stats.json 등)만.
복사하지 않는 것: 모델, 국립국어원 말뭉치와 파생 파일, 연구 대화방 원문·정답·html·가명 키·가명 표, AI Hub·공개 대화 자료.

복사 전에 파일마다 확인한다. 하나라도 걸리면 그 파일은 복사하지 않는다.
  - 이메일 주소, 휴대전화 번호 모양의 문자열
  - 저장소 코드(.py)에 나오지 않는 한글 낱말 (이름이나 대화 조각일 수 있음)
ksef_clean/clean_stats.json 은 대화에서 지운 표기 목록(top_removed_forms)을 빼고 나머지만 복사한다.
화면에는 경로·크기·개수만 출력하고, 파일 내용은 출력하지 않는다.

  python tools/backup_results.py            (기본: C:\\ksef_data -> %USERPROFILE%\\iCloudDrive\\KSEF_2027_결과\\PC_결과)
  python tools/backup_results.py --dest D:\\백업\\PC_결과
"""
import argparse
import glob
import json
import os
import re

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOMS = ["ksef_final", "ksef_m8", "ksef_v4", "ksef_v4_oldner", "ksef_v5", "ksef_v5_old", "ksef_v5_r2", "ksef_v7", "ext_v6"]
PATTERNS = (["gold/eval_*.json", "gold/sweep_v4.json", "gold2/eval_final_gold2.json",
             "ext_gold/eval_ext_*.json", "ext_gold/sweep_ext_dev.json",
             "ext_kakao/import_info.json", "ext_kakao/names_empty.json",
             "chat_demo_v3/eval.json", "chat_demo_v4/select.json", "ksef_clean/clean_stats.json"]
            + [r + "/stats.json" for r in ROOMS])
DROP_KEYS = {"ksef_clean/clean_stats.json": ["top_removed_forms"]}
NEVER = re.compile(r"^(secret\.key|pseudonym_map.*|gold.*\.json|.*\.(html|jsonl|safetensors|kodeid|key))$", re.I)  # 파일 이름 기준
ICLOUD = os.path.join(os.path.expanduser("~"), "iCloudDrive")  # iCloud for Windows 의 기본 폴더
EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
PHONE = re.compile(r"(?<![\d.])01[016789][-\s]?\d{3,4}[-\s]?\d{4}(?![\d.])")
HANGUL = re.compile(r"[가-힣]+")


def code_words():
    """저장소 코드에 나오는 한글 낱말 (결과 파일의 라벨은 모두 코드에서 나온다)."""
    words = set()
    for pat in ("*.py", "tools/*.py", "pipeline/*.py"):
        for p in glob.glob(os.path.join(ROOT, pat)):
            words.update(HANGUL.findall(open(p, encoding="utf-8", errors="ignore").read()))
    return words


def known(w, words):
    # 라벨 뒤에 조사가 붙은 경우도 허용 (예: '인명' + '은')
    return w in words or any(w.startswith(k) and len(w) - len(k) <= 1 for k in words if len(k) >= 2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=r"C:\ksef_data")
    ap.add_argument("--dest", default=os.path.join(ICLOUD, "KSEF_2027_결과", "PC_결과"))
    a = ap.parse_args()
    dest = os.path.expanduser(os.path.expandvars(a.dest))
    top = ICLOUD if dest.startswith(ICLOUD) else os.path.dirname(dest.rstrip("\\/"))
    if not os.path.isdir(top):
        raise SystemExit(f"백업 폴더의 상위 폴더가 없습니다: {top}\n"
                         "iCloud for Windows 를 설치하고 iCloud Drive 를 켠 뒤 다시 실행하거나, --dest 로 경로를 주세요.")
    words = code_words()
    files = []
    for pat in PATTERNS:
        files += sorted(glob.glob(os.path.join(a.src, pat)))
    ok, skip, total = 0, 0, 0
    for p in files:
        rel = os.path.relpath(p, a.src).replace("\\", "/")
        if NEVER.match(os.path.basename(rel)):
            print(f"  [제외] {rel}: 복사하지 않는 종류")
            skip += 1
            continue
        text = open(p, encoding="utf-8").read()
        if rel in DROP_KEYS:
            d = json.loads(text)
            for k in DROP_KEYS[rel]:
                d.pop(k, None)
            text = json.dumps(d, ensure_ascii=False, indent=1)
        n_mail, n_phone = len(EMAIL.findall(text)), len(PHONE.findall(text))
        unknown = {w for w in HANGUL.findall(text) if not known(w, words)}
        if n_mail or n_phone or unknown:
            print(f"  [제외] {rel}: 이메일 {n_mail}, 전화번호 {n_phone}, 코드에 없는 한글 낱말 {len(unknown)}")
            skip += 1
            continue
        q = os.path.join(dest, rel.replace("/", os.sep))
        os.makedirs(os.path.dirname(q), exist_ok=True)
        with open(q, "w", encoding="utf-8") as f:
            f.write(text)
        total += len(text.encode("utf-8"))
        ok += 1
        print(f"  [복사] {rel} ({os.path.getsize(q):,} B)" + ("  * 지운 표기 목록을 빼고 복사" if rel in DROP_KEYS else ""))
    with open(os.path.join(dest, "읽어보기.txt"), "w", encoding="utf-8") as f:
        f.write("PC(C:\\ksef_data)의 결과 중 숫자와 라벨만 들어 있는 파일의 복사본.\n"
                "모델, 말뭉치와 그 파생 파일, 연구 대화방 원문·정답·가명 키·가명 표, AI Hub·공개 대화 자료는 넣지 않았다.\n"
                "ksef_clean/clean_stats.json 은 대화에서 지운 표기 목록(top_removed_forms)을 뺐다.\n")
    print(f"\n복사 {ok}개 ({total / 1024:.1f} KB), 제외 {skip}개 -> {dest}")
    print("원본은 그대로 두었습니다 (지우거나 바꾼 파일 없음).")


if __name__ == "__main__":
    main()
