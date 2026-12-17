#!/usr/bin/env python3
"""연구 대화방 원본의 이메일·전화번호가 대화에 원래 있던 값인지, 합성해 넣은 값인지 가리는 단서 (숫자만 출력).

  python tools/pii_origin.py C:\\ksef_data\\ksef [카카오톡 내보내기 파일 또는 폴더 ...] [--mine 내연락처.txt]
  --mine: 연구자가 직접 넣은 연락처를 한 줄에 하나씩 적은 PC 안의 파일. 값은 출력하지 않고 겹치는 개수만 센다.
"""
# 숫자만 출력한다. 값(이메일·전화번호)과 대화 내용은 출력하지 않는다.
import glob, json, os, re, sys
EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
PHONE_RE = re.compile(r"(?<!\d)01[016789][-. ]?\d{3,4}[-. ]?\d{4}(?!\d)")
SYN_EMAIL = re.compile(r"^(kim|lee|park|choi|jung|han|song|yoon|sky|moon)\d{2,5}@(naver\.com|gmail\.com|daum\.net)$")
SYN_PHONE = re.compile(r"^010-\d{4}-\d{4}$")
args = sys.argv[1:]
mine_path = None
if "--mine" in args:
    k = args.index("--mine"); mine_path = args[k + 1]; del args[k:k + 2]
src = args[0] if args else r"C:\ksef_data\ksef"
d = [p for p in glob.glob(os.path.join(src, "*")) if os.path.basename(p).endswith("오리지널") or "오리지널" in os.path.basename(p)]
lines = []
for p in d:
    for f in ("train.jsonl", "test.jsonl"):
        fp = os.path.join(p, f)
        if os.path.exists(fp):
            lines += [json.loads(l)["text"] for l in open(fp, encoding="utf-8") if l.strip()]
emails = [m.group() for t in lines for m in EMAIL_RE.finditer(t)]
phones = [m.group() for t in lines for m in PHONE_RE.finditer(t)]
print(f"[1] 오리지널 줄 {len(lines)}, 이메일 {len(emails)} (서로 다른 값 {len(set(emails))}), 전화 {len(phones)} (서로 다른 값 {len(set(phones))})")
print(f"[2] 이메일 중 합성 생성기 꼴(kim·lee 등 10개 단어 + 숫자 2~5자리 @ naver/gmail/daum)과 똑같은 것: {sum(bool(SYN_EMAIL.match(e)) for e in emails)}")
dom = {}
for e in emails:
    k = e.split("@")[1].lower(); dom[k] = dom.get(k, 0) + 1
print(f"[3] 이메일 도메인 종류 수 {len(dom)}, 가장 많은 3개의 개수 {sorted(dom.values(), reverse=True)[:3]} (도메인 이름은 출력하지 않음)")
print(f"[4] 전화 중 '010-0000-0000' 꼴(하이픈 두 개): {sum(bool(SYN_PHONE.match(p)) for p in phones)}, 하이픈 없는 꼴: {sum(p.isdigit() for p in phones)}")
one = sum(1 for t in lines if EMAIL_RE.search(t) or PHONE_RE.search(t))
only = sum(1 for t in lines if (EMAIL_RE.search(t) or PHONE_RE.search(t)) and len(t) < 60)
print(f"[5] 이메일·전화가 든 줄 {one}개, 그중 60자 미만 {only}개")
# 원본 카카오톡 내보내기 파일이 있으면, 그 안에 같은 값이 몇 개 있는지만 센다
raw = args[1:]
for rp in raw:
    files = [rp] if os.path.isfile(rp) else [f for f in glob.glob(os.path.join(rp, "**", "*"), recursive=True) if f.lower().endswith((".txt", ".csv"))]
    text = ""
    for f in files:
        try: text += open(f, encoding="utf-8", errors="ignore").read()
        except OSError: pass
    print(f"[6] 내보내기 {rp}: 파일 {len(files)}개, 오리지널의 서로 다른 이메일 {len(set(emails))}개 중 그 안에 있는 것 {sum(e in text for e in set(emails))}개, "
          f"서로 다른 전화 {len(set(phones))}개 중 {sum(p in text for p in set(phones))}개")
def norm(v):
    return v.strip().lower() if "@" in v else re.sub(r"\D", "", v)
if mine_path:
    mine = {norm(l) for l in open(mine_path, encoding="utf-8", errors="ignore") if l.strip()}
    de, dp = {norm(e) for e in emails}, {norm(p) for p in phones}
    print(f"[7] 직접 넣은 목록 {len(mine)}개 중 오리지널에 있는 것: 이메일 {len(mine & de)}, 전화 {len(mine & dp)}"
          f" / 오리지널의 서로 다른 값 중 목록에 없는 것: 이메일 {len(de - mine)}, 전화 {len(dp - mine)}")
    for rp in raw:
        files = [rp] if os.path.isfile(rp) else [f for f in glob.glob(os.path.join(rp, "**", "*"), recursive=True) if f.lower().endswith((".txt", ".csv"))]
        text = ""
        for f in files:
            try: text += open(f, encoding="utf-8", errors="ignore").read()
            except OSError: pass
        rest_e, rest_p = sorted(set(emails) - {e for e in emails if norm(e) in mine}), sorted(set(phones) - {p for p in phones if norm(p) in mine})
        print(f"[8] 목록에 없는 값 중 내보내기 원본에 있는 것: 이메일 {sum(e in text for e in rest_e)}/{len(rest_e)}, 전화 {sum(p in text for p in rest_p)}/{len(rest_p)}")

# [9] 삽입 발화의 형태: 값만 있는 줄인지, 문장 틀이 있는지 (값은 [EMAIL]/[PHONE] 으로 가린 틀만 센다)
cl = [t for t in lines if EMAIL_RE.search(t) or PHONE_RE.search(t)]
masked = [PHONE_RE.sub("[PHONE]", EMAIL_RE.sub("[EMAIL]", t)).strip() for t in cl]
only_val = sum(1 for m in masked if m in ("[EMAIL]", "[PHONE]"))
from collections import Counter as _C
tc = _C(masked)
print(f"[9] 연락처가 든 줄 {len(cl)}개 중 값만 있는 줄 {only_val}개, 문장 틀 종류 {len(tc)}개, 값 밖의 글자 수 평균 {sum(len(m) - 7 for m in masked) / max(1, len(masked)):.1f}")
print("[10] 가장 많은 문장 틀 5개 (값은 가림. 사람 이름이 보이면 붙이지 말 것):")
for t, c in tc.most_common(5):
    print(f"     {c:>4}회  {t}")
