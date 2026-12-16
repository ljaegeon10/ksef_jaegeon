#!/bin/bash
# 빌드 -> 검증 -> PDF -> 쪽 수와 쪽마다 채운 정도(아래쪽 빈 공간)
cd "$(dirname "$0")"
S=/root/.claude/skills/synced/9730226b-5d6a-4ca4-9a17-c9b80d0a7a43_f04bf95a-e38b-4132-94d3-8c1f9bce40a7/docx
CONTENT=content_ner OUTNAME=paper_ner.docx python3 build.py 2>&1 | tail -1 | cut -c1-20
python3 $S/scripts/office/validate.py paper_ner.docx 2>&1 | tail -1
zip -d paper_ner.docx '*/' >/dev/null 2>&1
python3 $S/scripts/office/soffice.py --headless --convert-to pdf paper_ner.docx >/dev/null 2>&1
pdfinfo paper_ner.pdf | grep Pages
rm -f view/f-*.png; pdftoppm -r 40 -gray -png paper_ner.pdf view/f
python3 - <<'PY'
from PIL import Image
import glob
for f in sorted(glob.glob("view/f-*.png")):
    im = Image.open(f).convert("L"); w, h = im.size
    px = im.load()
    rows = [y for y in range(int(h*0.08), int(h*0.905)) if any(px[x, y] < 160 for x in range(int(w*0.1), int(w*0.9), 2))]
    last = max(rows) if rows else 0
    # 본문 안의 큰 빈 띠
    gaps, prev = [], None
    for y in rows:
        if prev is not None and y - prev > h*0.06: gaps.append((round(prev/h,2), round(y/h,2)))
        prev = y
    print(f[-6:-4], "끝", round(last/h, 2), "빈 띠", gaps)
PY
