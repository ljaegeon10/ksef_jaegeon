# -*- coding: utf-8 -*-
"""KSEF 논문 양식(docx)에 content.py 내용을 채워 paper.docx 를 만든다."""
import os, re, shutil, struct, sys, zipfile
from xml.sax.saxutils import escape

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import importlib
C = importlib.import_module(os.environ.get("CONTENT", "content"))

TPL = os.path.join(HERE, "..", "tpl", "template.docx")
WORK = os.path.join(HERE, "build_" + os.environ.get("CONTENT", "content"))
OUT = os.path.join(HERE, os.environ.get("OUTNAME", "paper.docx"))

shutil.rmtree(WORK, ignore_errors=True)
zipfile.ZipFile(TPL).extractall(WORK)
doc_path = os.path.join(WORK, "word", "document.xml")
# 양식의 쪽번호 표시('- 1 -')를 필드 갱신 뒤에도 유지: 대시를 필드 밖으로 뺀다
_fp = os.path.join(WORK, "word", "footer1.xml")
if os.path.exists(_fp):
    _f = open(_fp, encoding="utf-8").read()
    _res = ('<w:r w:rsidR="006E6FF1" w:rsidRPr="006E6FF1"><w:rPr><w:noProof/><w:lang w:val="ko-KR"/></w:rPr><w:t>-</w:t></w:r>'
            '<w:r w:rsidR="006E6FF1"><w:rPr><w:noProof/></w:rPr><w:t xml:space="preserve"> 1 -</w:t></w:r>')
    if _res in _f:
        _f = _f.replace(_res, '<w:r><w:rPr><w:noProof/></w:rPr><w:t>1</w:t></w:r>')
        _f = _f.replace('<w:r><w:fldChar w:fldCharType="begin"/></w:r>',
                        '<w:r><w:t xml:space="preserve">- </w:t></w:r><w:r><w:fldChar w:fldCharType="begin"/></w:r>', 1)
        _f = _f.replace('<w:r><w:fldChar w:fldCharType="end"/></w:r>',
                        '<w:r><w:fldChar w:fldCharType="end"/></w:r><w:r><w:t xml:space="preserve"> -</w:t></w:r>', 1)
        open(_fp, "w", encoding="utf-8").write(_f)

x = open(doc_path, encoding="utf-8").read()

SERIF = "바탕"
SANS = "돋움"


def rpr(sz=20, bold=False, italic=False, sup=False, font=SERIF, hl=None, color="000000", sub=False):
    ea = SERIF if font == "Cambria Math" else font  # 수식 속 한글은 바탕으로
    f = f'<w:rFonts w:ascii="{font}" w:eastAsia="{ea}" w:hAnsi="{font}" w:cs="Times New Roman"' + (' w:hint="eastAsia"/>' if ea == font else '/>')
    return ("<w:rPr>" + f + ("<w:b/><w:bCs/>" if bold else "") + ("<w:i/><w:iCs/>" if italic else "")
            + f'<w:color w:val="{color}"/><w:kern w:val="0"/><w:sz w:val="{sz}"/><w:szCs w:val="{sz}"/>'
            + (f'<w:highlight w:val="{hl}"/>' if hl else "")
            + ('<w:vertAlign w:val="superscript"/>' if sup else "")
            + ('<w:vertAlign w:val="subscript"/>' if sub else "") + "</w:rPr>")


def runs(text, sz=20, bold=False, font=SERIF):
    """**굵게**, *기울임*, ^위첨자^, [[형광]] 을 처리해 w:r 들을 만든다."""
    out = []
    for tok in re.split(r"(\*\*.+?\*\*|\[\[.+?\]\]|\^.+?\^|_\{.+?\}|(?<!\*)\*[^*]+?\*(?!\*))", text):
        if not tok:
            continue
        b, it, sp, hl, t, sb = bold, False, False, None, tok, False
        if tok.startswith("**"):
            b, t = True, tok[2:-2]
        elif tok.startswith("[["):
            hl, t = None, tok[2:-2]
        elif tok.startswith("_{") and tok.endswith("}"):
            sb, t = True, tok[2:-1]
        elif tok.startswith("^"):
            sp, t = True, tok[1:-1]
        elif tok.startswith("*") and tok.endswith("*") and len(tok) > 2:
            it, t = True, tok[1:-1]
        r = rpr(sz, b, it, sp, font, hl, sub=sb)
        for seg in re.split(r"([\u00C0-\u00D6\u00D8-\u00F6\u00F8-\u024F\u2212]+)", t):
            if not seg:
                continue
            rr = r
            if font in (SERIF, SANS) and re.match(r"[\u00C0-\u024F\u2212]", seg):
                # 대체 글꼴(나눔명조·나눔고딕)에 악센트 라틴 글자와 빼기 기호(−)가 없어 다른 글꼴(Unifont 등)이 섞이므로
                # 이 글자만 같은 계열의 Times New Roman(명조) / Arial(돋움)로 찍는다
                alt = "Times New Roman" if font == SERIF else "Arial"
                rr = (r.replace(f'w:ascii="{font}"', f'w:ascii="{alt}"')
                       .replace(f'w:hAnsi="{font}"', f'w:hAnsi="{alt}"').replace(f'w:eastAsia="{font}"', f'w:eastAsia="{alt}"')
                       .replace(' w:hint="eastAsia"', ''))
            out.append(f'<w:r>{rr}<w:t xml:space="preserve">{escape(seg)}</w:t></w:r>')
    return "".join(out)


def para(inner, jc="both", before=0, after=0, line=300, first=0, hanging=0, left=0, keep=False, ppr_extra="", keeplines=False):
    ind = ""
    if first or hanging or left:
        ind = f'<w:ind w:left="{left}"' + (f' w:firstLine="{first}"' if first else "") + (f' w:hanging="{hanging}"' if hanging else "") + "/>"
    return (f'<w:p><w:pPr>{"<w:keepNext/>" if keep else ""}{"<w:keepLines/>" if keeplines else ""}<w:wordWrap w:val="0"/><w:spacing w:before="{before}" w:after="{after}" '
            f'w:line="{line}" w:lineRule="auto"/>{ind}<w:jc w:val="{jc}"/>{ppr_extra}</w:pPr>{inner}</w:p>')


# ---------- 1. 표지 표(제목·저자·요약) 채우기 ----------
head_end = x.index("</w:tbl>") + len("</w:tbl>")
head = x[x.index("<w:body>") + 8:head_end]
paras = list(re.finditer(r"<w:p[ >].*?</w:p>", head, re.S))


def keep_ppr(p, new_runs):
    m = re.search(r"<w:pPr>.*?</w:pPr>", p, re.S)
    ppr = m.group() if m else ""
    ppr = re.sub(r"<w:snapToGrid[^>]*/>", "", ppr)
    return re.sub(r"<w:p([ >])", r"<w:p\1", p[:p.index(">") + 1]) + ppr + new_runs + "</w:p>"


T14 = dict(sz=28, bold=True, font=SERIF)
D10 = dict(sz=20, font=SANS)
repl = {
    0: "<w:r><w:br/></w:r>".join(runs(t, **T14) for t in C.TITLE_KO.split("\n")),
    2: runs(C.AUTH_KO, **D10),
    3: runs(C.AFF_KO, bold=True, **D10),  # 양식의 예시처럼 국문 소속은 굵게
    5: runs(C.TITLE_EN, **T14),
    7: runs(C.AUTH_EN, **D10),
    8: runs(C.AFF_EN, **D10),
    12: runs("**요 약** " + C.ABSTRACT_KO, sz=18),
    15: runs("**Abstract** " + C.ABSTRACT_EN, sz=18),
    18: runs("**Key Words :** " + C.KEYWORDS, sz=18),
}
drop = {1, 4, 6, 9, 10, 13, 16}
texts = ["".join(re.findall(r"<w:t[^>]*>([^<]*)</w:t>", m.group())) for m in paras]
assert texts[0].startswith("KSEF") and texts[12].startswith("요 약") and texts[18].startswith("Key"), texts
new_head, pos = [], 0
for i, m in enumerate(paras):
    new_head.append(head[pos:m.start()])
    if i in repl:
        new_head.append(keep_ppr(m.group(), repl[i]))
    elif i not in drop:
        new_head.append(m.group())
    pos = m.end()
new_head.append(head[pos:])
new_head = "".join(new_head)
# 요약·Abstract 는 양쪽 정렬
new_head = new_head.replace('<w:textAlignment w:val="baseline"/><w:rPr><w:rFonts w:ascii="명조"',
                            '<w:jc w:val="both"/><w:textAlignment w:val="baseline"/><w:rPr><w:rFonts w:ascii="명조"')
new_head = new_head.replace('<w:textAlignment w:val="baseline"/><w:rPr><w:rFonts w:ascii="Asia신명조"',
                            '<w:jc w:val="both"/><w:textAlignment w:val="baseline"/><w:rPr><w:rFonts w:ascii="Asia신명조"')

# ---------- 2. 본문 ----------
body = []
fig_no = tab_no = 0
rels = []
TEXT_W = 9638


def png_size(path):
    with open(path, "rb") as f:
        d = f.read(24)
    return struct.unpack(">II", d[16:24])


def border(sz):
    return f'w:val="single" w:sz="{sz}" w:space="0" w:color="000000"'


def table(spec):
    widths, rows, align = spec["widths"], spec["rows"], spec["align"]
    tw = sum(widths)
    out = [f'<w:tbl><w:tblPr><w:tblW w:w="{tw}" w:type="dxa"/><w:jc w:val="center"/>'
           f'<w:tblBorders><w:top {border(12)}/><w:bottom {border(12)}/></w:tblBorders>'
           '<w:tblLayout w:type="fixed"/><w:tblCellMar><w:top w:w="40" w:type="dxa"/><w:left w:w="80" w:type="dxa"/>'
           '<w:bottom w:w="40" w:type="dxa"/><w:right w:w="80" w:type="dxa"/></w:tblCellMar></w:tblPr><w:tblGrid>'
           + "".join(f'<w:gridCol w:w="{w}"/>' for w in widths) + "</w:tblGrid>"]
    for ri, row in enumerate(rows):
        out.append("<w:tr>" + ('<w:trPr><w:tblHeader/><w:cantSplit/></w:trPr>' if ri == 0 else '<w:trPr><w:cantSplit/></w:trPr>'))
        for ci, cell in enumerate(row):
            b = f'<w:tcBorders><w:bottom {border(6)}/></w:tcBorders>' if ri == 0 else ""
            shade = ""
            jc = "center" if ri == 0 else {"c": "center", "l": "left"}[align[ci]]
            out.append(f'<w:tc><w:tcPr><w:tcW w:w="{widths[ci]}" w:type="dxa"/>{b}{shade}<w:vAlign w:val="center"/></w:tcPr>'
                       + para(runs(cell, sz=17, bold=(ri == 0), font=SANS), jc=jc, line=240, keep=(spec.get("keep", True) and (ri < len(rows) - 1 or bool(spec.get("note"))))) + "</w:tc>")
        out.append("</w:tr>")
    out.append("</w:tbl>")
    return "".join(out)



# ---------- 수식 (Word 수식 개체, OMML) ----------
M_RPR = '<w:rPr><w:rFonts w:ascii="Cambria Math" w:hAnsi="Cambria Math"/><w:sz w:val="21"/><w:szCs w:val="21"/></w:rPr>'


def mrun(t, upright=False, aln=False):
    pr = ""
    if upright or aln:
        pr = "<m:rPr>" + ("<m:aln/>" if aln else "") + ('<m:sty m:val="p"/>' if upright else "") + "</m:rPr>"
    return f'<m:r>{pr}{M_RPR}<m:t xml:space="preserve">{escape(t)}</m:t></m:r>'


def M(n):
    """수식 구조 -> OMML. 문자열은 변수(기울임), ("rm", "exp") 는 곧은 글자."""
    if isinstance(n, str):
        return mrun(n)
    if isinstance(n, list):
        return "".join(M(k) for k in n)
    tag = n[0]
    if tag == "rm":
        return mrun(n[1], upright=True)
    if tag == "aln":  # 줄 맞춤 기준이 되는 등호
        return mrun(n[1], aln=True)
    if tag == "frac":
        return f"<m:f><m:num>{M(n[1])}</m:num><m:den>{M(n[2])}</m:den></m:f>"
    if tag == "sub":
        return f"<m:sSub><m:e>{M(n[1])}</m:e><m:sub>{M(n[2])}</m:sub></m:sSub>"
    if tag == "sup":
        return f"<m:sSup><m:e>{M(n[1])}</m:e><m:sup>{M(n[2])}</m:sup></m:sSup>"
    if tag == "subsup":
        return f"<m:sSubSup><m:e>{M(n[1])}</m:e><m:sub>{M(n[2])}</m:sub><m:sup>{M(n[3])}</m:sup></m:sSubSup>"
    if tag == "sum":
        hide = '<m:supHide m:val="1"/>' if n[2] is None else ""
        return (f'<m:nary><m:naryPr><m:chr m:val="∑"/><m:limLoc m:val="undOvr"/>{hide}</m:naryPr>'
                f'<m:sub>{M(n[1])}</m:sub><m:sup>{M(n[2]) if n[2] is not None else ""}</m:sup><m:e>{M(n[3])}</m:e></m:nary>')
    if tag == "bar":
        return f'<m:acc><m:accPr><m:chr m:val="̅"/></m:accPr><m:e>{M(n[1])}</m:e></m:acc>'
    if tag == "hat":
        return f'<m:acc><m:accPr><m:chr m:val="̂"/></m:accPr><m:e>{M(n[1])}</m:e></m:acc>'
    if tag == "d":  # 괄호: ("d", "(", ")", 내용)
        return f'<m:d><m:dPr><m:begChr m:val="{escape(n[1])}"/><m:endChr m:val="{escape(n[2])}"/></m:dPr><m:e>{M(n[3])}</m:e></m:d>'
    if tag == "rows":  # 여러 줄
        return "<m:eqArr>" + "".join(f"<m:e>{M(r)}</m:e>" for r in n[1]) + "</m:eqArr>"
    if tag == "fn":
        return f'<m:func><m:fName>{mrun(n[1], upright=True)}</m:fName><m:e>{M(n[2])}</m:e></m:func>'
    raise ValueError(tag)


def eq_block(node, no):
    """가운데 수식 + 오른쪽 번호 (테두리 없는 표 한 줄)."""
    ws = [700, TEXT_W - 1400, 700]
    cell = lambda w, inner: f'<w:tc><w:tcPr><w:tcW w:w="{w}" w:type="dxa"/><w:vAlign w:val="center"/></w:tcPr>{inner}</w:tc>'
    eq = ('<w:p><w:pPr><w:spacing w:before="90" w:after="90" w:line="240" w:lineRule="auto"/><w:jc w:val="center"/></w:pPr>'
          f'<m:oMathPara><m:oMathParaPr><m:jc m:val="center"/></m:oMathParaPr><m:oMath>{M(node)}</m:oMath></m:oMathPara></w:p>')
    return (f'<w:tbl><w:tblPr><w:tblW w:w="{TEXT_W}" w:type="dxa"/><w:jc w:val="center"/><w:tblLayout w:type="fixed"/>'
            '<w:tblCellMar><w:left w:w="0" w:type="dxa"/><w:right w:w="0" w:type="dxa"/></w:tblCellMar></w:tblPr><w:tblGrid>'
            + "".join(f'<w:gridCol w:w="{w}"/>' for w in ws) + '</w:tblGrid><w:tr><w:trPr><w:cantSplit/></w:trPr>'
            + cell(ws[0], para("", line=240)) + cell(ws[1], eq) + cell(ws[2], para(runs(f"({no})", sz=20), jc="right", line=240))
            + "</w:tr></w:tbl>")


def curly(t):
    return re.sub(r"'([^'\n]*)'", "\u2018\\1\u2019", t)


for kind, val in C.BODY:
    val = curly(val) if isinstance(val, str) else val
    if isinstance(val, dict):
        val = {k: (curly(v) if isinstance(v, str) else [[curly(c) for c in r] for r in v] if k == "rows" else v) for k, v in val.items()}
    if kind == "h1":
        body.append(para(runs(val, sz=24, bold=True), jc="left", before=250, after=110, keep=True))
    elif kind == "h2":
        body.append(para(runs(val, sz=21, bold=True), jc="left", before=130, after=50, keep=True))
    elif kind == "p":
        body.append(para(runs(val), first=200, after=40))
    elif kind == "eq":
        eq_no = globals().get("eq_no", 0) + 1
        globals()["eq_no"] = eq_no
        if isinstance(val, str):
            body.append(para(runs(val, sz=20, font="Cambria Math") + runs(f"        ({eq_no})", sz=20), jc="center", before=110, after=110, line=300))
        else:
            body.append(eq_block(val, eq_no))
    elif kind == "small":  # 표 아래 긴 목록: 작은 글씨, 쪽을 넘어가도 됨
        body.append(para(runs(val, sz=15, font=SANS), jc="left", before=0, after=100, line=240))
    elif kind == "li":
        body.append(para(runs(val), left=400, hanging=400, after=40))
    elif kind == "table":
        tab_no += 1
        body.append(para(runs(f"**표 {tab_no}.** " + val["cap"], sz=18, font=SANS), jc="center", before=130, after=60, keep=True))
        body.append(table(val))
        if val.get("note"):
            body.append(para(runs(val["note"], sz=16, font=SANS), jc="left", before=40, after=100, line=240, keeplines=True))
        else:
            body.append(para("", after=60, line=240))
    elif kind == "fig":
        fig_no += 1
        rid = f"rIdFig{fig_no}"
        src = os.path.join(HERE, val["file"])
        os.makedirs(os.path.join(WORK, "word", "media"), exist_ok=True)
        shutil.copy(src, os.path.join(WORK, "word", "media", f"fig{fig_no}.png"))
        rels.append(f'<Relationship Id="{rid}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/image" Target="media/fig{fig_no}.png"/>')
        pw, ph = png_size(src)
        cx = int(val["width_in"] * 914400)
        cy = int(cx * ph / pw)
        drawing = (f'<w:r><w:drawing><wp:inline distT="0" distB="0" distL="0" distR="0"><wp:extent cx="{cx}" cy="{cy}"/>'
                   f'<wp:docPr id="{100 + fig_no}" name="그림 {fig_no}"/><wp:cNvGraphicFramePr><a:graphicFrameLocks '
                   'xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" noChangeAspect="1"/></wp:cNvGraphicFramePr>'
                   '<a:graphic xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main"><a:graphicData '
                   'uri="http://schemas.openxmlformats.org/drawingml/2006/picture"><pic:pic '
                   'xmlns:pic="http://schemas.openxmlformats.org/drawingml/2006/picture"><pic:nvPicPr>'
                   f'<pic:cNvPr id="{100 + fig_no}" name="fig{fig_no}.png"/><pic:cNvPicPr/></pic:nvPicPr><pic:blipFill>'
                   f'<a:blip r:embed="{rid}"/><a:stretch><a:fillRect/></a:stretch></pic:blipFill><pic:spPr><a:xfrm>'
                   f'<a:off x="0" y="0"/><a:ext cx="{cx}" cy="{cy}"/></a:xfrm><a:prstGeom prst="rect"><a:avLst/>'
                   '</a:prstGeom></pic:spPr></pic:pic></a:graphicData></a:graphic></wp:inline></w:drawing></w:r>')
        body.append(para(drawing, jc="center", before=120, after=40, line=240, keep=True))
        body.append(para(runs(f"**그림 {fig_no}.** " + val["cap"], sz=18, font=SANS), jc="center", after=120, line=260, keeplines=True))

# 참고문헌 제목이 쪽 끝에 걸리지 않도록 새 쪽에서 시작 (REFS_NEWPAGE=0 이면 끔)
_rh = para(runs("참고문헌", sz=24, bold=True), jc="left", before=300, after=120, keep=True)
if os.environ.get("REFS_NEWPAGE", "1") == "1":
    _rh = _rh.replace("<w:keepNext/>", "<w:keepNext/><w:pageBreakBefore/>", 1)
body.append(_rh)
for i, r in enumerate(C.REFS, 1):
    body.append(para(runs(f"[{i}] " + r, sz=17), left=440, hanging=440, after=40, line=260, jc="left"))

sect = x[x.rindex("<w:sectPr"):x.rindex("</w:body>")]
spacer = para("", after=120)
new_doc = x[:x.index("<w:body>") + 8] + new_head + spacer + "".join(body) + sect + x[x.rindex("</w:body>"):]
open(doc_path, "w", encoding="utf-8").write(new_doc)

# 관계·콘텐츠 형식
rp = os.path.join(WORK, "word", "_rels", "document.xml.rels")
r = open(rp, encoding="utf-8").read()
r = r.replace("</Relationships>", "".join(rels) + "</Relationships>")
open(rp, "w", encoding="utf-8").write(r)
cp = os.path.join(WORK, "[Content_Types].xml")
c = open(cp, encoding="utf-8").read()
if 'Extension="png"' not in c:
    c = c.replace("<Default ", '<Default Extension="png" ContentType="image/png"/><Default ', 1)
open(cp, "w", encoding="utf-8").write(c)
# 문서 속성 제목
pp = os.path.join(WORK, "docProps", "core.xml")
if os.path.exists(pp):
    s = open(pp, encoding="utf-8").read()
    s = re.sub(r"<dc:title>.*?</dc:title>", "<dc:title>오프라인 개인정보 비식별화 도구 개발</dc:title>", s)
    s = re.sub(r"<dc:creator>.*?</dc:creator>", f"<dc:creator>{C.AUTH_KO}</dc:creator>", s)
    s = re.sub(r"<cp:lastModifiedBy>.*?</cp:lastModifiedBy>", f"<cp:lastModifiedBy>{C.AUTH_KO}</cp:lastModifiedBy>", s)
    open(pp, "w", encoding="utf-8").write(s)

if os.path.exists(OUT):
    os.remove(OUT)
with zipfile.ZipFile(OUT, "w", zipfile.ZIP_DEFLATED) as z:
    for root, _, files in os.walk(WORK):
        for f in files:
            full = os.path.join(root, f)
            z.write(full, os.path.relpath(full, WORK))
print("ok", OUT, "tables", tab_no, "figs", fig_no)
