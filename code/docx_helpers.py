"""Helpers to write JISTEM-formatted Word documents (Times New Roman 12, double spacing, 2.5 cm margins)."""
from docx import Document
from docx.shared import Pt, Cm, Inches, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_LINE_SPACING
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml.ns import qn
from docx.oxml import OxmlElement
import re

def new_doc(double=True):
    d = Document()
    for s in d.sections:
        s.top_margin = s.bottom_margin = s.left_margin = s.right_margin = Cm(2.5)
    st = d.styles["Normal"]; st.font.name = "Times New Roman"; st.font.size = Pt(12)
    st.element.rPr.rFonts.set(qn("w:eastAsia"), "Times New Roman")
    pf = st.paragraph_format; pf.line_spacing = 2.0 if double else 1.0; pf.space_after = Pt(0); pf.space_before = Pt(0)
    for h in ["Heading 1", "Heading 2", "Heading 3"]:
        hs = d.styles[h]; hs.font.name = "Times New Roman"; hs.font.color.rgb = RGBColor(0, 0, 0); hs.font.bold = True
        hs.font.size = Pt(12); hs.element.rPr.rFonts.set(qn("w:eastAsia"), "Times New Roman")
        hs.paragraph_format.line_spacing = 2.0 if double else 1.0; hs.paragraph_format.space_before = Pt(6); hs.paragraph_format.space_after = Pt(0)
        hs.paragraph_format.keep_with_next = True
        rf = hs.element.rPr.rFonts
        for a in ["w:asciiTheme", "w:hAnsiTheme", "w:eastAsiaTheme", "w:cstheme"]:
            if rf.get(qn(a)) is not None: del rf.attrib[qn(a)]
        rf.set(qn("w:ascii"), "Times New Roman"); rf.set(qn("w:hAnsi"), "Times New Roman"); rf.set(qn("w:cs"), "Times New Roman")
    d.styles["Heading 3"].font.italic = True
    add_page_numbers(d)
    return d

def add_page_numbers(d):
    p = d.sections[0].footer.paragraphs[0]; p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run(); f1 = OxmlElement("w:fldChar"); f1.set(qn("w:fldCharType"), "begin")
    it = OxmlElement("w:instrText"); it.set(qn("xml:space"), "preserve"); it.text = "PAGE"
    f2 = OxmlElement("w:fldChar"); f2.set(qn("w:fldCharType"), "end")
    r._r.append(f1); r._r.append(it); r._r.append(f2)

def rich(p, text, size=None):
    """Add text with *italic* and **bold** markup."""
    for part in re.split(r"(\*\*[^*]+\*\*|\*[^*]+\*)", text):
        if not part: continue
        if part.startswith("**"): r = p.add_run(part[2:-2]); r.bold = True
        elif part.startswith("*"): r = p.add_run(part[1:-1]); r.italic = True
        else: r = p.add_run(part)
        if size: r.font.size = Pt(size)
    return p

def para(d, text, indent=True, align=WD_ALIGN_PARAGRAPH.JUSTIFY, size=None, spacing=None):
    p = d.add_paragraph(); p.alignment = align
    if indent: p.paragraph_format.first_line_indent = Cm(1.25)
    if spacing: p.paragraph_format.line_spacing = spacing
    return rich(p, text, size)

def heading(d, text, level=1): return d.add_heading(text, level=level)

def equation(d, text, num):
    t = d.add_table(rows=1, cols=2); t.alignment = WD_TABLE_ALIGNMENT.CENTER
    c0, c1 = t.rows[0].cells; c0.width = Cm(14); c1.width = Cm(2)
    p = c0.paragraphs[0]; p.alignment = WD_ALIGN_PARAGRAPH.CENTER; r = p.add_run(text); r.italic = True
    p2 = c1.paragraphs[0]; p2.alignment = WD_ALIGN_PARAGRAPH.RIGHT; p2.add_run(f"({num})")

def table(d, title, header, rows, note=None, widths=None, size=9):
    cap = d.add_paragraph(); cap.paragraph_format.keep_with_next = True; cap.paragraph_format.line_spacing = 1.0
    cap.paragraph_format.space_before = Pt(6)
    rich(cap, title, 11)
    t = d.add_table(rows=1, cols=len(header)); t.style = "Table Grid"; t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for i, h in enumerate(header):
        c = t.rows[0].cells[i]; c.text = ""; r = c.paragraphs[0].add_run(h); r.bold = True; r.font.size = Pt(size)
        shade(c, "D9E2F3")
    for row in rows:
        cells = t.add_row().cells
        for i, v in enumerate(row):
            cells[i].text = ""; rich(cells[i].paragraphs[0], str(v), size)
    for row in t.rows:
        trPr = row._tr.get_or_add_trPr(); cs = OxmlElement("w:cantSplit"); trPr.append(cs)
        for c in row.cells:
            for p in c.paragraphs: p.paragraph_format.line_spacing = 1.0; p.paragraph_format.keep_with_next = True
    if widths:
        for row in t.rows:
            for i, w in enumerate(widths): row.cells[i].width = Cm(w)
    if note:
        n = d.add_paragraph(); n.paragraph_format.line_spacing = 1.0; n.paragraph_format.space_after = Pt(8); rich(n, note, 9)
    return t

def shade(cell, hexcolor):
    tcPr = cell._tc.get_or_add_tcPr(); s = OxmlElement("w:shd"); s.set(qn("w:val"), "clear"); s.set(qn("w:color"), "auto"); s.set(qn("w:fill"), hexcolor); tcPr.append(s)

def figure(d, path, caption, source="Source: research data (2026).", width=6.0):
    p = d.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER; p.paragraph_format.keep_with_next = True; p.paragraph_format.line_spacing = 1.0
    rich(p, caption, 11)
    p2 = d.add_paragraph(); p2.alignment = WD_ALIGN_PARAGRAPH.CENTER; p2.paragraph_format.keep_with_next = True; p2.paragraph_format.line_spacing = 1.0
    p2.add_run().add_picture(path, width=Inches(width))
    s = d.add_paragraph(); s.alignment = WD_ALIGN_PARAGRAPH.CENTER; s.paragraph_format.line_spacing = 1.0; s.paragraph_format.space_after = Pt(8)
    rich(s, source, 9)

def reference(d, text):
    p = d.add_paragraph(); p.paragraph_format.left_indent = Cm(1.25); p.paragraph_format.first_line_indent = Cm(-1.25)
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    m = re.search(r"(https?://\S+)$", text)
    if m:
        rich(p, text[:m.start()]); add_hyperlink(p, m.group(1))
    else: rich(p, text)

def add_hyperlink(p, url):
    part = p.part; r_id = part.relate_to(url, "http://schemas.openxmlformats.org/officeDocument/2006/relationships/hyperlink", is_external=True)
    h = OxmlElement("w:hyperlink"); h.set(qn("r:id"), r_id)
    r = OxmlElement("w:r"); rPr = OxmlElement("w:rPr")
    c = OxmlElement("w:color"); c.set(qn("w:val"), "0563C1"); rPr.append(c)
    u = OxmlElement("w:u"); u.set(qn("w:val"), "single"); rPr.append(u)
    r.append(rPr); t = OxmlElement("w:t"); t.text = url; r.append(t); h.append(r); p._p.append(h)
