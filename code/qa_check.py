"""
Phase 10 – Quality assurance for the manuscript package.
Checks: in-text citations vs reference list, figure/table numbering and mentions, abstract length, keyword count,
page count (via LibreOffice PDF if available), remaining placeholders, and re-verifies key numbers against result files.
Usage (from package root): python code/qa_check.py
"""
import re, json, docx, subprocess, os, glob
D = docx.Document("manuscript/Manuscript_JISTEM_anonymised.docx")
body = "\n".join(p.text for p in D.paragraphs) + "\n" + "\n".join(c.text for t in D.tables for r in t.rows for c in r.cells)
refs_start = body.index("REFERENCES"); main, refs = body[:refs_start], body[refs_start:]
out = []
# 1 citations
cites = set()
for m in re.finditer(r"\(([^()]*\d{4}[^()]*)\)", main):
    for part in m.group(1).split(";"):
        a = re.match(r"\s*(?:e\.g\.,\s*)?(?:[A-Z]\. )?([A-Z][A-Za-z'’\-]+)", part); y = re.search(r"(\d{4})", part)
        if a and y and a.group(1) not in ("Model", "OR", "Figure", "Table", "Kaggle"): cites.add((a.group(1), y.group(1)))
for m in re.finditer(r"([A-Z][A-Za-z'’\-]+)(?: et al\.| and [A-Z][a-z]+)? \((\d{4})\)", main): cites.add((m.group(1), m.group(2)))
missing = [c for c in sorted(cites) if not re.search(re.escape(c[0]) + r".{0,250}?\(" + c[1], refs, re.S)]
out.append(f"In-text citations found: {len(cites)}; missing from reference list: {missing or 'none'}")
ref_entries = [p.text for p in D.paragraphs[[p.text for p in D.paragraphs].index("REFERENCES")+1:]]
uncited = [r.split(",")[0] for r in ref_entries if r and not any(r.startswith(c[0]) for c in cites) and not r.startswith("AI agent adoption")]
out.append(f"References not cited in text: {uncited or 'none'}")
out.append(f"Reference list alphabetical: {ref_entries == sorted(ref_entries, key=lambda s: s.lower())}")
out.append(f"References with DOI/URL: {sum(('http' in r) for r in ref_entries)}/{len(ref_entries)}")
# 2 figures / tables
for kind in ["Figure", "Table"]:
    caps = sorted({int(n) for n in re.findall(kind + r" (\d+)\.", body)}); ment = sorted({int(n) for n in re.findall(kind + r" (\d+)(?!\.)", main)})
    out.append(f"{kind}s captioned: {caps}; mentioned in text: {ment}; uncaptioned mentions: {sorted(set(ment) - set(caps)) or 'none'}; never mentioned: {sorted(set(caps) - set(ment)) or 'none'}")
# 3 abstract & keywords
meta = json.load(open("manuscript/_build_meta.json")); out.append(f"Abstract words: {len(meta['abstract'].split())} (JISTEM: ~100)")
kw = [p.text for p in D.paragraphs if p.text.startswith("Keywords:")][0]; out.append(f"Keywords: {len(kw.split(':',1)[1].strip(' .').split(';'))} (JISTEM: 5)")
# 4 anonymisation
cp = D.core_properties; out.append(f"Document author metadata empty: {cp.author == '' and cp.last_modified_by == ''}")
# 5 placeholders
out.append("Placeholders remaining: " + "; ".join(sorted(set(re.findall(r"\[PLACEHOLDER[^\]]*\]", body)))))
# 6 key numbers cross-check against result files
P5 = json.load(open("outputs/phase5_8/phase5_results.json")); P6 = json.load(open("outputs/phase5_8/phase6_7_results.json"))
checks = {"interaction b": f"{P5['models']['M4_interaction']['coef']['AI_Agent_Usage_ord_c:AI_Skill_Level_ord_c']['b']:.2f}",
          "ridge CV R2": f"{P6['repeated_cv']['Ridge']['R2_mean']:.3f}", "logistic test AUC": f"{P6['classification']['Logistic regression']['test']['ROC_AUC']:.3f}",
          "M4 R2": f"{P5['models']['M4_interaction']['R2']:.3f}", "beginner slope": f"{P5['simple_slopes_M4']['Beginner']['slope']:.2f}",
          "expert slope": f"{P5['simple_slopes_M4']['Expert']['slope']:.2f}", "N complete case": str(P5['N_complete_case'])}
out.append("Key numbers present in manuscript: " + ", ".join(f"{k}={v}:{'OK' if v in body else 'MISSING'}" for k, v in checks.items()))
# 7 figures referenced exist & resolution
from PIL import Image
lowres = [f for f in glob.glob("outputs/**/*.jpg", recursive=True) if Image.open(f).info.get("dpi", (300, 300))[0] < 299]
out.append(f"Figures below 300 dpi: {lowres or 'none'}")
# 8 page count
try:
    subprocess.run(["soffice", "--headless", "--convert-to", "pdf", "--outdir", "/tmp/qa_pdf", "manuscript/Manuscript_JISTEM_anonymised.docx"], capture_output=True, timeout=180)
    from pypdf import PdfReader; out.append(f"Page count (LibreOffice render): {len(PdfReader('/tmp/qa_pdf/Manuscript_JISTEM_anonymised.pdf').pages)} (JISTEM max 30)")
except Exception as e: out.append(f"Page count not checked: {e}")
open("QA_report.txt", "w").write("\n".join(out)); print("\n".join(out))
