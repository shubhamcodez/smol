from pathlib import Path
from pypdf import PdfReader

# fix checklist curly quotes
p = Path(r"E:\smol\research\neurips_checklist_body.tex")
t = p.read_text(encoding="utf-8")
t = (
    t.replace("\u201c", "``")
    .replace("\u201d", "''")
    .replace("\u2014", "---")
    .replace("\u2019", "'")
)
p.write_text(t, encoding="utf-8")

r = PdfReader(r"E:\smol\research\main.pdf")
print("pages", len(r.pages))
for i, page in enumerate(r.pages[:12]):
    text = page.extract_text() or ""
    head = " ".join(text.split()[:18])
    print(f"p{i+1}: {head}")
for i, page in enumerate(r.pages):
    text = page.extract_text() or ""
    if "Conclusions" in text and "Large keep gains transfer" in text:
        print("Conclusions on page", i + 1)
    if "References" in text[:80]:
        print("References-ish page", i + 1)
    if "NeurIPS Paper Checklist" in text[:120]:
        print("Checklist page", i + 1)
    if "Additional Exp" in text[:120]:
        print("Extra tables page", i + 1)
