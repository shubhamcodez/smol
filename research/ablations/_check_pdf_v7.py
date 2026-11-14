from pypdf import PdfReader

r = PdfReader(r"E:\smol\research\main.pdf")
print("pages", len(r.pages))
for i, page in enumerate(r.pages[:14]):
    text = page.extract_text() or ""
    head = " ".join(text.split()[:22])
    print(f"p{i+1}: {head}")
for i, page in enumerate(r.pages):
    text = page.extract_text() or ""
    if "Conclusions" in text and "Large keep gains transfer" in text:
        print("Conclusions page", i + 1)
    if text.lstrip().startswith("References") or (
        "References" in text[:40] and i < 15
    ):
        print("References page", i + 1, text[:60].replace("\n", " "))
    if "NeurIPS Paper Checklist" in text[:150]:
        print("Checklist page", i + 1)
    if "Additional Exp" in text[:150]:
        print("Appendix extra page", i + 1)
    if "Study 1: wall-clock" in text or "Study~1: wall-clock" in text or "A Study" in text[:80]:
        if "wall-clock" in text:
            print("Study1 appendix page", i + 1)
