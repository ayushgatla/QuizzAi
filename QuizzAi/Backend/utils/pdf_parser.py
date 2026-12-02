try:
    import pymupdf
except ImportError:
    import fitz as pymupdf


def extract_text(filepath: str) -> str:
    doc = pymupdf.open(filepath)
    text_parts = []
    for page in doc:
        page_text = page.get_text()
        if page_text:
            text_parts.append(page_text)
    doc.close()
    return "\n".join(text_parts)
