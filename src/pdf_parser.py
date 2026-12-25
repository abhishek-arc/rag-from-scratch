from pathlib import Path
from docling.document_converter import DocumentConverter

def parse_pdf_to_markdown(
    pdf_path: Path,
    page_range: tuple[int,int] = (1,5)
) -> str:

    converter = DocumentConverter()
    result = converter.convert(pdf_path,page_range= page_range)

    markdown = result.document.export_to_markdown()
    
    return markdown


if __name__ == "__main__":
    
    file_path = Path(__file__).parent.parent/"data"/"raw"/"RBI-2026-27-327.pdf"

    markdown = parse_pdf_to_markdown(file_path, page_range=(1,38))

    output_path = Path(__file__).parent.parent/"data"/"rbi_full.md"

    output_path.write_text(markdown, encoding="utf-8")

    print(f"Saved {len(markdown)} chars")
