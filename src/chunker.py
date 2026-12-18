
from pathlib import Path
import re

def clean_markdown(text: str) -> str:

    text = text.replace("<!-- image -->", "")

    text = re.sub(r"\n{3,}", "\n\n", text)

    return text.strip()

def chunk_text(
    text: str, 
    chunk_size: int = 800, overlap: int = 150
) -> list[str]:

    if chunk_size <=0 or overlap < 0 or overlap >= chunk_size:
        raise ValueError("Invalid chunk_size or overlap value!")
    
    chunks = []
    step = chunk_size - overlap
    start = 0
    while start < len(text):
        chunk = text[start : start + chunk_size]
        if chunk.strip():
            chunks.append(chunk.strip())
        if start + chunk_size >= len(text): 
            break
        start += step

    return chunks

def split_by_heading(text: str) -> list[tuple[str,str]]:

    lines = text.splitlines()
    sections = []
    current_title = "preamble"
    current_lines =  []
    for line in lines:
        if line.startswith("#"):
            body = "\n".join(current_lines).strip()
            if body:
                sections.append((current_title, body))
            current_title = line.lstrip("# ").strip()
            current_lines = []
        else:
            current_lines.append(line.strip())
    
    body = "\n".join(current_lines).strip()
    if body:
        sections.append((current_title, body))

    return sections

def build_chunks(
    text: str, source: str,
    chunk_size: int = 800, overlap: int = 150
) -> list[dict]:

    sections = split_by_heading(text)
    records = []
    for section_title , section_body in sections:
        chunks = chunk_text(section_body, chunk_size, overlap)
        for chunk in chunks:
            one_chunk = {
                "text": chunk,
                "chunk_id": len(records),
                "section": section_title,
                "source": source,
            }
            records.append(one_chunk)

    return records



if __name__ == "__main__":

    file_path = Path(__file__).parent.parent /"data"/"rbi_preview.md"

    raw_text = file_path.read_text(encoding="utf-8")

    text = clean_markdown(raw_text)

    # chunks = chunk_text(text)

    # print(len(chunks))
    # print(chunks[0])
    # print(chunks[1])
    # print(chunks[-1])

    records = build_chunks(text, source="RBI-2026-27-327.pdf", chunk_size=800, overlap=150)

    print(len(records))
    print(records[-1]["section"])

