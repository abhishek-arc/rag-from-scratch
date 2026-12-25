import json
import os
import numpy as np
from pathlib import Path
from dotenv import load_dotenv
from google import genai

from chunker import build_chunks, clean_markdown
from minimal_rag import embed_texts

if __name__ == "__main__":
    load_dotenv()
    client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
    
    file_path = Path(__file__).parent.parent/"data"/"rbi_full.md"

    text = file_path.read_text(encoding="utf-8")

    text = clean_markdown(text)

    records = build_chunks(text, source="RBI-2026-27-327.pdf", chunk_size=800, overlap=150)

    chunks = []
    for record in records:
        chunk = record["contextual_text"]
        chunks.append(chunk)

    embeddings = embed_texts(client, chunks, task_type="RETRIEVAL_DOCUMENT", batch_size=50)

    index_dir = Path(__file__).parent.parent/"data"/"index"
    index_dir.mkdir(parents= True, exist_ok= True)

    json_text = json.dumps(records, indent= 2, ensure_ascii= False)
    (index_dir/ "records.json").write_text(json_text, encoding="utf-8")

    np.save(index_dir/"embeddings.npy", embeddings)







