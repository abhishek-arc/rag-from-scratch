import os
from dotenv import load_dotenv
from google import genai

load_dotenv()

client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])

response = client.models.embed_content(
    model="gemini-embedding-001",
    contents="Retrieval-Augmented Generation connects LLMs to external knowledge.",
)

vector = response.embeddings[0].values

print(f"Type: {type(vector)} of {type(vector[0])}")
print(f"Vector dimensions: {len(vector)}")
print(f"First 5 values: {vector[:5]}")