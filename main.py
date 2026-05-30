from fastapi import FastAPI, UploadFile, File, Form
from fastapi.responses import HTMLResponse
import uvicorn
import os
import httpx

from pathlib import Path
from dotenv import load_dotenv

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma

# -----------------------
# Load .env safely
# -----------------------
BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env", override=True)

api_key = os.getenv("OPENROUTER_API_KEY")
print("API KEY LOADED:", api_key)

if not api_key:
    raise ValueError("OPENROUTER_API_KEY missing in .env")

# -----------------------
# FastAPI app
# -----------------------
app = FastAPI()

os.makedirs("uploads", exist_ok=True)
os.makedirs("db", exist_ok=True)

# -----------------------
# Embeddings + Vector DB
# -----------------------
embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
vectordb = None

# -----------------------
# Home page
# -----------------------
@app.get("/", response_class=HTMLResponse)
async def home():
    with open("templates/index.html", "r", encoding="utf-8") as f:
        return f.read()

# -----------------------
# Upload PDF
# -----------------------
@app.post("/upload")
async def upload_pdf(file: UploadFile = File(...)):
    global vectordb

    file_path = f"uploads/{file.filename}"
    with open(file_path, "wb") as f:
        f.write(await file.read())

    loader = PyPDFLoader(file_path)
    documents = loader.load()

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50
    )

    chunks = splitter.split_documents(documents)

    vectordb = Chroma.from_documents(
        chunks,
        embeddings,
        persist_directory="db"
    )

    return {
        "message": "PDF uploaded successfully",
        "chunks": len(chunks)
    }

# -----------------------
# Ask question
# -----------------------
@app.post("/ask")
async def ask_question(question: str = Form(...)):
    global vectordb

    if vectordb is None:
        return {"answer": "Please upload a PDF first"}

    docs = vectordb.similarity_search(question, k=3)

    context = "\n\n".join(
        [f"[Chunk]\n{doc.page_content}" for doc in docs]
    )

    payload = {
        "model": "openrouter/auto",
        "messages": [
            {
                "role": "system",
                "content": "Use context to answer. If not found, say you don't know."
            },
            {
                "role": "user",
                "content": f"Context:\n{context}\n\nQuestion: {question}"
            }
        ]
    }

    async with httpx.AsyncClient() as client:
        response = await client.post(
            "https://openrouter.ai/api/v1/chat/completions",
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json"
            },
            json=payload,
            timeout=30
        )

    data = response.json()
    print("OPENROUTER RESPONSE:", data)

    if "error" in data:
        return {"error": data["error"].get("message")}

    if "choices" not in data:
        return {"error": "No valid response", "raw": data}

    answer = data["choices"][0]["message"]["content"]

    return {"answer": answer}

# -----------------------
# Run (IMPORTANT FIX)
# -----------------------
if __name__ == "__main__":
    # IMPORTANT: avoid reload crash with torch/pydantic
    uvicorn.run("main:app", host="127.0.0.1", port=8000, reload=False)