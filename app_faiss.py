import os
import pickle
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer
from pypdf import PdfReader
import docx2txt
import openpyxl
from langchain.text_splitter import RecursiveCharacterTextSplitter

# -------------------------------
# Globals
# -------------------------------
index = None
metadata = []

VECTOR_STORE_PATH = os.path.join("backend", "vector_store")
INDEX_PATH = os.path.join(VECTOR_STORE_PATH, "index.faiss")
META_PATH = os.path.join(VECTOR_STORE_PATH, "meta.pkl")

embedding_model = SentenceTransformer("all-MiniLM-L6-v2")

# Text splitter for chunking large docs
splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)


# -------------------------------
# Load FAISS index + metadata
# -------------------------------
def load_index():
    global index, metadata
    if os.path.exists(INDEX_PATH) and os.path.exists(META_PATH):
        index = faiss.read_index(INDEX_PATH)
        with open(META_PATH, "rb") as f:
            metadata = pickle.load(f)
        print(f"[INFO] Loaded FAISS index with {index.ntotal} vectors.")
    else:
        print("[INFO] No FAISS index found. Please ingest documents first.")


# -------------------------------
# Save FAISS index + metadata
# -------------------------------
def save_index():
    global index, metadata
    if index is not None:
        os.makedirs(VECTOR_STORE_PATH, exist_ok=True)
        faiss.write_index(index, INDEX_PATH)
        with open(META_PATH, "wb") as f:
            pickle.dump(metadata, f)
        print("[INFO] Saved FAISS index and metadata.")


# -------------------------------
# Extract text from files
# -------------------------------
def extract_text_from_file(filepath):
    ext = os.path.splitext(filepath)[1].lower()
    text = ""

    if ext == ".pdf":
        reader = PdfReader(filepath)
        for page in reader.pages:
            text += page.extract_text() or ""
    elif ext == ".docx":
        text = docx2txt.process(filepath)
    elif ext in [".xlsx", ".xlsm"]:
        wb = openpyxl.load_workbook(filepath)
        for sheet in wb.sheetnames:
            ws = wb[sheet]
            for row in ws.iter_rows(values_only=True):
                text += " ".join([str(cell) for cell in row if cell]) + "\n"
    elif ext in [".txt", ".md"]:
        with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
            text = f.read()
    else:
        print(f"[WARN] Unsupported file type: {ext}")

    return text.strip()


# -------------------------------
# Ingest documents from folder
# -------------------------------
def ingest_folder(folder_path: str):
    global index, metadata

    print(f"[INFO] Ingesting documents from {folder_path}")

    # ✅ Reset index and metadata before fresh ingest
    index = None
    metadata = []

    docs = []
    for root, _, files in os.walk(folder_path):
        for file in files:
            filepath = os.path.join(root, file)
            text = extract_text_from_file(filepath)
            if text:
                # Split into smaller chunks
                chunks = splitter.split_text(text)
                for chunk in chunks:
                    docs.append({"text": chunk, "source": filepath})

    if not docs:
        print("[WARN] No valid documents found.")
        return

    # Create embeddings
    texts = [d["text"] for d in docs]
    vectors = embedding_model.encode(texts, convert_to_numpy=True)

    # ✅ Always create a fresh FAISS index
    dim = vectors.shape[1]
    index = faiss.IndexFlatL2(dim)
    print(f"[INFO] Created new FAISS index (dim={dim})")

    # Add to index
    index.add(np.array(vectors).astype("float32"))
    metadata.extend(docs)

    # Save
    save_index()
    print(f"[INFO] Ingested {len(docs)} chunks from {len(files)} files.")


# -------------------------------
# Search FAISS
# -------------------------------
def search(query: str, k: int = 3, return_results: bool = True):
    global index, metadata

    if index is None:
        load_index()

    if index is None:
        return [{"text": "No index found. Please ingest documents first."}]

    # Encode query
    q_vector = embedding_model.encode([query], convert_to_numpy=True).astype("float32")

    # Search
    distances, indices = index.search(q_vector, k)

    results = []
    for idx in indices[0]:
        if idx < len(metadata):
            results.append({
                "text": metadata[idx].get("text", "")[:1000],  # limit to 1000 chars
                "source": metadata[idx].get("source", "unknown")
            })

    if return_results:
        return results
    else:
        return [r["text"] for r in results]


# -------------------------------
# Auto-load index at startup
# -------------------------------
load_index()
