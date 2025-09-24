import os
import io
import threading
from flask import Flask, request, jsonify, render_template, send_file, send_from_directory
from flask_cors import CORS
import app_faiss
from langchain.memory import ConversationBufferMemory
from langchain.prompts import PromptTemplate
from langchain_groq import ChatGroq

# -------------------
# Config
# -------------------
K = 3
CHUNK_SIZE = 1000
DEFAULT_MODEL = "llama-3.3-70b-versatile"

MODEL_MAP = {
    "Llama 3.3": "llama-3.3-70b-versatile",
    "Deepseek": "deepseek-r1-distill-llama-70b",
    "Mistral": "mistral-saba-24bt"
}

BASE_DIR = os.getcwd()
DATASET_DIR = os.path.join(BASE_DIR, "backend", "dataset")
os.makedirs(DATASET_DIR, exist_ok=True)

# -------------------
# Flask
# -------------------
app = Flask(__name__, static_folder="static", template_folder="templates")
CORS(app)

# -------------------
# LLM builder
# -------------------
def build_llm(api_key=None, model=None, temperature=0.0):
    groq_key = api_key or os.getenv("GROQ_API_KEY")
    model_name = model or DEFAULT_MODEL
    return ChatGroq(temperature=temperature, groq_api_key=groq_key, model=model_name)

# -------------------
# Prompt + memory
# -------------------
PROMPT_TEMPLATE = """
You are a helpful medical assistant. Use the retrieved context to answer user queries.
If context is insufficient, say you don’t have enough information.

Context:
{context}

Conversation history:
{chat_history}

User: {question}
Assistant:
"""
prompt = PromptTemplate(
    input_variables=["context", "chat_history", "question"],
    template=PROMPT_TEMPLATE,
)

def new_memory():
    return ConversationBufferMemory(memory_key="chat_history", return_messages=True)

# -------------------
# Routes
# -------------------
@app.route("/", methods=["GET"])
def index():
    return render_template("index.html")

# ✅ Upload route (non-blocking ingestion)
def background_ingest():
    if hasattr(app_faiss, "ingest_folder"):
        app_faiss.ingest_folder(DATASET_DIR, append=True)
    else:
        app_faiss.ingest(DATASET_DIR, chunk_size=CHUNK_SIZE)

@app.route("/upload", methods=["POST"])
def upload():
    if "file" not in request.files:
        return jsonify({"error": "No file uploaded"}), 400

    files = request.files.getlist("file")
    if not files or all(f.filename == "" for f in files):
        return jsonify({"error": "No valid files uploaded"}), 400

    saved_files = []
    for file in files:
        if file and file.filename != "":
            save_path = os.path.join(DATASET_DIR, file.filename)
            file.save(save_path)
            saved_files.append(file.filename)

    # start indexing in background thread
    threading.Thread(target=background_ingest).start()

    return jsonify({
        "message": f"✅ {len(saved_files)} file(s) uploaded. Indexing in background...",
        "files": saved_files
    })

# ✅ Chat route
@app.route("/chat", methods=["POST"])
def chat():
    try:
        data = request.get_json()
        message = data.get("message", "")
        if not message:
            return jsonify({"error": "Message is required"}), 400

        model_choice = data.get("model") or DEFAULT_MODEL
        model_id = MODEL_MAP.get(model_choice, model_choice)
        api_key = data.get("api_key") or None

        llm = build_llm(api_key=api_key, model=model_id)

        try:
            results = app_faiss.search(message, k=K, return_results=True)
        except TypeError:
            results = app_faiss.search(message, K)

        # prepare context
        context = "\n\n".join(
            [
                r.get("text") if isinstance(r, dict) and "text" in r else str(r)
                for r in results
            ]
        )

        memory = new_memory()
        chat_history = memory.load_memory_variables({}).get("chat_history", "")

        final_prompt = prompt.format(
            context=context, chat_history=chat_history, question=message
        )

        response = llm.invoke(final_prompt)
        answer = response.content if hasattr(response, "content") else str(response)

        memory.chat_memory.add_user_message(message)
        memory.chat_memory.add_ai_message(answer)

        return jsonify({"answer": answer, "sources": results})

    except Exception as e:
        return jsonify({"error": str(e)}), 500

# ✅ Report route
@app.route("/report", methods=["POST"])
def report():
    lines = []
    lines.append("AI Healthcare Assistant - Report\n")
    lines.append(f"Dataset directory: {DATASET_DIR}\n")
    files = []
    for root, _, filenames in os.walk(DATASET_DIR):
        for fn in filenames:
            rel = os.path.relpath(os.path.join(root, fn), DATASET_DIR)
            files.append(rel)
    lines.append("Files in dataset:\n")
    lines.extend([f"- {f}" for f in files]) if files else lines.append("- (no files found)")

    try:
        if hasattr(app_faiss, "index_info"):
            lines.append("\n\nIndex info:")
            lines.append(str(app_faiss.index_info()))
    except Exception:
        pass

    buf = io.BytesIO("\n".join(lines).encode("utf-8"))
    buf.seek(0)
    return send_file(buf, as_attachment=True, download_name="report.txt", mimetype="text/plain")

@app.route("/static/<path:filename>")
def static_files(filename):
    return send_from_directory(app.static_folder, filename)

# -------------------
# Run
# -------------------
if __name__ == "__main__":
    os.makedirs(DATASET_DIR, exist_ok=True)
    app.run(host="0.0.0.0", port=5000, debug=True)
