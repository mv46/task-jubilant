# agents.py
import app_faiss
from langchain.prompts import PromptTemplate
from langchain_groq import ChatGroq

# Shared LLM builder
def build_llm(model="llama-3.3-70b-versatile", api_key=None, temperature=0.0):
    groq_key = api_key or None
    return ChatGroq(temperature=temperature, groq_api_key=groq_key, model=model)

# ---------------------------
# Document Loader Agent
# ---------------------------
def document_loader_agent(dataset_dir, chunk_size=1000):
    return app_faiss.ingest_folder(dataset_dir)

# ---------------------------
# Q&A Agent (RAG)
# ---------------------------
def qa_agent(query, k=3, model="llama-3.3-70b-versatile", api_key=None):
    results = app_faiss.search(query, k=k, return_results=True)
    context = "\n\n".join([r["text"] for r in results])

    PROMPT_TEMPLATE = """
    You are a medical assistant. Use the retrieved context to answer.
    If information is missing, say so.

    Context:
    {context}

    Question: {question}
    Answer:
    """
    prompt = PromptTemplate(input_variables=["context", "question"], template=PROMPT_TEMPLATE)
    llm = build_llm(model=model, api_key=api_key)
    final_prompt = prompt.format(context=context, question=query)

    response = llm.invoke(final_prompt)
    return {"answer": response.content, "sources": results}

# ---------------------------
# Extraction Agent
# ---------------------------
def extraction_agent(query, k=2):
    """Return exact chunks/snippets (no summarization)."""
    return app_faiss.search(query, k=k, return_results=True)

# ---------------------------
# Summarization Agent
# ---------------------------
def summarization_agent(text, model="llama-3.3-70b-versatile", api_key=None):
    PROMPT_TEMPLATE = "Summarize this medical text in 5-6 sentences:\n\n{text}"
    llm = build_llm(model=model, api_key=api_key)
    prompt = PromptTemplate(input_variables=["text"], template=PROMPT_TEMPLATE)
    response = llm.invoke(prompt.format(text=text))
    return response.content

# ---------------------------
# Report Assembly Agent
# ---------------------------
def report_agent(dataset_dir):
    files = []
    for root, _, filenames in os.walk(dataset_dir):
        for fn in filenames:
            files.append(fn)
    report = f"AI Healthcare Assistant Report\n\nFiles: {files if files else '(none)'}"
    return report
