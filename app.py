import os
from pathlib import Path
from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

# Resolve paths relative to 4_sp_rag_basics
BASE_DIR = Path(__file__).resolve().parent
ENV_PATH = BASE_DIR.parent / ".env"
PDF_PATH = str(BASE_DIR / "telecom_guide.pdf")
CHROMA_DIR = str(BASE_DIR / "chroma_db")

load_dotenv(dotenv_path=ENV_PATH)
os.environ.pop("GEMINI_API_KEY", None)

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_groq import ChatGroq
from langchain_google_genai import ChatGoogleGenerativeAI

# 1. Embeddings
embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

# 2. Persistent ChromaDB (loads from disk if already created)
if Path(CHROMA_DIR).exists() and any(Path(CHROMA_DIR).iterdir()):
    print(f"Loading existing ChromaDB from {CHROMA_DIR}...")
    vector_store = Chroma(
        persist_directory=CHROMA_DIR,
        embedding_function=embeddings,
    )
else:
    print("Building new ChromaDB and persisting to disk...")
    loader = PyPDFLoader(PDF_PATH)
    pages = loader.load()
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=600,
        chunk_overlap=100,
        separators=["\n\n", "\n", ". ", " "],
    )
    chunks = splitter.split_documents(pages)
    vector_store = Chroma.from_documents(
        chunks,
        embeddings,
        persist_directory=CHROMA_DIR,
    )

print(f"Vector store ready. {vector_store._collection.count()} vectors stored.")

# 3. Prompt & LLM with fallback
SYSTEM_PROMPT = """\
You are a helpful telecom assistant.
Answer the question using ONLY the context provided below.
If the context does not contain enough information, say so clearly.

Context:
{context}
"""

prompt = ChatPromptTemplate.from_messages([
    ("system", SYSTEM_PROMPT),
    ("human", "{question}"),
])

primary_llm = ChatGroq(model="qwen/qwen3.8-27b", temperature=0)
backup_llm = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite",
    google_api_key=os.getenv("GOOGLE_API_KEY"),
    temperature=0,
)
llm = primary_llm.with_fallbacks([backup_llm])

def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)

# 4. FastAPI App
app = FastAPI()

class QueryRequest(BaseModel):
    question: str
    k: int = 4

@app.get("/", response_class=HTMLResponse)
def serve_ui():
    html_file = BASE_DIR / "index.html"
    return html_file.read_text(encoding="utf-8")

@app.post("/ask")
def ask_question(req: QueryRequest):
    retriever = vector_store.as_retriever(search_kwargs={"k": req.k})
    docs = retriever.invoke(req.question)
    context = format_docs(docs)

    chain = prompt | llm | StrOutputParser()
    answer = chain.invoke({"context": context, "question": req.question})

    return {
        "answer": answer,
        "k_used": req.k,
        "sources": [doc.page_content[:250] + "..." for doc in docs],
    }