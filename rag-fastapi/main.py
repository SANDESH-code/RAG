from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from rag_chain import get_rag_chain
from ingest import ingest

app = FastAPI(title="RAG FastAPI Server")

rag_chain = None


class Query(BaseModel):
    question: str


@app.on_event("startup")
def startup_event():
    global rag_chain
    rag_chain = get_rag_chain()
    print("RAG chain loaded.")


@app.get("/")
def root():
    return {
        "message": "RAG FastAPI Server",
        "endpoints": {
            "chat": "POST /chat - Ask questions to the RAG system",
            "reload": "POST /reload - Re-ingest documents and refresh the chain",
            "docs": "GET /docs - Interactive API documentation"
        },
        "example_request": {
            "endpoint": "/chat",
            "method": "POST",
            "body": {
                "question": "What is RAG?"
            }
        }
    }


@app.post("/chat")
def chat(query: Query):
    global rag_chain
    if not query.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty.")

    response = rag_chain.invoke({"input": query.question})
    answer = response.get("answer", "")
    sources = response.get("source_documents", [])

    return {
        "answer": answer,
        "sources": [doc.page_content for doc in sources]
    }


@app.post("/reload")
def reload_docs():
    ingest()
    global rag_chain
    rag_chain = get_rag_chain()
    return {"status": "reloaded", "message": "Documents re-ingested and chain refreshed."}

