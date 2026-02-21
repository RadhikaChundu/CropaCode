"""
backend/main.py — KrishiSahay FastAPI Application
Run: uvicorn backend.main:app --reload --host 0.0.0.0 --port 8000
"""

import os
import time
import json
from typing import Optional, List
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from dotenv import load_dotenv
load_dotenv()

from backend.retriever import retriever
from backend.llm import llm, build_prompt, enhanced_fallback
from backend.translator import process_language, translate_from_english, SUPPORTED_LANGUAGES
from backend.database import init_db, log_query, get_recent_queries, get_stats


# ─── Pydantic Models ─────────────────────────────────────────────────────────

class QueryRequest(BaseModel):
    question: str
    language: str = "en"  # language code: 'en', 'hi', 'ta', etc.

class QueryResponse(BaseModel):
    answer: str
    sources: List[dict]
    language: str
    llm_used: str
    response_ms: int
    query_id: int

class FeedbackRequest(BaseModel):
    query_id: int
    rating: int  # 1 = helpful, -1 = not helpful
    comment: Optional[str] = None


# ─── Startup/Shutdown ─────────────────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize all components on startup."""
    print("\n🌾 Starting KrishiSahay Server...")
    init_db()
    retriever.load()
    llm.load()
    demo = os.getenv("DEMO_MODE", "true").lower() == "true"
    if demo:
        print("ℹ️  Running in DEMO MODE (set DEMO_MODE=false for IBM Watsonx)")
    print("✅ KrishiSahay is ready!\n")
    yield
    print("👋 KrishiSahay shutting down...")


# ─── App ──────────────────────────────────────────────────────────────────────

app = FastAPI(
    title="KrishiSahay API",
    description="Generative AI-Powered Agricultural Query Resolution System",
    version="1.0.0",
    lifespan=lifespan
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ─── Core Query Endpoint ──────────────────────────────────────────────────────

@app.post("/query", response_model=QueryResponse)
async def query(request: QueryRequest):
    """Main endpoint: accepts a farmer's question, returns AI-generated answer."""
    start_ms = time.time()

    if not request.question or len(request.question.strip()) < 3:
        raise HTTPException(status_code=400, detail="Question is too short.")

    question = request.question.strip()
    lang_code = request.language

    # Step 1: Translate to English if needed
    en_question, detected_lang = process_language(question, lang_code)

    # Step 2: Retrieve relevant knowledge chunks
    if retriever._loaded:
        chunks = retriever.retrieve(en_question)
    else:
        # Load metadata for keyword fallback
        import pickle
        meta_path = os.path.join(os.path.dirname(__file__), "..", "models", "metadata.pkl")
        if os.path.exists(meta_path):
            with open(meta_path, "rb") as f:
                retriever.metadata = pickle.load(f)
        chunks = retriever.keyword_fallback(en_question)

    # Step 3: Generate answer
    llm_used = "fallback"
    answer_en = None

    demo_mode = os.getenv("DEMO_MODE", "true").lower() == "true"

    if not demo_mode and llm._ready:
        prompt = build_prompt(en_question, chunks)
        answer_en = llm.generate(prompt)
        if answer_en:
            llm_used = "ibm_watsonx"

    if not answer_en:
        answer_en = enhanced_fallback(en_question, chunks)
        llm_used = "knowledge_base"

    # Step 4: Translate answer back to user's language
    final_answer = translate_from_english(answer_en, detected_lang)

    # Step 5: Prepare source references
    sources = [
        {
            "id": c.get("id", ""),
            "question": c.get("question", ""),
            "category": c.get("category", ""),
            "crop": c.get("crop", ""),
            "score": round(c.get("score", 0), 3)
        }
        for c in chunks[:3]
    ]

    # Step 6: Log to database
    response_ms = int((time.time() - start_ms) * 1000)
    query_id = log_query(
        question=question,
        language=detected_lang,
        en_question=en_question,
        answer=final_answer,
        sources=[c.get("id", "") for c in chunks],
        llm_used=llm_used,
        response_ms=response_ms
    )

    return QueryResponse(
        answer=final_answer,
        sources=sources,
        language=detected_lang,
        llm_used=llm_used,
        response_ms=response_ms,
        query_id=query_id
    )


# ─── Health & Info Endpoints ─────────────────────────────────────────────────

@app.get("/health")
async def health():
    """Health check endpoint."""
    return {
        "status": "healthy",
        "service": "KrishiSahay",
        "retriever_ready": retriever._loaded,
        "llm_ready": llm._ready,
        "demo_mode": os.getenv("DEMO_MODE", "true").lower() == "true",
        "supported_languages": SUPPORTED_LANGUAGES
    }


@app.get("/stats")
async def stats():
    """Query statistics."""
    return get_stats()


@app.get("/history")
async def history(limit: int = 20):
    """Recent query history."""
    return {"queries": get_recent_queries(limit)}


@app.get("/languages")
async def languages():
    """Supported languages."""
    return {"languages": SUPPORTED_LANGUAGES}


@app.post("/feedback")
async def feedback(req: FeedbackRequest):
    """Accept user feedback on a response."""
    try:
        import sqlite3
        from backend.database import DB_PATH
        from datetime import datetime
        conn = sqlite3.connect(DB_PATH)
        cursor = conn.cursor()
        cursor.execute(
            "INSERT INTO feedback (query_id, rating, comment, timestamp) VALUES (?, ?, ?, ?)",
            (req.query_id, req.rating, req.comment, datetime.utcnow().isoformat())
        )
        conn.commit()
        conn.close()
        return {"status": "ok", "message": "Feedback recorded. Thank you!"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ─── Serve Frontend ───────────────────────────────────────────────────────────

frontend_dir = os.path.join(os.path.dirname(__file__), "..", "frontend")
if os.path.exists(frontend_dir):
    app.mount("/static", StaticFiles(directory=frontend_dir), name="static")

    @app.get("/")
    async def serve_ui():
        return FileResponse(os.path.join(frontend_dir, "index.html"))
else:
    @app.get("/")
    async def root():
        return {"message": "KrishiSahay API is running. Frontend not found."}
