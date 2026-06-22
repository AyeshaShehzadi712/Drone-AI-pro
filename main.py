from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from .config import settings
from .rag import generate_answer, get_collection
from .schemas import ChatRequest, ChatResponse

app = FastAPI(title="Drone AI Pro RAG Chatbot", version="1.0.0")

origins = (
    ["*"]
    if settings.allowed_origins.strip() == "*"
    else [o.strip() for o in settings.allowed_origins.split(",") if o.strip()]
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


@app.get("/health")
def health():
    try:
        count = get_collection().count()
    except Exception:
        count = None
    return {"status": "ok", "documents_indexed": count}


@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest):
    try:
        answer, sources, grounded = generate_answer(
            question=req.question,
            history=req.history,
        )
    except RuntimeError as e:
        # e.g. missing API key
        raise HTTPException(status_code=500, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"Upstream error: {e}")

    return ChatResponse(
        answer=answer,
        sources=sources,
        grounded=grounded,
    )
