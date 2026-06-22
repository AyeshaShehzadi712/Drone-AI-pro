from typing import List, Literal

from pydantic import BaseModel, Field


class Turn(BaseModel):
    role: Literal["user", "assistant"]
    content: str


class ChatRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=2000)
    # optional prior turns so follow-up questions keep context
    history: List[Turn] = Field(default_factory=list)


class Source(BaseModel):
    text: str
    metadata: dict
    score: float


class ChatResponse(BaseModel):
    answer: str
    sources: List[Source]
    grounded: bool  # True if retrieved context backed the answer
