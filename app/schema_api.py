from pydantic import BaseModel, Field
from typing import List, Optional

class AskRequest(BaseModel):
    question: str = Field(..., description="User question")

class Source(BaseModel):
    doc: str
    page: Optional[int] = None
    chunk: int
    score: float

class AskResponse(BaseModel):
    answer: str
    sources: List[Source]
