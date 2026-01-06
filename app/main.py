from fastapi import FastAPI, HTTPException
from app.schema import AskRequest, AskResponse
from app.service import ask_question

app = FastAPI(title="Compliance Document Q&A API")

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/ask", response_model=AskResponse)
def ask(req: AskRequest):
    if not req.question.strip():
        raise HTTPException(status_code=400, detail="Empty question")

    answer, sources = ask_question(req.question)
    return AskResponse(answer=answer, sources=sources)
