from fastapi import FastAPI, HTTPException
from app.schema_api import AskRequest, AskResponse, Source
from src.qa_engine import ask_question

app = FastAPI(title="Compliance Document Q&A API")

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/ask", response_model=AskResponse)
def ask(req: AskRequest):
    try:
        answer, sources = ask_question(req.question)
        return AskResponse(answer=answer, sources=[Source(**s) for s in sources])
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))
