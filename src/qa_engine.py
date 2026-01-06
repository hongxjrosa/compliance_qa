import json
import re
from pathlib import Path
from typing import List, Dict, Tuple

import faiss
from sentence_transformers import SentenceTransformer

BASE_DIR = Path(__file__).resolve().parents[1]
INDEX_PATH = BASE_DIR / "data" / "index" / "faiss.index"
META_PATH = BASE_DIR / "data" / "index" / "meta.json"

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

_model = None
_index = None
_meta = None

def normalize_text(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip().lower()

def keyword_score(question: str, text: str) -> float:
    q = normalize_text(question)
    t = normalize_text(text)
    q_tokens = set(re.findall(r"[a-z0-9]+|[\u4e00-\u9fff]{1,4}", q))
    t_tokens = set(re.findall(r"[a-z0-9]+|[\u4e00-\u9fff]{1,4}", t))
    if not q_tokens:
        return 0.0
    overlap = q_tokens & t_tokens
    return len(overlap) / max(len(q_tokens), 1)

def load_resources():
    global _model, _index, _meta
    if _model is None:
        _model = SentenceTransformer(MODEL_NAME)
    if _index is None:
        _index = faiss.read_index(str(INDEX_PATH))
    if _meta is None:
        _meta = json.loads(META_PATH.read_text(encoding="utf-8"))

def build_answer(question: str, hits: List[dict]) -> Tuple[str, List[dict]]:
    procedural_cues = ["request", "apply", "contact", "email", "within", "days", "删除", "申请", "邮箱", "天", "联系"]

    for h in hits:
        text = h["text"]
        low = normalize_text(text)
        if any(cue in low for cue in procedural_cues):
            sentences = re.split(r"(?<=[\.\!\?])\s+|(?<=。)\s*", text.strip())
            keep = []
            for s in sentences:
                s_low = normalize_text(s)
                if any(k in s_low for k in ["contact", "email", "request", "within", "days", "删除", "申请", "邮箱", "天"]):
                    keep.append(s.strip())
            answer = " ".join(keep) if keep else text.strip()
            return answer, [h["source"]]

    return "Not found in documents. Please refine the question or provide more documents.", []

def ask_question(question: str, k_retrieve: int = 12, k_return: int = 5) -> Tuple[str, List[Dict]]:
    load_resources()

    q_vec = _model.encode([question], normalize_embeddings=True).astype("float32")
    scores, ids = _index.search(q_vec, k=k_retrieve)

    candidates = []
    for idx, sim in zip(ids[0], scores[0]):
        m = _meta[idx]
        doc = m["doc"]
        page = m.get("page")
        chunk_id = m.get("chunk_id")
        text = m.get("text", "")

        kscore = keyword_score(question, text)
        final = float(sim) * 0.85 + kscore * 0.15  # keyword in CN/EN mix is often weak

        candidates.append({
            "final": final,
            "text": text,
            "source": {
                "doc": doc,
                "page": page,
                "chunk": int(chunk_id) if chunk_id is not None else -1,
                "score": float(final),
            }
        })

    candidates.sort(key=lambda x: x["final"], reverse=True)
    top_hits = candidates[:k_return]

    answer, sources = build_answer(question, top_hits)
    return answer, sources
