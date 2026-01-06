import json
from pathlib import Path
from typing import Tuple, List

import faiss
from sentence_transformers import SentenceTransformer

from src.search_rerank import keyword_score, build_answer, normalize_text

BASE_DIR = Path(__file__).resolve().parents[1]
INDEX_PATH = BASE_DIR / "data" / "index" / "faiss.index"
META_PATH = BASE_DIR / "data" / "index" / "meta.json"

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

# 模型和索引只加载一次（工程关键点）
model = SentenceTransformer(MODEL_NAME)
index = faiss.read_index(str(INDEX_PATH))
meta = json.loads(META_PATH.read_text(encoding="utf-8"))

def ask_question(question: str) -> Tuple[str, List[str]]:
    # 1. 向量召回
    q_vec = model.encode([question], normalize_embeddings=True).astype("float32")
    scores, ids = index.search(q_vec, k=12)

    candidates = []
    for idx, sim in zip(ids[0], scores[0]):
        m = meta[idx]
        text = m["text"]
        source = f"{m['doc']} chunk {m['chunk_id']}"

        k = keyword_score(question, text)
        final = float(sim) * 0.75 + k * 0.25

        candidates.append({
            "final": final,
            "text": text,
            "source": source
        })

    candidates.sort(key=lambda x: x["final"], reverse=True)
    top_hits = candidates[:5]

    answer, sources = build_answer(
        question,
        [{"text_full": h["text"], "source_str": h["source"]} for h in top_hits]
    )

    return answer, sources
