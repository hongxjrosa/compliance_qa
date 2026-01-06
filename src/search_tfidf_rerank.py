import json
import re
from pathlib import Path
from typing import List, Dict

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

BASE_DIR = Path(__file__).resolve().parents[1]
INDEX_PATH = BASE_DIR / "data" / "index" / "faiss.index"
META_PATH = BASE_DIR / "data" / "index" / "meta.json"

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


def safe_zscore(x: np.ndarray) -> np.ndarray:
    """
    Robust z-score:
    - use float64 for stability
    - clean inf/nan
    - if std is tiny, return zeros (avoid divide-by-zero and nan)
    """
    x = np.asarray(x, dtype=np.float64)
    x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
    mu = x.mean()
    sd = x.std()
    if sd < 1e-9:
        return np.zeros_like(x, dtype=np.float64)
    return (x - mu) / sd


def format_source(m: Dict) -> str:
    doc = m.get("doc", "unknown")
    page = m.get("page", None)
    chunk = m.get("chunk_id", None)
    if page:
        return f"{doc} page {page} chunk {chunk}"
    return f"{doc} chunk {chunk}"


def expand_query_cn_to_en(q: str) -> str:
    """
    Lightweight query expansion for CN questions over EN docs.
    No external API. Pure heuristic dictionary.
    """
    q2 = q
    mapping = [
        (r"删除|抹除|清除", " delete deletion erase remove "),
        (r"个人信息|隐私|数据", " personal data privacy information "),
        (r"申请|请求", " request apply "),
        (r"联系|邮箱|邮件", " contact email "),
        (r"多久|多长时间|多少天", " within days timeframe "),
        (r"保留|保存|留存", " retention retain keep "),
    ]
    for pattern, add in mapping:
        if re.search(pattern, q):
            q2 += add
    return q2


def pick_evidence_snippet(text: str) -> str:
    """
    Return a concise snippet from evidence chunk, without hallucination.
    """
    cues = ["request", "apply", "contact", "email", "within", "days", "delete", "deletion", "retention"]
    # split sentences (roughly)
    parts = re.split(r"(?<=[\.\!\?])\s+|(?<=。)\s*", text.strip())
    keep = []
    for p in parts:
        low = p.lower()
        if any(c in low for c in cues):
            keep.append(p.strip())
    if keep:
        out = " ".join(keep).strip()
        return out[:800]
    return text.strip()[:400]


def main():
    if not INDEX_PATH.exists() or not META_PATH.exists():
        raise FileNotFoundError("Index not found. Run: python src/build_index.py")

    print(f"Loading embedding model: {MODEL_NAME}")
    model = SentenceTransformer(MODEL_NAME)

    index = faiss.read_index(str(INDEX_PATH))
    meta = json.loads(META_PATH.read_text(encoding="utf-8"))

    question = input("Enter your question: ").strip()
    if not question:
        print("Empty question. Exit.")
        return

    # ---- Query expansion (CN -> add EN hints) ----
    q_for_tfidf = expand_query_cn_to_en(question)

    # -------- 1) Embedding retrieve (recall) --------
    k_retrieve = 40
    q_vec = model.encode([question], normalize_embeddings=True).astype("float32")
    emb_scores, emb_ids = index.search(q_vec, k=k_retrieve)

    cand_ids = emb_ids[0].tolist()
    cand_emb = emb_scores[0].astype(np.float64)  # use float64 downstream

    cand_texts: List[str] = []
    cand_meta: List[Dict] = []
    for idx in cand_ids:
        m = meta[idx]
        text = m.get("text", "")
        if not isinstance(text, str):
            text = str(text)
        cand_texts.append(text)
        cand_meta.append(m)

    # -------- 2) TF-IDF rerank within candidates --------
    # token_pattern modified to include Chinese + English tokens
    vectorizer = TfidfVectorizer(
        lowercase=True,
        ngram_range=(1, 2),
        max_features=8000,
        token_pattern=r"(?u)[a-zA-Z0-9_]+|[\u4e00-\u9fff]{1,4}"
    )
    X = vectorizer.fit_transform(cand_texts)
    qv = vectorizer.transform([q_for_tfidf])

    tfidf_sim = cosine_similarity(qv, X).ravel().astype(np.float64)

    # -------- 3) Combine scores --------
    emb_n = safe_zscore(cand_emb)
    tfidf_n = safe_zscore(tfidf_sim)

    # If TF-IDF is all zeros, just fallback to embedding
    if np.allclose(tfidf_sim, 0.0):
        alpha, beta = 1.0, 0.0
    else:
        alpha, beta = 0.75, 0.25

    final = alpha * emb_n + beta * tfidf_n
    order = np.argsort(-final)

    # -------- 4) Print top hits --------
    topk = 5
    print("\nTop hits (Embedding + TF-IDF rerank):")
    for rank, pos in enumerate(order[:topk], start=1):
        m = cand_meta[pos]
        src = format_source(m)
        print(
            f"\n[{rank}] final={float(final[pos]):.4f} "
            f"(emb={float(cand_emb[pos]):.4f}, tfidf={float(tfidf_sim[pos]):.4f}) "
            f"source={src}"
        )
        print(cand_texts[pos][:900])

    # -------- 5) Evidence-based answer --------
    best_pos = int(order[0])
    best_text = cand_texts[best_pos]
    best_src = format_source(cand_meta[best_pos])
    answer = pick_evidence_snippet(best_text)

    print("\n==============================")
    print("Answer (evidence-based):")
    print(answer)
    print("\nSources:")
    print(f"- {best_src}")
    print("==============================\n")


if __name__ == "__main__":
    main()

