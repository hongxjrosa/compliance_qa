import json
import re
from pathlib import Path
from typing import List, Tuple

import faiss
from sentence_transformers import SentenceTransformer

BASE_DIR = Path(__file__).resolve().parents[1]
INDEX_PATH = BASE_DIR / "data" / "index" / "faiss.index"
META_PATH = BASE_DIR / "data" / "index" / "meta.json"

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


def normalize_text(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip().lower()


def keyword_score(question: str, text: str) -> float:
    """
    Very simple keyword overlap score:
    - tokenize by alnum and Chinese
    - reward overlap
    This helps push "procedural" chunks (request/email/within 30 days) upwards.
    """
    q = normalize_text(question)
    t = normalize_text(text)

    # Extract tokens: English words/numbers + simple Chinese chars sequences
    q_tokens = set(re.findall(r"[a-z0-9]+|[\u4e00-\u9fff]{1,4}", q))
    t_tokens = set(re.findall(r"[a-z0-9]+|[\u4e00-\u9fff]{1,4}", t))

    if not q_tokens:
        return 0.0

    overlap = q_tokens & t_tokens
    return len(overlap) / max(len(q_tokens), 1)


def build_answer(question: str, hits: List[dict]) -> Tuple[str, List[str]]:
    """
    Evidence-driven answer (no hallucination):
    - If we find a chunk containing strong procedural cues, return it as answer snippet.
    - Otherwise return 'Not found in documents' style response.
    """
    procedural_cues = ["request", "apply", "contact", "email", "within", "days", "删除", "申请", "邮箱", "天", "联系"]

    for h in hits:
        text = h["text_full"]
        low = normalize_text(text)
        if any(cue in low for cue in procedural_cues):
            # Return a concise snippet as answer
            ans = text.strip()
            sources = [h["source_str"]]
            return ans, sources

    return "Not found in documents. Please refine the question or provide more documents.", []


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

    # 1) embedding retrieval
    q_vec = model.encode([question], normalize_embeddings=True).astype("float32")
    scores, ids = index.search(q_vec, k=12)  # retrieve more for rerank

    # 2) rerank by combined score
    candidates = []
    for idx, sim in zip(ids[0], scores[0]):
        m = meta[idx]
        doc = m["doc"]
        page = m.get("page")
        chunk_id = m.get("chunk_id")
        preview = m.get("text", "")

        # For answer building, we want more text, but meta only stored preview.
        # Simple: use preview as evidence (Day 6 we'll store full chunk or offsets).
        text_full = preview

        kscore = keyword_score(question, text_full)
        final = float(sim) * 0.75 + kscore * 0.25

        source_str = f"{doc}" + (f" page {page}" if page else "") + f" chunk {chunk_id}"

        candidates.append({
            "sim": float(sim),
            "kscore": float(kscore),
            "final": float(final),
            "source_str": source_str,
            "text_full": text_full
        })

    candidates.sort(key=lambda x: x["final"], reverse=True)

    # 3) pick top hits
    top_hits = candidates[:5]

    print("\nTop hits (after rerank):")
    for i, h in enumerate(top_hits, start=1):
        print(f"\n[{i}] final={h['final']:.4f} (sim={h['sim']:.4f}, k={h['kscore']:.4f}) source={h['source_str']}")
        print(h["text_full"])

    # 4) evidence-driven answer
    answer, sources = build_answer(question, top_hits)

    print("\n==============================")
    print("Answer (evidence-based):")
    print(answer)
    print("\nSources:")
    if sources:
        for s in sources:
            print(f"- {s}")
    else:
        print("- (none)")
    print("==============================\n")


if __name__ == "__main__":
    main()
