import json
from pathlib import Path

import faiss
from sentence_transformers import SentenceTransformer


BASE_DIR = Path(__file__).resolve().parents[1]
INDEX_PATH = BASE_DIR / "data" / "index" / "faiss.index"
META_PATH = BASE_DIR / "data" / "index" / "meta.json"

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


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

    q_vec = model.encode([question], normalize_embeddings=True).astype("float32")
    scores, ids = index.search(q_vec, k=5)

    print("\nTop hits:")
    for rank, (idx, score) in enumerate(zip(ids[0], scores[0]), start=1):
        m = meta[idx]
        print(f"\n[{rank}] score={float(score):.4f} source={m['doc']} chunk={m['chunk_id']}")
        print(m["text"])


if __name__ == "__main__":
    main()
