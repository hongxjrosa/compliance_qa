from pathlib import Path

# --- Robust imports for different LangChain versions ---
try:
    from langchain_community.vectorstores import FAISS
    from langchain_community.embeddings import HuggingFaceEmbeddings
except Exception:
    from langchain.vectorstores import FAISS
    from langchain.embeddings import HuggingFaceEmbeddings


BASE_DIR = Path(__file__).resolve().parents[1]
LC_INDEX_DIR = BASE_DIR / "data" / "lc_index"
EMB_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def format_source(meta: dict) -> str:
    source = meta.get("source") or meta.get("file_path") or "unknown"
    page = meta.get("page")
    if page is not None:
        # LangChain's PyPDFLoader uses 0-based page index; show 1-based for humans
        try:
            page_human = int(page) + 1
        except Exception:
            page_human = page
        return f"{Path(source).name} page={page_human}"
    return f"{Path(source).name} page=N/A"


def main():
    if not LC_INDEX_DIR.exists():
        raise FileNotFoundError("LangChain index not found. Run: python src/lc_build_index.py")

    print(f"Loading embeddings model: {EMB_MODEL}")
    embeddings = HuggingFaceEmbeddings(model_name=EMB_MODEL)

    print(f"Loading LangChain FAISS index from: {LC_INDEX_DIR}")
    db = FAISS.load_local(str(LC_INDEX_DIR), embeddings, allow_dangerous_deserialization=True)

    # retriever: you can tune k here
    retriever = db.as_retriever(search_kwargs={"k": 5})

    question = input("Enter your question: ").strip()
    if not question:
        print("Empty question. Exit.")
        return

    docs = retriever.get_relevant_documents(question)

    print("\nTop hits (LangChain Retriever):")
    for i, d in enumerate(docs, start=1):
        print(f"\n[{i}] source={format_source(d.metadata)}")
        print(d.page_content[:600])


if __name__ == "__main__":
    main()
