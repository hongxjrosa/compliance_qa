from pathlib import Path

# --- Robust imports for different LangChain versions ---
try:
    from langchain_community.document_loaders import PyPDFLoader, TextLoader
    from langchain_community.vectorstores import FAISS
    from langchain_community.embeddings import HuggingFaceEmbeddings
except Exception:
    from langchain.document_loaders import PyPDFLoader, TextLoader
    from langchain.vectorstores import FAISS
    from langchain.embeddings import HuggingFaceEmbeddings

try:
    from langchain_text_splitters import RecursiveCharacterTextSplitter
except Exception:
    from langchain.text_splitter import RecursiveCharacterTextSplitter


BASE_DIR = Path(__file__).resolve().parents[1]
DOCS_DIR = BASE_DIR / "data" / "docs"
LC_INDEX_DIR = BASE_DIR / "data" / "lc_index"
LC_INDEX_DIR.mkdir(parents=True, exist_ok=True)

EMB_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def load_documents():
    docs = []

    pdfs = sorted(DOCS_DIR.glob("*.pdf"))
    txts = sorted(DOCS_DIR.glob("*.txt"))

    if not pdfs and not txts:
        raise FileNotFoundError(
            f"No documents found in {DOCS_DIR}. Put *.pdf or *.txt into data/docs/"
        )

    for p in pdfs:
        loader = PyPDFLoader(str(p))
        docs.extend(loader.load())  # each doc has metadata including page

    for t in txts:
        # autodetect_encoding=True helps avoid encoding issues
        loader = TextLoader(str(t), encoding="utf-8", autodetect_encoding=True)
        docs.extend(loader.load())

    return docs


def main():
    print("Loading documents...")
    docs = load_documents()
    print(f"Loaded documents: {len(docs)}")

    print("Splitting documents...")
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=900,
        chunk_overlap=120
    )
    chunks = splitter.split_documents(docs)
    print(f"Chunks: {len(chunks)}")

    print(f"Loading embeddings model: {EMB_MODEL}")
    embeddings = HuggingFaceEmbeddings(model_name=EMB_MODEL)

    print("Building FAISS vector store (LangChain)...")
    db = FAISS.from_documents(chunks, embeddings)

    print(f"Saving LangChain FAISS index to: {LC_INDEX_DIR}")
    db.save_local(str(LC_INDEX_DIR))

    print("Done. (LangChain index saved)")


if __name__ == "__main__":
    main()
