import json
from pathlib import Path

import faiss
import numpy as np
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer

BASE_DIR = Path(__file__).resolve().parents[1]
DOCS_DIR = BASE_DIR / "data" / "docs"
INDEX_DIR = BASE_DIR / "data" / "index"
INDEX_DIR.mkdir(parents=True, exist_ok=True)

INDEX_PATH = INDEX_DIR / "faiss.index"
META_PATH = INDEX_DIR / "meta.json"

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


def read_pdf_by_page(path: Path):
    """Return list of (page_number, page_text). page_number starts at 1."""
    reader = PdfReader(str(path))
    pages = []
    for i, page in enumerate(reader.pages, start=1):
        txt = page.extract_text() or ""
        txt = txt.replace("\n", " ").strip()
        if txt:
            pages.append((i, txt))
    return pages


def read_txt(path: Path) -> str:
    """
    Read text file robustly.
    - Skip non-UTF8 files (e.g., Word temp files) without crashing the pipeline.
    """
    try:
        return path.read_text(encoding="utf-8").replace("\n", " ").strip()
    except UnicodeDecodeError:
        print(f"  Skip non-UTF8 text file: {path.name}")
        return ""
    except Exception as e:
        print(f"  Skip unreadable text file: {path.name} ({e})")
        return ""


def split_by_paragraph(text: str):
    """
    Simple robust splitting:
    - Try split by double spaces (common in PDF extraction)
    - Fallback split by sentence-like separators
    """
    parts = [p.strip() for p in text.split("  ") if p.strip()]
    if len(parts) < 4:
        parts = [p.strip() for p in text.replace(". ", ".\n").split("\n") if p.strip()]
    return parts


def pack_chunks(paragraphs, max_len=900, overlap=120):
    """
    Pack paragraphs into chunks with length control + overlap.
    """
    chunks = []
    cur = ""

    for p in paragraphs:
        if len(cur) + len(p) + 1 <= max_len:
            cur = (cur + " " + p).strip()
        else:
            if cur:
                chunks.append(cur)
            cur = p

    if cur:
        chunks.append(cur)

    # add overlap
    if overlap > 0 and len(chunks) > 1:
        new_chunks = [chunks[0]]
        for i in range(1, len(chunks)):
            prev_tail = chunks[i - 1][-overlap:]
            new_chunks.append((prev_tail + " " + chunks[i]).strip())
        chunks = new_chunks

    return chunks


def main():
    pdf_files = sorted(DOCS_DIR.glob("*.pdf"))
    txt_files = sorted(DOCS_DIR.glob("*.txt"))

    # IMPORTANT: filter out temp/hidden files like "~$xxx"
    files = [f for f in (pdf_files + txt_files) if not f.name.startswith("~$")]

    if not files:
        raise FileNotFoundError(
            f"No PDF or TXT files found in {DOCS_DIR}. Put docs into data/docs/."
        )

    print(f"Loading embedding model: {MODEL_NAME}")
    model = SentenceTransformer(MODEL_NAME)

    all_vectors = []
    meta = []

    for file in files:
        print(f"Reading: {file.name}")
        suffix = file.suffix.lower()

        if suffix == ".pdf":
            pages = read_pdf_by_page(file)
            if not pages:
                print(f"  Warning: empty PDF text: {file.name}")
                continue

            for page_num, page_text in pages:
                paragraphs = split_by_paragraph(page_text)
                chunks = pack_chunks(paragraphs, max_len=900, overlap=120)
                if not chunks:
                    continue

                embeddings = model.encode(chunks, normalize_embeddings=True)
                all_vectors.append(embeddings)

                for idx, c in enumerate(chunks):
                    meta.append(
                        {
                            "doc": file.name,
                            "page": page_num,
                            "chunk_id": idx,
                            "text": c[:3000],  # preview only
                        }
                    )

        elif suffix == ".txt":
            text = read_txt(file)
            if not text:
                # already printed skip reason inside read_txt
                continue

            paragraphs = split_by_paragraph(text)
            chunks = pack_chunks(paragraphs, max_len=900, overlap=120)
            if not chunks:
                print(f"  Warning: no chunks generated for TXT: {file.name}")
                continue

            embeddings = model.encode(chunks, normalize_embeddings=True)
            all_vectors.append(embeddings)

            for idx, c in enumerate(chunks):
                meta.append(
                    {
                        "doc": file.name,
                        "page": None,
                        "chunk_id": idx,
                        "text": c[:500],
                    }
                )

        else:
            print(f"  Skip unsupported file: {file.name}")
            continue

    if not all_vectors:
        raise RuntimeError(
            "No vectors generated. Check if documents contain extractable text."
        )

    vectors = np.vstack(all_vectors).astype("float32")
    dim = vectors.shape[1]

    print(f"Building FAISS index: vectors={vectors.shape}, dim={dim}")
    index = faiss.IndexFlatIP(dim)  # cosine similarity (since normalized)
    index.add(vectors)

    faiss.write_index(index, str(INDEX_PATH))
    META_PATH.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"Saved index to: {INDEX_PATH}")
    print(f"Saved meta  to: {META_PATH}")
    print("Done.")


if __name__ == "__main__":
    main()
