import os
import pathlib
from typing import List

from tqdm import tqdm

from langchain_community.document_loaders import PyMuPDFLoader, UnstructuredEmailLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_core.documents import Document

# Constants
BASE_DIR = pathlib.Path(__file__).parent
DOCS_DIR = BASE_DIR / "documents"
INDEX_DIR = BASE_DIR / "faiss_index"
SAMPLE_PDF = DOCS_DIR / "sample_policy.pdf"


def ensure_directories() -> None:
    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    INDEX_DIR.mkdir(parents=True, exist_ok=True)


def create_sample_pdf_if_missing() -> None:
    if SAMPLE_PDF.exists():
        return
    try:
        import fitz  # PyMuPDF
    except Exception:
        # If PyMuPDF not installed yet, leave a simple txt fallback
        fallback_txt = DOCS_DIR / "sample_policy.txt"
        fallback_txt.write_text(
            (
                "Sample Health Insurance Policy\n\n"
                "Section 1.1 Eligibility: Individuals aged 18 to 50 years are eligible.\n\n"
                "Section 2.3 Waiting Period: A minimum continuous coverage of 60 days is required before non-emergency surgeries.\n\n"
                "Section 4.2 Covered Procedures: Knee surgery is covered when medically necessary.\n\n"
                "Section 5.1 Geographic Coverage: Treatments within India, including Pune, are covered.\n\n"
                "Section 7.4 Sum Insured: Standard plan covers up to INR 250,000 per incident.\n\n"
                "Section 9.2 Exclusions: Cosmetic or elective procedures are excluded.\n"
            ),
            encoding="utf-8",
        )
        return

    # Create a basic PDF with policy clauses
    doc = fitz.open()
    page = doc.new_page()
    text = (
        "Sample Health Insurance Policy\n\n"
        "Section 1.1 Eligibility: Individuals aged 18 to 50 years are eligible.\n\n"
        "Section 2.3 Waiting Period: A minimum continuous coverage of 60 days is required before non-emergency surgeries.\n\n"
        "Section 4.2 Covered Procedures: Knee surgery is covered when medically necessary.\n\n"
        "Section 5.1 Geographic Coverage: Treatments within India, including Pune, are covered.\n\n"
        "Section 7.4 Sum Insured: Standard plan covers up to INR 250,000 per incident.\n\n"
        "Section 9.2 Exclusions: Cosmetic or elective procedures are excluded.\n"
    )
    rect = fitz.Rect(50, 50, 550, 800)
    page.insert_textbox(rect, text, fontsize=12, fontname="helv")
    doc.save(str(SAMPLE_PDF))
    doc.close()


def load_docx_to_documents(path: pathlib.Path) -> List[Document]:
    try:
        import docx  # python-docx
    except Exception as exc:
        raise RuntimeError("python-docx is required to load .docx files") from exc

    doc = docx.Document(str(path))
    text = "\n".join(p.text for p in doc.paragraphs)
    if not text.strip():
        return []
    metadata = {"source": str(path)}
    return [Document(page_content=text, metadata=metadata)]


def get_loaders_for_documents() -> List:
    loaders = []
    for path in DOCS_DIR.glob("**/*"):
        if path.is_dir():
            continue
        suffix = path.suffix.lower()
        if suffix == ".pdf":
            loaders.append(PyMuPDFLoader(str(path)))
        elif suffix == ".docx":
            # We'll handle .docx manually after loader loop by returning a callable
            loaders.append(path)
        elif suffix in {".eml", ".msg"}:
            loaders.append(UnstructuredEmailLoader(str(path)))
        elif suffix in {".txt", ".md"}:
            from langchain_community.document_loaders import TextLoader

            loaders.append(TextLoader(str(path), encoding="utf-8"))
        # else: ignore unknown types
    return loaders


def build_faiss_index() -> None:
    ensure_directories()
    create_sample_pdf_if_missing()

    raw_items = get_loaders_for_documents()
    all_docs: List[Document] = []
    for item in tqdm(raw_items, desc="Loading documents"):
        try:
            if isinstance(item, pathlib.Path) and item.suffix.lower() == ".docx":
                docs = load_docx_to_documents(item)
            else:
                docs = item.load()  # type: ignore[attr-defined]
            all_docs.extend(docs)
        except Exception as exc:
            print(f"Warning: failed to load {item}: {exc}")

    if not all_docs:
        raise RuntimeError("No content extracted from documents.")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=120,
        length_function=len,
        separators=["\n\n", "\n", ". ", ".", " "]
    )
    chunks = splitter.split_documents(all_docs)

    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

    vector_store = FAISS.from_documents(chunks, embeddings)
    vector_store.save_local(str(INDEX_DIR))
    print(f"FAISS index saved to: {INDEX_DIR}")


if __name__ == "__main__":
    build_faiss_index()
    print("Ingestion complete.")
