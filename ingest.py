import os
from pathlib import Path
from dotenv import load_dotenv
from langchain_community.document_loaders import PyMuPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_chroma import Chroma
import truststore
truststore.inject_into_ssl()

load_dotenv()

DOCS_DIR = Path("docs")
CHROMA_DIR = "./chroma_db"


def load_pdfs(docs_dir: Path) -> list:
    pdf_files = sorted(docs_dir.glob("*.pdf"))
    if not pdf_files:
        raise FileNotFoundError(f"לא נמצאו קבצי PDF בתיקייה: {docs_dir.resolve()}")

    all_docs = []
    for pdf_path in pdf_files:
        loader = PyMuPDFLoader(str(pdf_path))
        pages = loader.load()

        for doc in pages:
            page_num = doc.metadata.get("page", 0) + 1
            doc.metadata = {
                "file_name": pdf_path.name,
                "page": page_num,
                "source": str(pdf_path),
            }
        all_docs.extend(pages)

    print(f"נטענו {len(pdf_files)} קבצי PDF וסה״כ {len(all_docs)} עמודים.")
    return all_docs


def split_documents(documents: list, chunk_size: int = 800, chunk_overlap: int = 150) -> list:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_documents(documents)
    print(f"נוצרו {len(chunks)} מקטעים (chunk_size={chunk_size}, chunk_overlap={chunk_overlap}).")
    return chunks


def save_to_chroma(chunks: list, persist_directory: str = CHROMA_DIR) -> Chroma:
    embeddings = OpenAIEmbeddings()

    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=persist_directory,
        collection_name="rag_docs",
    )
    print(f"המקטעים נשמרו בהצלחה ב-ChromaDB בנתיב: {persist_directory}")
    return vectorstore


if __name__ == "__main__":
    docs = load_pdfs(DOCS_DIR)
    chunks = split_documents(docs, chunk_size=800, chunk_overlap=150)
    save_to_chroma(chunks)
