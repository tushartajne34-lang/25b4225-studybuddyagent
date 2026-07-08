"""Build the FAISS vector index from your course PDFs.

Run this once (and again whenever you add/remove PDFs):

    python build_index.py

It reads every PDF in course_pdfs/, splits the text into chunks, embeds them
locally, and saves the searchable index to faiss_index/.
"""
import glob

from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

import config


def build_index() -> None:
    config.PDF_DIR.mkdir(exist_ok=True)

    pdf_paths = glob.glob(str(config.PDF_DIR / "*.pdf"))
    if not pdf_paths:
        raise SystemExit(
            f"No PDFs found in {config.PDF_DIR}. "
            "Drop your notes/handouts/PYQs there and run this again."
        )

    docs = []
    for path in pdf_paths:
        docs.extend(PyPDFLoader(path).load())

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=config.CHUNK_SIZE,
        chunk_overlap=config.CHUNK_OVERLAP,
    )
    chunks = splitter.split_documents(docs)

    embeddings = HuggingFaceEmbeddings(model_name=config.EMBEDDING_MODEL)
    vectorstore = FAISS.from_documents(chunks, embeddings)
    vectorstore.save_local(str(config.INDEX_DIR))

    print(
        f"Indexed {len(chunks)} chunks from {len(docs)} pages "
        f"across {len(pdf_paths)} PDF(s). Saved to {config.INDEX_DIR}."
    )


if __name__ == "__main__":
    build_index()
