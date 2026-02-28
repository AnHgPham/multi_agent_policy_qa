"""
Script to load policy documents into vector database
"""
import os
import sys
from pathlib import Path
from pypdf import PdfReader
from docx import Document
from agents import RetrieverAgent
from config import POLICY_DOCS_DIR, CHUNK_SIZE, CHUNK_OVERLAP
import logging
import argparse
import shutil

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def _chunk_text(text: str, chunk_size: int, overlap: int) -> list[str]:
    """Split text into overlapping chunks by character length."""
    if not text or not text.strip():
        return []
    if chunk_size <= 0:
        return [text.strip()]
    overlap = max(0, min(overlap, chunk_size - 1))
    step = max(1, chunk_size - overlap)
    chunks = []
    start = 0
    while start < len(text):
        chunk = text[start:start + chunk_size]
        if chunk.strip():
            chunks.append(chunk.strip())
        start += step
    return chunks


def load_pdf(file_path: str) -> list:
    """Extract text from PDF file"""
    try:
        reader = PdfReader(file_path)
        documents = []
        
        for page_num, page in enumerate(reader.pages, 1):
            text = page.extract_text()
            if text and text.strip():
                chunks = _chunk_text(text, CHUNK_SIZE, CHUNK_OVERLAP)
                for i, chunk in enumerate(chunks, 1):
                    documents.append({
                        "text": chunk,
                        "metadata": {
                            "source": os.path.basename(file_path),
                            "page": page_num,
                            "type": "pdf",
                            "chunk": i
                        },
                        "id": f"{os.path.basename(file_path)}_page_{page_num}_chunk_{i}"
                    })
        
        logger.info(f"Loaded {len(documents)} pages from {file_path}")
        return documents
        
    except Exception as e:
        logger.error(f"Error loading PDF {file_path}: {e}")
        return []


def load_docx(file_path: str) -> list:
    """Extract text from DOCX file"""
    try:
        doc = Document(file_path)
        text_parts = []
        
        for para in doc.paragraphs:
            if para.text.strip():
                text_parts.append(para.text)
        
        full_text = "\n".join(text_parts)
        if not full_text.strip():
            return []

        documents = []
        chunks = _chunk_text(full_text, CHUNK_SIZE, CHUNK_OVERLAP)
        for i, chunk in enumerate(chunks, 1):
            documents.append({
                "text": chunk,
                "metadata": {
                    "source": os.path.basename(file_path),
                    "page": 1,
                    "type": "docx",
                    "chunk": i
                },
                "id": f"{os.path.basename(file_path)}_chunk_{i}"
            })
        return documents
        
    except Exception as e:
        logger.error(f"Error loading DOCX {file_path}: {e}")
        return []


def load_txt(file_path: str, chunk_size: int = CHUNK_SIZE) -> list:
    """Extract text from TXT file and split into chunks"""
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            content = f.read()
        
        if not content.strip():
            return []
        
        documents = []
        chunks = _chunk_text(content, chunk_size, CHUNK_OVERLAP)
        for i, chunk in enumerate(chunks, 1):
            documents.append({
                "text": chunk,
                "metadata": {
                    "source": os.path.basename(file_path),
                    "page": i,
                    "type": "txt",
                    "chunk": i
                },
                "id": f"{os.path.basename(file_path)}_chunk_{i}"
            })
        
        logger.info(f"Loaded {len(documents)} chunks from {file_path}")
        return documents
        
    except Exception as e:
        logger.error(f"Error loading TXT {file_path}: {e}")
        return []


def load_all_documents(docs_dir: str = POLICY_DOCS_DIR) -> list:
    """Load all documents from directory"""
    all_docs = []
    
    if not os.path.exists(docs_dir):
        logger.warning(f"Directory {docs_dir} does not exist. Creating it...")
        os.makedirs(docs_dir, exist_ok=True)
        return all_docs
    
    # Load PDFs
    pdf_files = list(Path(docs_dir).glob("*.pdf"))
    logger.info(f"Found {len(pdf_files)} PDF files")
    for pdf_file in pdf_files:
        logger.info(f"Loading PDF: {pdf_file}")
        docs = load_pdf(str(pdf_file))
        all_docs.extend(docs)
    
    # Load DOCX
    for docx_file in Path(docs_dir).glob("*.docx"):
        docs = load_docx(str(docx_file))
        all_docs.extend(docs)
    
    # Load TXT
    for txt_file in Path(docs_dir).glob("*.txt"):
        if txt_file.name == "README.txt":
            continue  # Skip README
        docs = load_txt(str(txt_file))
        all_docs.extend(docs)
    
    logger.info(f"Total documents loaded: {len(all_docs)}")
    return all_docs


def main():
    """Main function to load documents into vector DB"""
    parser = argparse.ArgumentParser(description="Load policy documents into vector DB")
    parser.add_argument(
        "--reset",
        action="store_true",
        help="Delete existing vector DB before loading"
    )
    parser.add_argument(
        "--yes",
        action="store_true",
        help="Skip confirmation when resetting DB"
    )
    args = parser.parse_args()

    print("="*70)
    print("Loading Policy Documents into Vector Database")
    print("="*70)

    if args.reset:
        db_path = Path("./data/vector_db")
        if db_path.exists():
            if not args.yes:
                confirm = input(f"Delete existing vector DB at {db_path}? [y/N]: ").strip().lower()
                if confirm not in ("y", "yes"):
                    print("Reset cancelled.")
                    return
            shutil.rmtree(db_path, ignore_errors=True)
            print(f"Deleted vector DB at {db_path}")
    
    # Load documents
    documents = load_all_documents()
    
    if not documents:
        print("\n⚠️  No documents found!")
        print(f"Please add PDF or DOCX files to: {POLICY_DOCS_DIR}")
        return
    
    # Initialize Retriever Agent
    print("\nInitializing Retriever Agent...")
    retriever = RetrieverAgent()
    
    # Add documents to vector DB
    print(f"\nAdding {len(documents)} document chunks to vector database...")
    retriever.add_documents(documents)
    
    print("\n✅ Documents loaded successfully!")
    print(f"   Total chunks: {len(documents)}")
    print(f"   Vector DB location: {retriever.vector_db_path}")


if __name__ == "__main__":
    main()
