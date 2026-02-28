"""
Single-Agent RAG Baseline for Comparison
Simple RAG system without multi-agent coordination

Modern implementation with:
- Pydantic models
- Proper exception handling
- Type safety
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from time import perf_counter
from typing import Any

from langchain_core.prompts import ChatPromptTemplate
import warnings
warnings.filterwarnings("ignore", message=".*class.*Chroma.*was deprecated.*", category=DeprecationWarning)
from langchain_community.vectorstores import Chroma
import chromadb
from chromadb.config import Settings as ChromaSettings
from pydantic import BaseModel, Field
from sentence_transformers import SentenceTransformer

from local_llm import LocalChatLLM

logger = logging.getLogger(__name__)


# ============================================================================
# Models
# ============================================================================

class RAGResult(BaseModel):
    """Result from the RAG system."""
    answer: str
    citations: list[str] = Field(default_factory=list)
    documents_used: int = 0
    confidence: float = Field(ge=0.0, le=1.0, default=0.0)
    processing_time: float = 0.0


@dataclass
class RAGConfig:
    """Configuration for SingleAgentRAG."""
    model_name: str = "google/flan-t5-small"
    vector_db_path: str = "./data/vector_db"
    collection_name: str = "policy_documents"
    embedding_model: str = "all-MiniLM-L6-v2"
    temperature: float = 0.1
    max_tokens: int = 1500
    default_top_k: int = 5
    device: str = "auto"


# ============================================================================
# Prompts
# ============================================================================

RAG_SYSTEM_PROMPT = """You are a helpful assistant that answers questions based on provided documents.
Answer the question using ONLY the information from the documents.
Include citations in the format [Source, page X] when referencing specific information.
If the answer is not in the documents, say "I cannot find this information in the provided documents."""


class LocalEmbeddings:
    """Wrapper for SentenceTransformer to work with LangChain."""
    
    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        self.model = SentenceTransformer(model_name)
    
    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self.model.encode(texts).tolist()
    
    def embed_query(self, text: str) -> list[float]:
        return self.model.encode(text).tolist()


class SingleAgentRAG:
    """
    Single-Agent RAG Baseline.
    
    Simple RAG pipeline:
    1. Retrieve documents
    2. Generate answer directly
    
    No planning, no verification, no multi-agent coordination.
    Used as a baseline for comparison with the multi-agent system.
    
    Attributes:
        model_name: Name of the LLM model
        llm: Local LLM instance
        embeddings: SentenceTransformer embeddings for vector search
        vectorstore: ChromaDB vector store
    """
    
    def __init__(
        self,
        model_name: str = "google/flan-t5-small",
        vector_db_path: str = "./data/vector_db",
        collection_name: str = "policy_documents",
        embedding_model: str = "all-MiniLM-L6-v2",
        temperature: float = 0.1,
        max_tokens: int = 1500,
        device: str = "auto"
    ) -> None:
        self.model_name = model_name
        self.vector_db_path = vector_db_path
        self.collection_name = collection_name
        
        self.llm = LocalChatLLM(
            model_name=model_name,
            temperature=temperature,
            max_tokens=max_tokens,
            device=device
        )
        self.embeddings = LocalEmbeddings(model_name=embedding_model)
        
        # Initialize vector store with proper error handling
        self._init_vectorstore(vector_db_path)
        
        self.qa_prompt = ChatPromptTemplate.from_messages([
            ("system", RAG_SYSTEM_PROMPT),
            ("human", """Context from documents:
{context}

Question: {question}

Answer:""")
        ])
        
        logger.info(f"[SingleAgentRAG] Initialized with model {model_name}")
    
    @classmethod
    def from_config(cls, config: RAGConfig) -> "SingleAgentRAG":
        """Create instance from configuration."""
        return cls(
            model_name=config.model_name,
            vector_db_path=config.vector_db_path,
            collection_name=config.collection_name,
            embedding_model=config.embedding_model,
            temperature=config.temperature,
            max_tokens=config.max_tokens
        )
    
    def _init_vectorstore(self, path: str) -> None:
        """Initialize vector store with error handling."""
        try:
            client = chromadb.PersistentClient(
                path=path,
                settings=ChromaSettings(anonymized_telemetry=False)
            )
            self.vectorstore = Chroma(
                client=client,
                collection_name=self.collection_name,
                embedding_function=self.embeddings
            )
            doc_count = self.vectorstore._collection.count()
            logger.info(f"[SingleAgentRAG] Vector store loaded with {doc_count} documents")
        except Exception as e:
            logger.warning(f"[SingleAgentRAG] Could not load vector store: {e}")
            self.vectorstore = None
    
    def _format_context(self, docs: list) -> tuple[str, list[str]]:
        """Format documents into context string and extract citations.
        
        Args:
            docs: List of retrieved documents
            
        Returns:
            Tuple of (formatted context, list of citations)
        """
        context_parts = []
        citations = set()
        
        for i, doc in enumerate(docs):
            source = doc.metadata.get("source", "Unknown")
            page = doc.metadata.get("page", "")
            
            # Build citation
            citation = source
            if page:
                citation += f" (page {page})"
            citations.add(citation)
            
            # Build context entry
            context_parts.append(
                f"[Document {i+1} - {source}]\n{doc.page_content}"
            )
        
        return "\n\n".join(context_parts), list(citations)
    
    def process(
        self,
        question: str,
        top_k: int = 5
    ) -> dict[str, Any]:
        """
        Process question using simple RAG.
        
        Args:
            question: User question to answer
            top_k: Number of documents to retrieve
            
        Returns:
            Dictionary containing:
            - answer: Generated answer text
            - citations: List of source citations
            - documents_used: Number of documents retrieved
            - confidence: Estimated confidence score
            - processing_time: Time taken in seconds
        """
        start_time = perf_counter()
        
        if not self.vectorstore:
            return RAGResult(
                answer="Vector database not initialized. Please run: python load_documents.py",
                processing_time=perf_counter() - start_time
            ).model_dump()
        
        try:
            if self.vectorstore._collection.count() == 0:
                return RAGResult(
                    answer="Vector database is empty. Please run: python load_documents.py",
                    processing_time=perf_counter() - start_time
                ).model_dump()
        except Exception:
            pass
        
        try:
            # Retrieve documents
            docs = self.vectorstore.similarity_search(question, k=top_k)
            
            if not docs:
                return RAGResult(
                    answer="I cannot find relevant information in the documents.",
                    processing_time=perf_counter() - start_time
                ).model_dump()
            
            # Format context and extract citations
            context, citations = self._format_context(docs)
            
            # Generate answer
            messages = self.qa_prompt.format_messages(
                context=context,
                question=question
            )
            response = self.llm.invoke(messages)
            
            # Calculate confidence based on retrieval
            confidence = min(1.0, len(docs) / top_k)
            
            result = RAGResult(
                answer=response.content,
                citations=citations,
                documents_used=len(docs),
                confidence=confidence,
                processing_time=perf_counter() - start_time
            )
            
            logger.info(
                f"[SingleAgentRAG] Processed question in {result.processing_time:.2f}s, "
                f"used {result.documents_used} docs"
            )
            
            return result.model_dump()
            
        except Exception as e:
            logger.error(f"Error in SingleAgentRAG: {e}", exc_info=True)
            return RAGResult(
                answer=f"Error processing question: {str(e)}",
                processing_time=perf_counter() - start_time
            ).model_dump()
    
    def add_documents(
        self,
        documents: list[str],
        metadatas: list[dict[str, Any]] | None = None
    ) -> int:
        """Add documents to vector store.
        
        Args:
            documents: List of document texts
            metadatas: Optional list of metadata dicts
            
        Returns:
            Number of documents added
        """
        if not documents:
            return 0
        
        metadatas = metadatas or [{} for _ in documents]
        
        try:
            if not self.vectorstore:
                # Create new vectorstore
                self.vectorstore = Chroma.from_texts(
                    texts=documents,
                    metadatas=metadatas,
                    embedding=self.embeddings,
                    persist_directory=self.vector_db_path
                )
            else:
                # Add to existing
                self.vectorstore.add_texts(
                    texts=documents,
                    metadatas=metadatas
                )
            
            logger.info(f"[SingleAgentRAG] Added {len(documents)} documents")
            return len(documents)
            
        except Exception as e:
            logger.error(f"Failed to add documents: {e}")
            return 0
    
    def get_document_count(self) -> int:
        """Get number of documents in vector store."""
        if not self.vectorstore:
            return 0
        try:
            return self.vectorstore._collection.count()
        except Exception:
            return 0
