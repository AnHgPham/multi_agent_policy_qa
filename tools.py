"""
Tools for Multi-Agent Policy QA System
======================================
All tools consolidated into a single module.

Tools:
- Search tools: search_index, search_by_keyword, extract_keywords
- Summarize tools: summarize_text, summarize_documents, batch_summarize
- Format tools: format_answer, format_verification_report, format_conversation_trace

Based on AI Engineering principles (Chip Huyen)
"""
from __future__ import annotations

import logging
import re
from collections import Counter
from functools import lru_cache
from dataclasses import dataclass
from datetime import datetime
from enum import Enum
from typing import Any, Callable

import chromadb
from chromadb.config import Settings as ChromaSettings
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field
from sentence_transformers import SentenceTransformer
import torch

from local_llm import LocalChatLLM

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


# =============================================================================
# SEARCH TOOLS
# =============================================================================

class SearchResult(BaseModel):
    """Result from a search operation."""
    id: str
    text: str
    score: float = Field(ge=0.0, le=1.0)
    metadata: dict[str, Any] = Field(default_factory=dict)
    source: str = ""


class SearchFilters(BaseModel):
    """Filters for search operations."""
    source: str | None = None
    date_from: str | None = None
    date_to: str | None = None
    category: str | None = None
    min_score: float = Field(default=0.0, ge=0.0, le=1.0)


# Module-level cache for embedding model
@lru_cache(maxsize=4)
def _get_embedding_model(
    model_name: str = "all-MiniLM-L6-v2",
    device: str = "auto"
) -> SentenceTransformer:
    """Get or create embedding model (cached)."""
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    return SentenceTransformer(model_name, device=device)


def search_index(
    query: str,
    collection_name: str = "policy_documents",
    vector_db_path: str = "./data/vector_db",
    top_k: int = 5,
    filters: SearchFilters | None = None,
    embedding_model_name: str = "all-MiniLM-L6-v2",
    device: str = "auto"
) -> list[SearchResult]:
    """
    Search the vector index for relevant documents.
    
    Args:
        query: The search query
        collection_name: Name of the ChromaDB collection
        vector_db_path: Path to the vector database
        top_k: Number of results to return
        filters: Optional filters to apply
        embedding_model_name: Name of the embedding model
    
    Returns:
        List of SearchResult objects
    """
    if not query or not query.strip():
        logger.warning("Empty query provided")
        return []
    
    try:
        # Initialize client and collection
        client = chromadb.PersistentClient(
            path=vector_db_path,
            settings=ChromaSettings(anonymized_telemetry=False)
        )
        
        try:
            collection = client.get_collection(collection_name)
        except Exception:
            logger.warning(f"Collection '{collection_name}' not found")
            return []
        
        # Get embedding model and encode query
        embedding_model = _get_embedding_model(embedding_model_name, device)
        query_embedding = embedding_model.encode(query).tolist()
        
        # Build where clause if filters provided
        where_clause = None
        if filters:
            conditions = []
            if filters.source:
                conditions.append({"source": filters.source})
            if filters.category:
                conditions.append({"category": filters.category})
            if conditions:
                where_clause = {"$and": conditions} if len(conditions) > 1 else conditions[0]
        
        # Execute query
        results = collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k,
            where=where_clause
        )
        
        # Process results
        search_results: list[SearchResult] = []
        
        if results["ids"] and results["ids"][0]:
            for i, doc_id in enumerate(results["ids"][0]):
                distance = results["distances"][0][i] if results.get("distances") else 0.5
                score = max(0.0, min(1.0, 1.0 - distance))
                
                # Apply min_score filter
                if filters and score < filters.min_score:
                    continue
                
                metadata = results["metadatas"][0][i] if results.get("metadatas") else {}
                
                search_results.append(SearchResult(
                    id=doc_id,
                    text=results["documents"][0][i],
                    score=score,
                    metadata=metadata,
                    source=metadata.get("source", "Unknown")
                ))
        
        logger.info(f"Search found {len(search_results)} results for query: {query[:50]}...")
        return search_results
        
    except Exception as e:
        logger.error(f"Search error: {e}")
        return []


def search_by_keyword(
    keywords: list[str],
    collection_name: str = "policy_documents",
    vector_db_path: str = "./data/vector_db",
    top_k: int = 5,
    combine_method: str = "or"
) -> list[SearchResult]:
    """
    Search by multiple keywords.
    
    Args:
        keywords: List of keywords to search
        collection_name: Name of the ChromaDB collection
        vector_db_path: Path to the vector database
        top_k: Number of results per keyword
        combine_method: How to combine results ('or' or 'and')
    
    Returns:
        List of SearchResult objects
    """
    if not keywords:
        return []
    
    all_results: dict[str, SearchResult] = {}
    keyword_hits: dict[str, int] = {}
    
    for keyword in keywords:
        results = search_index(
            query=keyword,
            collection_name=collection_name,
            vector_db_path=vector_db_path,
            top_k=top_k
        )
        
        for result in results:
            if result.id in all_results:
                # Update score to max
                if result.score > all_results[result.id].score:
                    all_results[result.id] = result
                keyword_hits[result.id] = keyword_hits.get(result.id, 0) + 1
            else:
                all_results[result.id] = result
                keyword_hits[result.id] = 1
    
    # Filter based on combine method
    if combine_method == "and":
        # Only keep results that matched all keywords
        final_results = [
            r for r in all_results.values()
            if keyword_hits[r.id] == len(keywords)
        ]
    else:
        final_results = list(all_results.values())
    
    # Sort by score
    final_results.sort(key=lambda x: x.score, reverse=True)
    
    return final_results[:top_k]


# Common Vietnamese and English stop words
STOP_WORDS = frozenset({
    # English
    "the", "a", "an", "is", "are", "was", "were", "be", "been", "being",
    "have", "has", "had", "do", "does", "did", "will", "would", "could",
    "should", "may", "might", "must", "to", "of", "in", "for", "on", "with",
    "at", "by", "from", "as", "into", "through", "during", "before", "after",
    "and", "or", "but", "if", "not", "this", "that", "what", "which", "who",
    # Vietnamese
    "và", "của", "là", "có", "được", "trong", "cho", "với", "các", "những",
    "một", "để", "đã", "này", "khi", "theo", "như", "về", "từ", "bởi"
})


def extract_keywords(
    text: str,
    max_keywords: int = 10,
    min_word_length: int = 3
) -> list[str]:
    """
    Extract keywords from text using simple frequency analysis.
    
    Args:
        text: Input text
        max_keywords: Maximum number of keywords to return
        min_word_length: Minimum word length to consider
    
    Returns:
        List of keywords sorted by frequency
    """
    if not text:
        return []
    
    # Normalize and tokenize
    text_lower = text.lower()
    words = re.findall(r'\b[a-zA-Zàáạảãâầấậẩẫăằắặẳẵèéẹẻẽêềếệểễìíịỉĩòóọỏõôồốộổỗơờớợởỡùúụủũưừứựửữỳýỵỷỹđ]+\b', text_lower)
    
    # Filter
    filtered_words = [
        word for word in words
        if len(word) >= min_word_length and word not in STOP_WORDS
    ]
    
    # Count frequencies
    word_counts = Counter(filtered_words)
    
    # Return top keywords
    return [word for word, _ in word_counts.most_common(max_keywords)]


# =============================================================================
# SUMMARIZE TOOLS
# =============================================================================

class SummaryResult(BaseModel):
    """Result of a summarization operation."""
    summary: str
    original_length: int
    summary_length: int
    compression_ratio: float = Field(ge=0.0)
    key_points: list[str] = Field(default_factory=list)


class DocumentSummary(BaseModel):
    """Summary of a single document."""
    document_id: str
    title: str = ""
    summary: str
    key_points: list[str] = Field(default_factory=list)
    source: str = ""


# Module-level LLM for summarization
_summarize_llm: LocalChatLLM | None = None


def _get_summarize_llm(model_name: str = "google/flan-t5-small", device: str = "auto") -> LocalChatLLM:
    """Get or create summarization LLM (singleton pattern)."""
    global _summarize_llm
    if _summarize_llm is None:
        _summarize_llm = LocalChatLLM(
            model_name=model_name,
            temperature=0.1,
            max_tokens=500,
            device=device
        )
    return _summarize_llm


SUMMARIZE_PROMPT = ChatPromptTemplate.from_messages([
    ("system", """You are a summarization assistant. Create a concise summary of the given text.
Focus on key information and main points. Be brief but comprehensive.
Output format: A clear summary paragraph followed by key points as bullet points."""),
    ("human", "Text to summarize:\n{text}\n\nProvide a summary:")
])


def summarize_text(
    text: str,
    max_length: int = 200,
    model_name: str = "google/flan-t5-small",
    extract_key_points: bool = True,
    device: str = "auto"
) -> SummaryResult:
    """
    Summarize a piece of text using local LLM.
    
    Args:
        text: Text to summarize
        max_length: Maximum length of summary in words
        model_name: Name of the model to use
        extract_key_points: Whether to extract key points
        device: Device to run model on
    
    Returns:
        SummaryResult object
    """
    if not text or not text.strip():
        return SummaryResult(
            summary="",
            original_length=0,
            summary_length=0,
            compression_ratio=0.0,
            key_points=[]
        )
    
    original_length = len(text.split())
    
    # For very short texts, return as-is
    if original_length <= max_length:
        return SummaryResult(
            summary=text,
            original_length=original_length,
            summary_length=original_length,
            compression_ratio=1.0,
            key_points=[]
        )
    
    try:
        llm = _get_summarize_llm(model_name, device)
        messages = SUMMARIZE_PROMPT.format_messages(text=text[:3000])  # Limit input
        response = llm.invoke(messages)
        
        summary_text = response.content.strip()
        
        # Extract key points if present
        key_points = []
        if extract_key_points:
            # Look for bullet points
            bullet_patterns = [r'[•\-\*]\s*(.+)', r'\d+\.\s*(.+)']
            for pattern in bullet_patterns:
                matches = re.findall(pattern, summary_text)
                if matches:
                    key_points.extend(matches)
                    break
            
            # If key points found, extract main summary
            if key_points:
                # Remove bullet points from summary
                main_summary_lines = []
                for line in summary_text.split('\n'):
                    if not any(re.match(p, line.strip()) for p in bullet_patterns):
                        main_summary_lines.append(line)
                summary_text = ' '.join(main_summary_lines).strip()
        
        summary_length = len(summary_text.split())
        compression_ratio = summary_length / original_length if original_length > 0 else 0.0
        
        return SummaryResult(
            summary=summary_text,
            original_length=original_length,
            summary_length=summary_length,
            compression_ratio=compression_ratio,
            key_points=key_points[:5]  # Limit to 5 key points
        )
        
    except Exception as e:
        logger.error(f"Summarization error: {e}")
        # Fallback: simple truncation
        words = text.split()
        truncated = ' '.join(words[:max_length]) + '...'
        return SummaryResult(
            summary=truncated,
            original_length=original_length,
            summary_length=max_length,
            compression_ratio=max_length / original_length,
            key_points=[]
        )


def summarize_documents(
    documents: list[dict[str, Any]],
    model_name: str = "google/flan-t5-small",
    max_summary_length: int = 100,
    device: str = "auto"
) -> list[DocumentSummary]:
    """
    Summarize multiple documents.
    
    Args:
        documents: List of documents with 'id', 'text', and optional 'metadata'
        model_name: Name of the model to use
        max_summary_length: Maximum summary length per document
        device: Device to run model on
    
    Returns:
        List of DocumentSummary objects
    """
    summaries = []
    
    for doc in documents:
        doc_id = doc.get("id", f"doc_{len(summaries)}")
        text = doc.get("text", "")
        metadata = doc.get("metadata", {})
        
        if not text:
            continue
        
        result = summarize_text(
            text=text,
            max_length=max_summary_length,
            model_name=model_name,
            device=device
        )
        
        summaries.append(DocumentSummary(
            document_id=doc_id,
            title=metadata.get("title", ""),
            summary=result.summary,
            key_points=result.key_points,
            source=metadata.get("source", "")
        ))
    
    return summaries


def batch_summarize(
    texts: list[str],
    model_name: str = "google/flan-t5-small",
    max_length: int = 100,
    device: str = "auto"
) -> list[SummaryResult]:
    """
    Summarize multiple texts in batch.
    
    Args:
        texts: List of texts to summarize
        model_name: Name of the model to use
        max_length: Maximum summary length
        device: Device to run model on
    
    Returns:
        List of SummaryResult objects
    """
    return [
        summarize_text(text, max_length, model_name, device=device)
        for text in texts
    ]


# =============================================================================
# FORMAT TOOLS
# =============================================================================

class CitationStyle(str, Enum):
    """Citation formatting styles."""
    INLINE = "inline"
    FOOTNOTE = "footnote"
    NUMBERED = "numbered"
    AUTHOR_DATE = "author_date"


class FormattedAnswer(BaseModel):
    """Formatted answer with citations."""
    answer: str
    formatted_citations: list[str] = Field(default_factory=list)
    citation_style: CitationStyle = CitationStyle.INLINE
    confidence_display: str = ""
    metadata: dict[str, Any] = Field(default_factory=dict)


class VerificationReport(BaseModel):
    """Formatted verification report."""
    decision: str
    score_display: str
    issues_formatted: list[str] = Field(default_factory=list)
    recommendation: str = ""
    timestamp: str = ""


def format_answer(
    answer: str,
    citations: list[str],
    confidence: float,
    citation_style: CitationStyle = CitationStyle.INLINE,
    include_confidence: bool = True
) -> FormattedAnswer:
    """
    Format an answer with citations and confidence.
    
    Args:
        answer: The answer text
        citations: List of citation sources
        confidence: Confidence score (0-1)
        citation_style: Style for formatting citations
        include_confidence: Whether to include confidence display
    
    Returns:
        FormattedAnswer object
    """
    # Format citations based on style
    formatted_citations = []
    
    match citation_style:
        case CitationStyle.INLINE:
            for i, citation in enumerate(citations):
                formatted_citations.append(f"[{i+1}] {citation}")
        
        case CitationStyle.FOOTNOTE:
            for i, citation in enumerate(citations):
                formatted_citations.append(f"^{i+1} {citation}")
        
        case CitationStyle.NUMBERED:
            for i, citation in enumerate(citations):
                formatted_citations.append(f"{i+1}. {citation}")
        
        case CitationStyle.AUTHOR_DATE:
            for citation in citations:
                # Extract author/source and add year if available
                parts = citation.split("(")
                if len(parts) > 1:
                    formatted_citations.append(citation)
                else:
                    formatted_citations.append(f"({citation})")
    
    # Format confidence
    confidence_display = ""
    if include_confidence:
        if confidence >= 0.8:
            confidence_display = f"High confidence ({confidence:.0%})"
        elif confidence >= 0.5:
            confidence_display = f"Medium confidence ({confidence:.0%})"
        else:
            confidence_display = f"Low confidence ({confidence:.0%})"
    
    return FormattedAnswer(
        answer=answer,
        formatted_citations=formatted_citations,
        citation_style=citation_style,
        confidence_display=confidence_display,
        metadata={"raw_confidence": confidence}
    )


def format_verification_report(
    decision: str,
    score: float,
    issues: list[str],
    citation_check: str = "",
    evidence_alignment: str = ""
) -> VerificationReport:
    """
    Format a verification report.
    
    Args:
        decision: The verification decision
        score: Verification score (0-1)
        issues: List of issues found
        citation_check: Result of citation check
        evidence_alignment: Result of evidence alignment check
    
    Returns:
        VerificationReport object
    """
    # Format score
    if score >= 0.8:
        score_display = f"✓ High quality ({score:.0%})"
    elif score >= 0.5:
        score_display = f"~ Acceptable ({score:.0%})"
    else:
        score_display = f"✗ Low quality ({score:.0%})"
    
    # Format issues
    issues_formatted = []
    for issue in issues:
        issues_formatted.append(f"• {issue}")
    
    # Generate recommendation
    recommendation = ""
    match decision.upper():
        case "ACCEPT":
            recommendation = "Answer meets quality standards."
        case "REFUSE":
            recommendation = "Answer needs improvement. Consider revising based on issues."
        case "ASK_CLARIFY":
            recommendation = "Clarification needed before final answer."
        case _:
            recommendation = f"Decision: {decision}"
    
    # Add check results to issues if provided
    if citation_check:
        issues_formatted.append(f"• Citation check: {citation_check}")
    if evidence_alignment:
        issues_formatted.append(f"• Evidence alignment: {evidence_alignment}")
    
    return VerificationReport(
        decision=decision,
        score_display=score_display,
        issues_formatted=issues_formatted,
        recommendation=recommendation,
        timestamp=datetime.now().isoformat()
    )


def format_conversation_trace(
    trace: list[dict[str, Any]],
    include_timestamps: bool = True,
    include_metadata: bool = False,
    max_content_length: int = 200
) -> str:
    """
    Format a conversation trace for display.
    
    Args:
        trace: List of trace entries
        include_timestamps: Whether to include timestamps
        include_metadata: Whether to include metadata
        max_content_length: Maximum content length before truncation
    
    Returns:
        Formatted trace string
    """
    if not trace:
        return "No conversation trace available."
    
    lines = ["=" * 60, "CONVERSATION TRACE", "=" * 60]
    
    for i, entry in enumerate(trace):
        # Header
        agent = entry.get("agent", "Unknown")
        entry_type = entry.get("type", "unknown")
        state = entry.get("state", "")
        
        header_parts = [f"[{i+1}] {agent}"]
        
        if include_timestamps:
            timestamp = entry.get("timestamp", "")
            if timestamp:
                # Shorten timestamp
                try:
                    dt = datetime.fromisoformat(timestamp)
                    header_parts.append(dt.strftime("%H:%M:%S"))
                except (ValueError, TypeError):
                    pass
        
        header_parts.append(f"({entry_type})")
        if state:
            header_parts.append(f"[{state}]")
        
        lines.append(" | ".join(header_parts))
        
        # Content
        content = entry.get("content", "")
        if content:
            if isinstance(content, dict):
                content_str = str(content)
            else:
                content_str = str(content)
            
            if len(content_str) > max_content_length:
                content_str = content_str[:max_content_length] + "..."
            
            lines.append(f"  {content_str}")
        
        # Metadata
        if include_metadata:
            metadata = entry.get("metadata", {})
            if metadata:
                lines.append(f"  Metadata: {metadata}")
        
        lines.append("-" * 40)
    
    lines.append("=" * 60)
    return "\n".join(lines)


# =============================================================================
# EXPORTS
# =============================================================================

__all__ = [
    # Search
    "SearchResult", "SearchFilters",
    "search_index", "search_by_keyword", "extract_keywords",
    # Summarize
    "SummaryResult", "DocumentSummary",
    "summarize_text", "summarize_documents", "batch_summarize",
    # Format
    "CitationStyle", "FormattedAnswer", "VerificationReport",
    "format_answer", "format_verification_report", "format_conversation_trace",
]
