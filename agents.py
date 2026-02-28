"""
Multi-Agent System for Policy QA
================================
All agents consolidated into a single module.

Agents:
- BaseAgent: Abstract base class for all agents
- PlannerAgent: Decomposes complex questions
- RetrieverAgent: Retrieves relevant documents
- AnswererAgent: Synthesizes answers from evidence
- VerifierAgent: Verifies answer quality

Based on AI Engineering principles (Chip Huyen)
"""
from __future__ import annotations

import json
import logging
import re
from functools import lru_cache
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum, auto
from typing import Any, Callable, Literal, Protocol, TypeAlias, TypedDict

import chromadb
from chromadb.config import Settings as ChromaSettings
# ChromaDB exceptions - handle collection not found via generic Exception
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field, field_validator, computed_field
from sentence_transformers import SentenceTransformer
import torch

from local_llm import LocalChatLLM

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


@lru_cache(maxsize=4)
def _get_embedding_model(model_name: str, device: str) -> SentenceTransformer:
    """Get cached embedding model to avoid reloading."""
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    return SentenceTransformer(model_name, device=device)


# =============================================================================
# TYPE ALIASES & ENUMS
# =============================================================================

ToolFunction: TypeAlias = Callable[..., Any]
Metadata: TypeAlias = dict[str, Any]


class AgentState(Enum):
    """Enum representing possible agent states."""
    IDLE = auto()
    PROCESSING = auto()
    CALLING_TOOL = auto()
    COMPLETED = auto()
    ERROR = auto()
    
    def __str__(self) -> str:
        return self.name.lower()


class QuestionType(str, Enum):
    """Types of questions the planner can handle."""
    SIMPLE = "simple"
    COMPLEX = "complex"
    MULTI_HOP = "multi_hop"


class InformationCompleteness(str, Enum):
    """Level of information completeness in the answer."""
    COMPLETE = "complete"
    PARTIAL = "partial"
    INSUFFICIENT = "insufficient"


class VerificationDecision(str, Enum):
    """Possible verification decisions."""
    ACCEPT = "ACCEPT"
    REFUSE = "REFUSE"
    ASK_CLARIFY = "ASK_CLARIFY"


class CheckResult(str, Enum):
    """Result of a verification check."""
    PASS = "pass"
    FAIL = "fail"
    PARTIAL = "partial"


class EvidenceAlignment(str, Enum):
    """How well the answer aligns with evidence."""
    ALIGNED = "aligned"
    PARTIAL = "partial"
    MISALIGNED = "misaligned"


# =============================================================================
# SHARED DATA STRUCTURES
# =============================================================================

class LogEntry(TypedDict):
    """Type definition for log entries."""
    timestamp: str
    agent: str
    type: str
    content: Any
    state: str
    metadata: Metadata


@dataclass
class Tool:
    """Dataclass representing a tool available to an agent."""
    name: str
    function: ToolFunction
    description: str
    
    def execute(self, **kwargs: Any) -> Any:
        return self.function(**kwargs)


@dataclass
class AgentConfig:
    """Configuration for an agent."""
    name: str
    role: str
    model_name: str = "google/flan-t5-small"
    max_memory_entries: int = 100
    enable_logging: bool = True
    device: str = "auto"


# =============================================================================
# BASE AGENT
# =============================================================================

class AgentProtocol(Protocol):
    """Protocol defining the interface for agents."""
    def process(self, input_data: dict[str, Any]) -> dict[str, Any]: ...
    def reset(self) -> None: ...


class BaseAgent(ABC):
    """
    Base class for all agents in the multi-agent system.
    
    Each agent has:
    - Role: Specific function (Planner, Retriever, Answerer, Verifier)
    - Tools: Functions the agent can call
    - Memory: Conversation history with configurable limit
    - State: Current status using AgentState enum
    """
    
    __slots__ = (
        "name", "role", "model_name", "_tools", "_memory",
        "_state", "_conversation_log", "_max_memory_entries", "_enable_logging"
    )
    
    def __init__(
        self,
        name: str,
        role: str,
        model_name: str = "google/flan-t5-small",
        max_memory_entries: int = 100,
        enable_logging: bool = True
    ) -> None:
        self.name = name
        self.role = role
        self.model_name = model_name
        self._tools: dict[str, Tool] = {}
        self._memory: list[LogEntry] = []
        self._state = AgentState.IDLE
        self._conversation_log: list[LogEntry] = []
        self._max_memory_entries = max_memory_entries
        self._enable_logging = enable_logging
    
    @property
    def state(self) -> AgentState:
        return self._state
    
    @state.setter
    def state(self, value: AgentState | str) -> None:
        if isinstance(value, str):
            try:
                self._state = AgentState[value.upper()]
            except KeyError:
                self._state = AgentState.PROCESSING
        else:
            self._state = value
    
    @property
    def memory(self) -> list[LogEntry]:
        return self._memory.copy()
    
    @property
    def tools(self) -> dict[str, Tool]:
        return self._tools
    
    def add_tool(self, tool_name: str, tool_func: ToolFunction, description: str) -> None:
        tool = Tool(name=tool_name, function=tool_func, description=description)
        self._tools[tool_name] = tool
        if self._enable_logging:
            logger.info(f"[{self.name}] Added tool: {tool_name}")
    
    def log_interaction(self, message_type: str, content: Any, metadata: Metadata | None = None) -> LogEntry:
        log_entry: LogEntry = {
            "timestamp": datetime.now().isoformat(),
            "agent": self.name,
            "type": message_type,
            "content": content,
            "state": str(self._state),
            "metadata": metadata or {}
        }
        self._conversation_log.append(log_entry)
        self._memory.append(log_entry)
        if len(self._memory) > self._max_memory_entries:
            self._memory = self._memory[-self._max_memory_entries:]
        return log_entry
    
    @abstractmethod
    def process(self, input_data: dict[str, Any]) -> dict[str, Any]:
        raise NotImplementedError("Subclasses must implement process()")
    
    def call_tool(self, tool_name: str, **kwargs: Any) -> Any:
        if tool_name not in self._tools:
            raise ValueError(f"Tool '{tool_name}' not available for {self.name}")
        self.log_interaction("tool_call", {"tool": tool_name, "args": kwargs})
        self._state = AgentState.CALLING_TOOL
        try:
            result = self._tools[tool_name].execute(**kwargs)
            self.log_interaction("tool_result", {"tool": tool_name, "result": str(result)[:200]})
            self._state = AgentState.IDLE
            return result
        except Exception as e:
            self._state = AgentState.ERROR
            raise
    
    def get_conversation_trace(self) -> list[LogEntry]:
        return self._conversation_log.copy()
    
    def reset(self) -> None:
        self._memory.clear()
        self._conversation_log.clear()
        self._state = AgentState.IDLE


# =============================================================================
# PLANNER AGENT
# =============================================================================

class PlanOutput(BaseModel):
    """Validated output structure from the planner."""
    question_type: QuestionType = Field(default=QuestionType.SIMPLE)
    sub_questions: list[str] = Field(default_factory=list)
    information_needed: list[str] = Field(default_factory=list)
    execution_plan: list[str] = Field(default_factory=list)
    needs_clarification: bool = Field(default=False)
    clarification_points: list[str] = Field(default_factory=list)
    
    @field_validator("sub_questions", mode="before")
    @classmethod
    def ensure_list(cls, v: Any) -> list[str]:
        if v is None: return []
        if isinstance(v, str): return [v]
        return list(v)


class PlannerInput(BaseModel):
    question: str = Field(..., min_length=1)
    context: dict[str, Any] = Field(default_factory=dict)


class PlannerResult(BaseModel):
    plan: PlanOutput
    question_type: QuestionType
    needs_clarification: bool
    confidence: float = Field(ge=0.0, le=1.0)
    sub_questions: list[str]
    execution_plan: list[str]


PLANNING_PROMPT = """You are a Planner Agent for a Policy QA system.
Decompose complex questions into simpler sub-questions.

Output JSON only:
{{"question_type": "simple"|"complex"|"multi_hop", "sub_questions": [...], "execution_plan": [...], "needs_clarification": true/false}}"""


class PlannerAgent(BaseAgent):
    """Planner Agent: Decomposes complex questions into sub-questions."""
    
    def __init__(self, model_name: str = "google/flan-t5-small", temperature: float = 0.1,
                 max_tokens: int = 1000, device: str = "auto") -> None:
        super().__init__(name="Planner", role="Question Decomposition", model_name=model_name)
        self.llm = LocalChatLLM(model_name=model_name, temperature=temperature, 
                                 max_tokens=max_tokens, device=device)
        self.prompt = ChatPromptTemplate.from_messages([
            ("system", PLANNING_PROMPT),
            ("human", "Question: {question}\n\nAnalyze and output JSON only.")
        ])
    
    def _parse_response(self, content: str) -> PlanOutput:
        cleaned = content.strip()
        if "```json" in cleaned:
            cleaned = cleaned.split("```json")[1].split("```")[0].strip()
        try:
            start, end = cleaned.find("{"), cleaned.rfind("}") + 1
            if start != -1 and end > start:
                return PlanOutput.model_validate(json.loads(cleaned[start:end]))
        except (json.JSONDecodeError, ValueError):
            pass
        return PlanOutput()
    
    def process(self, input_data: dict[str, Any]) -> dict[str, Any]:
        validated = PlannerInput.model_validate(input_data)
        self.state = AgentState.PROCESSING
        self.log_interaction("input", {"question": validated.question})
        
        try:
            messages = self.prompt.format_messages(question=validated.question)
            response = self.llm.invoke(messages)
            plan = self._parse_response(response.content)
            if not plan.sub_questions:
                plan.sub_questions = [validated.question]
            
            result = PlannerResult(
                plan=plan, question_type=plan.question_type,
                needs_clarification=plan.needs_clarification, confidence=0.9,
                sub_questions=plan.sub_questions, execution_plan=plan.execution_plan
            )
            self.state = AgentState.COMPLETED
            return result.model_dump()
        except Exception as e:
            logger.error(f"Error in Planner: {e}")
            self.state = AgentState.ERROR
            raise


# =============================================================================
# RETRIEVER AGENT
# =============================================================================

class RetrievedDocument(BaseModel):
    id: str
    text: str
    metadata: dict[str, Any] = Field(default_factory=dict)
    score: float = Field(ge=0.0, le=1.0, default=0.5)
    query: str = ""


class RetrieverInput(BaseModel):
    question: str = Field(default="")
    sub_questions: list[str] = Field(default_factory=list)
    top_k: int = Field(default=5, ge=1, le=50)
    sources: list[str] = Field(default_factory=list)
    
    def get_search_queries(self) -> list[str]:
        queries = []
        if self.question: queries.append(self.question)
        queries.extend(self.sub_questions)
        return queries


class RetrieverResult(BaseModel):
    documents: list[RetrievedDocument] = Field(default_factory=list)
    citations: list[str] = Field(default_factory=list)
    total_found: int = Field(ge=0, default=0)
    confidence: float = Field(ge=0.0, le=1.0, default=0.0)


class RetrieverAgent(BaseAgent):
    """Retriever Agent: Searches and retrieves relevant policy documents."""
    
    def __init__(self, model_name: str = "google/flan-t5-small", 
                 vector_db_path: str = "./data/vector_db",
                 embedding_model_name: str = "all-MiniLM-L6-v2",
                 collection_name: str = "policy_documents",
                 device: str = "auto") -> None:
        super().__init__(name="Retriever", role="Document Retrieval", model_name=model_name)
        self.vector_db_path = vector_db_path
        self.collection_name = collection_name
        self.device = device
        self.embedding_model = _get_embedding_model(embedding_model_name, device)
        self._init_vector_db()
    
    def _init_vector_db(self) -> None:
        self.client = chromadb.PersistentClient(
            path=self.vector_db_path,
            settings=ChromaSettings(anonymized_telemetry=False)
        )
        try:
            self.collection = self.client.get_collection(self.collection_name)
        except (ValueError, Exception) as e:
            self.collection = self.client.create_collection(name=self.collection_name)
    
    def _embed_query(self, query: str) -> list[float]:
        return self.embedding_model.encode(query).tolist()
    
    def _format_citation(self, metadata: dict[str, Any]) -> str:
        source = metadata.get("source", "Unknown")
        page = metadata.get("page", "")
        return f"{source} (page {page})" if page else source

    def _build_where(self, sources: list[str]) -> dict[str, Any] | None:
        if not sources:
            return None
        if len(sources) == 1:
            return {"source": sources[0]}
        return {"$or": [{"source": s} for s in sources]}
    
    def _search(
        self,
        query: str,
        top_k: int,
        seen_ids: set[str],
        where: dict[str, Any] | None
    ) -> list[RetrievedDocument]:
        docs = []
        try:
            results = self.collection.query(
                query_embeddings=[self._embed_query(query)],
                n_results=top_k,
                where=where
            )
            if results["ids"] and results["ids"][0]:
                for i, doc_id in enumerate(results["ids"][0]):
                    if doc_id in seen_ids: continue
                    seen_ids.add(doc_id)
                    distance = results["distances"][0][i] if results.get("distances") else 0.5
                    docs.append(RetrievedDocument(
                        id=doc_id, text=results["documents"][0][i],
                        metadata=results["metadatas"][0][i] if results.get("metadatas") else {},
                        score=max(0.0, min(1.0, 1.0 - distance)), query=query
                    ))
        except Exception as e:
            logger.warning(f"Search failed: {e}")
        return docs

    def _keyword_overlap_score(self, query: str, text: str) -> float:
        query_words = {w for w in re.findall(r"\b[a-z]{3,}\b", query.lower()) if w not in STOP_WORDS}
        if not query_words:
            return 0.0
        text_words = {w for w in re.findall(r"\b[a-z]{3,}\b", text.lower()) if w not in STOP_WORDS}
        if not text_words:
            return 0.0
        return len(query_words & text_words) / len(query_words)
    
    def process(self, input_data: dict[str, Any]) -> dict[str, Any]:
        validated = RetrieverInput.model_validate(input_data)
        queries = validated.get_search_queries()
        if not queries:
            raise ValueError("At least one question required")
        
        self.state = AgentState.PROCESSING
        where = self._build_where(validated.sources)
        all_docs, seen_ids = [], set()
        for query in queries:
            if query.strip():
                all_docs.extend(self._search(query, validated.top_k, seen_ids, where))

        # Lightweight rerank to improve relevance (hybrid embedding + keyword overlap)
        for doc in all_docs:
            overlap = self._keyword_overlap_score(doc.query, doc.text)
            doc.score = max(0.0, min(1.0, 0.7 * doc.score + 0.3 * overlap))
        
        all_docs.sort(key=lambda x: x.score, reverse=True)
        top_docs = all_docs[:validated.top_k]
        citations = list({self._format_citation(doc.metadata) for doc in top_docs})
        
        self.state = AgentState.COMPLETED
        return {
            "documents": [doc.model_dump() for doc in top_docs],
            "citations": citations,
            "total_found": len(all_docs),
            "confidence": min(1.0, len(top_docs) / validated.top_k) if top_docs else 0.0
        }
    
    def add_documents(self, documents: list[dict[str, Any]], batch_size: int = 100) -> int:
        if not documents: return 0
        added = 0
        for start in range(0, len(documents), batch_size):
            batch = documents[start:start + batch_size]
            try:
                texts = [d["text"] for d in batch]
                self.collection.add(
                    embeddings=self.embedding_model.encode(texts).tolist(),
                    documents=texts,
                    metadatas=[d.get("metadata", {}) for d in batch],
                    ids=[d.get("id", f"doc_{start+i}") for i, d in enumerate(batch)]
                )
                added += len(batch)
            except Exception as e:
                logger.error(f"Failed to add batch: {e}")
        return added
    
    def get_document_count(self) -> int:
        return self.collection.count()


# =============================================================================
# ANSWERER AGENT
# =============================================================================

class LLMAnswerOutput(BaseModel):
    answer: str = Field(default="")
    confidence: float = Field(default=0.7, ge=0.0, le=1.0)
    citations_used: list[str] = Field(default_factory=list)
    information_completeness: InformationCompleteness = Field(default=InformationCompleteness.COMPLETE)
    conflicts_detected: bool = Field(default=False)


class AnswererInput(BaseModel):
    question: str = Field(..., min_length=1)
    documents: list[dict[str, Any]] = Field(default_factory=list)
    citations: list[str] = Field(default_factory=list)
    max_documents: int = Field(default=5, ge=1, le=20)


class AnswererResult(BaseModel):
    answer: str
    citations: list[str]
    confidence: float = Field(ge=0.0, le=1.0)
    information_completeness: InformationCompleteness
    conflicts_detected: bool


ANSWERER_PROMPT = """You are an Answerer Agent for a Policy QA system.
Synthesize a clear answer from retrieved documents. Include citations.
Output JSON: {{"answer": "...", "confidence": 0.0-1.0, "information_completeness": "complete"|"partial"|"insufficient"}}"""


class AnswererAgent(BaseAgent):
    """Answerer Agent: Synthesizes final answer from retrieved evidence."""
    
    def __init__(self, model_name: str = "google/flan-t5-small", temperature: float = 0.1,
                 max_tokens: int = 1500, device: str = "auto") -> None:
        super().__init__(name="Answerer", role="Answer Synthesis", model_name=model_name)
        self.llm = LocalChatLLM(model_name=model_name, temperature=temperature,
                                 max_tokens=max_tokens, device=device)
        self.prompt = ChatPromptTemplate.from_messages([
            ("system", ANSWERER_PROMPT),
            ("human", "Question: {question}\n\nDocuments:\n{documents}\n\nOutput JSON only.")
        ])
    
    def _format_docs(self, documents: list[dict[str, Any]], max_docs: int = 5) -> str:
        parts = []
        for i, doc in enumerate(documents[:max_docs]):
            meta = doc.get("metadata", {})
            source = meta.get("source", f"Doc {i+1}")
            parts.append(f"[{source}]\n{doc.get('text', '')}")
        return "\n\n".join(parts)
    
    def _parse_response(self, content: str) -> LLMAnswerOutput:
        json_str = content.strip()
        if "```json" in json_str:
            json_str = re.search(r"```json\s*([\s\S]*?)\s*```", json_str).group(1) if re.search(r"```json\s*([\s\S]*?)\s*```", json_str) else json_str
        try:
            start, end = json_str.find("{"), json_str.rfind("}") + 1
            if start != -1 and end > start:
                return LLMAnswerOutput.model_validate(json.loads(json_str[start:end]))
        except:
            pass
        return LLMAnswerOutput(answer=content, confidence=0.5)
    
    def process(self, input_data: dict[str, Any]) -> dict[str, Any]:
        validated = AnswererInput.model_validate(input_data)
        self.state = AgentState.PROCESSING
        
        docs_text = self._format_docs(validated.documents, validated.max_documents)
        if not docs_text:
            self.state = AgentState.COMPLETED
            return AnswererResult(
                answer="Cannot find sufficient evidence.", citations=[],
                confidence=0.0, information_completeness=InformationCompleteness.INSUFFICIENT,
                conflicts_detected=False
            ).model_dump()
        
        try:
            messages = self.prompt.format_messages(question=validated.question, documents=docs_text)
            response = self.llm.invoke(messages)
            parsed = self._parse_response(response.content)
            
            self.state = AgentState.COMPLETED
            return AnswererResult(
                answer=parsed.answer, citations=validated.citations or parsed.citations_used,
                confidence=parsed.confidence, information_completeness=parsed.information_completeness,
                conflicts_detected=parsed.conflicts_detected
            ).model_dump()
        except Exception as e:
            self.state = AgentState.ERROR
            return AnswererResult(
                answer=f"Error: {e}", citations=[], confidence=0.0,
                information_completeness=InformationCompleteness.INSUFFICIENT, conflicts_detected=False
            ).model_dump()


# =============================================================================
# VERIFIER AGENT
# =============================================================================

STOP_WORDS = frozenset({
    "the", "a", "an", "is", "are", "was", "were", "be", "been", "being",
    "have", "has", "had", "do", "does", "did", "will", "would", "could",
    "should", "may", "might", "must", "to", "of", "in", "for", "on", "with",
    "and", "or", "but", "if", "not", "this", "that", "what", "which", "who"
})


class VerifierInput(BaseModel):
    question: str = Field(default="")
    answer: str = Field(default="")
    documents: list[dict[str, Any]] = Field(default_factory=list)
    citations: list[str] = Field(default_factory=list)
    answer_confidence: float = Field(default=0.5, ge=0.0, le=1.0)


class LLMVerificationOutput(BaseModel):
    decision: VerificationDecision = Field(default=VerificationDecision.ACCEPT)
    verification_score: float = Field(default=0.7, ge=0.0, le=1.0)
    issues_found: list[str] = Field(default_factory=list)
    citation_check: CheckResult = Field(default=CheckResult.PARTIAL)
    evidence_alignment: EvidenceAlignment = Field(default=EvidenceAlignment.PARTIAL)


class VerifierResult(BaseModel):
    decision: VerificationDecision
    verification_score: float = Field(ge=0.0, le=1.0)
    issues: list[str] = Field(default_factory=list)
    verification_note: str
    final_answer: str
    citation_check: CheckResult
    evidence_alignment: EvidenceAlignment


VERIFIER_PROMPT = """You are a Verifier Agent. Verify answer quality and decide: ACCEPT, REFUSE, or ASK_CLARIFY.
Output JSON: {{"decision": "ACCEPT"|"REFUSE"|"ASK_CLARIFY", "verification_score": 0.0-1.0, "issues_found": [...]}}"""


class VerifierAgent(BaseAgent):
    """Verifier Agent: Verifies answer quality and decides accept/refuse."""
    
    def __init__(self, model_name: str = "google/flan-t5-small", min_confidence: float = 0.7,
                 temperature: float = 0.1, max_tokens: int = 800, device: str = "auto") -> None:
        super().__init__(name="Verifier", role="Answer Verification", model_name=model_name)
        self.min_confidence = min_confidence
        self.llm = LocalChatLLM(model_name=model_name, temperature=temperature,
                                 max_tokens=max_tokens, device=device)
        self.prompt = ChatPromptTemplate.from_messages([
            ("system", VERIFIER_PROMPT),
            ("human", "Question: {question}\nAnswer: {answer}\nCitations: {citations}\n\nVerify and output JSON.")
        ])
    
    def _check_citations(self, answer: str, citations: list[str]) -> CheckResult:
        if not citations: return CheckResult.FAIL
        answer_lower = answer.lower()
        patterns = [r"\[.*?\]", r"\(.*?\)", r"according to", r"page \d+"]
        has_format = any(re.search(p, answer_lower) for p in patterns)
        return CheckResult.PASS if has_format else CheckResult.PARTIAL
    
    def _check_alignment(self, answer: str, documents: list[dict[str, Any]]) -> EvidenceAlignment:
        if not documents: return EvidenceAlignment.MISALIGNED
        answer_words = {w for w in re.findall(r'\b[a-z]{3,}\b', answer.lower()) if w not in STOP_WORDS}
        if not answer_words: return EvidenceAlignment.PARTIAL
        evidence_text = " ".join(d.get("text", "") for d in documents[:5])
        evidence_words = {w for w in re.findall(r'\b[a-z]{3,}\b', evidence_text.lower()) if w not in STOP_WORDS}
        overlap = len(answer_words & evidence_words) / len(answer_words)
        if overlap > 0.35: return EvidenceAlignment.ALIGNED
        if overlap > 0.15: return EvidenceAlignment.PARTIAL
        return EvidenceAlignment.MISALIGNED
    
    def _parse_response(self, content: str) -> LLMVerificationOutput:
        try:
            start, end = content.find("{"), content.rfind("}") + 1
            if start != -1 and end > start:
                return LLMVerificationOutput.model_validate(json.loads(content[start:end]))
        except:
            pass
        return LLMVerificationOutput()
    
    def process(self, input_data: dict[str, Any]) -> dict[str, Any]:
        validated = VerifierInput.model_validate(input_data)
        if not validated.answer:
            return VerifierResult(
                decision=VerificationDecision.REFUSE, verification_score=0.0,
                issues=["No answer"], verification_note="No answer provided",
                final_answer="", citation_check=CheckResult.FAIL,
                evidence_alignment=EvidenceAlignment.MISALIGNED
            ).model_dump()
        
        self.state = AgentState.PROCESSING
        citation_check = self._check_citations(validated.answer, validated.citations)
        evidence_check = self._check_alignment(validated.answer, validated.documents)

        # Fast-path decisions to avoid unnecessary LLM calls
        if validated.answer_confidence < self.min_confidence:
            issues = [f"Low confidence: {validated.answer_confidence:.2f}"]
            decision = VerificationDecision.REFUSE
            note = "REFUSE | Low confidence"
            if citation_check != CheckResult.FAIL and evidence_check != EvidenceAlignment.MISALIGNED:
                decision = VerificationDecision.ASK_CLARIFY
                note = "ASK_CLARIFY | Low confidence"
            self.state = AgentState.COMPLETED
            return VerifierResult(
                decision=decision,
                verification_score=0.0,
                issues=issues,
                verification_note=note,
                final_answer=f"[{decision.value}] {validated.answer}",
                citation_check=citation_check,
                evidence_alignment=evidence_check
            ).model_dump()

        if citation_check == CheckResult.FAIL or evidence_check == EvidenceAlignment.MISALIGNED:
            issues = []
            if citation_check == CheckResult.FAIL:
                issues.append("Missing or invalid citations")
            if evidence_check == EvidenceAlignment.MISALIGNED:
                issues.append("Answer does not align with evidence")
            self.state = AgentState.COMPLETED
            return VerifierResult(
                decision=VerificationDecision.REFUSE,
                verification_score=0.0,
                issues=issues,
                verification_note="REFUSE | Heuristic check failed",
                final_answer=f"[REFUSE] {validated.answer}",
                citation_check=citation_check,
                evidence_alignment=evidence_check
            ).model_dump()

        if citation_check == CheckResult.PASS and evidence_check == EvidenceAlignment.ALIGNED:
            self.state = AgentState.COMPLETED
            return VerifierResult(
                decision=VerificationDecision.ACCEPT,
                verification_score=max(validated.answer_confidence, self.min_confidence),
                issues=[],
                verification_note="ACCEPT | Heuristic check passed",
                final_answer=validated.answer,
                citation_check=citation_check,
                evidence_alignment=evidence_check
            ).model_dump()
        
        try:
            messages = self.prompt.format_messages(
                question=validated.question, answer=validated.answer,
                citations=", ".join(validated.citations) or "None"
            )
            response = self.llm.invoke(messages)
            llm_result = self._parse_response(response.content)
            
            issues = list(llm_result.issues_found)
            decision = llm_result.decision
            
            if validated.answer_confidence < self.min_confidence:
                issues.append(f"Low confidence: {validated.answer_confidence:.2f}")
                decision = VerificationDecision.REFUSE
            
            note = f"{decision.value} | Score: {llm_result.verification_score:.2f}"
            final_answer = validated.answer if decision == VerificationDecision.ACCEPT else f"[{decision.value}] {validated.answer}"
            
            self.state = AgentState.COMPLETED
            return VerifierResult(
                decision=decision, verification_score=llm_result.verification_score,
                issues=issues, verification_note=note, final_answer=final_answer,
                citation_check=citation_check, evidence_alignment=evidence_check
            ).model_dump()
        except Exception as e:
            self.state = AgentState.ERROR
            return VerifierResult(
                decision=VerificationDecision.REFUSE, verification_score=0.0,
                issues=[str(e)], verification_note="Error", final_answer=validated.answer,
                citation_check=CheckResult.FAIL, evidence_alignment=EvidenceAlignment.MISALIGNED
            ).model_dump()


# =============================================================================
# EXPORTS
# =============================================================================

__all__ = [
    # Enums
    "AgentState", "QuestionType", "InformationCompleteness",
    "VerificationDecision", "CheckResult", "EvidenceAlignment",
    # Base
    "BaseAgent", "AgentConfig", "AgentProtocol", "Tool", "LogEntry",
    # Agents
    "PlannerAgent", "RetrieverAgent", "AnswererAgent", "VerifierAgent",
    # Models
    "PlanOutput", "PlannerResult", "RetrievedDocument", "RetrieverResult",
    "AnswererResult", "VerifierResult",
]
