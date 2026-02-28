"""
Multi-Agent Orchestrator
Coordinates agents using message passing and state machine
Based on AI Engineering principles (Chip Huyen)
"""
from typing import Dict, List, Any, Optional
import logging

from agents import PlannerAgent, RetrieverAgent, AnswererAgent, VerifierAgent
from tools import search_index, summarize_text, format_answer
import json
from datetime import datetime

logger = logging.getLogger(__name__)


class MultiAgentOrchestrator:
    """
    Orchestrator for Multi-Agent Policy QA System.
    
    Flow:
    1. Planner: Decompose question
    2. Retriever: Fetch evidence
    3. Answerer: Synthesize answer
    4. Verifier: Verify and decide
    5. Return final result
    """
    
    def __init__(self, config: Dict[str, Any] = None):
        self.config = config or {}
        self.max_iterations = self.config.get("max_iterations", 10)
        self.max_verification_attempts = self.config.get("max_verification_attempts", 3)
        
        # Initialize agents with local model
        model_name = self.config.get("model_name", "google/flan-t5-small")
        device = self.config.get("device", "auto")
        
        self.planner = PlannerAgent(model_name=model_name, device=device)
        self.retriever = RetrieverAgent(model_name=model_name, device=device)
        self.answerer = AnswererAgent(model_name=model_name, device=device)
        self.verifier = VerifierAgent(
            model_name=model_name,
            min_confidence=self.config.get("min_confidence", 0.7),
            device=device
        )
        
        # Register tools for agents
        self._register_tools()
        
        # Conversation trace
        self.conversation_trace: List[Dict[str, Any]] = []
        self.current_state = "idle"
        
        logger.info("[Orchestrator] Initialized with 4 agents")
    
    def _register_tools(self):
        """Register tools for agents"""
        # Retriever can use search tool
        self.retriever.add_tool("search_index", search_index, "Search document index")
        
        # Answerer can use summarize and format
        self.answerer.add_tool("summarize", summarize_text, "Summarize long text")
        self.answerer.add_tool("format", format_answer, "Format answer with citations")
        
        logger.info("[Orchestrator] Tools registered")
    
    def process_question(
        self,
        question: str,
        context: Optional[Dict] = None,
        sources: Optional[List[str]] = None
    ) -> Dict[str, Any]:
        """
        Main entry point: Process a question through the multi-agent system.
        
        Args:
            question: User question
            context: Optional context (previous conversation, etc.)
            
        Returns:
            {
                "answer": str,
                "citations": List[str],
                "decision": "ACCEPT" | "REFUSE" | "ASK_CLARIFY",
                "verification_score": float,
                "conversation_trace": List[Dict],
                "metadata": Dict
            }
        """
        self.current_state = "processing"
        start_time = datetime.now()
        
        # Reset agents
        self.planner.reset()
        self.retriever.reset()
        self.answerer.reset()
        self.verifier.reset()
        self.conversation_trace = []
        
        logger.info(f"[Orchestrator] Processing question: {question[:100]}")
        
        try:
            # ============================================================
            # STEP 1: PLANNER - Decompose question
            # ============================================================
            self._log_step("PLANNER", "Starting question decomposition")
            
            plan_result = self.planner.process({"question": question})
            plan = plan_result.get("plan", {})
            sub_questions = plan_result.get("sub_questions", [question])
            needs_clarification = plan_result.get("needs_clarification", False)
            
            if needs_clarification:
                clarification_points = plan.get("clarification_points", [])
                return {
                    "answer": "",
                    "citations": [],
                    "decision": "ASK_CLARIFY",
                    "verification_score": 0.0,
                    "conversation_trace": self._get_trace(),
                    "metadata": {
                        "clarification_needed": True,
                        "clarification_points": clarification_points
                    }
                }
            
            self._log_step("PLANNER", f"Created plan with {len(sub_questions)} sub-questions")
            
            # ============================================================
            # STEP 2: RETRIEVER - Fetch evidence
            # ============================================================
            self._log_step("RETRIEVER", "Retrieving relevant documents")
            
            retrieval_result = self.retriever.process({
                "question": question,
                "sub_questions": sub_questions,
                "top_k": self.config.get("top_k", 5),
                "sources": sources or []
            })
            
            documents = retrieval_result.get("documents", [])
            citations = retrieval_result.get("citations", [])
            
            if not documents:
                # No documents found - refuse
                return {
                    "answer": "I cannot find sufficient evidence in the policy documents to answer this question.",
                    "citations": [],
                    "decision": "REFUSE",
                    "verification_score": 0.0,
                    "conversation_trace": self._get_trace(),
                    "metadata": {
                        "reason": "No documents found",
                        "retrieval_confidence": 0.0
                    }
                }
            
            self._log_step("RETRIEVER", f"Retrieved {len(documents)} documents")
            
            # ============================================================
            # STEP 3: ANSWERER - Synthesize answer
            # ============================================================
            self._log_step("ANSWERER", "Synthesizing answer from evidence")
            
            answer_result = self.answerer.process({
                "question": question,
                "documents": documents,
                "citations": citations
            })
            
            answer = answer_result.get("answer", "")
            answer_confidence = answer_result.get("confidence", 0.5)
            
            if not answer or answer_confidence < 0.3:
                return {
                    "answer": answer or "Unable to generate answer from available evidence.",
                    "citations": citations,
                    "decision": "REFUSE",
                    "verification_score": answer_confidence,
                    "conversation_trace": self._get_trace(),
                    "metadata": {
                        "reason": "Low confidence answer",
                        "answer_confidence": answer_confidence
                    }
                }
            
            self._log_step("ANSWERER", f"Generated answer (confidence: {answer_confidence:.2f})")
            
            # ============================================================
            # STEP 4: VERIFIER - Verify answer
            # ============================================================
            self._log_step("VERIFIER", "Verifying answer quality")
            
            verification_result = self.verifier.process({
                "question": question,
                "answer": answer,
                "documents": documents,
                "citations": citations,
                "answer_confidence": answer_confidence
            })
            
            raw_decision = verification_result.get("decision", "ACCEPT")
            decision = raw_decision.value if hasattr(raw_decision, 'value') else str(raw_decision)
            verification_score = verification_result.get("verification_score", 0.0)
            final_answer = verification_result.get("final_answer", answer)
            
            # Format answer with citations
            formatted_result = format_answer(final_answer, citations, answer_confidence)
            formatted_answer = formatted_result.answer
            
            # ============================================================
            # FINAL RESULT
            # ============================================================
            processing_time = (datetime.now() - start_time).total_seconds()
            
            result = {
                "answer": formatted_answer,
                "citations": citations,
                "decision": decision,
                "verification_score": verification_score,
                "verification_note": verification_result.get("verification_note", ""),
                "conversation_trace": self._get_trace(),
                "metadata": {
                    "processing_time_seconds": processing_time,
                    "question_type": str(plan_result.get("question_type", "unknown")),
                    "sub_questions_count": len(sub_questions),
                    "documents_retrieved": len(documents),
                    "answer_confidence": answer_confidence,
                    "verification_issues": verification_result.get("issues", []),
                    "information_completeness": answer_result.get("information_completeness", "unknown"),
                    "source_filters": sources or []
                }
            }
            
            self.current_state = "completed"
            logger.info(f"[Orchestrator] Completed in {processing_time:.2f}s, decision: {decision}")
            
            return result
            
        except Exception as e:
            logger.error(f"[Orchestrator] Error: {e}")
            self.current_state = "error"
            return {
                "answer": f"Error processing question: {str(e)}",
                "citations": [],
                "decision": "REFUSE",
                "verification_score": 0.0,
                "conversation_trace": self._get_trace(),
                "metadata": {"error": str(e)}
            }
    
    def _log_step(self, agent_name: str, message: str):
        """Log a step in the conversation trace"""
        entry = {
            "timestamp": datetime.now().isoformat(),
            "step": agent_name,
            "message": message,
            "state": self.current_state
        }
        self.conversation_trace.append(entry)
        logger.info(f"[{agent_name}] {message}")
    
    def _get_trace(self) -> List[Dict[str, Any]]:
        """Get full conversation trace from all agents"""
        full_trace = self.conversation_trace.copy()
        
        # Add agent-specific traces
        full_trace.extend(self.planner.get_conversation_trace())
        full_trace.extend(self.retriever.get_conversation_trace())
        full_trace.extend(self.answerer.get_conversation_trace())
        full_trace.extend(self.verifier.get_conversation_trace())
        
        # Sort by timestamp
        full_trace.sort(key=lambda x: x.get("timestamp", ""))
        
        return full_trace
    
    def reset(self):
        """Reset orchestrator for new conversation"""
        self.planner.reset()
        self.retriever.reset()
        self.answerer.reset()
        self.verifier.reset()
        self.conversation_trace = []
        self.current_state = "idle"
        logger.info("[Orchestrator] Reset")
