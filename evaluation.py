"""
Evaluation Metrics for Multi-Agent vs Single-Agent Comparison
"""
from typing import Dict, List, Any
import pandas as pd
import numpy as np
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import logging

logger = logging.getLogger(__name__)


class Evaluator:
    """
    Evaluator for comparing Multi-Agent vs Single-Agent systems.
    
    Metrics:
    1. Accuracy: Correct answers / Total questions
    2. Citation Correctness: Answers with proper citations / Total
    3. Refusal Precision: Correct refusals / Total refusals
    4. Latency: Average processing time
    5. Cost: Estimated API costs
    """
    
    def __init__(self):
        self.results = []
    
    def evaluate_answer(self, 
                        question: str,
                        ground_truth: str,
                        predicted_answer: str,
                        citations: List[str],
                        decision: str,
                        processing_time: float) -> Dict[str, Any]:
        """
        Evaluate a single answer.
        
        Args:
            question: Original question
            ground_truth: Expected answer (for accuracy)
            predicted_answer: Generated answer
            citations: List of citations
            decision: ACCEPT/REFUSE/ASK_CLARIFY
            processing_time: Time taken in seconds
            
        Returns:
            Evaluation metrics for this answer
        """
        # Simple accuracy (exact match or substring)
        # In real scenario, use semantic similarity or human evaluation
        answer_correct = ground_truth.lower() in predicted_answer.lower() or \
                        predicted_answer.lower() in ground_truth.lower()
        
        # Citation correctness
        has_citations = len(citations) > 0
        citation_correct = has_citations and any(
            citation.lower() in predicted_answer.lower() 
            for citation in citations
        )
        
        # Refusal precision (if decision is REFUSE, was it correct?)
        refusal_correct = None
        if decision == "REFUSE":
            # If ground truth is "cannot answer" or similar, refusal is correct
            refusal_correct = "cannot" in ground_truth.lower() or \
                            "insufficient" in ground_truth.lower() or \
                            "not found" in ground_truth.lower()
        
        result = {
            "question": question,
            "ground_truth": ground_truth,
            "predicted_answer": predicted_answer,
            "answer_correct": answer_correct,
            "has_citations": has_citations,
            "citation_correct": citation_correct,
            "decision": decision,
            "refusal_correct": refusal_correct,
            "processing_time": processing_time,
            "citations_count": len(citations)
        }
        
        self.results.append(result)
        return result
    
    def compute_metrics(self) -> Dict[str, float]:
        """
        Compute aggregate metrics from all evaluations.
        
        Returns:
            Dictionary with all metrics
        """
        if not self.results:
            return {}
        
        df = pd.DataFrame(self.results)
        
        # Accuracy
        accuracy = df["answer_correct"].mean() if "answer_correct" in df.columns else 0.0
        
        # Citation correctness
        citation_correctness = df["citation_correct"].mean() if "citation_correct" in df.columns else 0.0
        
        # Refusal precision
        refusals = df[df["decision"] == "REFUSE"]
        refusal_precision = refusals["refusal_correct"].mean() if len(refusals) > 0 and "refusal_correct" in refusals.columns else 0.0
        
        # Average processing time
        avg_latency = df["processing_time"].mean() if "processing_time" in df.columns else 0.0
        
        # Citation rate
        citation_rate = df["has_citations"].mean() if "has_citations" in df.columns else 0.0
        
        metrics = {
            "accuracy": accuracy,
            "citation_correctness": citation_correctness,
            "refusal_precision": refusal_precision,
            "avg_latency_seconds": avg_latency,
            "citation_rate": citation_rate,
            "total_questions": len(df),
            "accept_count": len(df[df["decision"] == "ACCEPT"]),
            "refuse_count": len(df[df["decision"] == "REFUSE"]),
            "ask_clarify_count": len(df[df["decision"] == "ASK_CLARIFY"])
        }
        
        return metrics
    
    def compare_systems(self, 
                       multi_agent_results: List[Dict],
                       single_agent_results: List[Dict]) -> pd.DataFrame:
        """
        Compare Multi-Agent vs Single-Agent results.
        
        Args:
            multi_agent_results: List of results from Multi-Agent system
            single_agent_results: List of results from Single-Agent system
            
        Returns:
            Comparison DataFrame
        """
        comparison_data = []
        
        for ma_result, sa_result in zip(multi_agent_results, single_agent_results):
            comparison_data.append({
                "question": ma_result.get("question", ""),
                "multi_agent_answer": ma_result.get("answer", ""),
                "single_agent_answer": sa_result.get("answer", ""),
                "multi_agent_citations": len(ma_result.get("citations", [])),
                "single_agent_citations": len(sa_result.get("citations", [])),
                "multi_agent_decision": ma_result.get("decision", "UNKNOWN"),
                "multi_agent_time": ma_result.get("metadata", {}).get("processing_time_seconds", 0),
                "single_agent_time": sa_result.get("processing_time", 0),
                "multi_agent_confidence": ma_result.get("verification_score", 0),
                "single_agent_confidence": sa_result.get("confidence", 0)
            })
        
        return pd.DataFrame(comparison_data)
    
    def generate_report(self, comparison_df: pd.DataFrame) -> str:
        """Generate human-readable comparison report"""
        report = []
        report.append("=" * 70)
        report.append("EVALUATION REPORT: Multi-Agent vs Single-Agent")
        report.append("=" * 70)
        report.append("")
        
        # Multi-Agent metrics
        ma_avg_time = comparison_df["multi_agent_time"].mean()
        ma_avg_citations = comparison_df["multi_agent_citations"].mean()
        ma_accept_rate = (comparison_df["multi_agent_decision"] == "ACCEPT").mean()
        
        # Single-Agent metrics
        sa_avg_time = comparison_df["single_agent_time"].mean()
        sa_avg_citations = comparison_df["single_agent_citations"].mean()
        
        report.append("Multi-Agent System:")
        report.append(f"  Average Processing Time: {ma_avg_time:.2f}s")
        report.append(f"  Average Citations per Answer: {ma_avg_citations:.2f}")
        report.append(f"  Accept Rate: {ma_accept_rate:.2%}")
        report.append("")
        
        report.append("Single-Agent System:")
        report.append(f"  Average Processing Time: {sa_avg_time:.2f}s")
        report.append(f"  Average Citations per Answer: {sa_avg_citations:.2f}")
        report.append("")
        
        # Comparison
        time_ratio = ma_avg_time / sa_avg_time if sa_avg_time > 0 else 0
        citation_improvement = ((ma_avg_citations - sa_avg_citations) / sa_avg_citations * 100) if sa_avg_citations > 0 else 0
        
        report.append("Comparison:")
        report.append(f"  Time Overhead: {time_ratio:.2f}x (Multi-Agent is {time_ratio:.2f}x slower)")
        report.append(f"  Citation Improvement: {citation_improvement:+.1f}%")
        report.append("")
        report.append("=" * 70)
        
        return "\n".join(report)
