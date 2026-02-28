"""
Main entry point for Multi-Agent Policy QA System
Demo and testing interface
"""
import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from orchestrator import MultiAgentOrchestrator
from baseline import SingleAgentRAG
from config import *
import logging
import json

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def demo_single_question():
    """Demo: Process a single question"""
    print("\n" + "="*70)
    print("MULTI-AGENT POLICY QA - DEMO")
    print("="*70)
    
    # Initialize orchestrator
    config = {
        "model_name": MODEL_NAME,
        "max_iterations": MAX_ITERATIONS,
        "top_k": TOP_K_RETRIEVAL,
        "min_confidence": MIN_CONFIDENCE_SCORE
    }
    
    orchestrator = MultiAgentOrchestrator(config)
    
    # Example question
    question = input("\nEnter your question (or press Enter for demo): ").strip()
    if not question:
        question = "What are the eligibility requirements for the program?"
        print(f"Using demo question: {question}")
    
    print("\nProcessing through Multi-Agent System...")
    print("-" * 70)
    
    # Process question
    result = orchestrator.process_question(question)
    
    # Display results
    print("\n" + "="*70)
    print("RESULT")
    print("="*70)
    print(f"\nDecision: {result['decision']}")
    print(f"Verification Score: {result['verification_score']:.2f}")
    print(f"\nAnswer:\n{result['answer']}")
    
    if result['citations']:
        print(f"\nCitations:")
        for i, citation in enumerate(result['citations'], 1):
            print(f"  [{i}] {citation}")
    
    if result.get('verification_note'):
        print(f"\nVerification Note: {result['verification_note']}")
    
    print(f"\nProcessing Time: {result['metadata']['processing_time_seconds']:.2f}s")
    
    # Display conversation trace
    print("\n" + "="*70)
    print("CONVERSATION TRACE")
    print("="*70)
    trace = result['conversation_trace']
    for entry in trace[:10]:  # Show first 10 entries
        print(f"[{entry.get('timestamp', '')[:19]}] {entry.get('step', '')}: {entry.get('message', '')[:60]}")
    
    if len(trace) > 10:
        print(f"... and {len(trace) - 10} more entries")
    
    return result


def compare_systems():
    """Compare Multi-Agent vs Single-Agent on test questions"""
    print("\n" + "="*70)
    print("COMPARISON: Multi-Agent vs Single-Agent")
    print("="*70)
    
    # Load test questions
    test_questions = [
        "What are the eligibility requirements?",
        "How do I apply for the program?",
        "What documents are needed?",
        "What is the deadline?",
        "Who is eligible?"
    ]
    
    print(f"\nTesting on {len(test_questions)} questions...")
    
    # Initialize systems
    config = {
        "model_name": MODEL_NAME,
        "max_iterations": MAX_ITERATIONS,
        "top_k": TOP_K_RETRIEVAL
    }
    
    multi_agent = MultiAgentOrchestrator(config)
    single_agent = SingleAgentRAG(model_name=MODEL_NAME)
    
    multi_results = []
    single_results = []
    
    for i, question in enumerate(test_questions, 1):
        print(f"\n[{i}/{len(test_questions)}] {question}")
        
        # Multi-Agent
        print("  Multi-Agent: Processing...")
        ma_result = multi_agent.process_question(question)
        multi_results.append({
            "question": question,
            **ma_result
        })
        
        # Single-Agent
        print("  Single-Agent: Processing...")
        sa_result = single_agent.process(question)
        single_results.append({
            "question": question,
            **sa_result
        })
    
    # Display comparison
    print("\n" + "="*70)
    print("COMPARISON RESULTS")
    print("="*70)
    
    from evaluation import Evaluator
    evaluator = Evaluator()
    comparison_df = evaluator.compare_systems(multi_results, single_results)
    
    print(comparison_df.to_string(index=False))
    
    # Summary
    print("\n" + "="*70)
    print("SUMMARY")
    print("="*70)
    print(f"Multi-Agent Avg Time: {comparison_df['multi_agent_time'].mean():.2f}s")
    print(f"Single-Agent Avg Time: {comparison_df['single_agent_time'].mean():.2f}s")
    print(f"Multi-Agent Avg Citations: {comparison_df['multi_agent_citations'].mean():.2f}")
    print(f"Single-Agent Avg Citations: {comparison_df['single_agent_citations'].mean():.2f}")


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Multi-Agent Policy QA System")
    parser.add_argument("--mode", choices=["demo", "compare"], default="demo",
                       help="Run mode: demo (single question) or compare (evaluation)")
    
    args = parser.parse_args()
    
    if args.mode == "demo":
        demo_single_question()
    else:
        compare_systems()
