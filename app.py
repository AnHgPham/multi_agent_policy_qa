"""
Streamlit UI for Multi-Agent Policy QA System
Displays agent conversation trace and results
"""
import streamlit as st
import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from orchestrator import MultiAgentOrchestrator
from baseline import SingleAgentRAG
from config import *
import json
from datetime import datetime
from pathlib import Path

# Page config
st.set_page_config(
    page_title="Multi-Agent Policy QA",
    page_icon="🤖",
    layout="wide"
)

# Initialize session state
if "orchestrator" not in st.session_state:
    config = {
        "model_name": MODEL_NAME,
        "max_iterations": MAX_ITERATIONS,
        "top_k": TOP_K_RETRIEVAL,
        "min_confidence": MIN_CONFIDENCE_SCORE
    }
    st.session_state.orchestrator = MultiAgentOrchestrator(config)
    st.session_state.single_agent = SingleAgentRAG(model_name=MODEL_NAME)
    st.session_state.history = []

# Title
st.title("🤖 Multi-Agent Policy QA + Verification")
st.markdown("**Topic 6**: Research multi-agent and build a multi-agent system for Policy QA")

# Sidebar
with st.sidebar:
    st.header("⚙️ Configuration")
    
    model_name = st.selectbox(
        "Model",
        ["google/flan-t5-small", "VietAI/vit5-large", "google/mt5-small"],
        index=0
    )
    
    top_k = st.slider("Top K Documents", 1, 10, 5)
    min_confidence = st.slider("Min Confidence", 0.0, 1.0, 0.7, 0.1)
    
    st.divider()
    
    st.header("Source Filter")
    docs_dir = Path(POLICY_DOCS_DIR)
    available_sources = []
    if docs_dir.exists():
        available_sources = sorted([p.name for p in docs_dir.iterdir() if p.is_file()])
    selected_sources = st.multiselect(
        "Restrict retrieval to selected files",
        options=available_sources,
        default=[]
    )
    
    st.divider()
    
    st.header("📊 System Info")
    st.info(f"**4 Agents**: Planner → Retriever → Answerer → Verifier")
    st.info(f"**Tools**: Search, Summarize, Format")
    
    if st.button("🔄 Reset System"):
        st.session_state.orchestrator.reset()
        st.session_state.history = []
        st.rerun()

# Main content
tab1, tab2, tab3 = st.tabs(["💬 Chat", "📊 Comparison", "📜 History"])

with tab1:
    st.header("Ask a Question")
    
    # Question input
    question = st.text_area(
        "Enter your question about policy documents:",
        height=100,
        placeholder="E.g., What are the eligibility requirements for the program?"
    )
    
    col1, col2 = st.columns(2)
    
    with col1:
        use_multi_agent = st.button("🤖 Multi-Agent", type="primary", use_container_width=True)
    
    with col2:
        use_single_agent = st.button("🔵 Single-Agent", use_container_width=True)
    
    # Process question
    if use_multi_agent and question:
        with st.spinner("Processing through Multi-Agent System..."):
            result = st.session_state.orchestrator.process_question(
                question,
                sources=selected_sources
            )
            
            # Store in history
            st.session_state.history.append({
                "timestamp": datetime.now().isoformat(),
                "question": question,
                "system": "multi-agent",
                "result": result
            })
            
            # Display result
            st.success("✅ Processing Complete!")
            
            # Decision badge
            raw_decision = result.get("decision", "UNKNOWN")
            decision = raw_decision.value if hasattr(raw_decision, 'value') else str(raw_decision)
            if decision == "ACCEPT":
                st.success(f"**Decision**: {decision} ✅")
            elif decision == "REFUSE":
                st.error(f"**Decision**: {decision} ❌")
            else:
                st.warning(f"**Decision**: {decision} ⚠️")
            
            # Answer
            st.subheader("📝 Answer")
            st.write(result.get("answer", "No answer generated"))
            
            # Citations
            citations = result.get("citations", [])
            if citations:
                st.subheader("📚 Citations")
                for i, citation in enumerate(citations, 1):
                    st.write(f"[{i}] {citation}")
            
            # Metadata
            with st.expander("📊 Metadata"):
                metadata = result.get("metadata", {})
                st.json(metadata)
            
            # Conversation Trace
            st.subheader("🔍 Conversation Trace")
            trace = result.get("conversation_trace", [])
            
            # Group by agent
            agents = {}
            for entry in trace:
                agent = entry.get("step", "Unknown")
                if agent not in agents:
                    agents[agent] = []
                agents[agent].append(entry)
            
            for agent_name, entries in agents.items():
                with st.expander(f"🤖 {agent_name} ({len(entries)} entries)"):
                    for entry in entries[:5]:  # Show first 5
                        st.text(f"[{entry.get('timestamp', '')[:19]}] {entry.get('message', '')}")
                    if len(entries) > 5:
                        st.caption(f"... and {len(entries) - 5} more entries")
    
    elif use_single_agent and question:
        with st.spinner("Processing through Single-Agent RAG..."):
            result = st.session_state.single_agent.process(question, top_k=top_k)
            
            # Store in history
            st.session_state.history.append({
                "timestamp": datetime.now().isoformat(),
                "question": question,
                "system": "single-agent",
                "result": result
            })
            
            st.success("✅ Processing Complete!")
            
            st.subheader("📝 Answer")
            st.write(result.get("answer", "No answer generated"))
            
            citations = result.get("citations", [])
            if citations:
                st.subheader("📚 Citations")
                for i, citation in enumerate(citations, 1):
                    st.write(f"[{i}] {citation}")
            
            with st.expander("📊 Metadata"):
                st.json({
                    "confidence": result.get("confidence", 0.0),
                    "documents_used": result.get("documents_used", 0)
                })

with tab2:
    st.header("📊 Multi-Agent vs Single-Agent Comparison")
    
    st.info("Run both systems on the same questions to compare performance")
    
    # Test questions
    test_questions = st.text_area(
        "Enter test questions (one per line):",
        height=150,
        value="What are the eligibility requirements?\nHow do I apply?\nWhat documents are needed?"
    )
    
    if st.button("🚀 Run Comparison"):
        questions = [q.strip() for q in test_questions.split("\n") if q.strip()]
        
        if not questions:
            st.warning("Please enter at least one question")
        else:
            progress_bar = st.progress(0)
            results = []
            
            for i, question in enumerate(questions):
                progress_bar.progress((i + 1) / len(questions))
                
                # Multi-Agent
                ma_result = st.session_state.orchestrator.process_question(question)
                
                # Single-Agent
                sa_result = st.session_state.single_agent.process(question, top_k=top_k)
                
                results.append({
                    "question": question,
                    "multi_agent": ma_result,
                    "single_agent": sa_result
                })
            
            # Display comparison table
            st.subheader("📈 Results")
            
            comparison_data = []
            for r in results:
                ma = r["multi_agent"]
                sa = r["single_agent"]
                
                raw_d = ma.get("decision", "N/A")
                ma_decision = raw_d.value if hasattr(raw_d, 'value') else str(raw_d)
                comparison_data.append({
                    "Question": r["question"][:50] + "...",
                    "MA Decision": ma_decision,
                    "MA Citations": len(ma.get("citations", [])),
                    "MA Time (s)": f"{ma.get('metadata', {}).get('processing_time_seconds', 0):.2f}",
                    "SA Citations": len(sa.get("citations", [])),
                    "SA Time (s)": f"{sa.get('processing_time', 0):.2f}"
                })
            
            st.dataframe(comparison_data, use_container_width=True)
            
            # Summary
            st.subheader("📊 Summary")
            col1, col2 = st.columns(2)
            
            with col1:
                st.metric("Multi-Agent Avg Time", 
                         f"{sum(float(d['MA Time (s)']) for d in comparison_data) / len(comparison_data):.2f}s")
                st.metric("Multi-Agent Avg Citations",
                         f"{sum(d['MA Citations'] for d in comparison_data) / len(comparison_data):.2f}")
            
            with col2:
                st.metric("Single-Agent Avg Time",
                         f"{sum(float(d['SA Time (s)']) for d in comparison_data) / len(comparison_data):.2f}s")
                st.metric("Single-Agent Avg Citations",
                         f"{sum(d['SA Citations'] for d in comparison_data) / len(comparison_data):.2f}")

with tab3:
    st.header("📜 Conversation History")
    
    if not st.session_state.history:
        st.info("No conversations yet. Start asking questions in the Chat tab!")
    else:
        for i, entry in enumerate(reversed(st.session_state.history)):
            with st.expander(f"💬 {entry['question'][:60]}... ({entry['system']})"):
                timestamp = entry.get("timestamp", "")
                st.caption(f"Time: {timestamp[:19] if timestamp else 'Unknown'}")
                st.caption(f"System: {entry['system']}")
                
                result = entry.get("result", {})
                
                if entry['system'] == "multi-agent":
                    st.write("**Answer:**")
                    st.write(result.get("answer", "N/A"))
                    raw_d = result.get('decision', 'N/A')
                    d_str = raw_d.value if hasattr(raw_d, 'value') else str(raw_d)
                    st.write(f"**Decision:** {d_str}")
                    st.write(f"**Verification Score:** {result.get('verification_score', 0):.2f}")
                else:
                    st.write("**Answer:**")
                    st.write(result.get("answer", "N/A"))
                    st.write(f"**Confidence:** {result.get('confidence', 0):.2f}")

# Footer
st.divider()
st.caption("Multi-Agent Policy QA System | Topic 6 | ESP-AIENG Project")
