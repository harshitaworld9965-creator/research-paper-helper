import streamlit as st
import sys
import os
from pathlib import Path
import time

# Add src to path
sys.path.append('src')

# Page configuration
st.set_page_config(
    page_title="Research Paper Helper",
    page_icon="📚",
    layout="wide"
)

def main():
    st.title("🧠 Research Paper Helper")
    st.markdown("### Ask questions about your research papers with AI-powered answers!")
    
    # Initialize session state
    if 'initialized' not in st.session_state:
        st.session_state.initialized = True
        st.session_state.uploaded_files = set()
    
    # Sidebar
    with st.sidebar:
        st.header("📄 Upload Papers")
        
        uploaded_file = st.file_uploader(
            "Choose a PDF file", 
            type="pdf",
            help="Upload a research paper in PDF format"
        )
        
        if uploaded_file and uploaded_file.name not in st.session_state.uploaded_files:
            with st.spinner(f"Processing {uploaded_file.name}..."):
                try:
                    # Save file
                    papers_dir = Path("research_papers")
                    papers_dir.mkdir(exist_ok=True)
                    file_path = papers_dir / uploaded_file.name
                    
                    with open(file_path, "wb") as f:
                        f.write(uploaded_file.getbuffer())
                    
                    # Import and process
                    from src.pdf_processor import ResearchPaperProcessor
                    from src.vector_store import VectorStore
                    
                    processor = ResearchPaperProcessor()
                    chunks = processor.process_paper(str(file_path))
                    
                    vector_store = VectorStore()
                    vector_store.add_paper_chunks(chunks)
                    
                    st.session_state.uploaded_files.add(uploaded_file.name)
                    st.success(f"✅ {uploaded_file.name} processed!")
                    time.sleep(2)
                    st.rerun()
                    
                except Exception as e:
                    st.error(f"❌ Error: {str(e)}")
        
        # Show available papers
        st.header("📚 Available Papers")
        try:
            from src.vector_store import VectorStore
            vector_store = VectorStore()
            papers = vector_store.list_papers()
            
            if papers:
                for paper in papers:
                    st.write(f"• {paper}")
            else:
                st.info("No papers yet. Upload one above!")
                
        except Exception as e:
            st.info("No papers in database yet.")
    
    # Main area - Always show question interface
    st.header("💬 Ask Questions")
    
    # Check if we have papers
    try:
        from src.vector_store import VectorStore
        vector_store = VectorStore()
        papers = vector_store.list_papers()
        
        if not papers:
            st.warning("👆 Please upload a research paper in the sidebar to start asking questions!")
            st.info("Once you upload a paper, you'll be able to ask questions about it here.")
            return
            
    except Exception:
        st.warning("👆 Please upload a research paper in the sidebar to start asking questions!")
        return
    
    # Question interface
    col1, col2 = st.columns([3, 1])
    
    with col1:
        question = st.text_input(
            "Enter your question:",
            placeholder="e.g., What are the main findings? What methods were used?",
            key="question_input"
        )
    
    with col2:
        st.write("")  # Spacer
        st.write("")  # Spacer
        ask_button = st.button("Ask Question", type="primary", use_container_width=True)
    
    # Paper selection
    paper_options = ["All Papers"] + papers
    selected_paper = st.selectbox("Select paper to query:", paper_options)
    
    # Sample questions
    st.subheader("🎯 Sample Questions")
    sample_cols = st.columns(3)
    sample_questions = [
        "What is the main research question?",
        "What methods are used?",
        "What are the key findings?",
        "What is the conclusion?",
        "What are the limitations?",
        "What future work is suggested?"
    ]
    
    for i, col in enumerate(sample_cols):
        with col:
            if st.button(sample_questions[i], use_container_width=True, key=f"sample_{i}"):
                st.session_state.question_input = sample_questions[i]
                st.rerun()
    
    # Process question
    if ask_button and question:
        with st.spinner("🔍 Searching papers and generating answer..."):
            try:
                from src.retrieval_system import RetrievalSystem
                from src.qa_system import QASystem
                from src.vector_store import VectorStore
                
                vector_store = VectorStore()
                retrieval_system = RetrievalSystem(vector_store)
                qa_system = QASystem(retrieval_system)
                
                paper_filter = selected_paper if selected_paper != "All Papers" else None
                result = qa_system.ask_question(question, n_chunks=3, paper_filter=paper_filter)
                
                # Display results
                st.subheader("🤖 Answer")
                st.markdown(result['answer'])
                
                # Sources
                st.subheader("📚 Sources")
                for i, source in enumerate(result['sources'], 1):
                    with st.expander(f"Source {i}: {source['metadata']['section']} (Score: {source['similarity_score']:.3f})"):
                        st.write(f"**From:** {source['metadata']['paper_title']}")
                        st.write(f"**Content:** {source['text']}")
                
            except Exception as e:
                st.error(f"❌ Error processing question: {str(e)}")

if __name__ == "__main__":
    main()