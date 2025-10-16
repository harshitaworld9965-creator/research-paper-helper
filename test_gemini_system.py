import sys
import os

sys.path.append('src')

from src.pdf_processor import ResearchPaperProcessor
from src.vector_store import VectorStore
from src.retrieval_system import RetrievalSystem
from src.qa_system import QASystem

def test_gemini_system():
    print("🧪 Testing Research Assistant with Google Gemini")
    print("=" * 60)
    
    # Test Gemini connection first
    print("🔗 Step 1: Testing Gemini API connection...")
    retrieval_system = RetrievalSystem(VectorStore())
    qa_system = QASystem(retrieval_system)
    
    if not qa_system.test_connection():
        print("❌ Gemini API connection failed. Please check your API key in .env file")
        print("💡 Get your free API key from: https://aistudio.google.com/")
        return
    
    # Process PDF if not already in database
    print("\n📄 Step 2: Checking vector database...")
    available_papers = qa_system.get_available_papers()
    
    if not available_papers:
        print("No papers in database, processing PDF...")
        processor = ResearchPaperProcessor()
        pdf_path = "research_papers/2510.12787v1.pdf"
        chunks = processor.process_paper(pdf_path)
        
        vector_store = VectorStore()
        vector_store.add_paper_chunks(chunks)
        print("✅ Paper added to database")
    else:
        print(f"✅ Found {len(available_papers)} paper(s) in database")
    
    # Step 3: Test Q&A with Gemini
    print("\n🎯 Step 3: Testing AI-Powered Q&A with Gemini...")
    
    test_questions = [
        "What is Ax-Prover and what does it do?",
        "How does the theorem proving system work?",
        "What are the main contributions of this research?",
    ]
    
    for i, question in enumerate(test_questions, 1):
        print(f"\n" + "="*60)
        print(f"Question {i}: {question}")
        print("="*60)
        
        try:
            result = qa_system.ask_question(question, n_chunks=3)
            
            print(f"\n🤖 AI ANSWER:")
            print("-" * 40)
            print(result['answer'])
            print("-" * 40)
            
            print(f"\n📚 SOURCES USED:")
            for j, source in enumerate(result['sources'][:2], 1):
                print(f"  Source {j}: {source['metadata']['section']} (Score: {source['similarity_score']:.3f})")
                print(f"     {source['text'][:100]}...")
            
            print(f"\n✅ Success: {result['success']}")
            
        except Exception as e:
            print(f"❌ Error processing question: {e}")
    
    print("\n" + "="*60)
    print("🚀 Research Assistant Ready!")
    print("="*60)
    print("Features:")
    print("  • Semantic search across research papers")
    print("  • AI-powered answers using Google Gemini")
    print("  • Source citations and references")
    print("  • Conversation memory")

if __name__ == "__main__":
    test_gemini_system()