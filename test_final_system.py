import sys
import os
import re
sys.path.append('src')

from src.pdf_processor import ResearchPaperProcessor
from src.vector_store import VectorStore
from src.retrieval_system import RetrievalSystem

def test_final_system():
    print("🧪 Testing Final RAG System with Clean Text")
    print("=" * 60)
    
    # Clear old database
    import shutil
    if os.path.exists("data/chroma_db"):
        shutil.rmtree("data/chroma_db")
        print("🗑️ Cleared old vector database")
    
    # Step 1: Process PDF with clean extraction
    print("📄 Step 1: Processing PDF with clean text extraction...")
    processor = ResearchPaperProcessor(chunk_size=400, chunk_overlap=50)
    pdf_path = "research_papers/2510.12787v1.pdf"
    
    chunks = processor.process_paper(pdf_path)
    print(f"✅ Created {len(chunks)} clean chunks")
    
    # Step 2: Initialize vector database
    print("\n🗄️ Step 2: Setting up vector database...")
    vector_store = VectorStore()
    
    # Step 3: Add chunks to vector database
    print("\n💾 Step 3: Adding clean chunks to vector database...")
    vector_store.add_paper_chunks(chunks)
    
    # Step 4: Initialize retrieval system
    print("\n🔍 Step 4: Setting up retrieval system...")
    retrieval_system = RetrievalSystem(vector_store)
    
    # Step 5: Test searches with clean text
    print("\n🎯 Step 5: Testing retrieval with clean text...")
    
    test_queries = [
        "What is Ax-Prover?",
        "How does theorem proving work?",
        "What are the main results?",
        "What methods are used in the research?",
        "What is the conclusion?"
    ]
    
    for query in test_queries:
        print(f"\n" + "="*50)
        print(f"Query: '{query}'")
        print("="*50)
        
        results = retrieval_system.retrieve_relevant_content(query, n_results=3)
        
        print(f"📊 Retrieved {results['total_chunks_retrieved']} relevant chunks")
        
        for i, chunk in enumerate(results['relevant_chunks']):
            print(f"\n--- Relevant Chunk {i+1} ---")
            print(f"📚 Paper: {chunk['metadata']['paper_title']}")
            print(f"📖 Section: {chunk['metadata']['section']}")
            print(f"⭐ Similarity Score: {chunk['similarity_score']:.3f}")
            print(f"📝 Text: {chunk['text'][:200]}...")
            
            # Verify text is clean
            if '  ' in chunk['text'][:200] or re.search(r'[a-z][A-Z]', chunk['text'][:200]):
                print("❌ Text still has issues!")
            else:
                print("✅ Text is clean!")
    
    # Step 6: Show system info
    print("\n" + "="*60)
    print("📈 Final System Information:")
    print("="*60)
    
    collection_info = vector_store.get_collection_info()
    print(f"Total chunks in database: {collection_info['total_chunks']}")
    print(f"Embedding dimension: {collection_info['embedding_dimension']}")
    
    available_papers = retrieval_system.get_available_papers()
    print(f"Available papers: {len(available_papers)}")
    for paper in available_papers:
        print(f"  - {paper}")

if __name__ == "__main__":
    test_final_system()