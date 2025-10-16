import sys
import os

sys.path.append('src')

from src.pdf_processor import ResearchPaperProcessor
from src.vector_store import VectorStore
from src.retrieval_system import RetrievalSystem

def test_fixed_system():
    print("🧪 Testing Fixed RAG System")
    print("=" * 60)
    
    # Step 1: Process PDF with improved processor
    print("📄 Step 1: Processing PDF with improved text cleaning...")
    processor = ResearchPaperProcessor()
    pdf_path = "research_papers/2510.12787v1.pdf"
    
    chunks = processor.process_paper(pdf_path)
    print(f"✅ Created {len(chunks)} chunks")
    
    # Show sample chunk to verify text cleaning
    if chunks:
        sample_chunk = chunks[0]
        print(f"\n🔍 Sample chunk text (first 200 chars):")
        print(f"'{sample_chunk['text'][:200]}'")
    
    # Step 2: Initialize vector database
    print("\n🗄️ Step 2: Setting up vector database...")
    vector_store = VectorStore()
    
    # Step 3: Add chunks to vector database
    print("\n💾 Step 3: Adding chunks to vector database...")
    vector_store.add_paper_chunks(chunks)
    
    # Step 4: Initialize retrieval system
    print("\n🔍 Step 4: Setting up retrieval system...")
    retrieval_system = RetrievalSystem(vector_store)
    
    # Step 5: Test searches with improved scoring
    print("\n🎯 Step 5: Testing retrieval with improved scoring...")
    
    test_queries = [
        "What is Ax-Prover?",
        "How does theorem proving work?",
        "What are the main results?",
        "What methods are used?",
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
            print(f"⭐ Similarity Score: {chunk['similarity_score']:.3f}")  # Fixed: 0-1 range
            print(f"📝 Text: {chunk['text'][:200]}...")
    
    # Step 6: Show system info
    print("\n" + "="*60)
    print("📈 System Information:")
    print("="*60)
    
    collection_info = vector_store.get_collection_info()
    print(f"Total chunks in database: {collection_info['total_chunks']}")
    print(f"Embedding dimension: {collection_info['embedding_dimension']}")
    
    available_papers = retrieval_system.get_available_papers()
    print(f"Available papers: {len(available_papers)}")
    for paper in available_papers:
        print(f"  - {paper}")

if __name__ == "__main__":
    test_fixed_system()