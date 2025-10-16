import chromadb
from typing import List, Dict, Optional
import os
import sys
from datetime import datetime

sys.path.append(os.path.dirname(__file__))

from embedding_system import EmbeddingSystem

class VectorStore:
    def __init__(self, persist_directory: str = "./data/chroma_db"):
        os.makedirs(persist_directory, exist_ok=True)
        
        print(f"🗄️ Initializing vector database at: {persist_directory}")
        self.client = chromadb.PersistentClient(path=persist_directory)
        self.collection = self.client.get_or_create_collection(
            name="research_papers",
            metadata={"description": "Research paper chunks with embeddings"}
        )
        self.embedder = EmbeddingSystem()
        print("✅ Vector database initialized")
    
    def add_paper_chunks(self, chunks: List[Dict]):
        """Add paper chunks to the vector database, avoiding duplicates"""
        if not chunks:
            print("⚠️ No chunks to add")
            return
        
        # Check if paper already exists to avoid duplicates
        paper_title = chunks[0]['paper_title']
        existing_papers = self.list_papers()
        
        if paper_title in existing_papers:
            print(f"⚠️ Paper '{paper_title}' already exists in database. Skipping...")
            return
        
        texts = [chunk['text'] for chunk in chunks]
        metadatas = [
            {
                'paper_title': chunk['paper_title'],
                'section': chunk['section'],
                'chunk_id': chunk['chunk_id'],
                'word_count': chunk['word_count'],
                'added_date': datetime.now().isoformat()
            }
            for chunk in chunks
        ]
        ids = [chunk['chunk_id'] for chunk in chunks]
        
        print("🔄 Generating embeddings...")
        embeddings = self.embedder.embed_batch(texts)
        
        # Add to ChromaDB
        batch_size = 100
        for i in range(0, len(texts), batch_size):
            end_idx = min(i + batch_size, len(texts))
            
            self.collection.add(
                embeddings=embeddings[i:end_idx],
                documents=texts[i:end_idx],
                metadatas=metadatas[i:end_idx],
                ids=ids[i:end_idx]
            )
            print(f"💾 Added batch {i//batch_size + 1}/{(len(texts)-1)//batch_size + 1}")
        
        print(f"✅ Added {len(chunks)} chunks from '{paper_title}' to vector database")
    
    def search_similar(self, query: str, n_results: int = 5, filter_metadata: Optional[Dict] = None) -> List[Dict]:
        """Search for similar content in the vector database"""
        if not query.strip():
            return []
        
        print(f"🔍 Searching for: '{query}'")
        
        results = self.collection.query(
            query_texts=[query],
            n_results=n_results,
            where=filter_metadata
        )
        
        # Calculate proper similarity scores (0-1 range)
        formatted_results = []
        if results['documents'] and results['documents'][0]:
            for i in range(len(results['documents'][0])):
                distance = results['distances'][0][i] if results['distances'] and i < len(results['distances'][0]) else 1.0
                similarity_score = 1.0 / (1.0 + distance)  # Simple conversion
                
                formatted_results.append({
                    'text': results['documents'][0][i],
                    'metadata': results['metadatas'][0][i],
                    'distance': distance,
                    'similarity_score': similarity_score
                })
        
        print(f"✅ Found {len(formatted_results)} relevant chunks")
        return formatted_results
    
    def get_collection_info(self) -> Dict:
        """Get information about the collection"""
        count = self.collection.count()
        return {
            'total_chunks': count,
            'embedding_dimension': self.embedder.embedding_dim
        }
    
    def list_papers(self) -> List[str]:
        """Get list of all unique papers in the database"""
        all_metadata = self.collection.get()
        paper_titles = set()
        
        for metadata in all_metadata['metadatas']:
            if metadata and 'paper_title' in metadata:
                paper_titles.add(metadata['paper_title'])
        
        return sorted(list(paper_titles))
    
    def remove_paper(self, paper_title: str) -> bool:
        """Remove all chunks for a specific paper"""
        try:
            self.collection.delete(where={"paper_title": paper_title})
            print(f"✅ Removed paper '{paper_title}' from database")
            return True
        except Exception as e:
            print(f"❌ Error removing paper '{paper_title}': {e}")
            return False