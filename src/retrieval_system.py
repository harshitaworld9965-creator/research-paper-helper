from typing import List, Dict, Optional
from vector_store import VectorStore

class RetrievalSystem:
    def __init__(self, vector_store: VectorStore):
        self.vector_store = vector_store
        print("✅ Retrieval system initialized")
    
    def retrieve_relevant_content(self, query: str, n_results: int = 5, paper_filter: Optional[str] = None) -> Dict:
        """Retrieve relevant content for a query"""
        filter_metadata = {"paper_title": paper_filter} if paper_filter else None
        
        relevant_chunks = self.vector_store.search_similar(
            query=query,
            n_results=n_results,
            filter_metadata=filter_metadata
        )
        
        context = self._format_context(relevant_chunks)
        
        return {
            'query': query,
            'relevant_chunks': relevant_chunks,
            'context': context,
            'total_chunks_retrieved': len(relevant_chunks)
        }
    
    def _format_context(self, chunks: List[Dict]) -> str:
        """Format retrieved chunks into a coherent context string"""
        if not chunks:
            return "No relevant information found."
        
        context_parts = []
        for i, chunk in enumerate(chunks):
            source_info = f"From: {chunk['metadata']['paper_title']} - {chunk['metadata']['section']} (Similarity: {chunk['similarity_score']:.3f})"
            context_parts.append(f"[Source {i+1}] {source_info}\n{chunk['text']}\n")
        
        return "\n".join(context_parts)
    
    def get_available_papers(self) -> List[str]:
        """Get list of available papers in the system"""
        return self.vector_store.list_papers()