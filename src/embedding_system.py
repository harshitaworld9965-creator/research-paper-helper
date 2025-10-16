from sentence_transformers import SentenceTransformer
import numpy as np
from typing import List
import logging

class EmbeddingSystem:
    def __init__(self, model_name: str = 'all-MiniLM-L6-v2'):
        """
        Initialize the embedding system with a sentence transformer model
        
        Args:
            model_name: Pre-trained model name from sentence-transformers
        """
        print(f"🔄 Loading embedding model: {model_name}")
        self.model = SentenceTransformer(model_name)
        self.embedding_dim = self.model.get_sentence_embedding_dimension()
        print(f"✅ Embedding model loaded (dimension: {self.embedding_dim})")
    
    def embed_text(self, text: str) -> List[float]:
        """Convert single text to vector embedding"""
        return self.model.encode(text).tolist()
    
    def embed_batch(self, texts: List[str]) -> List[List[float]]:
        """Convert multiple texts to embeddings efficiently"""
        if not texts:
            return []
        
        print(f"🔢 Generating embeddings for {len(texts)} texts...")
        embeddings = self.model.encode(texts, show_progress_bar=True)
        return embeddings.tolist()
    
    def get_model_info(self):
        """Get information about the embedding model"""
        return {
            'embedding_dimension': self.embedding_dim,
            'max_seq_length': self.model.max_seq_length
        }