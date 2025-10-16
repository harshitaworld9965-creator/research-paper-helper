from typing import Dict, List, Optional
from retrieval_system import RetrievalSystem
from gemini_client import GeminiClient  # Changed from DeepSeekClient

class QASystem:
    def __init__(self, retrieval_system: RetrievalSystem):
        """
        Initialize the complete Q&A system with Gemini
        """
        self.retrieval_system = retrieval_system
        self.gemini_client = GeminiClient()  # Changed from DeepSeekClient
        self.conversation_history = []
        print("✅ Q&A System initialized with Gemini")
    
    def ask_question(self, question: str, n_chunks: int = 5, paper_filter: Optional[str] = None) -> Dict:
        """
        Ask a question and get an answer based on research papers
        """
        print(f"🤔 Question: {question}")
        
        # Step 1: Retrieve relevant content
        retrieval_result = self.retrieval_system.retrieve_relevant_content(
            query=question,
            n_results=n_chunks,
            paper_filter=paper_filter
        )
        
        # Step 2: Generate answer using Gemini
        answer_result = self.gemini_client.generate_answer(
            question=question,
            context=retrieval_result['context'],
            conversation_history=self.conversation_history
        )
        
        # Step 3: Update conversation history
        self.conversation_history.append({"role": "user", "content": question})
        if answer_result.get('success', False):
            self.conversation_history.append({"role": "assistant", "content": answer_result['answer']})
        
        # Keep only last 6 messages to manage context length
        if len(self.conversation_history) > 6:
            self.conversation_history = self.conversation_history[-6:]
        
        # Step 4: Format final response
        response = {
            'question': question,
            'answer': answer_result['answer'],
            'sources': retrieval_result['relevant_chunks'],
            'success': answer_result.get('success', False),
            'retrieval_metadata': {
                'chunks_retrieved': retrieval_result['total_chunks_retrieved'],
                'paper_filter': paper_filter
            },
            'llm_metadata': {
                'model': answer_result.get('model', 'gemini-pro'),
            }
        }
        
        return response
    
    def clear_conversation_history(self):
        """Clear the conversation history"""
        self.conversation_history = []
        print("🗑️ Conversation history cleared")
    
    def get_available_papers(self) -> List[str]:
        """Get list of available papers"""
        return self.retrieval_system.get_available_papers()
    
    def test_connection(self) -> bool:
        """Test Gemini connection"""
        return self.gemini_client.test_connection()