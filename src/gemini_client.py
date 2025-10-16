import os
import google.generativeai as genai
from typing import Dict, List
from dotenv import load_dotenv

load_dotenv()

class GeminiClient:
    def __init__(self):
        self.api_key = os.getenv('GOOGLE_API_KEY')
        if not self.api_key:
            raise ValueError("❌ GOOGLE_API_KEY not found in environment variables")
        
        # Configure Gemini
        genai.configure(api_key=self.api_key)
        
        # Try available models in order
        model_attempts = [
            'models/gemini-2.0-flash',  # Fast and capable
            'models/gemini-pro-latest', # General purpose
            'models/gemini-2.0-flash-exp', # Experimental but works
            'models/gemini-2.0-flash-001', # Stable version
        ]
        
        self.model = None
        for model_name in model_attempts:
            try:
                self.model = genai.GenerativeModel(model_name)
                print(f"✅ Gemini client initialized with {model_name}")
                break
            except Exception as e:
                print(f"❌ Failed with {model_name}: {e}")
                continue
        
        if not self.model:
            raise ValueError("❌ No working Gemini model found")
    
    def generate_answer(self, question: str, context: str, conversation_history: List[Dict] = None) -> Dict:
        """
        Generate an answer using Google Gemini with retrieved context
        """
        system_prompt = """You are a helpful research assistant that answers questions based on provided research paper excerpts.

CRITICAL INSTRUCTIONS:
1. Answer STRICTLY based on the provided context. Do not use external knowledge.
2. If the context doesn't contain enough information to answer, say so explicitly.
3. Cite your sources using [Source X] format where X corresponds to the source number.
4. Be precise, academic, and factual.
5. If you're unsure, acknowledge the limitations of the available information."""

        user_prompt = f"""Based on the following research paper excerpts, please answer this question:

QUESTION: {question}

RESEARCH CONTEXT:
{context}

Please provide a comprehensive answer based only on the information above. Cite your sources using [Source X] format."""

        # Combine system prompt and user prompt
        full_prompt = f"{system_prompt}\n\n{user_prompt}"
        
        try:
            print("🔄 Generating answer with Gemini...")
            response = self.model.generate_content(
                full_prompt,
                generation_config=genai.types.GenerationConfig(
                    temperature=0.1,
                    max_output_tokens=1500,
                )
            )
            
            answer = response.text
            
            return {
                'answer': answer,
                'success': True,
                'model': self.model._model_name
            }
            
        except Exception as e:
            error_msg = f"Gemini API Error: {str(e)}"
            print(f"❌ {error_msg}")
            return {
                'answer': f"Sorry, I encountered an error: {error_msg}",
                'success': False,
                'error': True
            }

    def test_connection(self) -> bool:
        """Test the Gemini API connection"""
        try:
            # Simple test without listing models
            test_prompt = "Please respond with exactly: API test successful"
            response = self.model.generate_content(test_prompt)
            
            if response.text and "API test successful" in response.text:
                print("✅ Gemini API connection test successful")
                return True
            else:
                print(f"❌ Unexpected response: {response.text}")
                return False
                
        except Exception as e:
            print(f"❌ Gemini connection test failed: {e}")
            return False