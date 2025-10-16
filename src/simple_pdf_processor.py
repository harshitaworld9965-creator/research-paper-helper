import PyPDF2
import pdfplumber
import re
from typing import List, Dict
import os

class SimpleResearchPaperProcessor:
    def __init__(self, chunk_size: int = 500, chunk_overlap: int = 50):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
    
    def extract_clean_text(self, pdf_path: str) -> str:
        """Simple and reliable text extraction"""
        print(f"📄 Extracting text from: {os.path.basename(pdf_path)}")
        
        text = ""
        
        # Try multiple extraction methods
        methods = [
            self._extract_with_pdfplumber_simple,
            self._extract_with_pypdf2_simple
        ]
        
        for method in methods:
            try:
                result = method(pdf_path)
                if result and len(result.split()) > 100:
                    text = result
                    print(f"✅ Success with {method.__name__}")
                    break
            except Exception as e:
                print(f"❌ {method.__name__} failed: {e}")
                continue
        
        if not text:
            raise Exception("All extraction methods failed")
        
        # Clean the text
        text = self._clean_text_simple(text)
        word_count = len(text.split())
        print(f"✅ Extracted {word_count} clean words")
        
        return text
    
    def _extract_with_pdfplumber_simple(self, pdf_path: str) -> str:
        """Simple PDFPlumber extraction"""
        text = ""
        with pdfplumber.open(pdf_path) as pdf:
            for page in pdf.pages:
                page_text = page.extract_text()
                if page_text:
                    text += page_text + "\n"
        return text
    
    def _extract_with_pypdf2_simple(self, pdf_path: str) -> str:
        """Simple PyPDF2 extraction"""
        text = ""
        with open(pdf_path, 'rb') as file:
            reader = PyPDF2.PdfReader(file)
            for page in reader.pages:
                page_text = page.extract_text()
                if page_text:
                    text += page_text + "\n"
        return text
    
    def _clean_text_simple(self, text: str) -> str:
        """Simple but effective text cleaning"""
        # Fix the most common merged word patterns
        fixes = [
            # Fix lowercaseUPPERCASE patterns (most common issue)
            (r'([a-z])([A-Z])', r'\1 \2'),
            # Fix letter-number combinations
            (r'([a-zA-Z])(\d)', r'\1 \2'),
            (r'(\d)([a-zA-Z])', r'\1 \2'),
            # Fix punctuation spacing
            (r'([.!?])([A-Za-z])', r'\1 \2'),
            (r'([,:])([A-Za-z])', r'\1 \2'),
        ]
        
        for pattern, replacement in fixes:
            text = re.sub(pattern, replacement, text)
        
        # Remove excessive whitespace but preserve paragraphs
        text = re.sub(r' +', ' ', text)
        text = re.sub(r'\n\s*\n', '\n\n', text)
        
        return text.strip()
    
    def create_chunks(self, text: str, paper_title: str) -> List[Dict]:
        """Create simple chunks from text"""
        # Split by paragraphs first
        paragraphs = [p.strip() for p in text.split('\n\n') if p.strip()]
        
        chunks = []
        current_chunk = []
        current_word_count = 0
        
        for paragraph in paragraphs:
            para_words = paragraph.split()
            para_word_count = len(para_words)
            
            if current_word_count + para_word_count > self.chunk_size and current_chunk:
                # Save current chunk
                chunk_text = ' '.join(current_chunk)
                chunks.append({
                    'text': chunk_text,
                    'paper_title': paper_title,
                    'section': 'Content',  # Simple section name
                    'word_count': current_word_count,
                    'chunk_id': f"{paper_title}_chunk_{len(chunks)}"
                })
                
                # Start new chunk
                current_chunk = []
                current_word_count = 0
            
            current_chunk.append(paragraph)
            current_word_count += para_word_count
        
        # Add final chunk
        if current_chunk:
            chunk_text = ' '.join(current_chunk)
            chunks.append({
                'text': chunk_text,
                'paper_title': paper_title,
                'section': 'Content',
                'word_count': current_word_count,
                'chunk_id': f"{paper_title}_chunk_{len(chunks)}"
            })
        
        return chunks
    
    def process_paper(self, pdf_path: str) -> List[Dict]:
        """Process a paper with simple but reliable approach"""
        paper_title = os.path.basename(pdf_path).replace('.pdf', '')
        
        # Extract clean text
        clean_text = self.extract_clean_text(pdf_path)
        
        # Create chunks
        chunks = self.create_chunks(clean_text, paper_title)
        
        print(f"📊 Created {len(chunks)} clean chunks")
        
        # Show sample
        if chunks:
            sample = chunks[0]['text'][:200]
            print(f"🔍 Sample: {sample}")
        
        return chunks