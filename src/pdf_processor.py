import PyPDF2
import pdfplumber
import re
from typing import List, Dict
import os

class ResearchPaperProcessor:
    def __init__(self, chunk_size: int = 500, chunk_overlap: int = 50):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
    
    def extract_clean_text(self, pdf_path: str) -> str:
        """Reliable text extraction with proper cleaning"""
        print(f"📄 Extracting text from: {os.path.basename(pdf_path)}")
        
        text = ""
        
        # Try PDFPlumber first (usually better for academic papers)
        try:
            with pdfplumber.open(pdf_path) as pdf:
                for page in pdf.pages:
                    page_text = page.extract_text()
                    if page_text:
                        text += page_text + "\n"
            print("✅ Used PDFPlumber extraction")
        except Exception as e:
            print(f"❌ PDFPlumber failed: {e}")
            # Fallback to PyPDF2
            try:
                with open(pdf_path, 'rb') as file:
                    reader = PyPDF2.PdfReader(file)
                    for page in reader.pages:
                        page_text = page.extract_text()
                        if page_text:
                            text += page_text + "\n"
                print("✅ Used PyPDF2 extraction")
            except Exception as e2:
                print(f"❌ PyPDF2 also failed: {e2}")
                raise Exception("All PDF extraction methods failed")
        
        if not text or len(text.split()) < 50:
            raise Exception("Extracted text is too short or empty")
        
        # Clean the text
        text = self._clean_text(text)
        word_count = len(text.split())
        print(f"✅ Extracted {word_count} clean words")
        
        return text
    
    def _clean_text(self, text: str) -> str:
        """Clean extracted text while preserving proper formatting"""
        # Fix the most common merged word patterns
        fixes = [
            # Fix lowercaseUPPERCASE (most common issue)
            (r'([a-z])([A-Z])', r'\1 \2'),
            # Fix punctuation spacing
            (r'([.!?])([A-Za-z])', r'\1 \2'),
            (r'([,:;])([A-Za-z])', r'\1 \2'),
        ]
        
        for pattern, replacement in fixes:
            text = re.sub(pattern, replacement, text)
        
        # Remove excessive whitespace but preserve paragraphs
        text = re.sub(r' +', ' ', text)
        text = re.sub(r'\n\s*\n', '\n\n', text)
        
        # Remove common noise patterns
        lines = text.split('\n')
        cleaned_lines = []
        
        for line in lines:
            line = line.strip()
            if not line:
                continue
            if self._is_noise_line(line):
                continue
            cleaned_lines.append(line)
        
        return '\n'.join(cleaned_lines)
    
    def _is_noise_line(self, line: str) -> bool:
        """Identify and remove noise lines"""
        if len(line) < 5:
            return True
        
        # Page numbers
        if re.match(r'^\d+$', line):
            return True
        
        # Very short ALL CAPS lines
        if re.match(r'^[A-Z\s]{1,15}$', line):
            return True
        
        # Common academic noise
        noise_terms = ['proceedings', 'conference', 'journal', 'vol.', 'pp.', 'http://', 'doi:']
        for term in noise_terms:
            if term in line.lower() and len(line.split()) < 4:
                return True
        
        return False
    
    def smart_chunking(self, text: str, paper_title: str) -> List[Dict]:
        """Create intelligent chunks from the text"""
        # First, try to identify sections
        sections = self._identify_sections(text)
        
        if len(sections) > 1:
            chunks = []
            for section_name, section_text in sections:
                section_chunks = self._split_into_chunks(section_text, paper_title, section_name)
                chunks.extend(section_chunks)
            return chunks
        else:
            return self._split_into_chunks(text, paper_title, "Content")
    
    def _identify_sections(self, text: str) -> List[tuple]:
        """Identify academic paper sections"""
        section_patterns = [
            r'^\s*\d+\.\s*(Abstract|ABSTRACT)',
            r'^\s*\d+\.\s*(Introduction|INTRODUCTION)',
            r'^\s*\d+\.\s*(Methodology|Methods|METHODOLOGY|METHODS)',
            r'^\s*\d+\.\s*(Results|RESULTS|Experiments|EXPERIMENTS)',
            r'^\s*\d+\.\s*(Discussion|DISCUSSION|Analysis|ANALYSIS)',
            r'^\s*\d+\.\s*(Conclusion|CONCLUSION|Conclusions|CONCLUSIONS)',
            r'^\s*\d+\.\s*(References|REFERENCES|Bibliography|BIBLIOGRAPHY)',
            r'^\s*(Abstract|ABSTRACT)\s*$',
            r'^\s*(Introduction|INTRODUCTION)\s*$',
            r'^\s*(Methodology|Methods|METHODOLOGY|METHODS)\s*$',
            r'^\s*(Results|RESULTS|Experiments|EXPERIMENTS)\s*$',
            r'^\s*(Discussion|DISCUSSION|Analysis|ANALYSIS)\s*$',
            r'^\s*(Conclusion|CONCLUSION|Conclusions|CONCLUSIONS)\s*$',
            r'^\s*(References|REFERENCES|Bibliography|BIBLIOGRAPHY)\s*$',
        ]
        
        sections = []
        current_section = "Beginning"
        current_content = []
        
        for line in text.split('\n'):
            line = line.strip()
            if not line:
                continue
                
            section_found = False
            for pattern in section_patterns:
                if re.search(pattern, line, re.IGNORECASE) and len(line) < 100:
                    # Save previous section
                    if current_content:
                        section_text = '\n'.join(current_content)
                        if len(section_text.split()) > 20:  # Meaningful content
                            sections.append((current_section, section_text))
                    
                    # Start new section
                    new_section = re.sub(r'^\s*\d+\.\s*', '', line)
                    new_section = re.sub(r'\s+', ' ', new_section).strip()
                    current_section = new_section
                    current_content = []
                    section_found = True
                    break
            
            if not section_found:
                current_content.append(line)
        
        # Add final section
        if current_content:
            section_text = '\n'.join(current_content)
            if len(section_text.split()) > 20:
                sections.append((current_section, section_text))
        
        return sections if sections else [("Content", text)]
    
    def _split_into_chunks(self, text: str, paper_title: str, section: str) -> List[Dict]:
        """Split text into manageable chunks"""
        # Split by paragraphs first
        paragraphs = [p.strip() for p in text.split('\n\n') if p.strip() and len(p.split()) > 10]
        
        chunks = []
        current_chunk = []
        current_word_count = 0
        
        for paragraph in paragraphs:
            para_words = paragraph.split()
            para_word_count = len(para_words)
            
            # If adding this paragraph would exceed chunk size and we have content
            if (current_word_count + para_word_count > self.chunk_size and 
                current_chunk and current_word_count >= self.chunk_size * 0.6):
                
                # Save current chunk
                chunk_text = ' '.join(current_chunk)
                chunks.append({
                    'text': chunk_text,
                    'paper_title': paper_title,
                    'section': section,
                    'word_count': current_word_count,
                    'chunk_id': f"{paper_title}_{section}_{len(chunks)}"
                })
                
                # Start new chunk with overlap
                overlap_paragraphs = max(1, len(current_chunk) // 3)
                current_chunk = current_chunk[-overlap_paragraphs:]
                current_word_count = sum(len(p.split()) for p in current_chunk)
            
            current_chunk.append(paragraph)
            current_word_count += para_word_count
        
        # Add final chunk
        if current_chunk:
            chunk_text = ' '.join(current_chunk)
            chunks.append({
                'text': chunk_text,
                'paper_title': paper_title,
                'section': section,
                'word_count': current_word_count,
                'chunk_id': f"{paper_title}_{section}_{len(chunks)}"
            })
        
        return chunks
    
    def process_paper(self, pdf_path: str) -> List[Dict]:
        """Main method to process a research paper"""
        paper_title = os.path.basename(pdf_path).replace('.pdf', '').replace('_', ' ')
        
        # Extract and clean text
        clean_text = self.extract_clean_text(pdf_path)
        
        # Create chunks
        chunks = self.smart_chunking(clean_text, paper_title)
        
        print(f"📊 Created {len(chunks)} clean chunks from {paper_title}")
        
        # Show sample of clean text
        if chunks:
            sample = chunks[0]['text'][:200]
            print(f"🔍 Sample text: {sample}")
        
        return chunks