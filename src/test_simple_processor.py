import sys
import os
import re

sys.path.append('src')

from simple_pdf_processor import SimpleResearchPaperProcessor

def test_simple_processor():
    print("🧪 Testing Simple PDF Processor")
    print("=" * 50)
    
    processor = SimpleResearchPaperProcessor()
    pdf_path = "research_papers/2510.12787v1.pdf"
    
    print("📄 Processing with simple approach...")
    chunks = processor.process_paper(pdf_path)
    
    print(f"\n✅ Created {len(chunks)} chunks")
    
    # Check text quality
    print("\n🔍 Checking Text Quality:")
    print("=" * 50)
    
    good_chunks = 0
    for i, chunk in enumerate(chunks[:3]):
        print(f"\n--- Chunk {i+1} ---")
        text = chunk['text'][:200]
        print(f"Text: {text}")
        
        # Check for common issues
        merged_words = re.findall(r'[a-z][A-Z]', text)
        broken_words = re.findall(r'[A-Z]\s[a-z]', text)  # Like "A x-P rover"
        
        if not merged_words and not broken_words:
            print("✅ Text quality: EXCELLENT")
            good_chunks += 1
        else:
            print(f"❌ Issues found - Merged: {merged_words}, Broken: {broken_words}")
    
    print(f"\n📊 Quality Summary: {good_chunks}/3 chunks have clean text")

if __name__ == "__main__":
    test_simple_processor()