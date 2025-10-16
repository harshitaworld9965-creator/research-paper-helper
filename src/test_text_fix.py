import sys
import os
import re  # Add this missing import

sys.path.append('src')

from pdf_processor import ResearchPaperProcessor

def test_text_extraction():
    print("🧪 Testing Text Extraction Fix")
    print("=" * 50)
    
    processor = ResearchPaperProcessor()
    pdf_path = "research_papers/2510.12787v1.pdf"
    
    print("📄 Processing PDF with advanced text reconstruction...")
    chunks = processor.process_paper(pdf_path)
    
    print(f"\n✅ Created {len(chunks)} chunks")
    
    # Show multiple samples to verify text is clean
    print("\n🔍 Text Samples (checking for merged words):")
    print("=" * 50)
    
    for i, chunk in enumerate(chunks[:5]):
        print(f"\n--- Chunk {i+1} ({chunk['section']}) ---")
        sample_text = chunk['text'][:300]
        print(f"Text: {sample_text}")
        
        # Check for merged words
        merged_pattern = r'[a-z][A-Z]'
        merged_matches = re.findall(merged_pattern, sample_text)
        if merged_matches:
            print(f"❌ Still found merged words: {merged_matches}")
        else:
            print("✅ Text looks clean!")

if __name__ == "__main__":
    test_text_extraction()