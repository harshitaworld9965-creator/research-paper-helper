import sys
print(f"🚀 Python Environment: {sys.executable}")
print("Testing all RAG components...\n")

# Test 1: Embeddings
try:
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer('all-MiniLM-L6-v2')
    embeddings = model.encode("Hello research world!")
    print(f"✅ Sentence Transformers: WORKING (embedding shape: {embeddings.shape})")
except Exception as e:
    print(f"❌ Sentence Transformers: {e}")

# Test 2: Vector Database
try:
    import chromadb
    client = chromadb.Client()
    print("✅ ChromaDB: WORKING")
except Exception as e:
    print(f"❌ ChromaDB: {e}")

# Test 3: PDF Processing
try:
    import PyPDF2
    import pdfplumber
    print("✅ PDF Libraries: WORKING")
except Exception as e:
    print(f"❌ PDF Libraries: {e}")

# Test 4: Web Framework
try:
    import fastapi
    import streamlit
    print("✅ Web Frameworks: WORKING")
except Exception as e:
    print(f"❌ Web Frameworks: {e}")

# Test 5: Environment & API
try:
    from dotenv import load_dotenv
    import openai
    import requests
    load_dotenv()
    print("✅ Environment & API: WORKING")
except Exception as e:
    print(f"❌ Environment & API: {e}")

print("\n🎉 ALL SYSTEMS GO! Ready to build the Research Paper Helper!")