# PDF Question Answering (RAG) App

This is a Python Streamlit application that allows you to upload a PDF and ask questions about its content using a Retrieval-Augmented Generation (RAG) approach. The app retrieves relevant information from the PDF and answers strictly based on the document content.

---

## Features

- Upload any PDF and extract text automatically.
- Semantic search over document content using embeddings.
- Generate answers using OpenRouter AI (Mistral-7B-Instruct) based only on the PDF.
- Shows retrieved context for transparency.
- No external knowledge used; answers are strictly from the PDF.

---

## Requirements

- Python 3.10+  
- Install packages:

```bash
pip install -r requirements.txt
pip install streamlit pypdf faiss-cpu sentence-transformers openai

Setup:
1.Set your OpenRouter API Key in the command prompt/terminal:
2.Make sure your environment is active (if using venv or conda)

Windows (PowerShell):
setx OPENAI_API_KEY "your_api_key_here"

Linux/macOS:
export OPENAI_API_KEY="your_api_key_here"

Running the App:
streamlit run app.py

1.Upload a PDF file.
2.Enter a question about the PDF content.
3.The app will show the answer and the most relevant text chunks.

Dependencies:
streamlit
pypdf
faiss
sentence-transformers
openai
re
os