import streamlit as st
from pypdf import PdfReader
import faiss
from sentence_transformers import SentenceTransformer
import os
import re
from openai import OpenAI

# -------------------------------
# OpenRouter Client
# -------------------------------
client = OpenAI(
    api_key=os.getenv("OPENAI_API_KEY"),
    base_url="https://openrouter.ai/api/v1"
)

# -------------------------------
# Config
# -------------------------------
TOP_K = 5  
MAX_CONTEXT_CHARS = 3000  
SIMILARITY_THRESHOLD = 0.1  

# -------------------------------
# PDF Extraction
# -------------------------------
def extract_pdf_text(uploaded_file):
    """Extract text from all pages of a PDF"""
    try:
        reader = PdfReader(uploaded_file)
        pages = []
        for page in reader.pages:
            text = page.extract_text()
            if text:
                pages.append(text)
        return "\n".join(pages)
    except Exception as e:
        st.error(f"Error extracting PDF: {str(e)}")
        return ""

# -------------------------------
# Clean text
# -------------------------------
def clean_text(text):
    """Clean and normalize text"""
    # Remove stray model tokens
    text = re.sub(r"\[s\]", " ", text)          # remove [s]
    text = re.sub(r"<\|im_end\|>", " ", text)  # remove <|im_end|>
    
    # Remove excessive whitespace
    text = re.sub(r"\s+", " ", text)
    
    # Remove special characters that might interfere
    text = re.sub(r"[^\w\s.,;:?!()\-']", " ", text)
    
    return text.strip()

# -------------------------------
# Paragraph-based chunking 
# -------------------------------
def split_into_chunks(text, max_chars=1000, overlap=100):
    """
    Split text into chunks with overlap to preserve context.
    Increased chunk size for better context retention.
    """
    paragraphs = text.split("\n")
    chunks = []
    buffer = ""

    for para in paragraphs:
        para = para.strip()
        if not para:
            continue

        if len(buffer) + len(para) + 1 > max_chars:
            if buffer:
                chunks.append(clean_text(buffer))
                words = buffer.split()
                overlap_words = []
                char_count = 0
                for word in reversed(words):
                    if char_count + len(word) < overlap:
                        overlap_words.insert(0, word)
                        char_count += len(word) + 1
                    else:
                        break
                buffer = " ".join(overlap_words) + " " + para
            else:
                buffer = para
        else:
            buffer += " " + para if buffer else para

    if buffer:
        chunks.append(clean_text(buffer))

    return chunks

# -------------------------------
# Vector Store (Cosine similarity)
# -------------------------------
def build_vector_store(chunks, embedder):
    """Build FAISS index with normalized embeddings"""
    embeddings = embedder.encode(
        chunks,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=False
    ).astype("float32")

    # Using IndexFlatIP for inner product (cosine similarity with normalized vectors)
    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(embeddings)
    return index

# -------------------------------
# Retrieval
# -------------------------------
def retrieve_chunks(question, embedder, index, chunks):
    """Retrieve most relevant chunks based on semantic similarity"""
    q_emb = embedder.encode(
        [question],
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=False
    ).astype("float32")

    scores, indices = index.search(q_emb, min(TOP_K, len(chunks)))

    # Collect results with their scores for debugging
    results = []
    result_scores = []
    
    for score, i in zip(scores[0], indices[0]):
        if i != -1 and score >= SIMILARITY_THRESHOLD:
            results.append(chunks[i])
            result_scores.append(score)

    # Always include at least the top result to avoid false negatives
    if not results and indices[0][0] != -1:
        results = [chunks[indices[0][0]]]
        result_scores = [scores[0][0]]

    return results, result_scores

# -------------------------------
# LLM Answer Generation 
# -------------------------------
def generate_answer(question, context_chunks):
    """Generate answer using retrieved context"""
    if not context_chunks:
        return "The answer does not exist in the uploaded document."
    
    context = "\n\n---\n\n".join(context_chunks)
    if len(context) > MAX_CONTEXT_CHARS:
        context = context[:MAX_CONTEXT_CHARS]
        last_period = context.rfind('.')
        if last_period > MAX_CONTEXT_CHARS * 0.8:
            context = context[:last_period + 1]

    prompt = f"""You are a helpful assistant answering questions based solely on the provided document context.

CONTEXT FROM DOCUMENT:
{context}

QUESTION: {question}

INSTRUCTIONS:
1. Answer ONLY using the information provided in the context above
2. If the context contains relevant information, provide a clear and direct answer
3. You may paraphrase or summarize, but stay faithful to the source material
4. If the context does NOT contain enough information to answer the question, respond exactly: "The answer does not exist in the uploaded document."
5. Do not use any external knowledge or make assumptions beyond what's stated in the context

ANSWER:"""

    try:
        response = client.chat.completions.create(
            model="mistralai/mistral-7b-instruct:free",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.1,
            max_tokens=300
        )

        answer = response.choices[0].message.content.strip()

        # -------------------------------
        # CLEAN UP STRAY MODEL TOKENS
        # -------------------------------
        # Remove common end-of-sequence / model tokens
        answer = re.sub(r"\[s\]", "", answer)
        answer = re.sub(r"<\|vicuna_v1\.1\|>", "", answer)
        answer = re.sub(r"<\|im_end\|>", "", answer)
        # Remove extra whitespace
        answer = answer.strip()

        return answer
    
    except Exception as e:
        st.error(f"Error generating answer: {str(e)}")
        return "An error occurred while generating the answer. Please try again."
# -------------------------------
# Streamlit App
# -------------------------------
def main():
    st.set_page_config(page_title="PDF RAG System", layout="wide")
    st.title("📄 PDF Question Answering (RAG)")
    st.markdown("Upload a PDF and ask questions about its content")

    # Initialize session state
    if 'chunks' not in st.session_state:
        st.session_state.chunks = None
    if 'index' not in st.session_state:
        st.session_state.index = None
    if 'embedder' not in st.session_state:
        st.session_state.embedder = None

    uploaded_file = st.file_uploader("Upload a PDF", type="pdf")

    if uploaded_file:
        # Check if we need to reprocess 
        if st.session_state.chunks is None:
            with st.spinner("Processing PDF..."):
                # Extract text
                text = extract_pdf_text(uploaded_file)

                if not text:
                    st.error("No readable text found in the PDF.")
                    return

                # Split into chunks
                chunks = split_into_chunks(text, max_chars=1000, overlap=100)
                st.success(f"✅ PDF processed: {len(chunks)} chunks created")

                # Build vector store
                embedder = SentenceTransformer("all-MiniLM-L6-v2")
                index = build_vector_store(chunks, embedder)

                # Store in session state
                st.session_state.chunks = chunks
                st.session_state.index = index
                st.session_state.embedder = embedder

        # Question input
        question = st.text_input("💭 Ask a question about the PDF:", placeholder="e.g., What is the main topic discussed?")

        if question and st.session_state.chunks:
            with st.spinner("Searching for answer..."):
                # Retrieve relevant chunks
                retrieved, scores = retrieve_chunks(
                    question,
                    st.session_state.embedder,
                    st.session_state.index,
                    st.session_state.chunks
                )

                # Generate answer
                answer = generate_answer(question, retrieved)

                # Display answer
                st.subheader("Answer")
                st.write(answer)

                # Show retrieved context
                with st.expander("🔍 Retrieved Context (for transparency)"):
                    if retrieved:
                        for i, (chunk, score) in enumerate(zip(retrieved, scores)):
                            st.markdown(f"**Chunk {i+1}** (Similarity: {score:.3f})")
                            st.text_area(
                                f"Content {i+1}",
                                chunk,
                                height=150,
                                disabled=True,
                                key=f"chunk_{i}"
                            )
                    else:
                        st.write("No relevant chunks found")

    else:
        st.info("👆 Please upload a PDF to get started")

    # Add reset button
    if st.session_state.chunks is not None:
        if st.button("SEARCH"):
            st.session_state.chunks = None
            st.session_state.index = None
            st.session_state.embedder = None
            st.rerun()

# -------------------------------
if __name__ == "__main__":
    main()