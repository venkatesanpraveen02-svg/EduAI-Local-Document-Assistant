
import streamlit as st
import pymupdf
import requests
import psutil
import time
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

PDF_PATH = "data/syllabus.pdf"
OLLAMA_URL = "http://localhost:11434/api/generate"
MODEL = "qwen2.5:1.5b"

st.set_page_config(page_title="EduAI Assistant", page_icon="📚")
st.title("EduAI – Local PDF Assistant")
st.write("Ask questions about your syllabus. Your document and AI model stay on your device.")

@st.cache_resource
def load_document():
    doc = pymupdf.open(PDF_PATH)
    pages = []
    for page_number, page in enumerate(doc, start=1):
        content = page.get_text().strip()
        if content:
            pages.append({
                "page": page_number,
                "text": content
            })
    return pages

try:
    pages = load_document()
    st.success(f"Loaded {len(pages)} pages with text from syllabus.pdf")
except Exception as error:
    st.error(f"Could not load PDF: {error}")
    st.stop()

if not pages:
    st.error("No extractable text found in this PDF.")
    st.stop()

vectorizer = TfidfVectorizer(stop_words="english")
page_vectors = vectorizer.fit_transform([p["text"] for p in pages])

question = st.text_input("Enter your question")

if st.button("Ask EduAI") and question.strip():
    start_time = time.time()

    question_vector = vectorizer.transform([question])
    similarities = cosine_similarity(question_vector, page_vectors)[0]

    best_indices = similarities.argsort()[-3:][::-1]
    selected = [
        pages[i] for i in best_indices
        if similarities[i] > 0
    ]

    if not selected:
        st.warning("I could not find relevant information in the document.")
    else:
        context = "\n\n".join(
            f"Page {p['page']}:\n{p['text'][:2500]}"
            for p in selected
        )

        prompt = f"""Answer the question using only the document passages below.
If the answer is not present, clearly say that the document does not provide
enough information. Do not invent facts.
Cite the page number and include a short supporting quotation.

DOCUMENT PASSAGES:
{context}

QUESTION: {question}

ANSWER:"""

        try:
            response = requests.post(
                OLLAMA_URL,
                json={
                    "model": MODEL,
                    "prompt": prompt,
                    "stream": False
                },
                timeout=180
            )
            response.raise_for_status()
            answer = response.json()["response"]

            st.subheader("Answer")
            st.write(answer)

            st.subheader("Retrieved source passages")
            for p in selected:
                st.markdown(f"**PDF Page {p['page']}**")
                st.write(p["text"][:1200])

            st.caption(f"Response time: {time.time() - start_time:.2f} seconds")
            st.caption(f"System memory usage: {psutil.virtual_memory().percent}%")

        except requests.exceptions.RequestException as error:
            st.error(f"Could not connect to Ollama: {error}")
