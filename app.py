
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

st.set_page_config(page_title="EduAI Assistant")
st.title("EduAI – Local PDF Assistant")
st.write("Ask questions about your syllabus. Your document and AI model stay on your device.")

@st.cache_resource
def load_chunks():
    doc = pymupdf.open(PDF_PATH)
    chunks = []

    for page_number, page in enumerate(doc, start=1):
        text = page.get_text().strip()
        if not text:
            continue

        paragraphs = [p.strip() for p in text.split("\n") if p.strip()]
        current = ""

        for paragraph in paragraphs:
            if len(current) + len(paragraph) > 700 and current:
                chunks.append({"page": page_number, "text": current})
                current = ""

            current += paragraph + "\n"

        if current.strip():
            chunks.append({"page": page_number, "text": current})

    return chunks

try:
    chunks = load_chunks()
    st.success(f"Loaded {len(chunks)} text chunks from your 88-page syllabus.")
except Exception as error:
    st.error(f"Could not load PDF: {error}")
    st.stop()

if not chunks:
    st.error("No extractable text found.")
    st.stop()

@st.cache_resource
def build_search_index(texts):
    vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
    vectors = vectorizer.fit_transform(texts)
    return vectorizer, vectors

vectorizer, chunk_vectors = build_search_index(
    [chunk["text"] for chunk in chunks]
)

question = st.text_input("Enter your question")

if st.button("Ask EduAI") and question.strip():
    start_time = time.time()

    question_vector = vectorizer.transform([question])
    scores = cosine_similarity(question_vector, chunk_vectors)[0]

    best_indices = scores.argsort()[-2:][::-1]
    selected = [chunks[i] for i in best_indices if scores[i] > 0]

    if not selected:
        st.warning("No relevant information found in the syllabus.")
    else:
        context = "\n\n".join(
            f"PDF Page {p['page']}:\n{p['text']}"
            for p in selected
        )

        prompt = f"""You are a university syllabus question-answering assistant.

STRICT RULES:
1. Answer only using the supplied document passages.
2. If the question asks for Course Outcomes (CO), use only the section titled "Course Outcomes" or "Description of CO".
3. Never confuse Course Outcomes (CO) with Course Objectives, Program Outcomes (PO), or Program Specific Outcomes (PSO).
4. Do not invent, modify, or mix outcome statements.
5. Preserve the CO numbers and wording exactly as written in the document.
6. If all requested outcomes are not available in the passages, clearly say so.
7. Always mention the PDF page number.


ADDITIONAL STRICT GROUNDING RULES:

8. Every factual statement must be directly supported by the retrieved document passages.
9. Do not use pretrained knowledge or outside information to complete an answer.
10. If a passage only mentions a topic but does not explain it, do not create an explanation using general knowledge.
11. If the retrieved passages do not contain enough evidence, clearly state:
    "The information is not available in the provided document."
12. Never confuse related topics or information from different courses.
13. Do not assume, predict, or invent missing details.
14. Keep answers concise and include the supporting PDF page number.


DOCUMENT PASSAGES:
{context}

QUESTION:
{question}

ANSWER:"""

        try:
            response = requests.post(
                OLLAMA_URL,
                json={
                    "model": MODEL,
                    "prompt": prompt,
                    "stream": False,
                    "options": {"temperature": 0}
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
                st.write(p["text"])

            st.caption(f"Response time: {time.time() - start_time:.2f} seconds")
            st.caption(f"System memory usage: {psutil.virtual_memory().percent}%")

        except requests.exceptions.RequestException as error:
            st.error(f"Ollama connection error: {error}")
