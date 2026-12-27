# EduAI – Local AI-Powered Document Assistant

## Project Overview

EduAI is a local AI-powered document question-answering assistant that helps students and faculty retrieve information from academic PDF documents.

Users can upload a PDF, ask questions about its contents, and receive answers supported by retrieved document passages and PDF page numbers.

The application uses a locally running language model through Ollama, reducing dependence on external cloud AI APIs.

## Key Features

- Upload and process academic PDF documents.
- Extract text from PDFs using PyMuPDF.
- Split extracted content into smaller text chunks.
- Retrieve relevant passages using TF-IDF and cosine similarity.
- Generate answers using a locally running Qwen 2.5 1.5B model.
- Display retrieved source passages and PDF page numbers.
- Show response time and system memory usage.
- Provide an abstention response when information is unavailable in the document.

## Technology Stack

| Component | Technology |
|---|---|
| Programming language | Python 3.10 |
| User interface | Streamlit |
| PDF processing | PyMuPDF |
| Text retrieval | Scikit-learn (TF-IDF) |
| Similarity calculation | Cosine Similarity |
| Local language model | Qwen 2.5 1.5B |
| Model runtime | Ollama |
| System monitoring | psutil |

## System Architecture

1. **PDF Upload:** The user uploads an academic PDF.
2. **Text Extraction:** PyMuPDF extracts text page by page.
3. **Text Chunking:** Extracted content is divided into smaller chunks.
4. **Information Retrieval:** TF-IDF and cosine similarity identify relevant passages.
5. **Answer Generation:** Retrieved passages and the question are sent to the local Qwen model through Ollama.
6. **Source Display:** The application displays the generated answer along with supporting passages and page numbers.

## Requirements

- Windows, Linux or macOS
- Python 3.10 or later
- Ollama installed
- At least 4 GB of available RAM recommended; actual requirements depend on the model and operating system.
- Internet connection for initial software and model downloads.

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/EduAI-Local-Document-Assistant.git
cd EduAI-Local-Document-Assistant
```

Replace `YOUR_USERNAME` with your GitHub username.

### 2. Create a virtual environment

```bash
python -m venv venv
```

Activate it on Windows:

```bash
venv\Scripts\activate
```

On Linux/macOS:

```bash
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Install and download the local model

Install Ollama from:

https://ollama.com/

Download the model:

```bash
ollama pull qwen2.5:1.5b
```

### 5. Start the application

```bash
streamlit run app.py
```

The application will open in your browser, usually at:

```text
http://localhost:8501
```

Ollama should be running locally and available at:

```text
http://localhost:11434
```

## Evaluation

The assistant was evaluated using 25 manually prepared questions:

- 10 easy questions
- 10 difficult questions
- 5 unanswerable questions

The evaluation measured answer correctness, response time, memory usage and hallucination rate.

### Evaluation Results

| Metric | Initial Run | Improved Prompt |
|---|---:|---:|
| Answerable accuracy | 30% | 30% |
| Average response time | 10.56 seconds | 12.38 seconds |
| Average memory usage | 89.61% | 89.40% |
| Hallucination rate | 65% | 65% |
| Correctly rejected unanswerable questions | 5/5 | 5/5 |

The second experiment changed the prompt while keeping the model and retrieval configuration unchanged.

The results show that prompt changes alone did not improve answerable accuracy. Further improvements are required in document retrieval and evidence verification.

## Limitations

- Answer quality depends on the relevance of retrieved passages.
- The small language model may generate unsupported information.
- TF-IDF retrieval may fail to identify semantically related passages.
- Processing speed and memory consumption depend on available system resources.
- The current prototype has been tested with an academic syllabus document.

## Future Improvements

- Improve retrieval using semantic embeddings and reranking.
- Add stronger evidence-grounding and hallucination checks.
- Improve handling of complex and multi-part questions.
- Support multiple PDF documents.
- Improve response speed and memory efficiency.
- Add a more user-friendly interface.

## Privacy

The language model runs locally through Ollama. PDF text and questions are processed by the local application and model rather than sent to a paid cloud AI API.

This architecture can help protect document privacy, provided the application and its dependencies are configured to avoid external data transmission.

## Project Status

Academic prototype developed as part of an AI and Data Science internship assessment.

**Note:** This is an experimental system. Its answers should be verified against the original document before being used for important academic decisions.




