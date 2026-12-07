
# University Document Assistant

A document-based question-answering assistant built using Retrieval-Augmented Generation (RAG). It allows users to ask questions about the Academic Regulations 2026 and receive answers grounded in retrieved document passages.

## Project Overview

Navigating a lengthy university regulations document can be time-consuming. This project provides a conversational interface that helps users find relevant information more easily.

The assistant combines semantic search with a locally running Large Language Model (LLM) to retrieve relevant passages and generate answers.

## Architecture

The application follows a Retrieval-Augmented Generation pipeline:

1. **Document Loading:** Extract text from the university regulations PDF while preserving page metadata.
2. **Text Chunking:** Divide the extracted text into manageable chunks while preserving contextual information.
3. **Embedding Generation:** Convert text chunks into 384-dimensional vectors using Sentence Transformers.
4. **Vector Storage:** Store embeddings, document passages, and metadata in ChromaDB.
5. **Semantic Retrieval:** Convert user questions into embeddings and retrieve the two most relevant passages using cosine similarity.
6. **Answer Generation:** Pass retrieved context to Qwen2.5 through Ollama to generate answers.
7. **User Interface:** Use Streamlit to provide an interactive chat interface with source references.

## Technologies

- Python
- Sentence Transformers
- all-MiniLM-L6-v2
- ChromaDB
- Ollama
- Qwen2.5 1.5B
- Streamlit
- PyMuPDF
- Pytest

## Project Structure

```text
assistant-documentaire-rag/
│
├── data/
│   ├── pdfs/
        └── university_regulations.pdf
│   └── processed/
│
├── src/
│   ├── document_loader.py
│   ├── text_chunker.py
│   ├── embeddings.py
│   ├── vector_store.py
│   ├── retriever.py
│   ├── llm.py
│   └── rag_pipeline.py
│
├── evaluation/
│   └── evaluate_retrieval.py
│
├── tests/
│   └── test_text_chunker.py
│
├── app.py
├── requirements.txt
├── .gitignore
└── README.md
```

## Installation

### 1. Clone the repository

```bash
git clone YOUR_REPOSITORY_URL
cd assistant-documentaire-rag
```

### 2. Create a virtual environment

```bash
conda create -n rag-assistant python=3.11
conda activate rag-assistant
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Install Ollama

Download and install Ollama:

https://ollama.com/

Download the model:

```bash
ollama pull qwen2.5:1.5b
```

### 5. Prepare the document and vector database

Place the authorized university regulations PDF in:

```text
data/pdfs/university_regulations.pdf
```

Generate and store embeddings:

```bash
python -m src.vector_store
```

### 6. Launch the application

```bash
streamlit run app.py
```

## Evaluation

An initial qualitative retrieval evaluation was conducted using five representative questions.

The system retrieved relevant passages for most questions, with some partially relevant results.

| Evaluation question | Retrieved pages | Observation |
|---|---|---|
| RPL rules | 17, 17 | Relevant passages |
| Credit transfer | 112, 104 | Partially relevant |
| Failed module | 99, 124 | Relevant passages |
| Interruptions of study | 120, 94 | Relevant passages |
| Enrolment regulations | 92, 130 | Partially relevant |

These results provide an initial assessment of retrieval behavior, not a formal benchmark of overall answer accuracy.

Run the evaluation:

```bash
python -m evaluation.evaluate_retrieval
```

Run the tests:

```bash
pytest -v
```

## Current Limitations

- Retrieval quality can vary depending on question wording.
- Some queries may retrieve partially relevant passages.
- Answer quality depends on the retrieved context and the local LLM.
- The current system processes one university regulations document.

## Future Improvements

- Hybrid search combining semantic and keyword retrieval.
- Reranking of retrieved passages.
- Improved PDF parsing and document structure preservation.
- Support for multiple documents.
- Larger evaluation dataset and quantitative retrieval metrics.
- Improved answer faithfulness and source verification.

## Author

Kods Bechri

Master's Student in Data Science

**Project:** University Document Assistant — Local LLM & RAG
