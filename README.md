# DocuMind AI – Intelligent Document Assistant

DocuMind AI is an AI-powered PDF question-answering application built using Retrieval-Augmented Generation (RAG).

## Features

- Upload PDF documents
- Extract text from PDF pages
- Split text into overlapping chunks
- Generate semantic embeddings
- Store embeddings using FAISS
- Retrieve relevant document information
- Generate answers using Groq LLM
- Display source page references
- Interactive chat interface

## Technologies

- Python
- Streamlit
- PyPDF
- Sentence Transformers
- FAISS
- Groq API
- NumPy

## Architecture

PDF Upload
↓
Text Extraction
↓
Text Chunking
↓
Embedding Generation
↓
FAISS Vector Search
↓
Relevant Context Retrieval
↓
Groq LLM
↓
AI Generated Answer

## Installation

1. Clone the repository.
2. Create a virtual environment.
3. Install dependencies:

   pip install -r requirements.txt

4. Create a .env file and configure your Groq API key:

   GROQ_API_KEY=your_api_key

5. Run the application:

   streamlit run app.py

## Project Objective

To develop an intelligent document assistant that enables users to interact with PDF documents through natural language questions using Retrieval-Augmented Generation.
