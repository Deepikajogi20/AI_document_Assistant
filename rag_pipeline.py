
from io import BytesIO

import faiss
import numpy as np

from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
from groq import Groq


# -----------------------------------------
# 1. LOAD EMBEDDING MODEL
# -----------------------------------------

def load_embedding_model():
    """
    Loads a Sentence Transformer model.
    Converts text into numerical embeddings.
    """

    return SentenceTransformer("all-MiniLM-L6-v2")


# -----------------------------------------
# 2. EXTRACT TEXT FROM PDF
# -----------------------------------------

def extract_text(pdf_bytes):
    """
    Extracts readable text from every PDF page.
    Keeps the original page numbers.
    """

    reader = PdfReader(BytesIO(pdf_bytes))

    pages = []

    for page_number, page in enumerate(reader.pages, start=1):

        text = page.extract_text() or ""

        if text.strip():

            pages.append({
                "page": page_number,
                "text": text.strip()
            })

    if not pages:

        raise ValueError(
            "No readable text found. "
            "This PDF may contain scanned images. OCR is required."
        )

    return pages


# -----------------------------------------
# 3. SPLIT TEXT INTO CHUNKS
# -----------------------------------------

def create_chunks(pages, chunk_size=1000, overlap=150):
    """
    Splits PDF text into smaller overlapping chunks.
    Each chunk remembers its PDF page number.
    """

    chunks = []

    for page in pages:

        text = page["text"]

        start = 0

        while start < len(text):

            end = start + chunk_size

            chunk_text = text[start:end].strip()

            if chunk_text:

                chunks.append({
                    "text": chunk_text,
                    "page": page["page"]
                })

            if end >= len(text):
                break

            start = end - overlap

    return chunks


# -----------------------------------------
# 4. CREATE FAISS VECTOR STORE
# -----------------------------------------

def create_vector_store(chunks, model):
    """
    Converts chunks into embeddings
    and stores them in a FAISS index.
    """

    texts = [chunk["text"] for chunk in chunks]

    embeddings = model.encode(
        texts,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False
    )

    embeddings = np.asarray(
        embeddings,
        dtype="float32"
    )

    dimension = embeddings.shape[1]

    index = faiss.IndexFlatIP(dimension)

    index.add(embeddings)

    return index


# -----------------------------------------
# 5. PROCESS PDF
# -----------------------------------------

def process_pdf(pdf_bytes, model):
    """
    Complete PDF processing pipeline.
    """

    pages = extract_text(pdf_bytes)

    chunks = create_chunks(pages)

    if not chunks:

        raise ValueError(
            "No text chunks could be created."
        )

    index = create_vector_store(chunks, model)

    return index, chunks


# -----------------------------------------
# 6. RETRIEVE RELEVANT INFORMATION
# -----------------------------------------

def retrieve_context(
    question,
    index,
    chunks,
    model,
    top_k=4
):
    """
    Searches FAISS for the most relevant chunks.
    """

    query_embedding = model.encode(
        [question],
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    query_embedding = np.asarray(
        query_embedding,
        dtype="float32"
    )

    number_of_results = min(
        top_k,
        len(chunks)
    )

    scores, indices = index.search(
        query_embedding,
        number_of_results
    )

    results = []

    for score, idx in zip(scores[0], indices[0]):

        if idx < 0:
            continue

        results.append({
            "text": chunks[idx]["text"],
            "page": chunks[idx]["page"],
            "score": float(score)
        })

    return results


# -----------------------------------------
# 7. GENERATE ANSWER USING GROQ
# -----------------------------------------

def generate_answer(question, context, api_key):

    """
    Generates an answer using only
    the retrieved PDF context.
    """

    client = Groq(api_key=api_key)

    prompt = f"""
You are DocuMind AI, an intelligent PDF assistant.

Your task is to answer the user's question
using ONLY the information in the provided context.

Rules:
1. Do not invent information.
2. If the answer is not present in the context,
   clearly say that the document does not contain
   enough information.
3. Explain the answer in simple, clear English.
4. Use bullet points when useful.
5. Be accurate and concise.

DOCUMENT CONTEXT:

{context}

USER QUESTION:

{question}

ANSWER:
"""

    response = client.chat.completions.create(
        model="openai/gpt-oss-120b",
        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ],
        temperature=0.2
    )

    return response.choices[0].message.content


# -----------------------------------------
# 8. COMPLETE RAG PIPELINE
# -----------------------------------------

def answer_question(
    question,
    index,
    chunks,
    model,
    api_key
):

    """
    Retrieves relevant PDF information
    and generates an AI answer.
    """

    results = retrieve_context(
        question,
        index,
        chunks,
        model
    )

    if not results:

        return (
            "No relevant information was found.",
            []
        )

    context = "\n\n".join(
        [
            f"PDF Page {item['page']}:\n{item['text']}"
            for item in results
        ]
    )

    answer = generate_answer(
        question,
        context,
        api_key
    )

    return answer, results
