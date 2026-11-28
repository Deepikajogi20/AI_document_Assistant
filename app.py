
import os
import hashlib
import streamlit as st

from dotenv import load_dotenv

from rag_pipeline import (
    load_embedding_model,
    process_pdf,
    answer_question
)


# =========================================
# 1. PAGE CONFIGURATION
# =========================================

st.set_page_config(
    page_title="DocuMind AI",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded"
)

load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")


# =========================================
# 2. CUSTOM DASHBOARD DESIGN
# =========================================

st.markdown("""
<style>

/* Main application */
.stApp {
    background: #0B1020;
    color: #F8FAFC;
}

/* Main content spacing */
.block-container {
    max-width: 1250px;
    padding-top: 2rem;
    padding-bottom: 3rem;
}

/* Sidebar */
[data-testid="stSidebar"] {
    background: #111827;
    border-right: 1px solid #334155;
}

[data-testid="stSidebar"] h1,
[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3,
[data-testid="stSidebar"] p,
[data-testid="stSidebar"] label {
    color: #F8FAFC;
}

/* Sidebar uploader */
[data-testid="stSidebar"] [data-testid="stFileUploader"] {
    background: #172238;
    border: 1px solid #64748B;
    border-radius: 12px;
    padding: 12px;
}

[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] {
    background: #263650 !important;
    border: 2px dashed #818CF8 !important;
    border-radius: 10px;
}

[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] * {
    color: #FFFFFF !important;
}

/* Upload button */
[data-testid="stSidebar"] [data-testid="stFileUploader"] button {
    background: #6366F1 !important;
    color: #FFFFFF !important;
    border: none !important;
    border-radius: 8px;
}

/* Sidebar buttons */
[data-testid="stSidebar"] div.stButton > button {
    background: linear-gradient(90deg, #6366F1, #8B5CF6);
    color: white;
    border: none;
    border-radius: 10px;
    min-height: 45px;
    font-weight: 700;
}

/* Hero banner */
.hero {
    background: linear-gradient(
        120deg,
        #312E81,
        #1E40AF,
        #0F766E
    );
    padding: 35px;
    border-radius: 20px;
    margin-bottom: 25px;
    border: 1px solid #475569;
}

.hero h1 {
    color: #FFFFFF;
    font-size: 36px;
    margin-bottom: 10px;
}

.hero p {
    color: #DBEAFE;
    font-size: 16px;
}

/* Feature cards */
.feature-card {
    background: #172238;
    border: 1px solid #334155;
    padding: 22px;
    border-radius: 16px;
    min-height: 150px;
}

.feature-card h3 {
    color: #A5B4FC;
    font-size: 19px;
}

.feature-card p {
    color: #CBD5E1;
    font-size: 14px;
    line-height: 1.6;
}

/* Section headings */
.section-heading {
    color: #E0E7FF;
    font-size: 24px;
    font-weight: 700;
    margin-top: 28px;
    margin-bottom: 15px;
}

/* Main buttons */
div.stButton > button {
    background: linear-gradient(90deg, #6366F1, #8B5CF6);
    color: white;
    border: none;
    border-radius: 10px;
    min-height: 45px;
    font-weight: 700;
}

div.stButton > button:hover {
    background: #4F46E5;
    color: white;
    border: 1px solid #A5B4FC;
}

/* Chat messages */
[data-testid="stChatMessage"] {
    background: #172238;
    border: 1px solid #334155;
    border-radius: 14px;
    padding: 14px;
}

/* Chat input */
[data-testid="stChatInput"] {
    border: 1px solid #6366F1;
    border-radius: 12px;
}


/* Sidebar alert messages - visibility fix */

[data-testid="stSidebar"] [data-testid="stAlert"] {
    background: #1E293B !important;
    border: 1px solid #64748B !important;
    border-radius: 12px !important;
    padding: 14px !important;
}

/* Make all alert text readable */
[data-testid="stSidebar"] [data-testid="stAlert"] p,
[data-testid="stSidebar"] [data-testid="stAlert"] span,
[data-testid="stSidebar"] [data-testid="stAlert"] div {
    color: #FFFFFF !important;
}

/* Alert icons */
[data-testid="stSidebar"] [data-testid="stAlert"] svg {
    color: #A5B4FC !important;
    fill: none !important;
}


/* Metrics */
[data-testid="stMetric"] {
    background: #172238;
    padding: 15px;
    border-radius: 12px;
    border: 1px solid #334155;
}

/* Footer */
.footer {
    color: #94A3B8;
    text-align: center;
    padding: 20px;
    font-size: 13px;
}

</style>
""", unsafe_allow_html=True)


# =========================================
# 3. SESSION STATE
# =========================================

defaults = {
    "index": None,
    "chunks": None,
    "file_hash": None,
    "file_name": None,
    "messages": [],
    "page_count": 0
}

for key, value in defaults.items():

    if key not in st.session_state:
        st.session_state[key] = value


# =========================================
# 4. LOAD EMBEDDING MODEL
# =========================================

@st.cache_resource
def get_embedding_model():

    return load_embedding_model()


# =========================================
# 5. SIDEBAR
# =========================================

with st.sidebar:

    st.markdown("# 📚 DocuMind AI")

    st.caption("INTELLIGENT DOCUMENT ASSISTANT")

    st.divider()

    st.markdown("### 📂 Upload Document")

    uploaded_file = st.file_uploader(
        "Choose a PDF file",
        type=["pdf"],
        help="Upload a text-based PDF document."
    )

    if uploaded_file is not None:

        pdf_bytes = uploaded_file.getvalue()

        current_hash = hashlib.sha256(
            pdf_bytes
        ).hexdigest()

        if current_hash != st.session_state.file_hash:

            st.session_state.index = None
            st.session_state.chunks = None
            st.session_state.messages = []
            st.session_state.file_hash = current_hash
            st.session_state.file_name = uploaded_file.name
            st.session_state.page_count = 0

        st.success("PDF selected successfully")

        st.caption(f"📄 {uploaded_file.name}")

        if st.button(
            "⚡ Process Document",
            use_container_width=True
        ):

            if not GROQ_API_KEY:

                st.error(
                    "Groq API key is missing. "
                    "Check your .env file."
                )

            else:

                try:

                    with st.spinner(
                        "Loading AI model and processing PDF..."
                    ):

                        model = get_embedding_model()

                        index, chunks = process_pdf(
                            pdf_bytes,
                            model
                        )

                        st.session_state.index = index
                        st.session_state.chunks = chunks
                        st.session_state.page_count = len(
                            set(chunk["page"] for chunk in chunks)
                        )

                    st.success("Document processed successfully!")

                    st.rerun()

                except Exception as error:

                    st.error(
                        f"Document processing failed: {error}"
                    )

    else:

        st.info("Upload a PDF to begin.")

    st.divider()

    st.markdown("### 📊 Document Status")

    if st.session_state.index is not None:

        st.success("Document ready")

        st.caption(
            f"📄 {st.session_state.file_name}"
        )

        st.metric(
            "Text chunks",
            len(st.session_state.chunks)
        )

        st.metric(
            "Pages with extracted text",
            st.session_state.page_count
        )

    else:

        st.warning("No document processed")

    st.divider()

    if st.button(
        "🗑️ Clear Conversation",
        use_container_width=True
    ):

        st.session_state.messages = []

        st.rerun()

    st.divider()

    st.caption("Built with Python • FAISS • Groq")
    st.caption("Created by Deepika")


# =========================================
# 6. MAIN HERO SECTION
# =========================================

st.markdown("""
<div class="hero">
<h1>🚀 Your AI Document Workspace</h1>
<p>Upload your PDF, ask intelligent questions,
and discover information instantly using AI.</p>
</div>
""", unsafe_allow_html=True)


# =========================================
# 7. FEATURE CARDS
# =========================================

col1, col2, col3 = st.columns(3)

with col1:

    st.markdown("""
    <div class="feature-card">
    <h3>🔍 Smart Search</h3>
    <p>Find relevant information from your
    documents using semantic vector search.</p>
    </div>
    """, unsafe_allow_html=True)

with col2:

    st.markdown("""
    <div class="feature-card">
    <h3>🧠 AI Answers</h3>
    <p>Ask questions in natural language and
    receive context-aware answers.</p>
    </div>
    """, unsafe_allow_html=True)

with col3:

    st.markdown("""
    <div class="feature-card">
    <h3>📑 Source Tracking</h3>
    <p>View the original PDF page references
    used to generate your answers.</p>
    </div>
    """, unsafe_allow_html=True)


# =========================================
# 8. DOCUMENT INFORMATION
# =========================================

st.markdown(
    '<div class="section-heading">📄 Document Workspace</div>',
    unsafe_allow_html=True
)

if st.session_state.index is not None:

    st.success(
        f"Currently chatting with: "
        f"{st.session_state.file_name}"
    )

    metric1, metric2 = st.columns(2)

    with metric1:

        st.metric(
            "Total text chunks",
            len(st.session_state.chunks)
        )

    with metric2:

        st.metric(
            "Pages with extracted text",
            st.session_state.page_count
        )

else:

    st.info(
        "Upload a PDF from the sidebar and "
        "click Process Document to get started."
    )


# =========================================
# 9. SUGGESTED QUESTIONS
# =========================================

st.markdown(
    '<div class="section-heading">✨ What can you ask?</div>',
    unsafe_allow_html=True
)

suggestion1, suggestion2 = st.columns(2)

with suggestion1:

    st.markdown("""
    - Summarize this document.
    - What are the main topics?
    """)

with suggestion2:

    st.markdown("""
    - Explain important concepts.
    - Find specific information.
    """)


# =========================================
# 10. CHAT INTERFACE
# =========================================

st.markdown(
    '<div class="section-heading">💬 Chat with Your Document</div>',
    unsafe_allow_html=True
)

if st.session_state.index is None:

    st.info(
        "Your AI chat will become available "
        "after processing a PDF document."
    )

else:

    # Display previous messages

    for message in st.session_state.messages:

        with st.chat_message(message["role"]):

            st.markdown(message["content"])

            if message.get("sources"):

                with st.expander("📑 View source references"):

                    for source in message["sources"]:

                        st.markdown(
                            f"**Page {source['page']}** "
                            f"| Similarity: {source['score']:.3f}"
                        )

                        st.caption(
                            source["text"][:500]
                        )

    # Accept user question

    question = st.chat_input(
        "Ask anything about your PDF..."
    )

    if question:

        st.session_state.messages.append({
            "role": "user",
            "content": question
        })

        with st.chat_message("user"):

            st.markdown(question)

        with st.chat_message("assistant"):

            with st.spinner(
                "🤖 Searching document and generating answer..."
            ):

                try:

                    model = get_embedding_model()

                    answer, sources = answer_question(
                        question,
                        st.session_state.index,
                        st.session_state.chunks,
                        model,
                        GROQ_API_KEY
                    )

                    st.markdown(answer)

                    if sources:

                        with st.expander(
                            "📑 View source references",
                            expanded=True
                        ):

                            for source in sources:

                                st.markdown(
                                    f"**Page {source['page']}** "
                                    f"| Similarity: {source['score']:.3f}"
                                )

                                st.caption(
                                    source["text"][:500]
                                )

                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": answer,
                        "sources": sources
                    })

                except Exception as error:

                    error_message = (
                        f"Unable to generate an answer: {error}"
                    )

                    st.error(error_message)

                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": error_message,
                        "sources": []
                    })

        st.rerun()


# =========================================
# 11. FOOTER
# =========================================

st.markdown("---")

st.markdown("""
<div class="footer">
<p><b>DocuMind AI</b> | Intelligent PDF Question Answering</p>
<p>Powered by Retrieval-Augmented Generation (RAG)</p>
<p>Built using Python, Streamlit, FAISS, Sentence Transformers and Groq</p>
</div>
""", unsafe_allow_html=True)
