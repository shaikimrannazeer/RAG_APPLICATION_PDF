import streamlit as st
from langchain.llms import OpenAI
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate
import os
import tempfile
from ingestion.data_ingestion import ingest_data

# --- Page Config ---
st.set_page_config(page_title="Smart QA Assistant", layout="wide")

# --- Custom CSS Styling ---
st.markdown("""
    <style>
    body {
        background: linear-gradient(135deg, #f0f4ff, #dfe9f3);
        color: #222 !important;
    }
    .main {
        background-color: #ffffff;
        padding: 2rem;
        border-radius: 15px;
        box-shadow: 0px 4px 25px rgba(0,0,0,0.1);
    }

    /* Title */
    h1, h2, h3, h4, h5, h6 {
        color: #0d47a1 !important;
        font-weight: 700;
    }

    /* Sidebar */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #1565c0, #1e88e5);
        color: white !important;
    }
    [data-testid="stSidebar"] h1, 
    [data-testid="stSidebar"] h2, 
    [data-testid="stSidebar"] h3, 
    [data-testid="stSidebar"] label, 
    [data-testid="stSidebar"] p {
        color: white !important;
    }

    /* Buttons */
    .stButton>button {
        background-color: #1e88e5 !important;
        color: white !important;
        font-weight: 600;
        border-radius: 8px;
        transition: 0.3s;
        border: none;
        padding: 0.6rem 1.2rem;
    }
    .stButton>button:hover {
        background-color: #1565c0 !important;
        transform: scale(1.05);
    }

    /* Input boxes */
    .stTextInput>div>div>input {
        background-color: #f8f9fa !important;
        color: #000 !important;
    }

    /* Success / Answer Box */
    .stSuccess {
        background-color: #e3f2fd !important;
        color: #000 !important;
        border-radius: 10px;
        padding: 15px;
    }

    /* Footer */
    footer, .stCaption, small {
        color: #333 !important;
    }
    a {
        color: #0d47a1 !important;
        font-weight: 600;
        text-decoration: none;
    }
    a:hover {
        color: #1565c0 !important;
        text-decoration: underline;
    }
    </style>
""", unsafe_allow_html=True)

# --- Header ---
st.title("💡 Smart QA Assistant")
st.markdown("Upload PDFs • Ask Questions • Get Smart Answers")

# --- Sidebar ---
st.sidebar.header("⚙️ Settings & Upload")
uploaded_files = st.sidebar.file_uploader(
    "Upload one or more PDF files",
    type=["pdf"],
    accept_multiple_files=True
)
api_key = st.sidebar.text_input("🔑 Enter OpenAI API Key", type="password")

# --- Helper Function ---
def create_retrieval_qa_chain(vectorstore, api_key):
    llm = OpenAI(api_key=api_key)
    prompt = PromptTemplate(
        input_variables=["context", "question"],
        template="""
        You are a helpful AI assistant. Use the context below to answer clearly and precisely.

        Context: {context}

        Question: {question}

        Answer:
        """,
    )
    qa_chain = RetrievalQA.from_chain_type(
        llm=llm,
        retriever=vectorstore.as_retriever(),
        chain_type="stuff",
        chain_type_kwargs={"prompt": prompt}
    )
    return qa_chain

# --- Main App Logic ---
if uploaded_files and api_key:
    with st.spinner("Processing your documents..."):
        temp_dir = tempfile.mkdtemp()
        for file in uploaded_files:
            file_path = os.path.join(temp_dir, file.name)
            with open(file_path, "wb") as f:
                f.write(file.read())

        vectorstore = ingest_data(temp_dir)
        qa_chain = create_retrieval_qa_chain(vectorstore, api_key)

    st.success("✅ Documents processed successfully! You can now ask questions.")

    # Question Input
    st.markdown("### 💬 Ask a Question")
    user_question = st.text_input("Type your question here...", placeholder="e.g. What are the key skills mentioned in the resume?")

    if st.button("🚀 Get Answer"):
        if user_question.strip():
            with st.spinner("Thinking..."):
                answer = qa_chain.run(user_question)
                st.markdown("### 🧠 Answer")
                st.success(answer)
        else:
            st.warning("Please type a question first.")
else:
    st.info("Please upload PDFs and enter your OpenAI API key to start.")

# --- Footer ---
st.markdown("---")
st.markdown("""
<div style='text-align: center;'>
    <p><b>Developed by <span style='color:#0d47a1;'>Shaik Imran Nazeer</span></b></p>
    <p>
        <a href='https://github.com/shaikimrannazeer' target='_blank'>GitHub</a> |
        <a href='https://www.linkedin.com/in/shaikimrannazeer7/' target='_blank'>LinkedIn</a>
    </p>
    <small>Built with ❤️ using LangChain, OpenAI & Streamlit</small>
</div>
""", unsafe_allow_html=True)
