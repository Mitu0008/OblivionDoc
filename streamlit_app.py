# streamlit_app.py
import streamlit as st
from pathlib import Path
import os
import tempfile
import pandas as pd
import faiss
from sentence_transformers import SentenceTransformer
from PyPDF2 import PdfReader
import docx
from collections import Counter
from wordcloud import WordCloud
import matplotlib.pyplot as plt
import re
import textstat

# ==============================
# Page Setup
# ==============================
st.set_page_config(
    page_title="📘 OblivionDoc Analyzer",
    page_icon="📑",
    layout="wide"
)

# Background CSS (Dark Overlay)
page_bg = """
<style>
[data-testid="stAppViewContainer"] {
    background-image: url("https://encrypted-tbn0.gstatic.com/images?q=tbn:ANd9GcQA55ylqsk623KneLIIFBM50yQWssD7fPx5VSoAvgaGhTN1DemX-9Mw49g&s");
    background-size: cover;
    background-position: center;
    background-attachment: fixed;
}

/* Header transparent */
[data-testid="stHeader"] {background: rgba(0,0,0,0);}

/* Sidebar semi-dark */
[data-testid="stSidebar"] {
    background-color: rgba(20, 20, 20, 0.85);
    color: white;
}

/* Main container dark overlay */
.block-container {
    background-color: rgba(0, 0, 0, 0.75); 
    padding: 2rem;
    border-radius: 12px;
    color: white;
}
</style>
"""
st.markdown(page_bg, unsafe_allow_html=True)


st.title("📘 OblivionDoc: Document Analyzer")
st.caption("Upload files, preview them, get summaries, search, and visualize your data with style!")

# ==============================
# Helper functions
# ==============================
def read_txt(file_path):
    with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
        return f.read()

def read_pdf(file_path):
    text = ""
    pdf_reader = PdfReader(file_path)
    for page in pdf_reader.pages:
        if page.extract_text():
            text += page.extract_text() + "\n"
    return text

def read_docx(file_path):
    doc = docx.Document(file_path)
    return "\n".join([p.text for p in doc.paragraphs])

def load_document(file):
    suffix = Path(file.name).suffix.lower()
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(file.read())
        tmp_path = tmp.name

    if suffix == ".txt":
        return read_txt(tmp_path), "txt"
    elif suffix == ".pdf":
        return read_pdf(tmp_path), "pdf"
    elif suffix == ".docx":
        return read_docx(tmp_path), "docx"
    elif suffix == ".csv":
        return pd.read_csv(tmp_path), "csv"
    elif suffix in [".xls", ".xlsx"]:
        return pd.read_excel(tmp_path), "excel"
    else:
        st.error("Unsupported file format. Please upload .txt, .pdf, .docx, .csv, or Excel")
        return "", ""

def embed_texts(texts, model):
    return model.encode(texts, show_progress_bar=False)

def build_vector_index(chunks, model):
    embeddings = embed_texts(chunks, model)
    index = faiss.IndexFlatL2(embeddings.shape[1])
    index.add(embeddings)
    return index

def search_index(query, chunks, index, model, top_k=3):
    q_emb = model.encode([query])
    D, I = index.search(q_emb, top_k)
    return [chunks[i] for i in I[0]]

def chunk_text(text, chunk_size=400):
    words = text.split()
    return [" ".join(words[i:i+chunk_size]) for i in range(0, len(words), chunk_size)]

def summarize_text(text, n_sentences=3):
    sentences = text.split(". ")
    return ". ".join(sentences[:n_sentences]) + "..."

def extract_keywords(text, top_n=15):
    words = [w.lower() for w in text.split() if w.isalpha()]
    freq = Counter(words)
    return freq.most_common(top_n)

def extract_ngrams(text, n=2, top_n=10):
    words = [w.lower() for w in text.split() if w.isalpha()]
    ngrams = zip(*[words[i:] for i in range(n)])
    freq = Counter([" ".join(g) for g in ngrams])
    return freq.most_common(top_n)

def search_in_text(query, text):
    sentences = re.split(r'(?<=[.!?]) +', text)
    return [s for s in sentences if query.lower() in s.lower()]

# ==============================
# Initialize Session State
# ==============================
if "index" not in st.session_state:
    st.session_state.index = None
    st.session_state.chunks = []
    st.session_state.model = SentenceTransformer("all-MiniLM-L6-v2")
    st.session_state.uploaded_files = []
    st.session_state.text_data = ""
    st.session_state.file_type = ""

# ==============================
# Sidebar
# ==============================
with st.sidebar:
    st.header("⚙️ Settings")
    top_k = st.slider("Number of results", 1, 5, 3)
    st.markdown("### 📂 Uploaded Files")
    if st.session_state["uploaded_files"]:
        for fname in st.session_state["uploaded_files"]:
            st.write("📄", fname)

# ==============================
# File Upload
# ==============================
uploaded_file = st.file_uploader("📂 Upload your document", type=["pdf", "txt", "docx", "csv", "xls", "xlsx"])
if uploaded_file is not None:
    content, ftype = load_document(uploaded_file)
    if content is not None:
        st.session_state.file_type = ftype
        st.session_state.uploaded_files.append(uploaded_file.name)

        if ftype in ["txt", "pdf", "docx"]:
            st.session_state.text_data = content
            chunks = chunk_text(content)
            st.session_state.index = build_vector_index(chunks, st.session_state.model)
            st.session_state.chunks = chunks
            st.success(f"✅ {uploaded_file.name} uploaded and indexed!")

        elif ftype in ["csv", "excel"]:
            st.session_state.text_data = None
            st.success(f"✅ {uploaded_file.name} uploaded as DataFrame!")

# ==============================
# Tabs for Features
# ==============================
tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs(
    ["👀 Preview", "📊 Insights", "🔎 Q&A", "☁️ Keywords", "🔍 Search", "🗑️ Manage"]
)

# Preview Tab
with tab1:
    st.subheader("👀 File Preview")
    if st.session_state.file_type in ["txt", "pdf", "docx"]:
        preview = st.session_state.text_data[:1500] + "..."
        st.text_area("Preview", preview, height=250)
        st.download_button("⬇️ Download Full Text", st.session_state.text_data, file_name="document_text.txt")
    elif st.session_state.file_type in ["csv", "excel"]:
        st.dataframe(content.head())
    else:
        st.info("Upload a file to preview.")

# Insights Tab
with tab2:
    st.subheader("📊 File Insights")
    if st.session_state.file_type in ["txt", "pdf", "docx"]:
        text = st.session_state.text_data
        st.write(f"**Word Count:** {len(text.split())}")
        st.write(f"**Character Count:** {len(text)}")
        st.write(f"**Sentence Count:** {len(re.split(r'[.!?]', text))}")
        st.write(f"**Readability (Flesch score):** {textstat.flesch_reading_ease(text):.2f}")
        st.write("**Summary:**")
        st.success(summarize_text(text))
    elif st.session_state.file_type in ["csv", "excel"]:
        st.write("### Dataset Summary")
        st.write(content.describe(include="all"))
        st.bar_chart(content.select_dtypes(include="number"))
    else:
        st.info("Upload a file to see insights.")

# Q&A Tab
with tab3:
    st.subheader("🔎 Ask your document")
    query = st.text_input("Type your question here...")
    if st.button("Get Answer"):
        if st.session_state.file_type in ["txt", "pdf", "docx"]:
            if st.session_state.index is None:
                st.error("Please upload a document first!")
            else:
                results = search_index(query, st.session_state.chunks, st.session_state.index, st.session_state.model, top_k=top_k)
                with st.expander("📌 Answers", expanded=True):
                    for i, r in enumerate(results, 1):
                        st.markdown(f"**{i}.** {r}")
        elif st.session_state.file_type in ["csv", "excel"]:
            st.warning("Q&A currently supports only text-based documents.")

# Keywords Tab
with tab4:
    st.subheader("☁️ Keyword Extraction & Word Cloud")
    if st.session_state.file_type in ["txt", "pdf", "docx"]:
        keywords = extract_keywords(st.session_state.text_data)
        st.write("**Top Keywords:**")
        st.table(pd.DataFrame(keywords, columns=["Word", "Frequency"]))
        st.write("**Top Phrases (Bigrams):**")
        st.table(pd.DataFrame(extract_ngrams(st.session_state.text_data), columns=["Phrase", "Frequency"]))
        wc = WordCloud(width=800, height=400, background_color="white").generate(st.session_state.text_data)
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.imshow(wc, interpolation="bilinear")
        ax.axis("off")
        st.pyplot(fig)

# Search Tab
with tab5:
    st.subheader("🔍 Search in Document")
    if st.session_state.file_type in ["txt", "pdf", "docx"]:
        keyword = st.text_input("Enter keyword to search:")
        if st.button("Search"):
            matches = search_in_text(keyword, st.session_state.text_data)
            if matches:
                for m in matches[:10]:
                    st.markdown(f"✅ {m}")
            else:
                st.warning("No matches found.")
    else:
        st.info("Text search works for text-based documents only.")

# Manage Tab
with tab6:
    if st.button("🗑️ Clear All"):
        for key in ["index", "chunks", "uploaded_files", "text_data", "file_type"]:
            st.session_state[key] = [] if key == "uploaded_files" else None
        st.success("Session cleared!")
        st.rerun()
