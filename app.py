import numpy as np
import pandas as pd
import streamlit as st
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

st.set_page_config(page_title="Semantic Search — ANTARA", page_icon="🔎", layout="wide")

DATA_PATH = "dataset_semantic.csv"
EMB_PATH = "doc_embeddings.npy"
DOC_IDS_PATH = "embedding_doc_ids.csv"
MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"

@st.cache_resource
def load_model():
    return SentenceTransformer(MODEL_NAME)

@st.cache_data
def load_data():
    df = pd.read_csv(DATA_PATH, encoding="utf-8-sig")
    df["doc_id"] = df["doc_id"].astype(str).str.strip()
    df["doc_text"] = df["doc_text"].fillna("").astype(str).str.strip()
    doc_ids = pd.read_csv(DOC_IDS_PATH)["doc_id"].astype(str).str.strip().tolist()
    embeddings = np.load(EMB_PATH)
    df = df.set_index("doc_id").loc[doc_ids].reset_index()
    return df, embeddings

def make_snippet(text, max_chars=280):
    text = " ".join(str(text).split())
    return text if len(text) <= max_chars else text[:max_chars].rsplit(" ", 1)[0] + "..."

def search(query, model, df, doc_embeddings, top_k=5):
    q_emb = model.encode([query.strip()], convert_to_numpy=True, normalize_embeddings=True)
    scores = cosine_similarity(q_emb, doc_embeddings)[0]
    top_idx = np.argsort(scores)[::-1][:top_k]
    res = df.iloc[top_idx].copy().reset_index(drop=True)
    res["similarity"] = scores[top_idx]
    res.insert(0, "rank", range(1, len(res) + 1))
    return res

st.title("🔎 Prototipe Semantic Search — Berita Olahraga ANTARA")
df_docs, doc_embeddings = load_data()
model = load_model()

top_k = st.sidebar.slider("Jumlah hasil (Top-K)", 5, 15, 5)

with st.form("search_form"):
    query = st.text_input("Masukkan query pencarian:", placeholder="Contoh: juara tenis indonesia")
    submitted = st.form_submit_button("Cari Dokumen")

if submitted and query.strip():
    results = search(query, model, df_docs, doc_embeddings, top_k=top_k)
    st.subheader(f"Hasil Top-{top_k} untuk: \"{query}\"")
    for _, row in results.iterrows():
        with st.container(border=True):
            c1, c2 = st.columns([4, 1])
            c1.markdown(f"### #{row['rank']} · [{row['doc_id']}] {row['title']}")
            c2.metric("Cosine", f"{row['similarity']:.4f}")
            st.write(make_snippet(row["content"] if "content" in row else row["doc_text"]))
            st.caption(f"URL: {row['url']}")