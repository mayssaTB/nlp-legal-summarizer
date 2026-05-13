import streamlit as st
import os
from summarizer import (
    extract_text_from_pdf,
    extractive_summary,
    abstractive_summary,
    load_abstractive_model,
    compute_rouge,
)

# ─── Configuration de la page ────────────────────────────────────────────────
st.set_page_config(
    page_title="Legal Document Summarizer",
    page_icon="⚖️",
    layout="wide"
)

st.title("⚖️ Automatic Legal Document Summarizer")
st.markdown("Upload a legal PDF document and get an automatic summary using NLP.")

# ─── Chargement du modèle BART (une seule fois) ──────────────────────────────
@st.cache_resource
def get_abstractive_model():
    with st.spinner("Loading BART model... (first time only, ~1 min)"):
        return load_abstractive_model()

# ─── Sidebar : paramètres ────────────────────────────────────────────────────
st.sidebar.header("⚙️ Settings")

method = st.sidebar.selectbox(
    "Extractive method",
    ["textrank", "lexrank"],
    help="Algorithm used for extractive summarization"
)

num_sentences = st.sidebar.slider(
    "Number of sentences (extractive)",
    min_value=3, max_value=15, value=5
)

use_abstractive = st.sidebar.checkbox(
    "Enable Abstractive Summary (BART)",
    value=False,
    help="Slower but generates new sentences"
)

compute_rouge_scores = st.sidebar.checkbox(
    "Compute ROUGE scores",
    value=True
)

# ─── Upload du PDF ───────────────────────────────────────────────────────────
uploaded_file = st.file_uploader("📄 Upload your legal PDF", type=["pdf"])

if uploaded_file is not None:

    # Sauvegarde temporaire du PDF
    pdf_path = os.path.join("documents", uploaded_file.name)
    with open(pdf_path, "wb") as f:
        f.write(uploaded_file.read())

    st.success(f"✅ File uploaded: {uploaded_file.name}")

    # Extraction du texte
    with st.spinner("Extracting text from PDF..."):
        text = extract_text_from_pdf(pdf_path)

    if len(text) < 100:
        st.error("❌ Could not extract enough text from this PDF.")
        st.stop()

    # Affichage du texte original
    with st.expander("📖 Original Text (preview)"):
        st.write(text[:2000] + "..." if len(text) > 2000 else text)

    st.markdown("---")

    # ─── Résumé Extractif ────────────────────────────────────────────────────
    col1, col2 = st.columns(2)

    with col1:
        st.subheader(f"📝 Extractive Summary ({method.upper()})")
        with st.spinner("Generating extractive summary..."):
            ext_summary = extractive_summary(text, method=method, num_sentences=num_sentences)
        st.write(ext_summary)

        if compute_rouge_scores:
            rouge = compute_rouge(text[:3000], ext_summary)
            st.markdown("**ROUGE Scores:**")
            r1, r2, rl = st.columns(3)
            r1.metric("ROUGE-1", rouge["ROUGE-1"])
            r2.metric("ROUGE-2", rouge["ROUGE-2"])
            rl.metric("ROUGE-L", rouge["ROUGE-L"])

    # ─── Résumé Abstractif ───────────────────────────────────────────────────
    with col2:
        st.subheader("🤖 Abstractive Summary (BART)")
        if use_abstractive:
            model = get_abstractive_model()
            with st.spinner("Generating abstractive summary... (may take 1-2 min)"):
                abs_summary = abstractive_summary(text, model)
            st.write(abs_summary)

            if compute_rouge_scores:
                rouge_abs = compute_rouge(text[:3000], abs_summary)
                st.markdown("**ROUGE Scores:**")
                a1, a2, al = st.columns(3)
                a1.metric("ROUGE-1", rouge_abs["ROUGE-1"])
                a2.metric("ROUGE-2", rouge_abs["ROUGE-2"])
                al.metric("ROUGE-L", rouge_abs["ROUGE-L"])
        else:
            st.info("Enable 'Abstractive Summary' in the sidebar to activate BART.")

    st.markdown("---")
    st.caption("NLP Project — Legal Document Summarizer | ESPRIT 2024-2025")