"""
AI HR Interview Assistant — Streamlit app.

Level 1 : General CS questions sampled from general_questions.csv
Level 2 : Deep resume-specific questions from the trained Seq2Seq model
          (no API key, no internet — fully local inference)
"""
import os
import numpy as np
import torch
import streamlit as st
import pandas as pd
import fitz  # PyMuPDF
import easyocr

from model import Encoder, Decoder, Seq2Seq
from utils import (
    encode, pad_sequence,
    extract_skills_from_resume,
    load_general_questions,
    load_resume_questions,
)

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="AI HR Interview Assistant",
    page_icon="🤖",
    layout="wide",
)

st.markdown("""
<style>
.stButton>button {
    width:100%; height:55px; font-size:18px; font-weight:bold;
    border-radius:8px;
    background:linear-gradient(135deg,#4f46e5 0%,#7c3aed 100%);
    color:white; border:none;
    transition:transform .2s,box-shadow .2s;
}
.stButton>button:hover { transform:translateY(-2px); box-shadow:0 4px 12px rgba(124,58,237,.3); }
.q-card-general {
    background:rgba(99,102,241,.08); padding:1.25rem;
    border-radius:10px; border-left:5px solid #4f46e5; margin-bottom:1rem;
}
.q-card-resume {
    background:rgba(16,185,129,.08); padding:1.25rem;
    border-radius:10px; border-left:5px solid #10b981; margin-bottom:1rem;
}
.q-title { font-weight:800; font-size:1.05em; margin-bottom:.5rem;
           display:flex; align-items:center; gap:10px; }
.q-text  { font-size:1.1em; line-height:1.6; }
.badge-easy   { background:#10b981; color:white; padding:2px 8px; border-radius:12px; font-size:.8em; }
.badge-medium { background:#f59e0b; color:white; padding:2px 8px; border-radius:12px; font-size:.8em; }
.badge-hard   { background:#ef4444; color:white; padding:2px 8px; border-radius:12px; font-size:.8em; }
.badge-skill  { background:#6366f1; color:white; padding:2px 10px; border-radius:12px; font-size:.8em; }
</style>
""", unsafe_allow_html=True)


# ── Cached loaders ────────────────────────────────────────────────────────────
@st.cache_resource
def load_ocr():
    return easyocr.Reader(["en"], gpu=torch.cuda.is_available())


@st.cache_resource
def load_model():
    """Loads the trained Seq2Seq model from disk."""
    path = "saved_model/model.pth"
    if not os.path.exists(path):
        return None, None, None, None, None

    device     = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(path, map_location=device, weights_only=False)

    cfg        = checkpoint["config"]
    word2idx   = checkpoint["word2idx"]
    idx2word   = checkpoint["idx2word"]

    encoder = Encoder(cfg["vocab_size"], cfg["embed_dim"],
                      cfg["hidden_dim"], cfg["num_layers"], cfg["dropout"])
    decoder = Decoder(cfg["vocab_size"], cfg["embed_dim"],
                      cfg["hidden_dim"], cfg["num_layers"], cfg["dropout"])
    model   = Seq2Seq(encoder, decoder, device)
    model.load_state_dict(checkpoint["state_dict"])
    model.to(device).eval()

    return model, word2idx, idx2word, device, cfg


@st.cache_data
def cached_general_df():
    return load_general_questions()


@st.cache_data
def cached_resume_df():
    return load_resume_questions()


# ── PDF extraction ────────────────────────────────────────────────────────────
def extract_resume_text(uploaded_file) -> str:
    text = ""
    doc  = fitz.open(stream=uploaded_file.read(), filetype="pdf")
    for page in doc:
        text += page.get_text() + " "

    if not text.strip():
        st.info("No text layer — running OCR...")
        reader = load_ocr()
        for page in doc:
            pix = page.get_pixmap(alpha=False)
            img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.h, pix.w, pix.n)
            text += " ".join(reader.readtext(img, detail=0)) + " "

    return text.strip()


# ── Question generation ───────────────────────────────────────────────────────
def generate_question(model, word2idx, idx2word, device, cfg,
                      skill: str, temperature: float = 0.75) -> str:
    """Run inference: skill text → deep interview question."""
    src_ids = encode(skill, word2idx, add_sos=True, add_eos=True)
    src_ids = pad_sequence(src_ids, cfg["max_src_len"])
    src     = torch.tensor([src_ids], dtype=torch.long).to(device)

    q = model.generate(
        src, idx2word,
        sos_idx=word2idx["<sos>"],
        eos_idx=word2idx["<eos>"],
        max_len=cfg["max_trg_len"],
        temperature=temperature,
    )

    q = q.strip()
    if q and not q.endswith("?"):
        q += "?"
    return q[0].upper() + q[1:] if q else ""


# ── UI ────────────────────────────────────────────────────────────────────────
st.title("🤖 AI HR Interview Assistant")
st.markdown(
    "<p style='font-size:1.15em;color:gray;'>"
    "Generates a two-level Computer Science interview packet: "
    "<b>general fundamentals</b> (dataset) + "
    "<b>deep resume-specific questions</b> (trained Seq2Seq model — fully local)."
    "</p>",
    unsafe_allow_html=True,
)
st.divider()

model, word2idx, idx2word, device, cfg = load_model()
general_df = cached_general_df()
resume_df  = cached_resume_df()

if model is None:
    st.error("Model not found. Run `python train.py` first to train and save the model.")
    st.stop()

col1, col2 = st.columns([1, 1.5], gap="large")

with col1:
    st.subheader("1. Candidate Resume")
    method = st.radio("Input method:", ["Upload PDF", "Paste Text"], horizontal=True)
    resume_text = ""

    if method == "Upload PDF":
        uploaded = st.file_uploader("Drop resume PDF here", type=["pdf"])
        if uploaded:
            with st.spinner("Extracting text..."):
                try:
                    resume_text = extract_resume_text(uploaded)
                    if resume_text:
                        st.success(f"Extracted {len(resume_text)} characters.")
                    else:
                        st.error("Could not extract text from this PDF.")
                except Exception as e:
                    st.error(f"PDF error: {e}")
    else:
        resume_text = st.text_area("Paste resume text here:", height=280)

    st.write("")

    all_topics      = sorted(general_df["Topic"].unique())
    selected_topics = st.multiselect(
        "Filter Level 1 topics (leave empty = all):", options=all_topics
    )

    temperature = st.slider(
        "Generation temperature (higher = more creative):",
        min_value=0.5, max_value=1.2, value=0.75, step=0.05,
    )

    generate_clicked = st.button("Generate Interview Packet 🚀")

with col2:
    st.subheader("2. Interview Packet")

    if generate_clicked:
        if not resume_text.strip():
            st.error("Please provide a resume on the left first.")
        else:
            # ── Level 1: General CS Questions ─────────────────────────────
            st.markdown("#### Level 1 — Core CS Fundamentals")
            pool = general_df.copy()
            if selected_topics:
                pool = pool[pool["Topic"].isin(selected_topics)]
            if pool.empty:
                pool = general_df.copy()

            for _, row in pool.sample(n=min(5, len(pool))).iterrows():
                diff  = str(row.get("Difficulty", "Medium"))
                badge = f"badge-{diff.lower()}"
                topic = str(row.get("Topic", "CS"))
                st.markdown(f"""
                <div class="q-card-general">
                    <div class="q-title">{topic} <span class="{badge}">{diff}</span></div>
                    <div class="q-text">{row['Question']}</div>
                </div>
                """, unsafe_allow_html=True)

            st.write("")

            # ── Level 2: Resume-Specific Deep Dives ───────────────────────
            st.markdown("#### Level 2 — Resume-Specific Deep Dives")
            skills = extract_skills_from_resume(resume_text, resume_df)

            if not skills:
                st.warning(
                    "No recognised CS skills found in the resume. "
                    "Try including more of the technical sections."
                )
            else:
                seen_qs: set[str] = set()
                for skill in skills:
                    # Generate 2 questions per skill with different temperatures
                    for t_offset in [0.0, 0.15]:
                        q = generate_question(
                            model, word2idx, idx2word, device, cfg,
                            skill, temperature=temperature + t_offset,
                        )
                        if not q or q in seen_qs:
                            continue
                        seen_qs.add(q)

                        st.markdown(f"""
                        <div class="q-card-resume">
                            <div class="q-title">
                                Deep Dive <span class="badge-skill">{skill}</span>
                            </div>
                            <div class="q-text">{q}</div>
                        </div>
                        """, unsafe_allow_html=True)
