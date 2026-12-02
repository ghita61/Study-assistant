import json
from pathlib import Path

import streamlit as st
from PIL import Image

from assistant import repondre_structure

BASE = Path(__file__).parent
st.set_page_config(page_title="Study Assistant", page_icon="🪐")
st.title("Study Assistant: solar system")


@st.cache_data
def charger_figures():
    with open(BASE / "data/figures/figures.json", encoding="utf-8") as f:
        data = json.load(f)
    return data if isinstance(data, list) else data.get("figures", [])


FIGURES = charger_figures()

# ---------------- Sidebar: options and image ----------------
image = None
with st.sidebar:
    st.header("Options")
    utiliser_reranker = st.checkbox("Use the reranker (slower, slightly better ranking)")

    st.header("Image (optional)")
    mode = st.radio("Image source", ["None", "Upload an image", "Pick a course figure"])
    if mode == "Upload an image":
        fichier = st.file_uploader("PNG or JPG", type=["png", "jpg", "jpeg"])
        if fichier is not None:
            image = Image.open(fichier)
            st.image(image, caption="Your image")
    elif mode == "Pick a course figure" and FIGURES:
        documents = sorted({f["document"] for f in FIGURES})
        doc = st.selectbox("Document", documents)
        choix = [f for f in FIGURES if f["document"] == doc]
        figure = st.selectbox("Figure", choix, format_func=lambda f: f"page {f['page']} ({f['id']})")
        if figure:
            image = str(BASE / figure["file"])
            st.image(image, caption=f"{figure['document']}, page {figure['page']}")

# ---------------- Question form ----------------
with st.form("question"):
    question = st.text_input("Your question")
    envoyer = st.form_submit_button("Ask")

if envoyer:
    if not question.strip() and image is not None:
        question = "Explain this figure"           # default question when only an image is given
    if not question.strip():
        st.warning("Please type a question.")
    else:
        with st.spinner("Searching..."):
            st.session_state["resultat"] = repondre_structure(
                question, image=image, utiliser_reranker=utiliser_reranker
            )

# ---------------- Display ----------------
r = st.session_state.get("resultat")
if r:
    if r.besoin_clarification:
        st.info(r.question_clarification)
    elif r.refus:
        st.warning(r.reponse)
    else:
        st.write(r.reponse)
        st.caption(f"Confidence: {r.confiance}")

        for c in r.citations:
            with st.expander(f"[{c.numero}] {c.document}, page {c.page} (score {c.score:.2f})"):
                st.write(c.texte)
        for f in r.figures:
            st.image(str(BASE / f.file),
                     caption=f"[F{f.numero}] {f.document}, page {f.page} (score {f.score:.2f})")

    t = r.temps
    st.caption(f"Search: {t.get('recherche', 0)} s | CLIP: {t.get('clip', 0)} s | Model: {t.get('vlm', 0)} s")