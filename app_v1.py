import streamlit as st
from rag import repondre

st.set_page_config(page_title="Study Assistant")
st.title("Study Assistant (V1)")
st.caption("Pose une question sur les documents : Solar System, Sun, Earth, Moon, Mars, Jupiter, Saturn.")

# Un formulaire permet d'envoyer la question avec la touche Entrée
with st.form("formulaire"):
    question = st.text_input("Ta question")
    envoyer = st.form_submit_button("Demander")

if envoyer and question.strip():
    try:
        with st.spinner("Recherche en cours..."):
            resultat = repondre(question)
    except Exception as e:                      # par exemple : quota de l'API dépassé
        st.error(f"Erreur : {e}")
        st.stop()

    st.subheader("Réponse")
    st.markdown(resultat["reponse"])
    st.caption(f"Recherche : {resultat['temps']['recherche']:.2f} s | LLM : {resultat['temps']['llm']:.2f} s")

    if resultat["sources"]:
        st.subheader("Sources")
        for i, s in enumerate(resultat["sources"], start=1):
            # Même numéro que dans la réponse : [1], [2]... on peut cliquer pour vérifier
            with st.expander(f"[{i}] {s['document']}, page {s['page']} (score {s['score']:.2f})"):
                st.write(s["texte"])