import json
import time

import faiss
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer

from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.retrievers import BaseRetriever
from langchain_core.runnables import RunnableLambda, RunnableParallel, RunnablePassthrough
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()                                   # charge la clé API depuis le fichier .env

SEUIL = 0.35                                    # en dessous de ce score : "je ne sais pas"
K = 5                                           # nombre de passages donnés au LLM
MESSAGE_REFUS = "Je ne trouve pas la réponse dans les documents fournis."

# Modèles essayés dans l'ordre : si l'un est indisponible (erreur 503...), on passe au suivant
MODELES_LLM = ["gemini-3.5-flash-lite", "gemini-3.1-flash-lite", "gemini-3.8-flash"]

# ---------------------------------------------------------------
# Données chargées une seule fois : index FAISS, chunks, modèle d'embeddings
# ---------------------------------------------------------------
index = faiss.read_index("index/faiss.index")
with open("index/chunks.json", encoding="utf-8") as f:
    chunks = json.load(f)
modele = SentenceTransformer("all-MiniLM-L6-v2")


def est_reference(texte):
    # Les listes de références contiennent "Retrieved", "Archived" ou plusieurs liens
    return ("Retrieved" in texte) or ("Archived" in texte) or texte.count("http") >= 2


def rechercher(question, k=K):
    # Fonction de recherche inchangée : utilisée par le retriever et par les tests du notebook
    q = modele.encode([question], normalize_embeddings=True).astype("float32")
    scores, ids = index.search(q, 30)           # on cherche large, puis on filtre
    resultats = []
    for score, i in zip(scores[0], ids[0]):
        if est_reference(chunks[i]["texte"]):
            continue
        resultats.append({**chunks[i], "score": float(score)})
        if len(resultats) == k:
            break
    return resultats


# ---------------------------------------------------------------
# 1. Le retriever LangChain : il enveloppe notre fonction rechercher()
# ---------------------------------------------------------------
class RetrieverCours(BaseRetriever):
    def _get_relevant_documents(self, query, *, run_manager=None):
        return [
            Document(
                page_content=p["texte"],
                metadata={"document": p["document"], "page": p["page"], "score": p["score"]},
            )
            for p in rechercher(query)
        ]


retriever = RetrieverCours()

# ---------------------------------------------------------------
# 2. Le prompt
# ---------------------------------------------------------------
prompt = ChatPromptTemplate.from_template(
    """You are a study assistant. Answer the question using ONLY the passages below.
Cite the passages you use like [1], [2].
If the passages do not contain the answer, say that the documents do not contain it.
Do not use outside knowledge. Answer in the same language as the question.

PASSAGES:
{contexte}

QUESTION: {question}

ANSWER:"""
)

# ---------------------------------------------------------------
# 3. Le LLM Gemini, avec plusieurs modèles de secours
# ---------------------------------------------------------------
def creer_llm(nom):
    # thinking_level="low" : moins de réflexion interne, donc réponse plus rapide
    # max_retries=2 : LangChain réessaie 2 fois en cas d'erreur temporaire
    return ChatGoogleGenerativeAI(model=nom, thinking_level="low", max_retries=2)


llm = creer_llm(MODELES_LLM[0]).with_fallbacks([creer_llm(nom) for nom in MODELES_LLM[1:]])


def en_texte(message):
    # Avec Gemini 3, le contenu peut être une liste de blocs : .text donne toujours le texte simple
    return str(message.text)


def formater(docs):
    # On numérote les passages pour que le LLM puisse les citer [1], [2]...
    return "\n\n".join(
        f"[{i + 1}] ({d.metadata['document']}, page {d.metadata['page']})\n{d.page_content}"
        for i, d in enumerate(docs)
    )


# prompt -> LLM -> texte : la partie "génération" de la chaîne
generer = prompt | llm | RunnableLambda(en_texte)


def generer_ou_refuser(entree):
    docs = entree["docs"]
    # Meilleur passage trop éloigné de la question : on n'appelle pas le LLM
    if not docs or docs[0].metadata["score"] < SEUIL:
        return {"docs": [], "reponse": MESSAGE_REFUS, "t_llm": 0.0}
    t = time.perf_counter()
    reponse = generer.invoke({"contexte": formater(docs), "question": entree["question"]})
    return {"docs": docs, "reponse": reponse, "t_llm": time.perf_counter() - t}


# ---------------------------------------------------------------
# 4. La chaîne RAG complète : question -> retriever -> (refus ou génération)
# ---------------------------------------------------------------
chaine = RunnableParallel(docs=retriever, question=RunnablePassthrough()) | RunnableLambda(generer_ou_refuser)


def repondre(question):
    t0 = time.perf_counter()
    sortie = chaine.invoke(question)
    total = time.perf_counter() - t0

    # Même format qu'avant : l'application Streamlit n'a pas besoin de changer
    sources = [
        {
            "document": d.metadata["document"],
            "page": d.metadata["page"],
            "score": d.metadata["score"],
            "texte": d.page_content,
        }
        for d in sortie["docs"]
    ]
    return {
        "reponse": sortie["reponse"],
        "sources": sources,
        "temps": {"recherche": total - sortie["t_llm"], "llm": sortie["t_llm"]},
    }
