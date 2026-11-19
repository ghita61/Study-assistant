import json
import faiss
from sentence_transformers import SentenceTransformer
from dotenv import load_dotenv
from google import genai
from google.genai import types
import time

load_dotenv()                                   # charge GEMINI_API_KEY depuis .env

# Modèles essayés dans l'ordre. Ajoute un 2e nom (de préférence un "flash-lite") après avoir listé les modèles.
MODELES_LLM = ["gemini-3.5-flash-lite", "gemini-3.1-flash-lite", "gemini-3.8-flash"]
SEUIL = 0.35                                    # en dessous : "je ne sais pas"

# Chargés une seule fois : index FAISS, chunks, modèle d'embeddings, client LLM
index = faiss.read_index("index/faiss.index")
with open("index/chunks.json", encoding="utf-8") as f:
    chunks = json.load(f)
modele = SentenceTransformer("all-MiniLM-L6-v2")
client = genai.Client()


def est_reference(texte):
    # Les listes de références contiennent "Retrieved", "Archived" ou plusieurs liens
    return ("Retrieved" in texte) or ("Archived" in texte) or texte.count("http") >= 2


def rechercher(question, k=5):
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

def appeler_llm(prompt):
    derniere_erreur = None
    for nom in MODELES_LLM:                      # on essaie chaque modèle dans l'ordre
        for tentative in range(3):               # 3 essais par modèle
            try:
                reponse = client.models.generate_content(
                    model=nom,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        thinking_config=types.ThinkingConfig(thinking_level="low")
                    ),
                )
                return reponse.text
            except Exception as e:
                derniere_erreur = e
                if "503" in str(e) or "UNAVAILABLE" in str(e):
                    time.sleep(2 * (tentative + 1))   # modèle surchargé : on attend 2 s, 4 s, 6 s
                else:
                    raise                              # autre erreur (clé, quota) : inutile de réessayer
    raise derniere_erreur

def repondre(question, k=5):
    t0 = time.perf_counter()
    passages = rechercher(question, k)
    t_recherche = time.perf_counter() - t0          # durée de la recherche

    if not passages or passages[0]["score"] < SEUIL:
        return {"reponse": "Je ne trouve pas la réponse dans les documents fournis.",
                "sources": [], "temps": {"recherche": t_recherche, "llm": 0.0}}

    contexte = "\n\n".join(
        f"[{i+1}] ({p['document']}, page {p['page']})\n{p['texte']}"
        for i, p in enumerate(passages)
    )
    prompt = f"""You are a study assistant. Answer the question using ONLY the passages below.
Cite the passages you use like [1], [2].
If the passages do not contain the answer, say that the documents do not contain it.
Do not use outside knowledge. Answer in the same language as the question.

PASSAGES:
{contexte}

QUESTION: {question}

ANSWER:"""

    t1 = time.perf_counter()
    texte = appeler_llm(prompt)
    t_llm = time.perf_counter() - t1

    return {"reponse": texte, "sources": passages,
            "temps": {"recherche": t_recherche, "llm": t_llm}}