"""C2: structured answers (Pydantic) on top of the A4 pipeline. multimodal.py is not modified."""
import time
import re

from langchain_core.messages import HumanMessage

from multimodal import (rechercher, SEUIL, SEUIL_FIGURE, MAX_FIGURES, MESSAGE_REFUS,
                        BASE, _bloc_image)
from rag import creer_llm, MODELES_LLM
from visual_search import chercher_figures
from schemas import SortieLLM, ReponseStructuree, construire_reponse

PROMPT = """You are a study assistant for a course on the solar system.
Use ONLY the numbered passages and the figures given below.

Fill in the fields:
- reponse: the answer. Cite passages as [1], [2] and figures as [F1], [F2] inside the text. Answer in the same language as the question (English question: English answer; French question: French answer).
- passages_utilises: the numbers n of the passages [n] you actually used.
- figures_utilisees: the numbers n of the figures [Fn] you actually used.
- confiance: "haute" if the sources clearly answer, "moyenne" if they answer partly, "faible" if weak or loosely related.
- besoin_clarification: true ONLY if the question is too vague to answer (for example "tell me more about it"). Then leave reponse empty and write one short question in question_clarification. Otherwise false.

Rules:
- If a "Student image" is given, explain it first. Describe only what is visible; if it is unclear, say you cannot tell.
- The closest course figures may be only loosely related: say so if they do not match.
- Do not invent anything. If the material does not answer the question, set reponse to exactly: "{refus}", use no passages or figures, and set confiance to "faible".

Question: {question}
"""

MOTS_COURS = ("sun", "solar", "earth", "moon", "mars", "jupiter", "saturn", "planet",
              "asteroid", "comet", "orbit", "star", "galax", "eclipse")
MOTS_VAGUES = {"it", "this", "that", "these", "those", "them", "they", "its", "more"}
QUESTION_PAR_DEFAUT = "Which planet or topic of the course do you mean? Please give more details."


def est_vague(question):
    """Free rule, no API call. Vague = no course term AND (2 words or fewer, or a vague word like 'it')."""
    q = question.lower()
    if any(m in q for m in MOTS_COURS):
        return False
    mots = re.findall(r"[a-zà-ÿ']+", q)
    return len(mots) <= 2 or any(m in MOTS_VAGUES for m in mots)

def _appeler_llm_structure(contenu):
    """Try the Gemini models in order; each one must return a valid SortieLLM."""
    message = HumanMessage(content=contenu)
    erreurs = []
    for nom in MODELES_LLM:
        try:
            return creer_llm(nom).with_structured_output(SortieLLM).invoke([message]), None
        except Exception as e:                     # 503, quota, invalid output: next model
            erreurs.append(f"{nom}: {str(e)[:100]}")
    return None, " | ".join(erreurs)


def repondre_structure(question, image=None, utiliser_reranker=False):
    temps = {"recherche": 0.0, "clip": 0.0, "vlm": 0.0}

    # 1. text path (V1, optionally with the Block B reranker)
    t = time.time()
    if utiliser_reranker:
        from reranker import rechercher_rerank
        passages = rechercher_rerank(question, k=5)
    else:
        passages = rechercher(question)
    temps["recherche"] = round(time.time() - t, 3)
    texte_ok = bool(passages) and max(p["score"] for p in passages) >= SEUIL
    passages = passages if texte_ok else []

    # 2. visual path (same rules and thresholds as multimodal.py)
    t = time.time()
    figures = []
    if image is not None:
        figures += chercher_figures(image=image, k=MAX_FIGURES)
    for f in chercher_figures(texte=question, k=3):
        if f["score"] >= SEUIL_FIGURE and all(f["id"] != g["id"] for g in figures):
            figures.append(f)
    figures = figures[:MAX_FIGURES]
    temps["clip"] = round(time.time() - t, 3)

    # 3. nothing relevant and no student image: refuse, no API call
    # 3. nothing relevant and no student image: ask for details if vague, otherwise refuse (no API call)
    if image is None and not passages and not figures:
        if est_vague(question):
            return ReponseStructuree(reponse="", confiance="faible", besoin_clarification=True,
                                     question_clarification=QUESTION_PAR_DEFAUT, temps=temps)
        return ReponseStructuree(reponse=MESSAGE_REFUS, confiance="faible", refus=True, temps=temps)

    # 4. ask the model for a structured answer
    contenu = [{"type": "text", "text": PROMPT.format(refus=MESSAGE_REFUS, question=question)}]
    if image is not None:
        contenu += [{"type": "text", "text": "Student image:"}, _bloc_image(image)]
    for i, p in enumerate(passages, 1):
        contenu.append({"type": "text", "text": f"[{i}] ({p['document']}, page {p['page']}) {p['texte']}"})
    for i, f in enumerate(figures, 1):
        contenu += [{"type": "text", "text": f"[F{i}] Course figure ({f['document']}, page {f['page']}):"},
                    _bloc_image(BASE / f["file"])]

    t = time.time()
    sortie, erreur = _appeler_llm_structure(contenu)
    temps["vlm"] = round(time.time() - t, 3)

    if sortie is None:
        return ReponseStructuree(reponse="Error: no model could answer. " + erreur,
                                 confiance="faible", temps=temps)
    return construire_reponse(sortie, passages, figures, temps)