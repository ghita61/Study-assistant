"""A4 (L2.3, part 2): answer using text passages (V1) and course figures (CLIP + Gemini)."""
import base64
import io
import time
from pathlib import Path

from PIL import Image
from langchain_core.messages import HumanMessage

from rag import rechercher, SEUIL, creer_llm, MODELES_LLM
from visual_search import chercher_figures

BASE = Path(__file__).parent
MESSAGE_REFUS = "Je ne trouve pas la réponse dans les documents fournis."

# CLIP threshold chosen in A3, observed on a small test:
# off-topic queries scored 0.23 to 0.27, course queries (top 1) scored 0.29 to 0.34.
# CLIP scores are NOT comparable with the V1 text score (SEUIL), never mix them.
SEUIL_FIGURE = 0.28          # text -> figure
MAX_FIGURES = 2

PROMPT = """You are a study assistant for a course on the solar system.
Answer the question using ONLY the numbered passages and the figures given below.
- Cite passages as [1], [2] and figures as [F1], [F2]. When you use a figure, also give its document and page.
- If a "Student image" is given, explain it first. Describe only what is visible. If it is unclear or unreadable, say you cannot tell.
- The closest course figures may be only loosely related: say so if they do not match.
- Do not invent anything. If the material does not answer the question, answer exactly: "{refus}"
- Answer in the language of the question.

Question: {question}
"""


def _b64(image):
    """Path or PIL image -> PNG as base64 text (shrunk to save tokens)."""
    if not isinstance(image, Image.Image):
        image = Image.open(image)
    image = image.convert("RGB")
    image.thumbnail((1024, 1024))
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("utf-8")


def _bloc_image(image):
    return {"type": "image_url",
            "image_url": {"url": "data:image/png;base64," + _b64(image)}}


def _texte(reponse):
    contenu = reponse.content
    if isinstance(contenu, str):
        return contenu.strip()
    morceaux = []
    for b in contenu:
        if isinstance(b, str):
            morceaux.append(b)
        elif isinstance(b, dict) and b.get("type") == "text":
            morceaux.append(b.get("text", ""))
    return "".join(morceaux).strip()


def _appeler_vlm(contenu):
    message = HumanMessage(content=contenu)
    erreurs = []
    for nom in MODELES_LLM:
        try:
            return _texte(creer_llm(nom).invoke([message]))
        except Exception as e:  # 503, quota...: try the next model
            erreurs.append(f"{nom}: {str(e)[:100]}")
    return "Erreur : aucun modèle n'a pu répondre. " + " | ".join(erreurs)


def repondre_multimodal(question, image=None):
    temps = {"recherche": 0.0, "clip": 0.0, "vlm": 0.0}

    # 1. text path (V1)
    t = time.time()
    passages = rechercher(question)
    temps["recherche"] = round(time.time() - t, 3)
    texte_ok = bool(passages) and max(p["score"] for p in passages) >= SEUIL
    passages = passages if texte_ok else []

    # 2. visual path
    t = time.time()
    figures = []
    if image is not None:  # closest course figures to the student's image
        figures += chercher_figures(image=image, k=MAX_FIGURES)
    for f in chercher_figures(texte=question, k=3):
        if f["score"] >= SEUIL_FIGURE and all(f["id"] != g["id"] for g in figures):
            figures.append(f)
    figures = figures[:MAX_FIGURES]
    temps["clip"] = round(time.time() - t, 3)

    # 3. nothing relevant and no student image: refuse, no VLM call
    if image is None and not passages and not figures:
        return {"reponse": MESSAGE_REFUS, "sources": [], "figures": [], "temps": temps}

    # 4. ask the VLM
    contenu = [{"type": "text",
                "text": PROMPT.format(refus=MESSAGE_REFUS, question=question)}]
    if image is not None:
        contenu += [{"type": "text", "text": "Student image:"}, _bloc_image(image)]
    for i, p in enumerate(passages, 1):
        contenu.append({"type": "text",
                        "text": f"[{i}] ({p['document']}, page {p['page']}) {p['texte']}"})
    for i, f in enumerate(figures, 1):
        contenu += [{"type": "text",
                     "text": f"[F{i}] Course figure ({f['document']}, page {f['page']}):"},
                    _bloc_image(BASE / f["file"])]

    t = time.time()
    reponse = _appeler_vlm(contenu)
    temps["vlm"] = round(time.time() - t, 3)

    return {
        "reponse": reponse,
        "sources": [{"document": p["document"], "page": p["page"],
                     "score": p["score"], "texte": p["texte"]} for p in passages],
        "figures": [{"document": f["document"], "page": f["page"],
                     "file": f["file"], "score": f["score"]} for f in figures],
        "temps": temps,
    }