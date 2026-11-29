"""A2 (L2.2): explain an image with a vision-language model (Gemini via LangChain)."""
import base64
import io
import sys

from PIL import Image
from langchain_core.messages import HumanMessage

from rag import creer_llm, MODELES_LLM  # same models and order as V1

PROMPT = """You are a study assistant for a course on the solar system.
Look at the image and answer the question.

Rules:
- Describe and explain only what is visible in the image.
- {legende}
- If the image is too small, blurry, unreadable or ambiguous, say clearly that you cannot tell. Do not guess and do not invent details, names or numbers.
- Answer in the same language as the question.

Question: {question}"""

MAX_SIDE = 1024  # shrink big images to save tokens and time


def _image_en_base64(chemin_image):
    """Open any image, convert to RGB, shrink if needed, return a PNG as base64 text."""
    img = Image.open(chemin_image).convert("RGB")
    img.thumbnail((MAX_SIDE, MAX_SIDE))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("utf-8")


def _texte(reponse):
    """Gemini can return a string or a list of blocks: always give back text."""
    contenu = reponse.content
    if isinstance(contenu, str):
        return contenu.strip()
    morceaux = []
    for bloc in contenu:
        if isinstance(bloc, str):
            morceaux.append(bloc)
        elif isinstance(bloc, dict) and bloc.get("type") == "text":
            morceaux.append(bloc.get("text", ""))
    return "".join(morceaux).strip()


def expliquer_image(chemin_image, question="Explain this figure", legende=None):
    """Explain one image. Tries the Gemini models in the V1 order."""
    if legende:
        texte_legende = f"Use this caption as context: {legende}"
    else:
        texte_legende = "No caption is available."
    consigne = PROMPT.format(legende=texte_legende, question=question)

    message = HumanMessage(content=[
        {"type": "text", "text": consigne},
        {"type": "image_url",
         "image_url": {"url": "data:image/png;base64," + _image_en_base64(chemin_image)}},
    ])

    erreurs = []
    for nom in MODELES_LLM:
        try:
            llm = creer_llm(nom)
            return _texte(llm.invoke([message]))
        except Exception as e:  # 503, quota, etc.: try the next model
            erreurs.append(f"{nom}: {str(e)[:120]}")
    return "Erreur : aucun modèle n'a pu répondre. " + " | ".join(erreurs)


if __name__ == "__main__":
    chemin = sys.argv[1]
    q = sys.argv[2] if len(sys.argv) > 2 else "Explain this figure"
    print(expliquer_image(chemin, q))