"""A3 (L2.3, part 1): find course figures from a text query or an example image (CLIP)."""
import json
from pathlib import Path

import numpy as np
from PIL import Image
from sentence_transformers import SentenceTransformer

BASE = Path(__file__).parent
FIGURES_JSON = BASE / "data" / "figures" / "figures.json"
INDEX_PATH = BASE / "index" / "figures_clip.npy"
NOM_MODELE = "clip-ViT-B-32"

_modele = None
_figures = None
_vecteurs = None


def _charger_modele():
    global _modele
    if _modele is None:
        _modele = SentenceTransformer(NOM_MODELE)  # CPU
    return _modele


def _normaliser(v):
    v = np.asarray(v, dtype="float32")
    if v.ndim == 1:
        return v / np.linalg.norm(v)
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def _lire_figures():
    return json.loads(FIGURES_JSON.read_text(encoding="utf-8"))


def construire_index():
    """Embed every figure of figures.json (same order) and save the vectors."""
    figures = _lire_figures()
    modele = _charger_modele()
    images = [Image.open(BASE / f["file"]).convert("RGB") for f in figures]
    vecteurs = modele.encode(images, batch_size=16, show_progress_bar=True)
    vecteurs = _normaliser(vecteurs)
    INDEX_PATH.parent.mkdir(parents=True, exist_ok=True)
    np.save(INDEX_PATH, vecteurs)
    return vecteurs


def _charger_index():
    """Load saved vectors (build them once if missing or out of date)."""
    global _figures, _vecteurs
    if _vecteurs is None:
        _figures = _lire_figures()
        if INDEX_PATH.exists():
            _vecteurs = np.load(INDEX_PATH)
            if len(_vecteurs) != len(_figures):  # figures.json changed
                _vecteurs = construire_index()
        else:
            _vecteurs = construire_index()
    return _figures, _vecteurs


def chercher_figures(texte=None, image=None, k=3):
    """Top-k course figures for a text query OR an image (path or PIL image)."""
    if (texte is None) == (image is None):
        raise ValueError("Give either texte or image.")
    figures, vecteurs = _charger_index()
    modele = _charger_modele()

    if texte is not None:
        requete = modele.encode([texte])[0]
    else:
        if not isinstance(image, Image.Image):
            image = Image.open(image)
        requete = modele.encode([image.convert("RGB")])[0]

    scores = vecteurs @ _normaliser(requete)
    meilleurs = np.argsort(-scores)[:k]
    return [{
        "id": figures[i]["id"],
        "file": figures[i]["file"],
        "document": figures[i]["document"],
        "page": figures[i]["page"],
        "score": round(float(scores[i]), 4),
    } for i in meilleurs]


if __name__ == "__main__":
    for r in chercher_figures(texte="rings of Saturn"):
        print(r)