from sentence_transformers import CrossEncoder
from rag import rechercher

# Small pretrained cross-encoder (about 90 MB, runs on CPU). Downloaded on first use.
reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2", max_length=512)


def rechercher_rerank(question, k=5, candidats=30):
    # 1. FAISS finds up to 30 candidates (reference lists already filtered)
    passages = rechercher(question, k=candidats)
    if not passages:
        return []

    # 2. The cross-encoder reads (question, passage) together and scores each pair
    paires = [(question, p["texte"]) for p in passages]
    scores = reranker.predict(paires)

    # 3. Sort by reranker score and keep the best k.
    #    "score" keeps the ORIGINAL FAISS score (used for refusal), "score_rerank" is new.
    for p, s in zip(passages, scores):
        p["score_rerank"] = float(s)
    passages.sort(key=lambda p: p["score_rerank"], reverse=True)
    return passages[:k]