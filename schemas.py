from typing import Literal, Optional
from pydantic import BaseModel, Field, model_validator


class SortieLLM(BaseModel):
    """What the LLM fills in (used with with_structured_output in C2)."""
    reponse: str = Field(description="Answer for the student, based ONLY on the given passages and figures. Empty if a clarification is needed.")
    passages_utilises: list[int] = Field(default_factory=list, description="Numbers n of the passages [n] actually used")
    figures_utilisees: list[int] = Field(default_factory=list, description="Numbers n of the figures [Fn] actually used")
    confiance: Literal["haute", "moyenne", "faible"] = Field(description="Confidence that the answer is supported by the sources")
    besoin_clarification: bool = Field(description="True if the question is too vague to answer")
    question_clarification: Optional[str] = Field(default=None, description="Question to ask the student when clarification is needed")

    @model_validator(mode="after")
    def verifier_clarification(self):
        # If clarification is needed, a question must be given
        if self.besoin_clarification and not (self.question_clarification or "").strip():
            raise ValueError("question_clarification is required when besoin_clarification is True")
        return self


class CitationPassage(BaseModel):
    numero: int
    document: str
    page: int
    score: float
    texte: str = ""


class CitationFigure(BaseModel):
    numero: int
    document: str
    page: int
    file: str
    score: float


class ReponseStructuree(BaseModel):
    """What the application receives and displays."""
    reponse: str
    citations: list[CitationPassage] = Field(default_factory=list)
    figures: list[CitationFigure] = Field(default_factory=list)
    confiance: Literal["haute", "moyenne", "faible"]
    besoin_clarification: bool = False
    question_clarification: Optional[str] = None
    refus: bool = False                      # True when the assistant refuses (off-topic)
    temps: dict[str, float] = Field(default_factory=dict)


def construire_reponse(sortie, passages, figures, temps=None):
    """Turn the LLM output into a ReponseStructuree, filling document and page from OUR data.
    passages: list of dicts {document, page, score, texte}, numbered 1..n in this order.
    figures:  list of dicts {document, page, file, score}, numbered F1..Fn in this order."""
    citations = [
        CitationPassage(numero=n, document=passages[n - 1]["document"],
                        page=passages[n - 1]["page"], score=passages[n - 1]["score"],
                        texte=passages[n - 1]["texte"])
        for n in sorted(set(sortie.passages_utilises)) if 1 <= n <= len(passages)   # invalid numbers are dropped
    ]
    figs = [
        CitationFigure(numero=n, document=figures[n - 1]["document"], page=figures[n - 1]["page"],
                       file=figures[n - 1]["file"], score=figures[n - 1]["score"])
        for n in sorted(set(sortie.figures_utilisees)) if 1 <= n <= len(figures)
    ]
    confiance = sortie.confiance
    # Guard: an answer with no valid source cannot have a high confidence
    if not sortie.besoin_clarification and not citations and not figs:
        confiance = "faible"
    return ReponseStructuree(
        reponse=sortie.reponse, citations=citations, figures=figs, confiance=confiance,
        besoin_clarification=sortie.besoin_clarification,
        question_clarification=sortie.question_clarification, temps=temps or {},
    )