# V2 Block A: handoff and progress tracker

**Project:** MultiModal Study Assistant
**This file covers:** V2, Block A (images and multimodal search) only
**Owner (V1, Block B, coordination):** [name]
**Block A:** [partner name]
**Last updated:** 2026-11-29

---

## 0. How to use this file

This file is both the guide and the progress tracker. It lives in the repo, so progress travels with the code.

- Work on your own branch: `v2-block-a` (see section 6).
- After each step, **tick the boxes, update the table in section 1, add a line to the log (section 7)**, and commit this file together with your code.
- If you are blocked or need a change in files you don't own, write it in section 8 ("Requests to owner") and set the step to `BLOCKED`.
- Read section 2 before you start. It says what to do and what **not** to do.

---

## 1. Progress tracker

Status values: `TODO`, `IN PROGRESS`, `BLOCKED`, `DONE`.

| Step | What | Roadmap deliverable | Status | Date | Commit or note |
| --- | --- | --- | --- | --- | --- |
| A0 | Setup and V1 smoke test | none | DONE | 2026-11-29 | V1 tested OK on my machine |
| A1 | Extract figures from the PDFs | L2.1 | IN PROGRESS | 2026-11-29 | 170 figures extracted; 10-figure check against the PDFs still to do |
| A2 | Explain an image with a VLM | L2.2 | TODO | | |
| A3 | Image search with CLIP | L2.3 (part 1) | TODO | | |
| A4 | Combine text and visual search | L2.3 (part 2) | TODO | | |
| A5 | Wrap-up and handoff to the owner | none | TODO | | |

---

## 2. Your mission and its limits

### Goal of Block A

Extend the V1 text assistant so that it can work with the **images and figures** of the course PDFs: extract them, explain them with a vision-language model (VLM), search them, and combine that with the text search.

### Roadmap text for Block A (source of truth)

From "Étape 2, A. Multimodalité":

- Extraire les images, figures et schémas des documents PDF.
- Conserver les informations de provenance : document, page et position de l'image si possible.
- Intégrer un modèle de vision-langage (VLM) pré-entraîné pour analyser les images et expliquer les schémas.
- Permettre à l'étudiant d'envoyer une image ou de sélectionner une figure extraite d'un cours.
- Développer une recherche visuelle ou texte-image à l'aide d'un encodeur compatible CLIP, si les ressources disponibles le permettent.
- Combiner les résultats de recherche textuelle et visuelle dans un pipeline multimodal simplifié.

**Your deliverables:** L2.1 (figure extraction module), L2.2 (image analysis module with a VLM), L2.3 (multimodal search pipeline).

**Validation criterion (Étape 2):** "Un étudiant peut soumettre une image ou un schéma provenant de son cours et obtenir une explication pertinente, accompagnée de références lorsque celles-ci sont disponibles."

### In scope

- Everything in steps A0 to A5 below.
- "Send an image or select a figure" means, in Block A, passing an image file or a figure id to your functions and showing it in the notebook. The Streamlit buttons for this are added later, in Block C.

### Out of scope (do not build these, they belong to someone else or to later steps)

- The reranker, its dataset and its comparison (Block B, owner).
- Pydantic structured answers and clarification requests (Block C).
- LangGraph, MCP tools, Docker (V3 and V4).
- Changes to `app.py` or `rag.py` (owner's files). If you need a change there, write it in section 8.
- A new corpus or new PDFs, a different text embedding model, or a locally installed VLM. We have no GPU.

---

## 3. What was done in V1 (so you don't redo it)

### 3.1 How V1 works

Preparation, done once (already done, the results are in `index/`):

1. Read the 7 PDFs page by page with PyMuPDF, keeping the document name and page number.
2. Cut the text into 1,903 chunks of about 800 characters (100 overlap), each keeping its document and page.
3. Turn each chunk into a 384-number vector with `all-MiniLM-L6-v2`.
4. Store the vectors in a FAISS index.

For each question (`rag.py`):

1. Embed the question and ask FAISS for the 30 closest chunks.
2. Drop reference-list chunks (text containing "Retrieved", "Archived" or 2 or more links), keep the best 5.
3. If the best score is below 0.35, answer "Je ne trouve pas la réponse dans les documents fournis." and do not call the LLM.
4. Otherwise send the 5 numbered passages to Gemini through a LangChain prompt, with the instruction to use only those passages and cite them as [1], [2].
5. `app.py` (Streamlit) shows the answer and the sources, each source expandable to read the passage, its document and its page.

### 3.2 Files in the repo

| File or folder | What it is |
| --- | --- |
| `v1.ipynb` | Ingestion (PDF to chunks), embeddings, FAISS index, and the test cells (test set, metrics, answer check) |
| `rag.py` | The LangChain RAG chain. Useful for you: `rechercher(question, k=5)`, `repondre(question)`, `SEUIL`, `creer_llm(nom)`, `MODELES_LLM` |
| `rag_plain.py` | Earlier version without LangChain, kept as a backup. Do not use |
| `app.py` | Streamlit interface |
| `data/pdfs/` | The 7 Wikipedia PDFs: Solar_System, Sun, Earth, Moon, Mars, Jupiter, Saturn |
| `index/faiss.index`, `index/chunks.json` | The saved vector index and the chunks with their metadata |
| `.env` | **Not in git.** Each person creates their own (see A0) |

What the V1 functions return (keep this format, Block C builds on it):

- `rechercher(question)` returns a list of dicts with the keys `id`, `document`, `page`, `texte`, `score`.
- `repondre(question)` returns `{"reponse": str, "sources": [ {document, page, score, texte} ], "temps": {"recherche": s, "llm": s}}`.

### 3.3 V1 results (observed on a small test, not guarantees)

| Measure | Value |
| --- | --- |
| Recall@5 (10 test questions) | 1.00 |
| MRR@5 | 0.85 |
| Precision@5 | 0.52 |
| Correct refusals (3 off-topic questions) | 3 / 3 |
| Search time | about 0.03 s |
| LLM time | about 1.4 s (one observation, varies with API load) |

### 3.4 Decisions to keep

- Corpus: the 7 Wikipedia solar system PDFs. Do not change it without asking.
- Text embeddings: `all-MiniLM-L6-v2` (it reads 256 tokens; the multilingual model reads only 128 and would cut our chunks). CLIP is used **only for images**.
- Gemini through LangChain (`langchain-google-genai`), `thinking_level="low"`, `max_retries=2`, models tried in this order: `gemini-3.5-flash-lite`, `gemini-3.1-flash-lite`, `gemini-3.8-flash`.
- Answers cite passages as [1], [2] and always show document and page.
- Results are always presented as observations on a small test.

### 3.5 Problems already met in V1

- **503 "model overloaded" or very slow answers:** caused by the free API. The fallback models handle it. If all fail, wait a few minutes.
- **Old code still running:** after editing a `.py` file, restart Streamlit. In a notebook, use `importlib.reload(module)` or restart the kernel.
- **Previews hide text:** in V1 a 300-character preview made a correct result look wrong. Check the full text, and here, open the real image file.
- **Free API quotas:** do not loop over dozens of images while testing. Test with a handful.
- **Reference lists** in Wikipedia PDFs pollute text search. Already filtered in `rag.py`.

---

## 4. Steps

### A0. Setup and V1 smoke test

**Goal:** a working copy of V1 on your machine.

Do:

1. Clone the repo and create your branch (section 6).
2. Create a virtual environment and install the packages (Windows PowerShell shown; on macOS or Linux use `source .venv/bin/activate`):

```
python -m venv .venv
.venv\Scripts\activate
pip install ipykernel pymupdf langchain-text-splitters sentence-transformers faiss-cpu streamlit python-dotenv numpy pillow
pip install -U langchain-core langchain-google-genai
```

3. Get your own Gemini API key at https://aistudio.google.com/apikey (choose "Default Gemini Project"). Create a file `.env` in the project root with one line, no quotes:

```
GEMINI_API_KEY=paste_your_key_here
```

4. If `data/pdfs/` or `index/` are missing from the repo, ask the owner for them (or put the PDFs in `data/pdfs/` and run the ingestion cells of `v1.ipynb`).
5. In VS Code, open the notebook and select the `.venv` kernel.

Done when:

- [x] The environment is ready and `.env` exists.
- [x] `git status` does **not** list `.env` or `.venv` (they must be ignored).
- [x] `streamlit run app.py` works. "Why does Mars look red?" gives an answer mentioning iron(III) oxide with a Mars.pdf source. "Who won the 2022 World Cup?" gives the "Je ne trouve pas la réponse…" message with no sources.
- [x] You are on the branch `v2-block-a`.

---

### A1. Extract figures from the PDFs (L2.1)

**Goal:** a folder of figure images, each linked to its document and page.
**Files to create:** `figures.py` (the code), `data/figures/` (images), `data/figures/figures.json` (the records).

Do:

1. For each PDF in `data/pdfs/`, loop over the pages. For each image on a page, use PyMuPDF: `page.get_images(full=True)` lists them, `doc.extract_image(xref)` gets the bytes, `page.get_image_rects(xref)` gives the position.
2. Remove icons and decoration. Start by keeping only images at least 150 pixels wide and 150 pixels high, then adjust after you look at the results. Skip duplicates (same `xref` or same image bytes).
3. Save each image as `data/figures/<document>_p<page>_<n>.<ext>`.
4. Write `figures.json`: one record per figure with `id`, `file`, `document`, `page`, `width`, `height`, and the position if available. Optional, only if time allows: a `caption` with the text just below the image.
5. Print the number of figures per document.

Done when:

- [x] `figures.json` exists and the count per document is printed.
- [ ] You opened at least 10 random figures and checked in the PDF that the recorded document and page are correct.
- [x] No icons, flags or logos remain, or the filter rule is written in the log.
- [x] The script runs again from scratch without errors (delete `data/figures/` first and rerun).

Watch out: Wikipedia PDFs may also contain vector drawings that `get_images` cannot see. If a document gives almost no figures, a fallback is to render the page, or the area of the figure, as an image with `page.get_pixmap(dpi=100)`. Whatever rule you choose, write it in the log.

---

### A2. Explain an image with a VLM (L2.2)

**Goal:** a function that takes an image and returns a clear explanation.
**File to create:** `vlm.py` with `expliquer_image(chemin_image, question="Explain this figure")`.

Do:

1. Use Gemini through LangChain, the same way as `rag.py` (same model order, same fallbacks, `thinking_level="low"`, key from `.env`). You can import `creer_llm` and `MODELES_LLM` from `rag.py`.
2. Send the image together with a text instruction in one message. Check the LangChain documentation on image inputs for the exact message format of the installed `langchain-google-genai` version.
3. Prompt rules: describe and explain only what is visible; use the caption if you have one; say clearly when the image is unreadable or ambiguous instead of guessing; answer in the language of the question.

Done when:

- [ ] The function works on at least 5 figures from at least 3 different PDFs.
- [ ] You compared each explanation with the real figure and wrote the result in the log (for example "4 of 5 correct").
- [ ] A tiny or blurry image gets an "I can't tell" answer, not an invented one.
- [ ] API errors (503) do not crash the function (fallback models work).

Watch out: do not run the VLM on all figures in a loop. The free quota is limited.

---

### A3. Image search with CLIP (L2.3, part 1)

**Goal:** find the course figures that match a text query or an example image.
**File to create:** `visual_search.py` with `chercher_figures(texte=None, image=None, k=3)`. **Saved index:** `index/figures_clip.npy`.

Do:

1. Load the CLIP model `clip-ViT-B-32` with `sentence-transformers`. The first run downloads about 600 MB. It runs on CPU.
2. Embed every figure of `figures.json` (open them with Pillow), normalize the vectors, and save them in `index/figures_clip.npy` in the same order as `figures.json`.
3. For a search, embed the text or the image with the same model, compute cosine similarity, and return the top `k` figures with `id`, `file`, `document`, `page`, `score`.
4. Mini-test: write 8 text queries (adapt to the figures you really have), look at the figures to decide which figure each query should find, and compute **hit@3** (the expected figure is in the top 3). Examples: "Olympus Mons on Mars", "rings of Saturn", "Great Red Spot on Jupiter", "phases of the Moon", "layers of the Sun", "internal structure of the Earth", "orbits of the planets", "surface of Mars".
5. Test one image-to-image search: use a figure as the query, it should come back first, followed by similar ones.
6. Test 2 off-topic queries ("a pizza", "a football match") and note their score range. You need it for a threshold in A4.

Done when:

- [ ] `figures_clip.npy` is saved and reloads without recomputing.
- [ ] The mini-test table is in the notebook (query, expected figure, top 3, hit or miss) and the hit@3 value is in the log.
- [ ] The score range of on-topic and off-topic queries is noted, and a figure threshold is chosen.

Watch out: CLIP works best with short English descriptions. CLIP scores are **not comparable** with the V1 text scores (different model), so never mix them in one threshold.

---

### A4. Combine text and visual search (L2.3, part 2)

**Goal:** one function that answers using both the text passages and the figures.
**File to create:** `multimodal.py` with `repondre_multimodal(question, image=None)`.

Do:

1. Text path: call V1's `rechercher(question)` to get the passages.
2. Visual path: `chercher_figures(texte=question)`. If the student gives an image, also run `chercher_figures(image=image)`. Keep at most 2 figures, only those above your threshold from A3.
3. Ask the VLM to answer from the passages and the selected figures (images attached). Passages are cited as [1], [2]; figures as [F1], [F2], each with document and page.
4. If the student's image is **not** from the course, explain it (A2) and show the closest course figures with their source.
5. If neither the passages nor the figures are relevant, answer with the same "Je ne trouve pas la réponse dans les documents fournis." message and make no VLM call.
6. Return `{"reponse", "sources", "figures", "temps"}` where `sources` keeps exactly the V1 format and `figures` is a list of `{document, page, file, score}`.

Done when (demo cells in the notebook):

- [ ] Scenario 1: a text question is answered from the passages, like V1.
- [ ] Scenario 2: a question about a figure ("What does the diagram of Saturn's rings show?") uses a retrieved figure and cites its document and page.
- [ ] Scenario 3: an image given by the student (a figure file passed by path, or an image from outside the PDFs) gets an explanation plus the closest course figure with its source.
- [ ] An off-topic question is refused without any API call.
- [ ] Timings are recorded (search, CLIP, VLM).

---

### A5. Wrap-up and handoff

Do:

1. Put the demo in a notebook `v2_block_a.ipynb` and check that it runs top to bottom on a fresh kernel.
2. Write a short summary for the V2 report: what was built, the numbers (figures per document, VLM check, hit@3), the problems and how you fixed them (copy them from the log).
3. Tick everything here, update section 1, commit, push your branch, and message the owner: "Block A ready for review".

Done when:

- [ ] The notebook runs cleanly from the top.
- [ ] The summary for the report is written (in the log or in a `V2_BLOCK_A_REPORT.md` file).
- [ ] The branch is pushed and the owner has been told.

---

## 5. Rules to not drift

Do:

- Stay inside L2.1 to L2.3.
- Put new code in new files. Do not change how V1 behaves.
- Keep the V1 return formats (section 3.2).
- Keep the text embedding model, the index and the Gemini model order as they are.
- Report results honestly: "observed on a small test", never as guarantees.
- Note every problem and every decision in the log, with the date.
- Keep the source of every figure (document and page). Wikipedia images can have different licences, so the report must cite where they come from.

Do not:

- Build a reranker, a Pydantic output, a LangGraph workflow, an MCP tool or a Docker setup.
- Edit `app.py` or `rag.py` (ask in section 8).
- Add PDFs or change the corpus without asking.
- Download a local VLM or any large model other than CLIP.
- Commit `.env`, `.venv` or any API key.

---

## 6. Git workflow

```
git clone <repo-url>
cd <repo-folder>
git checkout -b v2-block-a
# work on a step, then:
git add <the files you changed> V2_BLOCK_A_HANDOFF.md
git commit -m "A1: extract figures (L2.1)"
git push -u origin v2-block-a      # first push; later just: git push
```

- One commit per step, with the step number in the message.
- Pull before you start each session: `git pull`.
- The owner reviews and merges into `main`.
- If `data/figures/` and `index/figures_clip.npy` are small (about 50 MB or less in total), commit them so the owner does not have to regenerate them. If they are larger, commit only the code and write in the log how to regenerate them.

---

## 7. Progress log (add a line for every session)

| Date | Who | Step | What happened (done, problem, decision) |
| --- | --- | --- | --- |
| 2026-11-19 | Owner | none | V1 finished (code, tests, report). Handoff file created. Block A not started. |
| 2026-11-29 | Block A | A0 | Repo cloned into a dedicated folder (Projets/Study-assistant-v2), branch `v2-block-a` created, `.env` created, V1 smoke test OK (Mars red answer with Mars.pdf source; World Cup question refused with no sources). Problem: a stray git repository in the Windows home folder made git commands act on the wrong repo. Decision: clone into a separate folder so the project has its own `.git`. Problem: first API key rejected (bad `.env` content). Decision: each person uses their own key. |
| 2026-11-29 | Block A | A1 | `figures.py` written. 170 figures extracted: Earth 21, Jupiter 16, Mars 26, Moon 42, Saturn 14, Solar_System 26, Sun 25 (6.9 MB, small enough to commit). Filter rule: width and height at least 150 px, width/height ratio at most 6, duplicates removed by xref and by image bytes (md5). Smallest figure is 250x155, so no icons, flags or logos remain. Every document gave at least 14 figures, so the `get_pixmap` fallback for vector drawings was not needed. Rerun from scratch works (the script clears old images first). Observation on a small check: the figures are Wikipedia thumbnails (250 or 330 px wide). To do: check 10 random figures against the PDFs (document and page) and write the result here. |
| | | | |

---

## 8. Requests to owner and open questions

| Date | Step | Request or question | Answer |
| --- | --- | --- | --- |
| | | | |

---

## 9. Files expected at the end of Block A

```
figures.py                      # A1
vlm.py                          # A2
visual_search.py                # A3
multimodal.py                   # A4
v2_block_a.ipynb                # demo of A1 to A4
data/figures/                   # extracted images
data/figures/figures.json       # document, page, size, position of each figure
index/figures_clip.npy          # CLIP vectors of the figures
V2_BLOCK_A_HANDOFF.md           # this file, with progress up to date
```
| 2026-11-29 | Block A | A2 | vlm.py written (Gemini via LangChain, same models and order as V1, image sent as base64 PNG, resized to 1024 px max). Checked on 5 figures from 5 PDFs (Mars_p22_1, Sun_p12_1, Moon_p17_2, Solar_System_p17_1, Jupiter_p14_2): 5 of 5 explanations matched the real figure (observed on a small test). Tiny grey image (24x24): the answer says it cannot tell what it shows. 503 fallback not forced during tests (the loop over the 3 models is in place, no run crashed). Remark: for the Moon figure the answer added historical context (Galileo) that may not be visible on the image. |