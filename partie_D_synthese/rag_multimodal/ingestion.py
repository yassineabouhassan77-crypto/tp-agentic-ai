"""Indexation multimodale des manuels PDF dans ChromaDB.

PDF --> texte  --> chunks ----------------------------------------> ChromaDB (type="texte")
    `-> images --> PNG + légende "Figure N" (+ description vision) --> ChromaDB (type="figure")

    uv run python partie_D_synthese/rag_multimodal/ingestion.py --force
"""
import sys
from pathlib import Path

import pymupdf
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.messages import HumanMessage
from langchain_text_splitters import RecursiveCharacterTextSplitter

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rag_multimodal.config import (CHROMA_DIR, FIGURES_DIR, MANUELS_DIR, USE_VISION_INGESTION,  # noqa: E402
                                   get_embeddings, get_llm, image_en_data_url)

COLLECTION = "manuels_sav"


def get_vectorstore() -> Chroma:
    return Chroma(collection_name=COLLECTION, embedding_function=get_embeddings(),
                  persist_directory=str(CHROMA_DIR))


def _legende_sous_image(page: "pymupdf.Page", rect: "pymupdf.Rect") -> str:
    """Cherche le bloc de texte 'Figure ...' situé juste sous l'image."""
    candidats = []
    for x0, y0, x1, y1, texte, *_ in page.get_text("blocks"):
        if y0 >= rect.y1 - 2 and y0 - rect.y1 < 60 and texte.strip().startswith("Figure"):
            candidats.append((y0, " ".join(texte.split())))
    return min(candidats)[1] if candidats else ""


def _decrire_figure(path: Path) -> str:
    llm = get_llm()
    msg = HumanMessage(content=[
        {"type": "text", "text": "Décris en une ou deux phrases ce pictogramme extrait d'un manuel technique "
                                 "(forme, couleur, ce qu'il représente). Réponds en français."},
        {"type": "image_url", "image_url": {"url": image_en_data_url(path)}},
    ])
    return llm.invoke([msg]).text  # .text : texte seul (Gemini 3 renvoie une liste de blocs dans .content)


def extraire_documents() -> list[Document]:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    splitter = RecursiveCharacterTextSplitter(chunk_size=700, chunk_overlap=100)
    docs: list[Document] = []
    for pdf in sorted(MANUELS_DIR.glob("*.pdf")):
        modele = pdf.stem.replace("manuel_", "")
        with pymupdf.open(pdf) as doc:
            for page in doc:
                num_page = page.number + 1
                # ---- texte
                for chunk in splitter.split_text(page.get_text()):
                    docs.append(Document(page_content=chunk, metadata={
                        "type": "texte", "source": pdf.name, "page": num_page, "modele": modele}))
                # ---- figures
                for i, img in enumerate(page.get_images(full=True), 1):
                    xref = img[0]
                    rects = page.get_image_rects(xref)
                    pix = pymupdf.Pixmap(doc, xref)
                    if pix.n - pix.alpha >= 4:  # CMYK -> RGB
                        pix = pymupdf.Pixmap(pymupdf.csRGB, pix)
                    fig_path = FIGURES_DIR / f"{pdf.stem}_p{num_page}_{i}.png"
                    pix.save(fig_path)
                    legende = _legende_sous_image(page, rects[0]) if rects else ""
                    description = ""
                    if USE_VISION_INGESTION:
                        try:
                            description = _decrire_figure(fig_path)
                        except Exception as e:
                            print(f"  (description vision ignorée pour {fig_path.name} : {e})")
                    contenu = f"[FIGURE] {legende or 'Figure sans légende'}"
                    if description:
                        contenu += f"\nDescription visuelle : {description}"
                    docs.append(Document(page_content=contenu, metadata={
                        "type": "figure", "source": pdf.name, "page": num_page, "modele": modele,
                        "legende": legende, "figure_path": str(fig_path.relative_to(FIGURES_DIR.parent))}))
    return docs


def ingerer(force: bool = False) -> int:
    vs = get_vectorstore()
    existants = vs.get()["ids"]
    if existants and not force:
        return len(existants)
    if existants:
        vs.delete(ids=existants)
    if not any(MANUELS_DIR.glob("*.pdf")):
        raise FileNotFoundError("Aucun manuel -> lancez : uv run python partie_D_synthese/generer_donnees.py")
    docs = extraire_documents()
    vs.add_documents(docs)
    n_fig = sum(d.metadata["type"] == "figure" for d in docs)
    print(f"Indexation : {len(docs) - n_fig} passages texte + {n_fig} figures dans ChromaDB")
    return len(docs)


if __name__ == "__main__":
    ingerer(force="--force" in sys.argv)
