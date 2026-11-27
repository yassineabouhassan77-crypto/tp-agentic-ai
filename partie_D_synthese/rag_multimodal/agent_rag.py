"""Agent RAG multimodal : cherche des passages ET des figures dans les manuels, puis produit une réponse sourcée.
C'est cet agent qui s'exécute derrière le tool MCP `rag_multimodal`.

Test direct :  uv run python partie_D_synthese/rag_multimodal/agent_rag.py
"""
import asyncio
import sys
from pathlib import Path

from langchain.agents import create_agent
from langchain.tools import tool
from langchain_core.messages import HumanMessage

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rag_multimodal.config import chemin_photo, get_llm, image_en_data_url  # noqa: E402
from rag_multimodal.ingestion import get_vectorstore, ingerer  # noqa: E402

ingerer()  # construit la base au premier lancement
_vs = get_vectorstore()


def _format(docs) -> str:
    blocs = []
    for d in docs:
        m = d.metadata
        if m.get("type") == "figure":
            ref = f"[Figure : {m['source']}, page {m['page']}, image {m.get('figure_path', '')}]"
        else:
            ref = f"[Source : {m['source']}, page {m['page']}]"
        blocs.append(f"{ref}\n{d.page_content}")
    return "\n\n".join(blocs) or "Aucun résultat."


@tool
def rechercher_passages(requete: str) -> str:
    """Recherche des passages de texte (procédures de dépannage, voyants, garantie) dans les manuels."""
    print(f"   [RAG] rechercher_passages({requete!r})")
    return _format(_vs.similarity_search(requete, k=4, filter={"type": "texte"}))


@tool
def rechercher_figures(requete: str) -> str:
    """Recherche des figures/pictogrammes des manuels à partir d'une description visuelle
    (forme, couleur, symbole) ou d'un mot-clé."""
    print(f"   [RAG] rechercher_figures({requete!r})")
    return _format(_vs.similarity_search(requete, k=3, filter={"type": "figure"}))


SYSTEM_PROMPT = """Tu es l'agent RAG documentaire du service après-vente d'un distributeur d'électronique.
Méthode :
1. Si une photo est jointe, identifie le pictogramme / voyant visible (forme, couleur, texte affiché).
2. Appelle rechercher_figures avec une description visuelle du pictogramme pour trouver la figure du manuel.
3. Appelle rechercher_passages pour trouver la signification et la procédure de dépannage correspondante.
4. Rédige une réponse claire en français : signification du pictogramme, étapes à suivre numérotées.
5. Termine par une section "Sources :" listant chaque manuel + page et chaque figure utilisée.
N'invente rien : si les manuels ne contiennent pas la réponse, dis-le et conseille de contacter le SAV."""

_agent = create_agent(model=get_llm(), tools=[rechercher_passages, rechercher_figures], system_prompt=SYSTEM_PROMPT)


async def repondre(question: str, image_ref: str | None = None) -> str:
    """Point d'entrée du RAG multimodal : question (+ référence de photo optionnelle) -> réponse sourcée."""
    contenu = [{"type": "text", "text": f"Question du client : {question}"}]
    photo = chemin_photo(image_ref)
    if image_ref and photo is None:
        contenu[0]["text"] += f"\n(Photo '{image_ref}' introuvable : réponds sans la photo.)"
    elif photo is not None:
        contenu[0]["text"] += f"\nPhoto jointe (référence {image_ref}) :"
        contenu.append({"type": "image_url", "image_url": {"url": image_en_data_url(photo)}})
    resp = await _agent.ainvoke({"messages": [HumanMessage(content=contenu)]})
    return resp["messages"][-1].text  # .text : texte seul (Gemini 3 renvoie une liste de blocs dans .content)


if __name__ == "__main__":
    q = "Mon imprimante PX-200 affiche un voyant clignotant. Que signifie le pictogramme sur la photo jointe ?"
    print(asyncio.run(repondre(q, "img_px200_01")))
