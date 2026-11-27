"""Génère le document PDF de démonstration utilisé par les chatbots RAG (parties A.6 et B).
Vous pouvez aussi déposer vos propres PDF dans data/pdfs/.

    uv run python data/generer_pdf_demo.py
"""
from pathlib import Path

from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Spacer

OUT = Path(__file__).resolve().parent / "pdfs" / "guide_agentic_ai.pdf"

SECTIONS = {
    "1. Qu'est-ce qu'un agent IA ?": [
        "Un agent IA est une entité autonome composée d'un cerveau, le modèle de langage (LLM), et d'un corps, "
        "les outils (tools) qui lui permettent d'agir sur son environnement. Un prompt système décrit le but à "
        "atteindre et une mémoire conversationnelle permet de conserver le contexte entre les échanges.",
        "Le fonctionnement d'un agent suit le pattern ReAct (Reasoning and Acting) : le LLM raisonne, choisit une "
        "action (l'appel d'un tool), reçoit une observation (le résultat du tool) puis recommence jusqu'à disposer "
        "de toutes les informations nécessaires pour produire la réponse finale.",
    ],
    "2. LangChain": [
        "LangChain est un framework de haut niveau qui fournit la fonction create_agent pour créer un agent à "
        "partir d'un modèle, d'une liste de tools et d'un prompt système. La mémoire est ajoutée grâce à un "
        "checkpointer, par exemple InMemorySaver, associé à un identifiant de conversation appelé thread_id.",
        "Les middlewares de LangChain permettent d'intercepter l'exécution de l'agent : wrap_model_call pour "
        "choisir dynamiquement le modèle, dynamic_prompt pour adapter le prompt système, wrap_tool_call pour gérer "
        "les erreurs des tools, PIIMiddleware pour masquer les données personnelles et HumanInTheLoopMiddleware "
        "pour exiger une validation humaine avant une action sensible.",
    ],
    "3. LangGraph": [
        "LangGraph est un framework d'orchestration de bas niveau qui modélise un système d'agents sous forme de "
        "graphe. Ses trois concepts clés sont l'état (State), les noeuds (Nodes) et les arêtes (Edges). "
        "Les arêtes conditionnelles permettent de créer des branches et des boucles.",
        "LangGraph est conçu pour des exécutions durables : il permet de sauvegarder l'état exact (checkpointing), "
        "de reprendre après une interruption, d'insérer un humain dans la boucle avec la fonction interrupt et "
        "de déboguer les graphes avec LangGraph Studio et LangSmith.",
    ],
    "4. RAG agentique": [
        "Le RAG (Retrieval Augmented Generation) consiste à rechercher des passages pertinents dans une base "
        "vectorielle puis à les fournir au LLM comme contexte. Les documents sont découpés en chunks, transformés "
        "en vecteurs par un modèle d'embedding et stockés dans une base comme ChromaDB ou FAISS.",
        "Dans un RAG agentique, la recherche documentaire est exposée comme un tool : c'est l'agent qui décide "
        "quand interroger la base, avec quelle requête, et s'il doit relancer une recherche. Cela améliore la "
        "qualité des réponses pour les questions complexes.",
    ],
    "5. Model Context Protocol (MCP)": [
        "MCP standardise la manière d'exposer des tools et du contexte aux applications d'IA. Le protocole utilise "
        "des messages JSON-RPC 2.0 et définit plusieurs transports : STDIO pour un sous-processus local, SSE et "
        "Streamable HTTP pour un serveur distant.",
        "Un serveur MCP Python se crée avec FastMCP et le décorateur @mcp.tool(). Il peut être testé avec l'outil "
        "MCP Inspector (npx @modelcontextprotocol/inspector). Côté client, la librairie langchain-mcp-adapters "
        "fournit MultiServerMCPClient qui convertit les tools MCP en tools LangChain.",
    ],
    "6. Bonnes pratiques": [
        "Il est recommandé de rédiger des descriptions de tools précises, de limiter le nombre de tools par agent, "
        "de tracer les exécutions avec LangSmith, de protéger les clés API dans un fichier .env non versionné et "
        "d'ajouter des garde-fous pour les actions irréversibles.",
    ],
}


def main():
    OUT.parent.mkdir(parents=True, exist_ok=True)
    styles = getSampleStyleSheet()
    story = [Paragraph("Guide pratique : Agentic AI, LangChain, LangGraph et MCP", styles["Title"]),
             Paragraph("Document de démonstration pour le chatbot RAG agentique", styles["Italic"]),
             Spacer(1, 20)]
    for i, (titre, paragraphes) in enumerate(SECTIONS.items()):
        story.append(Paragraph(titre, styles["Heading2"]))
        for p in paragraphes:
            story.append(Paragraph(p, styles["BodyText"]))
            story.append(Spacer(1, 8))
        if i in (1, 3):
            story.append(PageBreak())
    SimpleDocTemplate(str(OUT), pagesize=A4).build(story)
    print(f"PDF généré : {OUT}")


if __name__ == "__main__":
    main()
