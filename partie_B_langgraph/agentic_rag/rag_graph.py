"""Partie B.2 — Chatbot Agentic RAG avec LangGraph.

Graphe :  START -> agent --(tool_calls ?)--> tools -> agent -> ... -> END

- Utilisé par LangGraph Studio  (langgraph.json -> "agentic_rag": ...rag_graph.py:graph)
- Utilisé par l'interface Streamlit (app_streamlit.py)
- Test en console :  uv run python partie_B_langgraph/agentic_rag/rag_graph.py
"""
import logging
import sys
import warnings
from pathlib import Path
from typing import Annotated, Literal, Sequence, TypedDict

from dotenv import load_dotenv
from langchain.messages import HumanMessage, SystemMessage
from langchain.tools import tool
from langchain_chroma import Chroma
from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain_core.messages import BaseMessage
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode

warnings.filterwarnings("ignore", category=DeprecationWarning)
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tp_llm import get_embeddings, get_llm  # noqa: E402
load_dotenv(ROOT / ".env", override=True)

PDF_DIR = ROOT / "data" / "pdfs"
CHROMA_DIR = ROOT / "data" / "chroma_partie_B"

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")
logger = logging.getLogger("agentic_rag")

# ---------------------------------------------------------------------------
# 1) Base vectorielle (construite au premier lancement puis réutilisée)
# ---------------------------------------------------------------------------
embedding_model = get_embeddings()
vectorstore = Chroma(collection_name="docs_partie_B", embedding_function=embedding_model,
                     persist_directory=str(CHROMA_DIR))


def indexer_documents(force: bool = False) -> int:
    """Charge les PDF de data/pdfs, les découpe et les indexe dans Chroma. Retourne le nombre de chunks."""
    deja = vectorstore.get()["ids"]
    if deja and not force:
        return len(deja)
    if deja:
        vectorstore.delete(ids=deja)
    if not any(PDF_DIR.glob("*.pdf")):
        raise FileNotFoundError("Aucun PDF dans data/pdfs -> lancez : uv run python data/generer_pdf_demo.py")
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    chunks = PyPDFDirectoryLoader(str(PDF_DIR)).load_and_split(text_splitter=splitter)
    vectorstore.add_documents(chunks)
    logger.info(f"Indexation terminée : {len(chunks)} chunks")
    return len(chunks)


indexer_documents()
retriever = vectorstore.as_retriever(search_type="similarity", search_kwargs={"k": 4})


# ---------------------------------------------------------------------------
# 2) Tool de recherche
# ---------------------------------------------------------------------------
@tool
def retriever_tool(query: str) -> str:
    """Recherche des informations dans la base documentaire : agents IA, pattern ReAct, LangChain,
    middlewares, LangGraph, RAG, MCP, bonnes pratiques.
    Args:
        query: question ou mots-clés à rechercher
    """
    try:
        docs = retriever.invoke(query)
        return "\n\n".join(
            f"[Source : {Path(d.metadata.get('source', '?')).name}, page {d.metadata.get('page', 0) + 1}]\n"
            f"{d.page_content}" for d in docs
        )
    except Exception as e:
        return f"Erreur lors de la recherche : {e}"


tools = [retriever_tool]
llm = get_llm()
llm_with_tools = llm.bind_tools(tools)

SYSTEM_PROMPT = """Tu es un assistant spécialisé dans les cours d'Agentic AI (LangChain, LangGraph, RAG, MCP).
- Pour toute question technique, utilise le tool retriever_tool (tu peux l'appeler plusieurs fois avec
  des requêtes différentes si nécessaire).
- Réponds uniquement à partir des passages trouvés et cite les sources (fichier, page).
- Si la réponse n'est pas dans les documents, réponds : "Je ne sais pas - cette information n'est pas
  disponible dans la base documentaire."
- Réponds en français, au format Markdown."""


# ---------------------------------------------------------------------------
# 3) Graphe
# ---------------------------------------------------------------------------
class AgentState(TypedDict):
    messages: Annotated[Sequence[BaseMessage], add_messages]


def agent_node(state: AgentState) -> dict:
    logger.info("AGENT NODE : appel du LLM")
    response = llm_with_tools.invoke([SystemMessage(SYSTEM_PROMPT)] + list(state["messages"]))
    if response.tool_calls:
        for tc in response.tool_calls:
            logger.info(f"   -> décide d'appeler {tc['name']}({tc['args']})")
    else:
        logger.info("   -> réponse finale générée")
    return {"messages": [response]}


def should_continue(state: AgentState) -> Literal["tools", "end"]:
    last = state["messages"][-1]
    return "tools" if getattr(last, "tool_calls", None) else "end"


def build_graph(checkpointer=None):
    workflow = StateGraph(AgentState)
    workflow.add_node("agent", agent_node)
    workflow.add_node("tools", ToolNode(tools))
    workflow.add_edge(START, "agent")
    workflow.add_conditional_edges("agent", should_continue, {"tools": "tools", "end": END})
    workflow.add_edge("tools", "agent")
    return workflow.compile(checkpointer=checkpointer)


# Graphe exporté pour LangGraph Studio (Studio gère lui-même la persistance -> pas de checkpointer ici)
graph = build_graph()


if __name__ == "__main__":
    print(graph.get_graph().draw_mermaid())
    question = "Quels sont les concepts clés de LangGraph et à quoi sert LangGraph Studio ?"
    resp = graph.invoke({"messages": [HumanMessage(question)]})
    print("\nQuestion :", question)
    print("Réponse  :", resp["messages"][-1].content)
