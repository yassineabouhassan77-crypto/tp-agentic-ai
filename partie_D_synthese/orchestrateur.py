"""Synthèse — Système multi-agents du service après-vente piloté par un orchestrateur LangGraph.

                         ┌──────────── Finish ───────────► END
   START ─► orchestrateur ┤
       (question + photo) ├─► agent_documentaire ⇄ outils_documentaire ──MCP streamable-http──► rag_multimodal
                          │        └──► rend la main à l'orchestrateur
                          └─► agent_garantie     ⇄ outils_garantie (tool local consulter_garantie, lecture seule)
                                   └──► rend la main à l'orchestrateur

Prérequis : serveur MCP lancé ->  uv run python partie_D_synthese/mcp_server_sav.py
Studio    :  uv run langgraph dev   (graphe "sav_orchestrateur")
"""
import re
import sys
from pathlib import Path
from typing import Annotated, Literal, Optional, TypedDict

from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_mcp_adapters.client import MultiServerMCPClient
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode
from pydantic import BaseModel, Field

sys.path.insert(0, str(Path(__file__).resolve().parent))
from outil_garantie import consulter_garantie  # noqa: E402
from rag_multimodal.config import MCP_SAV_URL, get_llm  # noqa: E402

AGENT_DOC, AGENT_GAR = "agent_documentaire", "agent_garantie"
AGENT_PAR_CATEGORIE = {"documentation": AGENT_DOC, "garantie": AGENT_GAR}


# =============================================================================== État partagé
class SAVState(TypedDict, total=False):
    messages: Annotated[list[AnyMessage], add_messages]
    image_ref: Optional[str]                                   # ex : "img_px200_01"
    categorie: Optional[Literal["documentation", "garantie"]]
    agent: Optional[str]
    reponse_finale: Optional[str]


class Classification(BaseModel):
    """Catégorie de la demande client (une seule catégorie par demande)."""
    categorie: Literal["documentation", "garantie"] = Field(
        description="documentation = dépannage / question technique / signification d'un voyant ou pictogramme "
                    "(éventuellement avec photo). garantie = vérifier si un appareil est encore sous garantie "
                    "à partir d'un numéro de série.")
    justification: str = Field(description="Courte justification")


llm = get_llm()
classifieur = llm.with_structured_output(Classification)


def _derniere_question(state: SAVState) -> str:
    for m in reversed(state.get("messages", [])):
        if isinstance(m, HumanMessage):
            return m.content if isinstance(m.content, str) else " ".join(
                p.get("text", "") for p in m.content if isinstance(p, dict))
    return ""


def _historique_agent(state: SAVState, nom_agent: str) -> list[AnyMessage]:
    """Messages utiles à un agent spécialisé : la question + ses propres échanges avec ses tools."""
    msgs = state.get("messages", [])
    idx = max((i for i, m in enumerate(msgs) if isinstance(m, HumanMessage)), default=-1)
    question = [msgs[idx]] if idx >= 0 else []
    suite = [m for m in msgs[idx + 1:] if isinstance(m, ToolMessage) or getattr(m, "name", None) == nom_agent]
    return question + suite


# =============================================================================== Orchestrateur
def orchestrateur(state: SAVState) -> dict:
    """Analyse la demande et choisit l'agent spécialisé, ou termine si une réponse finale est disponible."""
    dernier = state["messages"][-1] if state.get("messages") else None
    if not isinstance(dernier, HumanMessage) and state.get("reponse_finale"):
        print(f"[orchestrateur] réponse finale reçue de {state.get('agent')} -> FIN")
        return {}

    question = _derniere_question(state)
    image_ref = state.get("image_ref")
    if not image_ref:  # la référence peut aussi être donnée dans le texte
        m = re.search(r"\bimg_[\w\-]+", question)
        image_ref = m.group(0) if m else None

    try:
        decision: Classification = classifieur.invoke([
            SystemMessage("Tu es l'orchestrateur du service après-vente d'un distributeur d'appareils électroniques. "
                          "Classe la demande du client dans UNE seule catégorie."),
            HumanMessage(question + (f"\n(Photo jointe : {image_ref})" if image_ref else "")),
        ])
    except Exception as e:  # secours si le LLM est indisponible (quota gratuit atteint...)
        garantie = re.search(r"garantie|num[ée]ro de s[ée]rie|\b[A-Z]{2}\d{2,3}-\d{3,4}\b", question, re.I)
        decision = Classification(categorie="garantie" if garantie else "documentation",
                                  justification=f"classification par mots-clés ({type(e).__name__})")
    agent = AGENT_PAR_CATEGORIE[decision.categorie]
    print(f"[orchestrateur] catégorie={decision.categorie} -> {agent}  ({decision.justification})")
    return {
        "categorie": decision.categorie,
        "agent": agent,
        "image_ref": image_ref,
        "reponse_finale": None,
        "messages": [AIMessage(f"Catégorie : {decision.categorie} · Agent : {agent}", name="orchestrateur")],
    }


def route_orchestrateur(state: SAVState) -> Literal["agent_documentaire", "agent_garantie", "__end__"]:
    if state.get("reponse_finale"):
        return END
    return state["agent"]


# =============================================================================== Agent documentaire (tool MCP distant)
_outils_mcp: list | None = None


async def get_outils_mcp() -> list:
    """Récupère (une fois) le tool distant rag_multimodal via le client MCP (streamable-http)."""
    global _outils_mcp
    if _outils_mcp is None:
        client = MultiServerMCPClient({"sav": {"transport": "streamable_http", "url": MCP_SAV_URL}})
        _outils_mcp = [t for t in await client.get_tools() if t.name == "rag_multimodal"]
        if not _outils_mcp:
            raise RuntimeError("Le serveur MCP ne publie pas le tool rag_multimodal")
    return _outils_mcp


async def agent_documentaire(state: SAVState) -> dict:
    try:
        outils = await get_outils_mcp()
    except Exception as e:
        msg = (f"Le service documentaire est indisponible (serveur MCP {MCP_SAV_URL} injoignable : "
               f"{type(e).__name__}). Lancez partie_D_synthese/mcp_server_sav.py puis réessayez.")
        return {"reponse_finale": msg, "messages": [AIMessage(msg, name=AGENT_DOC)]}

    systeme = SystemMessage(
        "Tu es agent_documentaire, l'agent de dépannage du SAV. "
        "Appelle le tool rag_multimodal UNE fois avec la question complète du client"
        + (f" et image_ref='{state['image_ref']}'" if state.get("image_ref") else " (pas de photo : image_ref vide)")
        + ". Ensuite, transmets au client la réponse obtenue en français, clairement structurée, "
          "en conservant obligatoirement la section Sources.")
    reponse = await llm.bind_tools(outils).ainvoke([systeme] + _historique_agent(state, AGENT_DOC))
    reponse.name = AGENT_DOC
    if reponse.tool_calls:
        print(f"[{AGENT_DOC}] appelle {[tc['name'] for tc in reponse.tool_calls]} via MCP")
        return {"messages": [reponse]}
    print(f"[{AGENT_DOC}] réponse finale prête -> rend la main à l'orchestrateur")
    return {"messages": [reponse], "reponse_finale": reponse.text}  # .text : texte seul (Gemini 3)


async def outils_documentaire(state: SAVState) -> dict:
    """Exécute le tool MCP. La référence de la photo est injectée depuis l'état (on ne dépend pas du LLM)."""
    appel = state["messages"][-1]
    if state.get("image_ref"):
        appel = appel.model_copy(update={"tool_calls": [
            {**tc, "args": {**tc["args"], "image_ref": state["image_ref"]}} for tc in appel.tool_calls]})
    resultat = await ToolNode(await get_outils_mcp()).ainvoke({"messages": state["messages"][:-1] + [appel]})
    return {"messages": [appel] + resultat["messages"]}  # même id -> l'appel est mis à jour dans l'historique


# =============================================================================== Agent garantie (tool local)
OUTILS_GARANTIE = [consulter_garantie]


def agent_garantie(state: SAVState) -> dict:
    systeme = SystemMessage(
        "Tu es agent_garantie, l'agent de vérification de garantie du SAV. "
        "Extrais le numéro de série de la demande et appelle le tool consulter_garantie. "
        "Réponds ensuite au client en français : statut (sous garantie / expirée), modèle, date d'achat, "
        "date de fin de garantie et jours restants. Si le numéro est absent ou introuvable, demande-le poliment. "
        "Ne modifie jamais le registre (lecture seule).")
    reponse = llm.bind_tools(OUTILS_GARANTIE).invoke([systeme] + _historique_agent(state, AGENT_GAR))
    reponse.name = AGENT_GAR
    if reponse.tool_calls:
        print(f"[{AGENT_GAR}] appelle {[tc['name'] for tc in reponse.tool_calls]} (tool local)")
        return {"messages": [reponse]}
    print(f"[{AGENT_GAR}] réponse finale prête -> rend la main à l'orchestrateur")
    return {"messages": [reponse], "reponse_finale": reponse.text}  # .text : texte seul (Gemini 3)


# =============================================================================== Routage des agents
def route_doc(state: SAVState) -> Literal["outils_documentaire", "orchestrateur"]:
    return "outils_documentaire" if getattr(state["messages"][-1], "tool_calls", None) else "orchestrateur"


def route_gar(state: SAVState) -> Literal["outils_garantie", "orchestrateur"]:
    return "outils_garantie" if getattr(state["messages"][-1], "tool_calls", None) else "orchestrateur"


def build_graph(checkpointer=None):
    g = StateGraph(SAVState)
    g.add_node("orchestrateur", orchestrateur)
    g.add_node(AGENT_DOC, agent_documentaire)
    g.add_node("outils_documentaire", outils_documentaire)
    g.add_node(AGENT_GAR, agent_garantie)
    g.add_node("outils_garantie", ToolNode(OUTILS_GARANTIE))

    g.add_edge(START, "orchestrateur")
    g.add_conditional_edges("orchestrateur", route_orchestrateur,
                            {AGENT_DOC: AGENT_DOC, AGENT_GAR: AGENT_GAR, END: END})
    g.add_conditional_edges(AGENT_DOC, route_doc)
    g.add_edge("outils_documentaire", AGENT_DOC)
    g.add_conditional_edges(AGENT_GAR, route_gar)
    g.add_edge("outils_garantie", AGENT_GAR)
    return g.compile(checkpointer=checkpointer)


graph = build_graph()  # exporté pour LangGraph Studio


async def traiter_demande(question: str, image_ref: str | None = None) -> dict:
    """Exécute le graphe pour une demande et retourne {categorie, agent, reponse}."""
    etat = await graph.ainvoke({"messages": [HumanMessage(question)], "image_ref": image_ref},
                               config={"recursion_limit": 20})
    return {"categorie": etat.get("categorie"), "agent": etat.get("agent"), "reponse": etat.get("reponse_finale")}
