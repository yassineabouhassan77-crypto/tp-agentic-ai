# %% [markdown]
# # Partie B.1 — Bases de LangGraph
# State (état partagé) + Nodes (fonctions) + Edges (transitions normales / conditionnelles)
# 1. Graphe simple   2. Arête conditionnelle   3. Boucle   4. Agent LLM + tools   5. Mémoire   6. Streaming
# 7. Human in the loop avec interrupt()

# %%
import sys
import warnings
from pathlib import Path
from typing import Annotated, Literal, Sequence, TypedDict

from dotenv import load_dotenv
from langchain.messages import AIMessage, AnyMessage, HumanMessage, SystemMessage
from langchain.tools import tool
from langchain_core.messages import BaseMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode
from langgraph.types import Command, interrupt

warnings.filterwarnings("ignore", category=DeprecationWarning)
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tp_llm import get_llm  # noqa: E402
load_dotenv(ROOT / ".env", override=True)
GRAPHS_DIR = Path(__file__).resolve().parent / "graphes"
GRAPHS_DIR.mkdir(exist_ok=True)


def afficher_graphe(graph, nom: str):
    """Affiche le graphe en Mermaid et tente de l'exporter en PNG (nécessite internet : mermaid.ink)."""
    print(graph.get_graph().draw_mermaid())
    try:
        (GRAPHS_DIR / f"{nom}.png").write_bytes(graph.get_graph().draw_mermaid_png())
        print(f"-> image sauvegardée : partie_B_langgraph/graphes/{nom}.png")
    except Exception as e:
        print(f"(export PNG impossible : {type(e).__name__})")


def titre(t):
    print("\n" + "=" * 70 + f"\n{t}\n" + "=" * 70)


# %% [markdown]
# ## 1) Graphe simple : START -> node -> END

# %%
class SimpleGraphState(TypedDict):
    messages: Sequence[AnyMessage]
    counter: int


def graph_node(state: SimpleGraphState) -> SimpleGraphState:
    """Inverse la chaîne en majuscules."""
    query = state["messages"][-1].content
    reponse = AIMessage(content=f"Réponse à [{query}] -> {query.upper()[::-1]}")
    return {"messages": list(state["messages"]) + [reponse], "counter": state.get("counter", 0) + 1}


workflow = StateGraph(SimpleGraphState)
workflow.add_node("node", graph_node)
workflow.add_edge(START, "node")
workflow.add_edge("node", END)
graph = workflow.compile()

titre("1) GRAPHE SIMPLE")
afficher_graphe(graph, "1_graphe_simple")
resp = graph.invoke({"messages": [HumanMessage("Mon nom est Yassine")], "counter": 0})
for m in resp["messages"]:
    m.pretty_print()
print("counter =", resp["counter"])

# %% [markdown]
# ## 2) Arête conditionnelle (routage RH selon l'âge et le salaire)

# %%
class EmployeeState(TypedDict, total=False):
    name: str
    age: int
    salary: float
    decision: Literal["standard_hr", "forced_hr"]
    result: str


def analyze_employee(state: EmployeeState) -> dict:
    ok = state["age"] <= 30 and state["salary"] <= 40000
    return {"decision": "standard_hr" if ok else "forced_hr"}


def standard_hr_process(state: EmployeeState) -> dict:
    return {"result": f"Demande de {state['name']} envoyée au traitement RH standard"}


def forced_hr_validation(state: EmployeeState) -> dict:
    return {"result": f"Demande de {state['name']} envoyée à la validation RH forcée"}


def router_rh(state: EmployeeState) -> str:
    return state["decision"]


wf = StateGraph(EmployeeState)
wf.add_node("analyze", analyze_employee)
wf.add_node("standard", standard_hr_process)
wf.add_node("forced", forced_hr_validation)
wf.add_edge(START, "analyze")
wf.add_conditional_edges("analyze", router_rh, {"standard_hr": "standard", "forced_hr": "forced"})
wf.add_edge("standard", END)
wf.add_edge("forced", END)
graph_rh = wf.compile()

titre("2) ARÊTE CONDITIONNELLE")
afficher_graphe(graph_rh, "2_conditionnel")
print(graph_rh.invoke({"name": "Mohamed", "age": 23, "salary": 20000})["result"])
print(graph_rh.invoke({"name": "Yassine", "age": 55, "salary": 65000})["result"])

# %% [markdown]
# ## 3) Graphe avec boucle (relances jusqu'à dossier complet)

# %%
class AdministrativeFileState(TypedDict):
    name: str
    remaining_documents: int
    reminders: int
    status: Literal["incomplete", "complete", "validated"]


def verify_employee_file(state: AdministrativeFileState) -> dict:
    status = "incomplete" if state["remaining_documents"] > 0 else "complete"
    print(f"  Vérification du dossier de {state['name']} : {status}")
    return {"status": status}


def notify_employee(state: AdministrativeFileState) -> dict:
    remaining = max(state["remaining_documents"] - 1, 0)
    print(f"  Relance n°{state['reminders'] + 1} -> documents restants : {remaining}")
    return {"reminders": state["reminders"] + 1, "remaining_documents": remaining}


def validate_file(state: AdministrativeFileState) -> dict:
    print(f"  Dossier de {state['name']} validé [OK]")
    return {"status": "validated"}


def router_dossier(state: AdministrativeFileState) -> Literal["notify", "validate"]:
    return "notify" if state["status"] == "incomplete" else "validate"


workflow = StateGraph(AdministrativeFileState)
workflow.add_node("file_verification", verify_employee_file)
workflow.add_node("employee_notification", notify_employee)
workflow.add_node("file_validation", validate_file)
workflow.add_edge(START, "file_verification")
workflow.add_conditional_edges("file_verification", router_dossier,
                               {"notify": "employee_notification", "validate": "file_validation"})
workflow.add_edge("employee_notification", "file_verification")  # <- la boucle
workflow.add_edge("file_validation", END)
graph_boucle = workflow.compile()

titre("3) BOUCLE")
afficher_graphe(graph_boucle, "3_boucle")
print(graph_boucle.invoke({"name": "Mohamed", "remaining_documents": 3, "reminders": 0, "status": "incomplete"}))

# %% [markdown]
# ## 4) Agent LLM + tools (pattern ReAct construit à la main)
# Le reducer `add_messages` ajoute les nouveaux messages au lieu de remplacer la liste.

# %%
class AgentState(TypedDict):
    messages: Annotated[Sequence[BaseMessage], add_messages]


@tool
def add_tool(a: float, b: float) -> float:
    """Add 2 numbers a and b."""
    print(f"  >> add({a}, {b})")
    return a + b


@tool
def multiply_tool(a: float, b: float) -> float:
    """Multiply 2 numbers a and b."""
    print(f"  >> multiply({a}, {b})")
    return a * b


@tool
def divide_tool(a: float, b: float) -> float:
    """Divide a by b."""
    print(f"  >> divide({a}, {b})")
    return a / b


tools = [add_tool, multiply_tool, divide_tool]
llm = get_llm()
llm_with_tools = llm.bind_tools(tools)


def assistant(state: AgentState) -> dict:
    system = SystemMessage("Réponds à la question en utilisant les tools fournis pour les calculs.")
    return {"messages": [llm_with_tools.invoke([system] + list(state["messages"]))]}


def should_continue(state: AgentState) -> Literal["continue", "end"]:
    return "continue" if state["messages"][-1].tool_calls else "end"


workflow = StateGraph(AgentState)
workflow.add_node("assistant", assistant)
workflow.add_node("tools", ToolNode(tools))
workflow.add_edge(START, "assistant")
workflow.add_conditional_edges("assistant", should_continue, {"continue": "tools", "end": END})
workflow.add_edge("tools", "assistant")
graph_agent = workflow.compile()

titre("4) AGENT + TOOLS")
afficher_graphe(graph_agent, "4_agent_tools")
resp = graph_agent.invoke({"messages": [HumanMessage("Add 5 to 80 then multiply by 23, puis donne un proverbe")]})
print(resp["messages"][-1].content)

# %% [markdown]
# ## 5) Mémoire : compile(checkpointer=...) + thread_id

# %%
titre("5) MÉMOIRE")
graph_with_memory = workflow.compile(checkpointer=InMemorySaver())
config = {"configurable": {"thread_id": "1"}}
print(graph_with_memory.invoke({"messages": [HumanMessage("Mon nom est Yassine")]}, config)["messages"][-1].content)
print(graph_with_memory.invoke({"messages": [HumanMessage("C'est quoi mon nom ?")]}, config)["messages"][-1].content)
print("Messages dans l'état :", len(graph_with_memory.get_state(config).values["messages"]))

# %% [markdown]
# ## 6) Streaming des étapes

# %%
titre("6) STREAMING")
for step in graph_agent.stream({"messages": [HumanMessage("Multiply 6 by 7")]}, stream_mode="updates"):
    for node, update in step.items():
        print(f"--- noeud '{node}' ---")
        update["messages"][-1].pretty_print()

# %% [markdown]
# ## 7) Human in the loop avec interrupt() et Command(resume=...)

# %%
class VirementState(TypedDict, total=False):
    montant: float
    approuve: bool
    resultat: str


def demander_validation(state: VirementState) -> dict:
    decision = interrupt({"message": f"Valider le virement de {state['montant']} DH ?"})
    return {"approuve": decision == "oui"}


def executer(state: VirementState) -> dict:
    return {"resultat": "Virement effectué [OK]" if state["approuve"] else "Virement annulé [KO]"}


b = StateGraph(VirementState)
b.add_node("validation", demander_validation)
b.add_node("execution", executer)
b.add_edge(START, "validation")
b.add_edge("validation", "execution")
b.add_edge("execution", END)
graph_hitl = b.compile(checkpointer=InMemorySaver())

titre("7) HUMAN IN THE LOOP")
config = {"configurable": {"thread_id": "virement-1"}}
r = graph_hitl.invoke({"montant": 5000}, config)
print("[PAUSE]", r["__interrupt__"][0].value["message"])
r = graph_hitl.invoke(Command(resume="oui"), config)  # remplacer par input() pour une saisie clavier
print(r["resultat"])
