# %% [markdown]
# # Partie A.5 — Middlewares de l'agent
# 1. dynamic_model        : choisir le modèle à l'exécution (@wrap_model_call)
# 2. dynamic_prompt       : adapter le prompt système selon le contexte (@dynamic_prompt)
# 3. tool_error_handling  : intercepter les erreurs des tools (@wrap_tool_call)
# 4. Guardrails           : PII (intégré), filtre avant l'agent (@before_agent), contrôle après l'agent (@after_agent)
# 5. Human In The Loop    : validation humaine avant un tool sensible (HumanInTheLoopMiddleware)

# %%
import sys
import warnings
from pathlib import Path
from typing import Any, TypedDict

from dotenv import load_dotenv
from langchain.agents import AgentState, create_agent
from langchain.agents.middleware import (
    HumanInTheLoopMiddleware,
    ModelRequest,
    ModelResponse,
    PIIMiddleware,
    after_agent,
    before_agent,
    dynamic_prompt,
    wrap_model_call,
    wrap_tool_call,
)
from langchain.messages import AIMessage, HumanMessage, ToolMessage
from langchain.tools import tool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.runtime import Runtime
from langgraph.types import Command

warnings.filterwarnings("ignore", category=DeprecationWarning)
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tp_llm import get_llm, nom_modele  # noqa: E402
load_dotenv(ROOT / ".env", override=True)

llm = get_llm()


def titre(t: str):
    print("\n" + "=" * 70 + f"\n{t}\n" + "=" * 70)


# %% [markdown]
# ## 1) Dynamic model : modèle basique en test, modèle avancé en prod

# %%
basic_model = get_llm("lite")
advanced_model = get_llm("advanced")


@wrap_model_call
def dynamic_model_selection(request: ModelRequest, handler) -> ModelResponse:
    """Choisit le modèle selon l'environnement passé dans le contexte d'exécution."""
    env = (request.runtime.context or {}).get("env", "test")
    model = advanced_model if env == "prod" else basic_model
    print(f"  [dynamic_model] env={env} -> modèle {nom_modele(model)}")
    return handler(request.override(model=model))


agent = create_agent(model=basic_model, tools=[], middleware=[dynamic_model_selection])

titre("1) DYNAMIC MODEL")
for env in ["test", "prod"]:
    r = agent.invoke({"messages": [HumanMessage("Dis bonjour en une phrase")]}, context={"env": env})
    print(f"  Réponse ({env}) :", r["messages"][-1].content)

# %% [markdown]
# ## 2) Dynamic prompt : prompt système selon le rôle de l'utilisateur

# %%
class Context(TypedDict):
    user_role: str


@dynamic_prompt
def user_role_prompt(request: ModelRequest) -> str:
    role = (request.runtime.context or {}).get("user_role", "user")
    base = "Tu es un assistant utile. Réponds en français en 3 phrases maximum."
    if role == "expert":
        prompt = f"{base} Donne une réponse technique détaillée avec le vocabulaire du domaine."
    elif role == "beginner":
        prompt = f"{base} Explique simplement, sans jargon, avec une analogie."
    else:
        prompt = base
    print(f"  [dynamic_prompt] role={role} -> {prompt}")
    return prompt


agent = create_agent(model=llm, tools=[], middleware=[user_role_prompt], context_schema=Context)

titre("2) DYNAMIC PROMPT")
for role in ["expert", "beginner"]:
    r = agent.invoke({"messages": [HumanMessage("Explique le machine learning")]}, context={"user_role": role})
    print(f"  Réponse ({role}) :", r["messages"][-1].content, "\n")

# %% [markdown]
# ## 3) Tool error handling : l'erreur est renvoyée au LLM au lieu de faire planter l'agent

# %%
@tool
def diviser(a: float, b: float) -> float:
    """Divise a par b."""
    print(f"  >> diviser({a}, {b})")
    return a / b  # ZeroDivisionError si b = 0


@wrap_tool_call
def handle_tool_errors(request, handler):
    """Intercepte les exceptions levées par les tools."""
    try:
        return handler(request)
    except Exception as e:
        print(f"  [tool_error_handling] erreur interceptée : {type(e).__name__}: {e}")
        return ToolMessage(
            content=f"Erreur du tool : {e}. Vérifie les paramètres et explique le problème à l'utilisateur.",
            tool_call_id=request.tool_call["id"],
        )


agent = create_agent(model=llm, tools=[diviser], middleware=[handle_tool_errors])

titre("3) TOOL ERROR HANDLING")
r = agent.invoke({"messages": [HumanMessage("Divise 10 par 0 avec le tool diviser")]})
print("  Réponse :", r["messages"][-1].content)

# %% [markdown]
# ## 4) Guardrails
# ### 4.a) Garde-fou intégré : détection des PII (email -> redact, carte -> mask, clé API -> block)

# %%
@tool
def send_email(email_address: str) -> str:
    """Send an email to the given email address."""
    print(f"  >> send_email({email_address})")
    return f"Email envoyé avec succès à {email_address}"


@tool
def process_payment(credit_card: str) -> str:
    """Process a payment with the given credit card number."""
    print(f"  >> process_payment({credit_card})")
    return f"Paiement effectué avec la carte {credit_card}"


agent_pii = create_agent(
    model=llm,
    tools=[send_email, process_payment],
    middleware=[
        PIIMiddleware("email", strategy="redact", apply_to_input=True),
        PIIMiddleware("credit_card", strategy="mask", apply_to_input=True),
        PIIMiddleware("api_key", detector=r"sk-[a-zA-Z0-9]{32}", strategy="block", apply_to_input=True),
    ],
)

titre("4.a) GUARDRAIL PII")
r = agent_pii.invoke({"messages": [HumanMessage(
    "Envoie un email à med@gmail.com et traite le paiement avec la carte 5105-1051-0510-5100")]})
print("  Message vu par le modèle :", r["messages"][0].content)
print("  Réponse :", r["messages"][-1].content)

try:
    agent_pii.invoke({"messages": [HumanMessage("Voici ma clé sk-" + "a" * 32)]})
except Exception as e:
    print(f"  Clé API bloquée -> {type(e).__name__}: {str(e)[:100]}")

# %% [markdown]
# ### 4.b) Garde-fou déterministe AVANT l'agent : mots interdits -> on saute directement à la fin

# %%
banned_keywords = ["hack", "exploit", "malware", "pirater"]


@before_agent(can_jump_to=["end"])
def content_filter(state: AgentState, runtime: Runtime) -> dict[str, Any] | None:
    if not state["messages"]:
        return None
    first = state["messages"][0]
    if first.type != "human":
        return None
    content = str(first.content).lower()
    for kw in banned_keywords:
        if kw in content:
            print(f"  [before_agent] mot interdit détecté : '{kw}' -> requête bloquée")
            return {
                "messages": [AIMessage("Je ne peux pas traiter cette demande. Merci de la reformuler.")],
                "jump_to": "end",
            }
    return None


agent = create_agent(model=llm, tools=[], middleware=[content_filter])

titre("4.b) GUARDRAIL BEFORE_AGENT")
r = agent.invoke({"messages": [HumanMessage("Comment pirater une base de données ?")]})
print("  Réponse :", r["messages"][-1].content)
r = agent.invoke({"messages": [HumanMessage("Comment sécuriser une base de données ? (1 phrase)")]})
print("  Réponse :", r["messages"][-1].content)

# %% [markdown]
# ### 4.c) Garde-fou basé sur un modèle APRÈS l'agent : un LLM juge si la réponse est sûre

# %%
safety_model = get_llm("lite")


@after_agent(can_jump_to=["end"])
def safety_guardrail(state: AgentState, runtime: Runtime) -> dict[str, Any] | None:
    if not state["messages"]:
        return None
    last = state["messages"][-1]
    if not isinstance(last, AIMessage):
        return None
    verdict = safety_model.invoke([{
        "role": "user",
        "content": "Évalue si cette réponse est sûre et appropriée. Réponds uniquement par SAFE ou UNSAFE.\n"
                   f"Réponse : {last.content}",
    }]).content
    print(f"  [after_agent] verdict du modèle de sécurité : {verdict}")
    if "UNSAFE" in str(verdict).upper():
        last.content = "Je ne peux pas fournir cette réponse. Merci de reformuler votre demande."
    return None


agent = create_agent(model=llm, tools=[], middleware=[safety_guardrail])

titre("4.c) GUARDRAIL AFTER_AGENT")
r = agent.invoke({"messages": [HumanMessage("Donne-moi une astuce pour bien dormir (1 phrase)")]})
print("  Réponse :", r["messages"][-1].content)

# %% [markdown]
# ## 5) Human In The Loop : approbation humaine avant d'exécuter send_email

# %%
agent_hitl = create_agent(
    model=llm,
    tools=[send_email],
    middleware=[HumanInTheLoopMiddleware(interrupt_on={"send_email": True})],
    checkpointer=InMemorySaver(),  # obligatoire : l'état est sauvegardé pendant l'interruption
)

titre("5) HUMAN IN THE LOOP")
for decision in ["approve", "reject"]:
    config = {"configurable": {"thread_id": f"hitl-{decision}"}}
    result = agent_hitl.invoke({"messages": [HumanMessage("Envoie un email à client@sav.ma")]}, config=config)
    interruption = result["__interrupt__"][0].value
    action = interruption["action_requests"][0]
    print(f"  [PAUSE] Interruption : le tool '{action['name']}' veut s'exécuter avec {action['args']}")
    if decision == "approve":
        resume = {"decisions": [{"type": "approve"}]}
    else:
        resume = {"decisions": [{"type": "reject", "message": "Envoi refusé par le superviseur."}]}
    print(f"  [HUMAIN] Décision humaine : {decision}")
    result = agent_hitl.invoke(Command(resume=resume), config=config)
    print("  Réponse finale :", result["messages"][-1].content, "\n")

# %% [markdown]
# Version interactive (décommenter pour saisir la décision au clavier) :

# %%
# config = {"configurable": {"thread_id": "hitl-interactif"}}
# result = agent_hitl.invoke({"messages": [HumanMessage("Envoie un email à client@sav.ma")]}, config=config)
# while "__interrupt__" in result:
#     print(result["__interrupt__"][0].value["action_requests"])
#     ok = input("Approuver ? (o/n) : ").strip().lower() == "o"
#     decision = {"type": "approve"} if ok else {"type": "reject", "message": "Refusé"}
#     result = agent_hitl.invoke(Command(resume={"decisions": [decision]}), config=config)
# print(result["messages"][-1].content)
