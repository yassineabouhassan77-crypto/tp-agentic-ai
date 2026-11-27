# %% [markdown]
# # Partie A.3 — Ajouter des tools à l'agent
# Pattern ReAct : Raisonnement (LLM) -> Action (appel d'un tool) -> Observation (résultat) -> ...

# %%
import sys
import warnings
from pathlib import Path

from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.messages import HumanMessage
from langchain.tools import tool

warnings.filterwarnings("ignore", category=DeprecationWarning)
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tp_llm import get_llm  # noqa: E402
load_dotenv(ROOT / ".env", override=True)

llm = get_llm()

# %% [markdown]
# ### Définition des tools (la docstring sert de description pour le LLM)

# %%
@tool
def search_news(query: str) -> dict:
    """Search for latest news about a topic."""
    print(f"  >> search_news tool appelé pour : {query}")
    return {"query": query, "news": ["Le temps est très glacial", "Les conditions météo sont très délicates"]}


@tool
def get_weather(location: str) -> str:
    """Get weather information for a location (city)."""
    print(f"  >> get_weather tool appelé pour : {location}")
    return f"Météo à {location} : ensoleillé, 32°C"


@tool
def get_employee_info(name: str) -> dict:
    """Get information (salary, job) about the given employee name."""
    print(f"  >> get_employee_info tool appelé pour : {name}")
    return {"name": name, "salary": 12000, "job": "Développeur"}


@tool
def calculer(expression: str) -> str:
    """Évalue une expression arithmétique simple, par exemple '12000 * 12'."""
    print(f"  >> calculer tool appelé pour : {expression}")
    autorises = set("0123456789+-*/(). ")
    if not set(expression) <= autorises:
        return "Expression invalide : seuls les chiffres et + - * / ( ) sont autorisés"
    return str(eval(expression))


tools = [search_news, get_weather, get_employee_info, calculer]

# %%
agent = create_agent(
    model=llm,
    tools=tools,
    system_prompt="Réponds à la question de l'utilisateur en utilisant les tools fournis. Réponds en français.",
)

# %%
questions = [
    "Quel temps fait-il à Marrakech ?",
    "Quelles sont les dernières news ?",
    "Quel est le salaire et le job de Mohamed ?",
    "Quel est le salaire annuel de Yassine (salaire mensuel x 12) ?",
]
for q in questions:
    print("=" * 70)
    print("Question :", q)
    resp = agent.invoke({"messages": [HumanMessage(q)]})
    print("Réponse  :", resp["messages"][-1].content)

# %% [markdown]
# ### Visualiser le cycle ReAct (messages AI -> Tool -> AI)

# %%
resp = agent.invoke({"messages": [HumanMessage("Météo à Casablanca et salaire de Sara ?")]})
for m in resp["messages"]:
    m.pretty_print()
