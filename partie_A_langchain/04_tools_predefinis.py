# %% [markdown]
# # Partie A.4 — Tools prédéfinis : DuckDuckGo, Tavily, PythonREPLTool

# %%
import os
import sys
import warnings
from datetime import datetime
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
today = datetime.now().strftime("%Y-%m-%d")

# %% [markdown]
# ## 1) DuckDuckGo (gratuit, sans clé API)
# a) Tool prédéfini de LangChain  b) Tool personnalisé avec la librairie `ddgs`

# %%
from langchain_community.tools import DuckDuckGoSearchResults

ddg_tool = DuckDuckGoSearchResults(num_results=5)

# %%
from ddgs import DDGS


@tool
def web_search(query: str, num_results: int = 5) -> str:
    """Search the web using DuckDuckGo.
    Args:
        query: search query string
        num_results: number of results to return (default 5)
    """
    print(f"  >> web_search (DuckDuckGo) appelé pour : {query}")
    try:
        results = DDGS().text(query, max_results=num_results)
        if not results:
            return f"Aucun résultat pour {query}"
        lignes = [f"{i}. {r.get('title')} - {r.get('body')} ({r.get('href')})" for i, r in enumerate(results, 1)]
        return "\n".join(lignes)
    except Exception as e:  # réseau indisponible, rate limit...
        return f"Erreur de recherche : {e}"


# %%
agent_ddg = create_agent(
    model=llm,
    tools=[ddg_tool, web_search],
    system_prompt=f"Tu recherches des informations sur le web. Date du jour : {today}. Cite tes sources.",
)
resp = agent_ddg.invoke({"messages": [HumanMessage("Trouve des tutoriels Python pour débutants")]})
print(resp["messages"][-1].content)

# %% [markdown]
# ## 2) Tavily (clé gratuite sur https://tavily.com -> TAVILY_API_KEY dans .env)

# %%
if os.getenv("TAVILY_API_KEY"):
    from langchain_tavily import TavilySearch

    tavily_tool = TavilySearch(max_results=5, search_depth="advanced")
    agent_tavily = create_agent(
        model=llm,
        tools=[tavily_tool],
        system_prompt=f"Tu recherches des informations récentes sur le web. Date du jour : {today}.",
    )
    resp = agent_tavily.invoke({"messages": [HumanMessage("Quel temps fait-il aujourd'hui à Casablanca ?")]})
    print(resp["messages"][-1].content)
else:
    print("TAVILY_API_KEY absente dans .env -> démo Tavily ignorée")

# %% [markdown]
# ## 3) PythonREPLTool : l'agent génère du code Python et l'exécute
# ⚠️ Exécute du code arbitraire sur la machine : à utiliser uniquement en local / démo.

# %%
from langchain_experimental.tools import PythonREPLTool
from langchain_experimental.utilities import PythonREPL

python_repl = PythonREPL()
print(python_repl.run('print(f"la somme de 5 et 9 est {5+9}")'))

# %%
DOC_PATH = ROOT / "doc.txt"
agent_python = create_agent(
    model=llm,
    tools=[PythonREPLTool()],
    system_prompt=(
        "Génère le code Python nécessaire et exécute-le avec le tool Python_REPL. "
        "Utilise toujours print() pour afficher les résultats. "
        f"Si on te demande d'enregistrer un résultat, écris-le dans le fichier '{DOC_PATH.as_posix()}'."
    ),
)
resp = agent_python.invoke(
    {"messages": [HumanMessage(
        "Trie les deux listes [6,5,8,3,2] et [65,15,8,13,2], fais la somme de chaque liste triée, "
        "puis enregistre le code et les résultats dans le fichier doc.txt"
    )]}
)
print(resp["messages"][-1].content)
if DOC_PATH.exists():
    print("\nContenu de doc.txt :\n", DOC_PATH.read_text(encoding="utf-8"))
