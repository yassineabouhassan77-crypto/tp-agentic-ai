# %% [markdown]
# # Partie A.1 — Créer un simple agent avec LangChain
# Un agent = un LLM (cerveau) + des tools (corps) + un prompt système (+ mémoire).
# Ici : agent sans tools ni mémoire -> chaque appel est indépendant.

# %%
import sys
import warnings
from pathlib import Path

from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.messages import HumanMessage

warnings.filterwarnings("ignore", category=DeprecationWarning)
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tp_llm import get_llm  # noqa: E402
load_dotenv(ROOT / ".env", override=True)


# %% [markdown]
# ### Configuration et contrôle du modèle

# %%
llm = get_llm(temperature=0.1)  # Gemini (gratuit) ou OpenAI selon .env -> voir tp_llm.py

agent = create_agent(
    model=llm,
    tools=[],
    system_prompt="Tu es un assistant utile. Réponds en français de manière concise.",
)

# %%
response = agent.invoke({"messages": [HumanMessage("Mon nom est Yassine")]})
print("Réponse 1 :", response["messages"][-1].content)

# %% [markdown]
# Sans mémoire, l'agent ne se souvient pas du message précédent :

# %%
response = agent.invoke({"messages": [HumanMessage("Quel est mon nom ?")]})
print("Réponse 2 :", response["messages"][-1].content)

# %%
response = agent.invoke({"messages": [HumanMessage("Quelle est la plus grande ville du Maroc ?")]})
print("Réponse 3 :", response["messages"][-1].content)

# %% [markdown]
# Le state retourné contient toute la liste des messages (Human + AI)

# %%
for m in response["messages"]:
    m.pretty_print()
