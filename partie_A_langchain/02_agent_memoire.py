# %% [markdown]
# # Partie A.2 — Ajouter une mémoire à l'agent
# La mémoire conversationnelle est gérée par un *checkpointer* (InMemorySaver).
# Chaque conversation est identifiée par un `thread_id`.

# %%
import sys
import warnings
from pathlib import Path

from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.messages import HumanMessage
from langgraph.checkpoint.memory import InMemorySaver

warnings.filterwarnings("ignore", category=DeprecationWarning)
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tp_llm import get_llm  # noqa: E402
load_dotenv(ROOT / ".env", override=True)

llm = get_llm()

# %%
agent = create_agent(
    model=llm,
    system_prompt="Tu es un assistant utile. Réponds en français.",
    checkpointer=InMemorySaver(),
)

config_1 = {"configurable": {"thread_id": "conversation-1"}}

# %%
res = agent.invoke({"messages": [HumanMessage("Mon nom est Yassine, je suis étudiant à l'EMSI")]}, config=config_1)
print(res["messages"][-1].content)

# %%
res = agent.invoke({"messages": [HumanMessage("Quel est mon nom et où est-ce que j'étudie ?")]}, config=config_1)
print("Même thread  ->", res["messages"][-1].content)

# %% [markdown]
# Un autre `thread_id` = une nouvelle conversation, sans historique :

# %%
config_2 = {"configurable": {"thread_id": "conversation-2"}}
res = agent.invoke({"messages": [HumanMessage("Quel est mon nom ?")]}, config=config_2)
print("Autre thread ->", res["messages"][-1].content)

# %% [markdown]
# Lire l'état sauvegardé (historique) d'un thread :

# %%
state = agent.get_state(config_1)
print(f"Nombre de messages mémorisés dans conversation-1 : {len(state.values['messages'])}")
for m in state.values["messages"]:
    print(f"  [{m.type}] {m.content[:80]}")
