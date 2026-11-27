"""Partie C — Agent LangChain qui utilise le serveur MCP via le protocole streamable-http.

1) Terminal 1 :  uv run python partie_C_mcp/mcp_server.py
2) Terminal 2 :  uv run python partie_C_mcp/agent_mcp_client.py
   (ou en mode démo non interactif :  uv run python partie_C_mcp/agent_mcp_client.py --demo)
"""
import asyncio
import os
import sys
import warnings
from pathlib import Path

from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.messages import HumanMessage
from langchain_mcp_adapters.client import MultiServerMCPClient
from langgraph.checkpoint.memory import InMemorySaver

warnings.filterwarnings("ignore", category=DeprecationWarning)
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tp_llm import get_llm  # noqa: E402
load_dotenv(ROOT / ".env", override=True)

MCP_URL = os.getenv("MCP_URL", "http://localhost:24000/mcp")

mcp_client = MultiServerMCPClient(
    {
        "mcp_server": {
            "transport": "streamable_http",
            "url": MCP_URL,
        }
    }
)


async def main(demo: bool = False):
    try:
        tools = await mcp_client.get_tools()
    except Exception as e:
        raise SystemExit(f"Impossible de joindre le serveur MCP ({MCP_URL}). Est-il lancé ? -> {e}")
    print("Tools découverts via MCP :", [t.name for t in tools])

    agent = create_agent(
        model=get_llm(),
        tools=tools,
        system_prompt="Réponds à la question de l'utilisateur en utilisant les tools fournis. Réponds en français.",
        checkpointer=InMemorySaver(),
    )
    config = {"configurable": {"thread_id": "mcp-client"}}

    async def demander(q: str) -> str:
        resp = await agent.ainvoke({"messages": [HumanMessage(q)]}, config=config)
        return resp["messages"][-1].content

    if demo:
        for q in ["Quel est le salaire de Mohamed ?", "Quelles sont les dernières nouvelles sur l'IA au Maroc ?"]:
            print(f"\nQuestion : {q}\nRéponse  : {await demander(q)}")
        return

    while True:
        user_query = input("\nQuestion (exit pour quitter) : ").strip()
        if user_query.lower() == "exit":
            break
        if user_query:
            print(await demander(user_query))


if __name__ == "__main__":
    asyncio.run(main(demo="--demo" in sys.argv))
