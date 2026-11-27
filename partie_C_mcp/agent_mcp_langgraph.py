"""Partie C (variante LangGraph) — même serveur MCP, mais l'agent est construit à la main avec StateGraph.

1) Terminal 1 :  uv run python partie_C_mcp/mcp_server.py
2) Terminal 2 :  uv run python partie_C_mcp/agent_mcp_langgraph.py
"""
import asyncio
import os
import sys
import warnings
from pathlib import Path
from typing import Annotated, Literal, Sequence, TypedDict

from dotenv import load_dotenv
from langchain.messages import HumanMessage, SystemMessage
from langchain_core.messages import BaseMessage
from langchain_mcp_adapters.client import MultiServerMCPClient
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode

warnings.filterwarnings("ignore", category=DeprecationWarning)
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tp_llm import get_llm  # noqa: E402
load_dotenv(ROOT / ".env", override=True)

MCP_URL = os.getenv("MCP_URL", "http://localhost:24000/mcp")


class AgentState(TypedDict):
    messages: Annotated[Sequence[BaseMessage], add_messages]


async def build_graph():
    client = MultiServerMCPClient({"mcp_server": {"transport": "streamable_http", "url": MCP_URL}})
    tools = await client.get_tools()  # tools MCP convertis en tools LangChain
    llm_with_tools = get_llm().bind_tools(tools)

    async def assistant(state: AgentState):
        system = SystemMessage("Réponds en utilisant les tools MCP fournis. Réponds en français.")
        return {"messages": [await llm_with_tools.ainvoke([system] + list(state["messages"]))]}

    def should_continue(state: AgentState) -> Literal["tools", "end"]:
        return "tools" if state["messages"][-1].tool_calls else "end"

    g = StateGraph(AgentState)
    g.add_node("assistant", assistant)
    g.add_node("tools", ToolNode(tools))
    g.add_edge(START, "assistant")
    g.add_conditional_edges("assistant", should_continue, {"tools": "tools", "end": END})
    g.add_edge("tools", "assistant")
    return g.compile()


async def main():
    graph = await build_graph()
    print(graph.get_graph().draw_mermaid())
    for q in ["Donne-moi les infos de l'employée Sara", "Cherche sur le web : Model Context Protocol"]:
        resp = await graph.ainvoke({"messages": [HumanMessage(q)]})
        print(f"\nQuestion : {q}\nRéponse  : {resp['messages'][-1].content}")


if __name__ == "__main__":
    asyncio.run(main())
