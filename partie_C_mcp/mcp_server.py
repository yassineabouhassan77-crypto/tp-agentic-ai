"""Partie C — Serveur MCP qui expose deux tools via le transport streamable-http.

Lancer :   uv run python partie_C_mcp/mcp_server.py
URL MCP :  http://localhost:24000/mcp
Tester  :  npx @modelcontextprotocol/inspector   (Transport: Streamable HTTP, URL: http://localhost:24000/mcp)
"""
import os
import warnings
from pathlib import Path

from dotenv import load_dotenv
from mcp.server.fastmcp import FastMCP

warnings.filterwarnings("ignore", category=DeprecationWarning)
ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env", override=True)

PORT = int(os.getenv("MCP_PORT", "24000"))
# stateless_http=True : chaque requête est indépendante (pas de session SSE à maintenir)
mcp = FastMCP(name="mcp-server-tp", host="0.0.0.0", port=PORT, stateless_http=True)

# Petit "registre RH" en lecture seule pour le tool 1
EMPLOYES = {
    "mohamed": {"name": "Mohamed", "salary": 21000, "seniority": 12, "job": "Architecte logiciel"},
    "yassine": {"name": "Yassine", "salary": 15000, "seniority": 2, "job": "Data Scientist"},
    "sara": {"name": "Sara", "salary": 18000, "seniority": 6, "job": "Cheffe de projet"},
}


@mcp.tool()
def get_employee_infos(name: str) -> dict:
    """Get information (salary, seniority, job) about a given employee by name."""
    print(f"[MCP] get_employee_infos(name={name!r})")
    info = EMPLOYES.get(name.strip().lower())
    if info is None:
        return {"error": f"Employé '{name}' introuvable", "employes_connus": [e["name"] for e in EMPLOYES.values()]}
    return info


@mcp.tool()
def web_search(query: str, max_results: int = 5) -> str:
    """Search the web for the given query and return titles, snippets and URLs."""
    print(f"[MCP] web_search(query={query!r})")
    try:
        if os.getenv("TAVILY_API_KEY"):
            from langchain_tavily import TavilySearch

            res = TavilySearch(max_results=max_results).invoke({"query": query})
            items = res.get("results", []) if isinstance(res, dict) else []
            return "\n".join(f"- {r['title']}: {r['content'][:300]} ({r['url']})" for r in items) or str(res)
        from ddgs import DDGS  # fallback gratuit sans clé

        items = DDGS().text(query, max_results=max_results)
        return "\n".join(f"- {r['title']}: {r['body']} ({r['href']})" for r in items) or "Aucun résultat"
    except Exception as e:
        return f"Erreur de recherche web : {e}"


if __name__ == "__main__":
    print(f"Serveur MCP démarré sur http://localhost:{PORT}/mcp  (transport streamable-http)")
    mcp.run(transport="streamable-http")
