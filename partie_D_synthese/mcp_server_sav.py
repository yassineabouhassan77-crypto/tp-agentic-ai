"""Serveur MCP du SAV : publie le tool distant `rag_multimodal` (transport streamable-http).
Derrière ce tool, un agent RAG cherche passages + figures dans les manuels et répond avec ses sources.

Lancer :   uv run python partie_D_synthese/mcp_server_sav.py
URL MCP :  http://localhost:25000/mcp
Tester  :  npx @modelcontextprotocol/inspector
"""
import sys
from pathlib import Path

from mcp.server.fastmcp import FastMCP

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rag_multimodal.config import MCP_SAV_PORT  # noqa: E402

print("Chargement du RAG multimodal (indexation des manuels au premier lancement)...")
from rag_multimodal.agent_rag import repondre  # noqa: E402

mcp = FastMCP(name="mcp-sav-documentation", host="0.0.0.0", port=MCP_SAV_PORT, stateless_http=True)


@mcp.tool()
async def rag_multimodal(question: str, image_ref: str = "") -> str:
    """Répond à une question de dépannage à partir des manuels techniques (texte + figures).
    Args:
        question: la question du client (modèle de l'appareil, symptôme...)
        image_ref: référence de la photo d'écran jointe par le client (ex: 'img_px200_01'), chaîne vide si aucune photo
    Returns:
        une réponse sourcée (manuel, page, figure)
    """
    print(f"[MCP] rag_multimodal(question={question[:60]!r}..., image_ref={image_ref!r})")
    return await repondre(question, image_ref or None)


if __name__ == "__main__":
    print(f"Serveur MCP SAV démarré : http://localhost:{MCP_SAV_PORT}/mcp")
    mcp.run(transport="streamable-http")
