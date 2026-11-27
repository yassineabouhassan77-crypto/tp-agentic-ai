"""Configuration commune de la partie D (chemins, modèles, utilitaires image)."""
import base64
import os
import re
import sys
import warnings
from pathlib import Path

from dotenv import load_dotenv

warnings.filterwarnings("ignore", category=DeprecationWarning)

PARTIE_D = Path(__file__).resolve().parents[1]
ROOT = PARTIE_D.parent
load_dotenv(ROOT / ".env", override=True)

DATA = PARTIE_D / "data"
MANUELS_DIR = DATA / "manuels"
PHOTOS_DIR = DATA / "photos"
FIGURES_DIR = DATA / "figures"
CHROMA_DIR = DATA / "chroma_db"
GARANTIES_DB = DATA / "garanties.db"

MCP_SAV_PORT = int(os.getenv("MCP_SAV_PORT", "25000"))
MCP_SAV_URL = os.getenv("MCP_SAV_URL", f"http://localhost:{MCP_SAV_PORT}/mcp")
# Décrire chaque figure avec le modèle vision pendant l'indexation (meilleure recherche, quelques centimes)
USE_VISION_INGESTION = os.getenv("USE_VISION_INGESTION", "1") == "1"


sys.path.insert(0, str(ROOT))
from tp_llm import get_embeddings, get_llm  # noqa: E402,F401  (Gemini gratuit par défaut, voir tp_llm.py)


def image_en_data_url(path: Path) -> str:
    mime = "image/jpeg" if path.suffix.lower() in {".jpg", ".jpeg"} else "image/png"
    return f"data:{mime};base64,{base64.b64encode(path.read_bytes()).decode()}"


def chemin_photo(image_ref: str | None) -> Path | None:
    """Résout une référence de photo (ex: 'img_px200_01') vers data/photos/<ref>.png|jpg. None si absente."""
    if not image_ref:
        return None
    ref = image_ref.strip()
    if not re.fullmatch(r"[\w\-]+", ref):  # empêche les chemins du type ../../secret
        return None
    for ext in (".png", ".jpg", ".jpeg"):
        p = PHOTOS_DIR / f"{ref}{ext}"
        if p.exists():
            return p
    return None
