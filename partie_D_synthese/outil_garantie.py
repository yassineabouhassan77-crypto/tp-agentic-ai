"""Tool LOCAL de l'agent garantie : consulter_garantie interroge le registre des garanties en LECTURE SEULE."""
import calendar
import re
import sqlite3
import sys
from datetime import date
from pathlib import Path

from langchain.tools import tool

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rag_multimodal.config import GARANTIES_DB  # noqa: E402


def _ajouter_mois(d: date, mois: int) -> date:
    annee, m = divmod(d.month - 1 + mois, 12)
    annee, m = d.year + annee, m + 1
    return date(annee, m, min(d.day, calendar.monthrange(annee, m)[1]))


def verifier_garantie(numero_serie: str, aujourd_hui: date | None = None) -> dict:
    """Logique métier (testable sans LLM)."""
    numero = numero_serie.strip().upper()
    if not re.fullmatch(r"[A-Z0-9]+-\d+", numero):
        return {"trouve": False, "erreur": f"Format de numéro de série invalide : '{numero_serie}' (ex : PX200-0042)"}
    if not GARANTIES_DB.exists():
        return {"trouve": False, "erreur": "Registre introuvable : lancez partie_D_synthese/generer_donnees.py"}
    # mode=ro : connexion en lecture seule, toute écriture lèverait une erreur
    with sqlite3.connect(f"{GARANTIES_DB.resolve().as_uri()}?mode=ro", uri=True) as con:
        con.row_factory = sqlite3.Row
        row = con.execute("SELECT * FROM garanties WHERE numero_serie = ?", (numero,)).fetchone()
    if row is None:
        return {"trouve": False, "numero_serie": numero, "erreur": "Numéro de série absent du registre"}
    aujourd_hui = aujourd_hui or date.today()
    achat = date.fromisoformat(row["date_achat"])
    fin = _ajouter_mois(achat, row["duree_mois"])
    sous_garantie = aujourd_hui <= fin
    return {
        "trouve": True,
        "numero_serie": numero,
        "modele": row["modele"],
        "date_achat": achat.isoformat(),
        "duree_mois": row["duree_mois"],
        "type_garantie": row["type_garantie"],
        "revendeur": row["revendeur"],
        "date_fin_garantie": fin.isoformat(),
        "statut": "SOUS GARANTIE" if sous_garantie else "GARANTIE EXPIRÉE",
        "jours_restants": max((fin - aujourd_hui).days, 0),
        "date_verification": aujourd_hui.isoformat(),
    }


@tool
def consulter_garantie(numero_serie: str) -> dict:
    """Consulte le registre des garanties (lecture seule) pour un numéro de série (ex : PX200-0042).
    Retourne le modèle, la date d'achat, la date de fin de garantie et le statut."""
    print(f"   [TOOL LOCAL] consulter_garantie({numero_serie!r})")
    return verifier_garantie(numero_serie)
