"""Exécute les deux exemples de l'énoncé et vérifie la catégorie / l'agent choisis par l'orchestrateur.

1) Terminal 1 :  uv run python partie_D_synthese/mcp_server_sav.py
2) Terminal 2 :  uv run python partie_D_synthese/run_exemples.py
"""
import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from orchestrateur import graph, traiter_demande  # noqa: E402

EXEMPLES = [
    {
        "titre": "Exemple 1 — Assistance documentaire",
        "question": "Mon imprimante PX-200 affiche un voyant clignotant. Que signifie le pictogramme sur la photo jointe ?",
        "image_ref": "img_px200_01",
        "attendu": ("documentation", "agent_documentaire"),
    },
    {
        "titre": "Exemple 2 — Vérification de garantie",
        "question": "Est-ce que mon imprimante est encore sous garantie ? Son numéro de série est PX200-0042.",
        "image_ref": None,
        "attendu": ("garantie", "agent_garantie"),
    },
]


async def main():
    print(graph.get_graph().draw_mermaid())
    ok_total = True
    for ex in EXEMPLES:
        print("\n" + "=" * 90 + f"\n{ex['titre']}\n« {ex['question']} »"
              + (f"  [photo : {ex['image_ref']}]" if ex["image_ref"] else "") + "\n" + "=" * 90)
        res = await traiter_demande(ex["question"], ex["image_ref"])
        ok = (res["categorie"], res["agent"]) == ex["attendu"]
        ok_total &= ok
        print(f"\nCatégorie obtenue : {res['categorie']} · Agent : {res['agent']}   "
              f"(attendu : {ex['attendu'][0]} · {ex['attendu'][1]})  {'[OK]' if ok else '[KO]'}")
        print("\nRéponse finale :\n" + str(res["reponse"]))
    print("\n" + ("[OK] Les deux exemples sont routés correctement" if ok_total else "[KO] Routage incorrect"))


if __name__ == "__main__":
    asyncio.run(main())
