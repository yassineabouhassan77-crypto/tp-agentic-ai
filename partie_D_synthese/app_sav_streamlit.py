"""Interface web du SAV multi-agents (question + photo optionnelle).

1) uv run python partie_D_synthese/mcp_server_sav.py
2) uv run streamlit run partie_D_synthese/app_sav_streamlit.py
"""
import asyncio
import sys
import uuid
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))
from orchestrateur import traiter_demande  # noqa: E402
from rag_multimodal.config import PHOTOS_DIR  # noqa: E402

st.set_page_config(page_title="SAV multi-agents", page_icon="🛠️", layout="wide")
st.title("🛠️ Service après-vente — Orchestrateur LangGraph + MCP")
st.caption("L'orchestrateur classe la demande (documentation / garantie) et délègue à l'agent spécialisé.")

with st.sidebar:
    st.header("Exemples de l'énoncé")
    if st.button("Exemple 1 — Documentation"):
        st.session_state.q = ("Mon imprimante PX-200 affiche un voyant clignotant. "
                              "Que signifie le pictogramme sur la photo jointe ?")
        st.session_state.ref = "img_px200_01"
    if st.button("Exemple 2 — Garantie"):
        st.session_state.q = "Est-ce que mon imprimante est encore sous garantie ? Son numéro de série est PX200-0042."
        st.session_state.ref = ""

photos = [""] + sorted(p.stem for p in PHOTOS_DIR.glob("*") if p.suffix.lower() in {".png", ".jpg", ".jpeg"})
col1, col2 = st.columns([2, 1])
with col1:
    question = st.text_area("Votre demande", value=st.session_state.get("q", ""), height=110)
    upload = st.file_uploader("Photo de l'écran (optionnel)", type=["png", "jpg", "jpeg"])
    ref_defaut = st.session_state.get("ref", "")
    image_ref = st.selectbox("…ou photo déjà enregistrée", photos,
                             index=photos.index(ref_defaut) if ref_defaut in photos else 0)
with col2:
    if upload is not None:
        st.image(upload, caption="Photo envoyée")
    elif image_ref:
        st.image(str(next(PHOTOS_DIR.glob(f"{image_ref}.*"))), caption=image_ref)

if st.button("Envoyer", type="primary", disabled=not question.strip()):
    if upload is not None:  # la photo reçoit une référence, comme dans l'énoncé (img_...)
        image_ref = f"img_{uuid.uuid4().hex[:8]}"
        (PHOTOS_DIR / f"{image_ref}{Path(upload.name).suffix.lower()}").write_bytes(upload.getbuffer())
    with st.spinner("Traitement par les agents..."):
        res = asyncio.run(traiter_demande(question, image_ref or None))
    c1, c2, c3 = st.columns(3)
    c1.metric("Catégorie", res["categorie"] or "-")
    c2.metric("Agent", res["agent"] or "-")
    c3.metric("Photo", image_ref or "aucune")
    st.markdown("### Réponse")
    st.markdown(res["reponse"] or "_Pas de réponse_")
