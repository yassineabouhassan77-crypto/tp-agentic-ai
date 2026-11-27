"""Interface web Streamlit pour le chatbot Agentic RAG (LangGraph).

    uv run streamlit run partie_B_langgraph/agentic_rag/app_streamlit.py
"""
import uuid

import streamlit as st
from langchain.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver

st.set_page_config(page_title="Chatbot Agentic RAG", page_icon="🤖", layout="wide")


@st.cache_resource(show_spinner="Chargement de la base vectorielle et du graphe...")
def charger():
    import rag_graph  # import ici pour profiter du cache Streamlit
    return rag_graph, rag_graph.build_graph(checkpointer=InMemorySaver())


rag_graph, graph = charger()

if "thread_id" not in st.session_state:
    st.session_state.thread_id = str(uuid.uuid4())
    st.session_state.historique = []  # [(role, contenu, sources)]

# ------------------------------ Barre latérale ------------------------------
with st.sidebar:
    st.header("📚 Base documentaire")
    pdfs = sorted(rag_graph.PDF_DIR.glob("*.pdf"))
    for p in pdfs:
        st.write(f"• {p.name}")
    uploads = st.file_uploader("Ajouter des PDF", type="pdf", accept_multiple_files=True)
    if uploads and st.button("Indexer les nouveaux PDF"):
        for f in uploads:
            (rag_graph.PDF_DIR / f.name).write_bytes(f.getbuffer())
        with st.spinner("Réindexation..."):
            n = rag_graph.indexer_documents(force=True)
        st.success(f"{n} chunks indexés")
    st.divider()
    afficher_etapes = st.toggle("Afficher les appels de tools", value=True)
    if st.button("🗑️ Nouvelle conversation"):
        st.session_state.thread_id = str(uuid.uuid4())
        st.session_state.historique = []
        st.rerun()
    st.caption(f"thread_id : {st.session_state.thread_id[:8]}")

# ------------------------------ Zone de chat ------------------------------
st.title("🤖 Chatbot Agentic RAG — LangGraph")
st.caption("L'agent décide quand interroger la base vectorielle (ChromaDB) et cite ses sources.")

for role, contenu, etapes in st.session_state.historique:
    with st.chat_message(role):
        st.markdown(contenu)
        if etapes and afficher_etapes:
            with st.expander(f"🔧 {len(etapes)} appel(s) de tool"):
                for e in etapes:
                    st.code(e)

question = st.chat_input("Posez votre question (ex : C'est quoi le pattern ReAct ?)")
if question:
    st.session_state.historique.append(("user", question, []))
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        etapes, reponse = [], ""
        config = {"configurable": {"thread_id": st.session_state.thread_id}}
        with st.status("L'agent réfléchit...", expanded=afficher_etapes) as status:
            for update in graph.stream({"messages": [HumanMessage(question)]}, config, stream_mode="updates"):
                for node, data in update.items():
                    msg = data["messages"][-1]
                    if isinstance(msg, AIMessage) and msg.tool_calls:
                        for tc in msg.tool_calls:
                            txt = f"{tc['name']}({tc['args']})"
                            etapes.append(txt)
                            st.write(f"🔎 {txt}")
                    elif isinstance(msg, ToolMessage):
                        st.write(f"📄 {len(str(msg.content))} caractères retrouvés")
                    elif isinstance(msg, AIMessage):
                        reponse = msg.text  # .text : texte seul (Gemini 3 renvoie une liste de blocs dans .content)
            status.update(label="Terminé", state="complete", expanded=False)
        st.markdown(reponse)
    st.session_state.historique.append(("assistant", reponse, etapes))
