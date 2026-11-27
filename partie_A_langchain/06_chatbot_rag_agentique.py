# %% [markdown]
# # Partie A.6 — Chatbot basé sur un RAG agentique (LangChain)
# PDF -> chunks -> embeddings -> ChromaDB -> retriever exposé comme TOOL -> agent avec mémoire.
# L'agent décide lui-même quand chercher dans la base documentaire.
#
# Lancer :  uv run python partie_A_langchain/06_chatbot_rag_agentique.py
# (tapez "exit" pour quitter)

# %%
import sys
import warnings
from pathlib import Path

from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.messages import HumanMessage
from langchain.tools import tool
from langchain_chroma import Chroma
from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langgraph.checkpoint.memory import InMemorySaver

warnings.filterwarnings("ignore", category=DeprecationWarning)
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tp_llm import get_embeddings, get_llm  # noqa: E402
load_dotenv(ROOT / ".env", override=True)

PDF_DIR = ROOT / "data" / "pdfs"
CHROMA_DIR = ROOT / "data" / "chroma_partie_A"

# %% [markdown]
# ### 1) Chargement + découpage + indexation (une seule fois, la base est persistée)

# %%
embeddings = get_embeddings()
vectorstore = Chroma(collection_name="docs_partie_A", embedding_function=embeddings,
                     persist_directory=str(CHROMA_DIR))

if not vectorstore.get(limit=1)["ids"]:
    if not any(PDF_DIR.glob("*.pdf")):
        raise SystemExit("Aucun PDF dans data/pdfs -> lancez d'abord : uv run python data/generer_pdf_demo.py")
    docs = PyPDFDirectoryLoader(str(PDF_DIR)).load()
    splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=150)
    chunks = splitter.split_documents(docs)
    vectorstore.add_documents(chunks)
    print(f"Indexation : {len(docs)} pages -> {len(chunks)} chunks")
else:
    print("Base vectorielle déjà construite (supprimez data/chroma_partie_A pour réindexer)")

retriever = vectorstore.as_retriever(search_kwargs={"k": 4})

# %% [markdown]
# ### 2) Le retriever devient un tool de l'agent

# %%
@tool
def recherche_documents(query: str) -> str:
    """Recherche des passages dans la base documentaire (cours Agentic AI, LangChain, LangGraph, RAG, MCP).
    Args:
        query: la question ou les mots-clés à rechercher
    """
    print(f"  >> recherche_documents('{query}')")
    docs = retriever.invoke(query)
    return "\n\n".join(
        f"[Source : {Path(d.metadata.get('source', '?')).name}, page {d.metadata.get('page', 0) + 1}]\n{d.page_content}"
        for d in docs
    )


# %%
agent = create_agent(
    model=get_llm(),
    tools=[recherche_documents],
    system_prompt=(
        "Tu es un assistant pédagogique. Pour toute question technique, utilise le tool recherche_documents "
        "et base ta réponse uniquement sur les passages retrouvés, en citant la source (fichier, page). "
        "Si l'information n'est pas dans les documents, réponds : 'Je ne sais pas, cette information n'est pas "
        "dans la base documentaire.' Tu peux répondre normalement aux salutations. Réponds en français."
    ),
    checkpointer=InMemorySaver(),
)
config = {"configurable": {"thread_id": "chatbot-rag"}}


def demander(question: str) -> str:
    resp = agent.invoke({"messages": [HumanMessage(question)]}, config=config)
    return resp["messages"][-1].content


# %% [markdown]
# ### 3) Boucle de chat

# %%
if __name__ == "__main__":
    print("\nChatbot RAG agentique prêt. Exemples : 'C'est quoi le pattern ReAct ?', "
          "'Quels transports propose MCP ?'  (exit pour quitter)\n")
    while True:
        try:
            question = input("Vous : ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if question.lower() in {"exit", "quit", "q"}:
            break
        if question:
            print("Bot :", demander(question), "\n")
