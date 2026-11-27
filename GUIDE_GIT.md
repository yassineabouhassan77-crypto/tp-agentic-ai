# Guide : lancer et pousser le TP étape par étape (VS Code + GitHub)

Principe : pour chaque étape → **tu lances le script, tu vérifies que ça marche, tu fais une capture si besoin,
puis tu commit + push**. Chaque push arrive donc au moment où l'étape a vraiment été testée.

Les commandes marchent dans le terminal de VS Code (PowerShell ou Git Bash).

---

## Étape 0 — Créer le dépôt

1. Sur GitHub : **New repository** → nom `tp-agentic-ai-langchain-langgraph-mcp` → *Public* → **sans** README → *Create*.
2. Décompresser le projet, l'ouvrir dans VS Code (`File > Open Folder`), puis dans le terminal :

```bash
uv sync
copy .env.example .env        # (Git Bash/Linux : cp .env.example .env)  -> coller GOOGLE_API_KEY (gratuite)
git init
git branch -M main
git remote add origin https://github.com/yassineabouhassan77-crypto/tp-agentic-ai-langchain-langgraph-mcp.git
git add .gitignore .env.example pyproject.toml uv.lock requirements.txt tp_llm.py
git commit -m "Initialisation du projet : dépendances et configuration"
git push -u origin main
```

> `.env` est dans `.gitignore` : ta clé API ne sera jamais poussée. Vérifie avec `git status` avant chaque commit.

Astuce : crée un dossier `captures/` et mets-y les screenshots de chaque étape (terminal, Inspector, Studio, n8n, Streamlit).
Ajoute-les dans le commit de l'étape correspondante (`git add captures/xxx.png`).

---

## Partie A — LangChain

| # | Lancer | Commit |
|---|---|---|
| A1 | `uv run python partie_A_langchain/01_agent_simple.py` | `git add partie_A_langchain/01_agent_simple.py` → `git commit -m "A1 : agent simple LangChain"` |
| A2 | `uv run python partie_A_langchain/02_agent_memoire.py` | `git add partie_A_langchain/02_agent_memoire.py` → `git commit -m "A2 : mémoire de l'agent (InMemorySaver + thread_id)"` |
| A3 | `uv run python partie_A_langchain/03_agent_tools.py` | `git add partie_A_langchain/03_agent_tools.py` → `git commit -m "A3 : tools personnalisés"` |
| A4 | `uv run python partie_A_langchain/04_tools_predefinis.py` | `git add partie_A_langchain/04_tools_predefinis.py` → `git commit -m "A4 : tools prédéfinis DuckDuckGo, Tavily, PythonREPL"` |
| A5 | `uv run python partie_A_langchain/05_middlewares.py` | `git add partie_A_langchain/05_middlewares.py` → `git commit -m "A5 : middlewares dynamic model/prompt, erreurs tools, guardrails, HITL"` |
| A6 | `uv run python data/generer_pdf_demo.py` puis `uv run python partie_A_langchain/06_chatbot_rag_agentique.py` | `git add data/generer_pdf_demo.py data/pdfs partie_A_langchain/06_chatbot_rag_agentique.py` → `git commit -m "A6 : chatbot RAG agentique"` |

Après chaque commit : `git push`

## Partie B — LangGraph

| # | Lancer | Commit |
|---|---|---|
| B1 | `uv run python partie_B_langgraph/01_bases_langgraph.py` | `git add partie_B_langgraph/01_bases_langgraph.py` → `git commit -m "B1 : bases LangGraph (state, nodes, edges, boucle, mémoire, interrupt)"` |
| B2 | `uv run python partie_B_langgraph/agentic_rag/rag_graph.py` puis `uv run langgraph dev` (tester dans Studio) | `git add partie_B_langgraph/agentic_rag/rag_graph.py langgraph.json` → `git commit -m "B2 : chatbot Agentic RAG LangGraph + LangGraph Studio"` |
| B3 | `uv run streamlit run partie_B_langgraph/agentic_rag/app_streamlit.py` | `git add partie_B_langgraph/agentic_rag/app_streamlit.py` → `git commit -m "B3 : interface Streamlit du chatbot"` |

> Si B1 a pu exporter les images des graphes (`partie_B_langgraph/graphes/*.png`), ajoute-les au commit B1.

## Partie C — MCP

| # | Lancer | Commit |
|---|---|---|
| C1 | Terminal 1 : `uv run python partie_C_mcp/mcp_server.py` — Terminal 2 : `npx @modelcontextprotocol/inspector` (Streamable HTTP, `http://localhost:24000/mcp`) | `git add partie_C_mcp/mcp_server.py` → `git commit -m "C1 : serveur MCP avec 2 tools (streamable-http) + test Inspector"` |
| C2 | (serveur toujours lancé) `uv run python partie_C_mcp/agent_mcp_client.py` puis `uv run python partie_C_mcp/agent_mcp_langgraph.py` | `git add partie_C_mcp/agent_mcp_client.py partie_C_mcp/agent_mcp_langgraph.py` → `git commit -m "C2 : agent LangChain/LangGraph client MCP"` |
| C3 | Importer le workflow dans n8n (voir README), tester le chat | `git add partie_C_mcp/n8n_agent_mcp_workflow.json` → `git commit -m "C3 : agent n8n connecté au serveur MCP"` |

## Partie D — Synthèse

| # | Lancer | Commit |
|---|---|---|
| D1 | `uv run python partie_D_synthese/generer_donnees.py` | `git add partie_D_synthese/generer_donnees.py partie_D_synthese/data` → `git commit -m "D1 : données SAV (manuels, photo, registre garanties)"` |
| D2 | `uv run python partie_D_synthese/rag_multimodal/agent_rag.py` puis `uv run python partie_D_synthese/mcp_server_sav.py` (+ test Inspector sur `http://localhost:25000/mcp`) | `git add partie_D_synthese/rag_multimodal partie_D_synthese/mcp_server_sav.py` → `git commit -m "D2 : RAG multimodal ChromaDB + serveur MCP rag_multimodal"` |
| D3 | (serveur D2 lancé) `uv run python partie_D_synthese/run_exemples.py` | `git add partie_D_synthese/outil_garantie.py partie_D_synthese/orchestrateur.py partie_D_synthese/run_exemples.py` → `git commit -m "D3 : orchestrateur LangGraph, agent documentaire et agent garantie"` |
| D4 | `uv run streamlit run partie_D_synthese/app_sav_streamlit.py` et `uv run langgraph dev` (graphe `sav_orchestrateur`) | `git add partie_D_synthese/app_sav_streamlit.py README.md GUIDE_GIT.md` → `git commit -m "D4 : interface Streamlit SAV + documentation"` |

Après chaque commit : `git push`

---

## Vérifications avant de rendre le lien dans Classroom

```bash
git status          # doit être "nothing to commit, working tree clean"
git log --oneline   # ~17 commits, un par étape
```

Vérifie sur GitHub que **`.env` n'apparaît pas** et que les dossiers `chroma_*` ne sont pas poussés (ils sont ignorés).
