# TP — Agentic AI : LangChain, LangGraph, MCP

Activité pratique n°5 — Service après-vente d'un distributeur (Pr. Youssfi).

| Partie | Contenu | Dossier |
|---|---|---|
| A | Agent LangChain : simple, mémoire, tools, tools prédéfinis (DuckDuckGo, Tavily, PythonREPL), middlewares (dynamic model, dynamic prompt, tool error handling, guardrails, Human-in-the-loop), chatbot RAG agentique | `partie_A_langchain/` |
| B | LangGraph : bases (state, nodes, edges, boucles, mémoire, streaming, interrupt), chatbot Agentic RAG, LangGraph Studio, interface Streamlit | `partie_B_langgraph/` |
| C | Serveur MCP (2 tools, streamable-http), MCP Inspector, agent LangChain/LangGraph client, agent n8n | `partie_C_mcp/` |
| D | Synthèse : orchestrateur LangGraph + agent documentaire (tool MCP distant `rag_multimodal`) + agent garantie (tool local `consulter_garantie`) | `partie_D_synthese/` |

---

## 1. Installation (une seule fois)

Prérequis : **Python 3.11+**, **[uv](https://docs.astral.sh/uv/)**, **Node.js** (pour MCP Inspector), une clé **Google Gemini gratuite** (https://aistudio.google.com/apikey, sans carte bancaire).

> 💸 Tout le TP est **gratuit** : Gemini (free tier), DuckDuckGo, ChromaDB local, n8n local, LangSmith gratuit. Pour utiliser OpenAI à la place : `LLM_PROVIDER=openai` dans `.env` (voir `tp_llm.py`).

```bash
uv sync                      # crée .venv et installe toutes les dépendances
cp .env.example .env         # Windows PowerShell : copy .env.example .env
```

Ouvrir `.env` et coller la clé Gemini dans `GOOGLE_API_KEY=...` (Tavily optionnel : sans clé, DuckDuckGo est utilisé).

Dans VS Code : `Ctrl+Shift+P` → *Python: Select Interpreter* → choisir `.venv`.
Les scripts contiennent des cellules `# %%` : on peut les exécuter cellule par cellule (*Run Cell*) comme un notebook.

> ⚠️ Le projet fixe `mcp<2` : `langchain-mcp-adapters` n'est pas encore compatible avec `mcp 2.x`.

---

## 2. Partie A — LangChain

```bash
uv run python data/generer_pdf_demo.py                 # PDF de démo pour le RAG (data/pdfs/)
uv run python partie_A_langchain/01_agent_simple.py
uv run python partie_A_langchain/02_agent_memoire.py
uv run python partie_A_langchain/03_agent_tools.py
uv run python partie_A_langchain/04_tools_predefinis.py
uv run python partie_A_langchain/05_middlewares.py
uv run python partie_A_langchain/06_chatbot_rag_agentique.py   # chat interactif, "exit" pour quitter
```

## 3. Partie B — LangGraph

```bash
uv run python partie_B_langgraph/01_bases_langgraph.py
uv run python partie_B_langgraph/agentic_rag/rag_graph.py           # test console du chatbot
uv run streamlit run partie_B_langgraph/agentic_rag/app_streamlit.py
uv run langgraph dev                                                # LangGraph Studio
```

**LangGraph Studio** : `langgraph dev` ouvre `https://smith.langchain.com/studio/?baseUrl=http://127.0.0.1:2024`
(compte LangSmith gratuit). Choisir le graphe `agentic_rag`, saisir un message dans *messages*, lancer.

## 4. Partie C — MCP

```bash
# Terminal 1 : serveur MCP (tools get_employee_infos + web_search) -> http://localhost:24000/mcp
uv run python partie_C_mcp/mcp_server.py

# Terminal 2 : tester avec MCP Inspector
npx @modelcontextprotocol/inspector
#   Transport Type = Streamable HTTP, URL = http://localhost:24000/mcp -> Connect -> Tools -> List Tools
#   (version ligne de commande :)
npx @modelcontextprotocol/inspector --cli http://localhost:24000/mcp --transport http --method tools/list

# Terminal 2 : agent LangChain client MCP (streamable-http)
uv run python partie_C_mcp/agent_mcp_client.py          # interactif   (--demo pour 2 questions auto)
uv run python partie_C_mcp/agent_mcp_langgraph.py       # variante LangGraph (StateGraph + ToolNode)
```

**Agent n8n** (`partie_C_mcp/n8n_agent_mcp_workflow.json`) :
1. Lancer n8n : `npx n8n` puis ouvrir http://localhost:5678 (créer le compte local, gratuit).
2. *Workflows → Import from File* → choisir le JSON.
3. Ouvrir le nœud **Google Gemini Chat Model** → *Create new credential* → coller la clé Gemini (gratuite).
4. Nœud **MCP Client** : URL `http://localhost:24000/mcp` (si n8n tourne dans Docker : `http://host.docker.internal:24000/mcp`). Transport = *HTTP Streamable*.
5. Cliquer **Open chat** → « Quel est le salaire de Mohamed ? ».

## 5. Partie D — Synthèse SAV

```mermaid
flowchart LR
    S([START]) -->|question + photo| O[Orchestrateur]
    O -->|documentation| D[agent_documentaire]
    O -->|garantie| G[agent_garantie]
    O -->|Finish| E([END])
    D <--> TD[outils_documentaire] -->|MCP streamable-http| M[Serveur MCP<br/>tool rag_multimodal]
    M --> R[Agent RAG] --> C[(ChromaDB<br/>texte + figures)]
    P[Manuels PDF] -->|texte| C
    P -->|images + légendes| C
    G <--> TG[outils_garantie<br/>consulter_garantie] --> DB[(Registre SQLite<br/>lecture seule)]
    D -->|rend la main| O
    G -->|rend la main| O
```

```bash
uv run python partie_D_synthese/generer_donnees.py      # manuels PDF, photo img_px200_01, registre garanties.db

# Terminal 1 : serveur MCP du SAV (indexe les manuels au 1er lancement) -> http://localhost:25000/mcp
uv run python partie_D_synthese/mcp_server_sav.py

# Terminal 2 :
uv run python partie_D_synthese/run_exemples.py          # exemples 1 et 2 de l'énoncé + vérification du routage
uv run streamlit run partie_D_synthese/app_sav_streamlit.py
uv run langgraph dev                                     # graphe "sav_orchestrateur" dans Studio
```

Dans Studio, pour l'exemple 1 : *messages* = la question, *image_ref* = `img_px200_01`.

| Exemple | Catégorie attendue | Agent |
|---|---|---|
| « Mon imprimante PX-200 affiche un voyant clignotant. Que signifie le pictogramme sur la photo jointe ? » + `img_px200_01` | documentation | agent_documentaire |
| « Est-ce que mon imprimante est encore sous garantie ? Son numéro de série est PX200-0042. » | garantie | agent_garantie |

**Fonctionnement du RAG multimodal** : PyMuPDF extrait le texte (chunks) **et** les images des manuels ; chaque figure
est enregistrée avec sa légende « Figure N » et une description générée par le modèle vision, puis indexée dans
ChromaDB (`type=texte` / `type=figure`). L'agent RAG reçoit la question **et la photo**, appelle
`rechercher_figures` puis `rechercher_passages`, et répond avec une section *Sources* (manuel, page, figure).

---

## Dépannage

| Problème | Solution |
|---|---|
| `ImportError: cannot import name 'RequestContext'` | `mcp 2.x` installé → `uv sync` (le projet fixe `mcp<2`) |
| `Impossible de joindre le serveur MCP` | lancer d'abord le serveur dans un autre terminal |
| `API key not valid` / `401` / `403` | vérifier `GOOGLE_API_KEY` dans `.env` (sans espaces ni guillemets) |
| `429` / `RESOURCE_EXHAUSTED` | limite gratuite par minute atteinte : attendre 1 minute et relancer (les scripts réessaient déjà automatiquement) |
| Modèle introuvable (`404 model not found`) | mettre un modèle gratuit actuel dans `.env`, ex. `GOOGLE_MODEL=gemini-3.6-flash` |
| Résultats RAG incohérents après modification des PDF | supprimer `data/chroma_*` ou `partie_D_synthese/data/chroma_db` (réindexation auto) |
| `Port already in use` | fermer l'ancien serveur (Ctrl+C) ou changer `MCP_PORT` / `MCP_SAV_PORT` dans `.env` |
| n8n ne joint pas le serveur | Docker → `host.docker.internal` au lieu de `localhost` |
