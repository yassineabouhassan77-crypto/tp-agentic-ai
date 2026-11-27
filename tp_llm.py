"""Choix du fournisseur de modèles pour tout le TP (un seul endroit à modifier).

Par défaut : Google Gemini (GRATUIT, clé sur https://aistudio.google.com/apikey).
Pour utiliser OpenAI à la place : LLM_PROVIDER=openai dans .env.
"""
import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parent / ".env", override=True)

PROVIDER = os.getenv("LLM_PROVIDER", "google").lower()


def get_llm(kind: str = "default", temperature: float = 0):
    """Modèle de chat (supporte tools + images). kind = "default" | "lite" | "advanced"."""
    if PROVIDER == "openai":
        from langchain_openai import ChatOpenAI

        noms = {"default": os.getenv("OPENAI_MODEL", "gpt-4o-mini"), "lite": "gpt-4o-mini",
                "advanced": os.getenv("OPENAI_MODEL_ADVANCED", "gpt-4o")}
        return ChatOpenAI(model=noms[kind], temperature=temperature)

    from langchain_google_genai import ChatGoogleGenerativeAI

    noms = {"default": os.getenv("GOOGLE_MODEL", "gemini-2.5-flash"),
            "lite": os.getenv("GOOGLE_MODEL_LITE", "gemini-2.5-flash-lite"),
            "advanced": os.getenv("GOOGLE_MODEL_ADVANCED", "gemini-2.5-flash")}
    # max_retries : réessaie automatiquement si la limite gratuite (requêtes/minute) est atteinte
    return ChatGoogleGenerativeAI(model=noms[kind], temperature=temperature, max_retries=6)


def get_embeddings():
    """Modèle d'embeddings pour les bases vectorielles (RAG)."""
    if PROVIDER == "openai":
        from langchain_openai import OpenAIEmbeddings

        return OpenAIEmbeddings(model=os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small"))

    from langchain_google_genai import GoogleGenerativeAIEmbeddings

    return GoogleGenerativeAIEmbeddings(model=os.getenv("GOOGLE_EMBEDDING_MODEL", "models/gemini-embedding-001"))


def nom_modele(llm) -> str:
    return getattr(llm, "model_name", None) or getattr(llm, "model", "?")
