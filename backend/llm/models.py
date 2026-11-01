"""
Point d'entrée unique vers les modèles : choisit Bedrock ou les API directes selon
MODEL_PROVIDER. Le reste du code n'importe que ce module.
"""
from langchain_core.embeddings import Embeddings

from ..config.settings import settings


def _provider():
    if settings.MODEL_PROVIDER == "direct":
        from . import direct
        return direct
    from . import bedrock
    return bedrock


def small_llm(max_tokens: int, temperature: float = 0.0):
    return _provider().chat_model(settings.MODEL_SMALL_ID, max_tokens, temperature)


def large_llm(max_tokens: int, temperature: float = 0.0):
    return _provider().chat_model(settings.MODEL_ID, max_tokens, temperature)


def reasoning_llm():
    return _provider().reasoning_llm()


def judge_llm(max_tokens: int):
    """Juge d'évaluation : par l'API Mistral, quel que soit MODEL_PROVIDER."""
    from .direct import mistral_chat_model
    return mistral_chat_model(settings.EVAL_JUDGE_MODEL_ID, max_tokens)


def get_embeddings() -> Embeddings:
    return _provider().embeddings()


def reranker():
    """Client de rerank : `.rerank(model, query, documents, top_n)`, réponse au format Cohere."""
    return _provider().reranker()
