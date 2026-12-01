_embedding_models = {}


def get_embedding_model(model_name="all-MiniLM-L6-v2"):
    """Lazily loads and caches SentenceTransformer models to avoid slow imports at startup."""
    if model_name not in _embedding_models:
        from sentence_transformers import SentenceTransformer

        _embedding_models[model_name] = SentenceTransformer(model_name)
    return _embedding_models[model_name]
