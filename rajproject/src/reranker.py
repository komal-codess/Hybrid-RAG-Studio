from src.llm_utils import generate_text, get_default_model, parse_json_response

_cross_encoder_model = None


def get_cross_encoder():
    """Lazily loads and caches the CrossEncoder reranking model."""
    global _cross_encoder_model
    if _cross_encoder_model is None:
        from sentence_transformers import CrossEncoder

        _cross_encoder_model = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
    return _cross_encoder_model


def llm_rerank(query, candidates, top_k=5, model=None):
    """
    candidates: list of dicts with 'text' key (RRF fusion output, top ~20)
    Returns top_k candidates reranked by LLM relevance score.
    """
    if not candidates:
        return []

    target_model = model or get_default_model(role="primary")
    numbered = "\n\n".join(f"[{i}] {c['text'][:500]}" for i, c in enumerate(candidates))
    prompt = f"""Query: {query}
Below are {len(candidates)} candidate text chunks, numbered [0] to [{len(candidates)-1}].
Score each chunk's relevance to the query on a 0-10 scale (10 = directly answers query, 0 = irrelevant).
Chunks:
{numbered}
Respond ONLY with valid JSON, no other text, in this exact format:
{{"scores": [{{"index": 0, "score": 7}}, {{"index": 1, "score": 3}}]}}
"""
    raw = generate_text(prompt, model=target_model, temperature=0)
    parsed = parse_json_response(raw)
    scored = []
    for item in parsed.get("scores", []):
        idx = item.get("index")
        if isinstance(idx, int) and 0 <= idx < len(candidates):
            scored.append({**candidates[idx], "llm_score": item["score"]})
    scored.sort(key=lambda x: x["llm_score"], reverse=True)
    return scored[:top_k]


def cross_encoder_rerank(query, candidates, top_k=5):
    """
    candidates: list of dicts with 'text' key (RRF fusion output, top ~20)
    Returns top_k candidates reranked by cross-encoder relevance score.
    Uses ms-marco-MiniLM-L-6-v2, trained specifically on query-passage relevance
    (MS MARCO), unlike llm_rerank's general-purpose LLM judgment.
    """
    if not candidates:
        return []

    model = get_cross_encoder()
    pairs = [[query, c["text"]] for c in candidates]
    scores = model.predict(pairs)
    scored = [{**c, "cross_encoder_score": float(s)} for c, s in zip(candidates, scores)]
    scored.sort(key=lambda x: x["cross_encoder_score"], reverse=True)
    return scored[:top_k]
