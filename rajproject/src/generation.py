from src.llm_utils import generate_text, get_default_model


def generate_answer(query, chunks, model=None):
    """
    chunks: top-k reranked chunks (list of dicts with 'text' key)
    Returns dict: {"answer": str, "sources": chunks} — sources kept alongside
    so the numbered [n] citations in the answer can be traced back to the
    actual chunk text/metadata for verification later.
    """
    target_model = model or get_default_model(role="primary")
    numbered = "\n\n".join(f"[{i+1}] {c['text'][:1500]}" for i, c in enumerate(chunks))

    prompt = f"""Answer the question using ONLY the numbered sources below.

Citation rules (follow strictly):
- Write your answer as plain prose sentences, not a numbered or bulleted list. Even if the source content is organized as a list, express it in flowing sentences.
- Cite a source with [n] immediately after the specific claim it supports — not at the end of a sentence that combines multiple ideas.
- Each [n] must point to a source that directly and specifically supports the claim right before it. Do not cite a source just because it's topically related.
- Never cite more than 2 sources for a single claim. If you find yourself citing 3+ sources together, that means the claim is too vague — break it into specific claims instead, or drop it.
- Do not write a closing/summary sentence that cites all sources together. If you have nothing more to add, stop instead.
- If the sources do not contain enough information to answer the question, say so clearly and stop. Do not pad the answer with a generic disclaimer citing everything.

Question: {query}

Sources:
{numbered}

Answer:"""

    answer = generate_text(prompt, model=target_model, temperature=0)
    return {
        "answer": answer,
        "sources": chunks,
    }
