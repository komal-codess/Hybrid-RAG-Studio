import re
from src.llm_utils import generate_text, get_default_model, parse_json_response


def verify_citations(answer, sources, model=None):
    """
    answer: the generated answer text (from generate_answer())
    sources: the same chunks list passed into generate_answer() — indices
             must match the [n] numbering used in the answer.
    Returns: {"claims": [...], "all_supported": bool}
    Each claim: {"claim": str, "citations": [n,...], "verdict": "supported"|"partial"|"unsupported", "reason": str}
    """
    # deterministic extraction: split into sentences, pull citation numbers per sentence
    sentences = re.split(r'(?<=[.!?])\s+', answer.strip())
    claims = []
    for sent in sentences:
        nums = [int(n) for n in re.findall(r'[\[【](\d+)[\]】]', sent)]
        if nums:
            claims.append({"claim": sent.strip(), "citations": nums})

    if not claims:
        return {"claims": [], "all_supported": True}

    target_model = model or get_default_model(role="fast")
    blocks = []
    for i, c in enumerate(claims):
        src_texts = "\n".join(
            f"[{n}] {sources[n-1]['text'][:1500]}"
            for n in c["citations"] if 1 <= n <= len(sources)
        )
        blocks.append(f'Claim {i}: "{c["claim"]}"\nCited source(s):\n{src_texts}')

    prompt = f"""For each claim below, judge whether the cited source(s) actually support it.

Verdicts:
- "supported": the source directly states this
- "partial": the source implies this or supports part of it, but the claim adds an inference or connection the source doesn't state
- "unsupported": the source does not support this claim at all

{chr(10).join(blocks)}

Respond ONLY with valid JSON, no other text, in this exact format:
{{"verdicts": [{{"claim_index": 0, "verdict": "supported", "reason": "short reason"}}]}}
"""
    raw = generate_text(prompt, model=target_model, temperature=0)
    parsed = parse_json_response(raw)

    results = []
    for v in parsed.get("verdicts", []):
        idx = v.get("claim_index")
        if isinstance(idx, int) and 0 <= idx < len(claims):
            results.append({**claims[idx], "verdict": v["verdict"], "reason": v.get("reason", "")})

    all_supported = bool(results) and all(r["verdict"] == "supported" for r in results)
    return {"claims": results, "all_supported": all_supported}
