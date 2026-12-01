import json
import os
import random
import re
import time
from dotenv import load_dotenv

load_dotenv()

_gemini_client = None
_groq_client = None


def call_with_retry(fn, max_retries=3, base_delay=2):
    """Retries an LLM API call with exponential backoff + jitter on transient failure."""
    for attempt in range(max_retries):
        try:
            return fn()
        except (RuntimeError, ValueError):
            raise
        except Exception as e:
            is_last = attempt == max_retries - 1
            if is_last:
                raise
            delay = base_delay * (2 ** attempt) + random.uniform(0, 1)
            print(
                f"LLM call failed ({type(e).__name__}: {e}), retrying in {delay:.1f}s "
                f"(attempt {attempt + 1}/{max_retries})..."
            )
            time.sleep(delay)


def _valid_key(value):
    """Returns stripped API key if non-empty and not an example placeholder."""
    if not value:
        return None
    stripped = value.strip()
    if not stripped or stripped.startswith("your_"):
        return None
    return stripped


def get_provider():
    """Returns active LLM provider ('gemini' or 'groq') based on env configuration."""
    explicit = os.environ.get("LLM_PROVIDER", "").strip().lower()
    if explicit in {"gemini", "groq"}:
        return explicit
    if _valid_key(os.environ.get("GEMINI_API_KEY")) or _valid_key(os.environ.get("GOOGLE_API_KEY")):
        return "gemini"
    if _valid_key(os.environ.get("GROQ_API_KEY")):
        return "groq"
    return "gemini"


def is_llm_configured(provider=None):
    """Returns True if the selected provider has an API key configured."""
    active = provider or get_provider()
    if active == "gemini":
        return bool(_valid_key(os.environ.get("GEMINI_API_KEY")) or _valid_key(os.environ.get("GOOGLE_API_KEY")))
    if active == "groq":
        return bool(_valid_key(os.environ.get("GROQ_API_KEY")))
    return False


def get_default_model(role="primary", provider=None):
    """Returns the default model identifier for the given provider and role."""
    active = provider or get_provider()
    if active == "gemini":
        if role == "fast":
            return os.environ.get("GEMINI_FAST_MODEL", "gemini-3.5-flash-lite")
        return os.environ.get("GEMINI_MODEL", "gemini-4-hydrogen")
    if role == "fast":
        return os.environ.get("GROQ_FAST_MODEL", "openai/gpt-oss-20b")
    return os.environ.get("GROQ_MODEL", "openai/gpt-oss-120b")


def get_gemini_client():
    """Lazily initializes and returns the google-genai Client."""
    global _gemini_client
    if _gemini_client is not None:
        return _gemini_client

    api_key = _valid_key(os.environ.get("GEMINI_API_KEY")) or _valid_key(os.environ.get("GOOGLE_API_KEY"))
    if not api_key:
        raise RuntimeError(
            "GEMINI_API_KEY is not configured. Add GEMINI_API_KEY=your_key_here to a .env file in the project root."
        )

    from google import genai

    _gemini_client = genai.Client(api_key=api_key)
    return _gemini_client


def get_groq_client():
    """Lazily initializes and returns the Groq Client."""
    global _groq_client
    if _groq_client is not None:
        return _groq_client

    api_key = _valid_key(os.environ.get("GROQ_API_KEY"))
    if not api_key:
        raise RuntimeError(
            "GROQ_API_KEY is not configured. Add GROQ_API_KEY=your_key_here to .env or switch LLM_PROVIDER=gemini."
        )

    from groq import Groq

    _groq_client = Groq(api_key=api_key)
    return _groq_client


def generate_text(prompt, model=None, temperature=0.0, provider=None):
    """Generates text using the configured LLM provider (Gemini by default, or Groq)."""
    active = provider or get_provider()
    target_model = model or get_default_model(role="primary", provider=active)

    if active == "gemini":
        client = get_gemini_client()
        interaction = call_with_retry(
            lambda: client.interactions.create(
                model=target_model,
                input=prompt,
                generation_config={"temperature": temperature},
                store=False,
            )
        )
        return (interaction.output_text or "").strip()

    if active == "groq":
        client = get_groq_client()
        response = call_with_retry(
            lambda: client.chat.completions.create(
                model=target_model,
                messages=[{"role": "user", "content": prompt}],
                temperature=temperature,
            )
        )
        return (response.choices[0].message.content or "").strip()

    raise ValueError(f"Unsupported LLM provider: {active}")


def parse_json_response(raw_text):
    """Strips optional markdown code fences and parses a JSON response."""
    cleaned = raw_text.strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    return json.loads(cleaned.strip())
