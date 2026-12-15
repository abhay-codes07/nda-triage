"""One small LLM client: Gemini (free tier) or Ollama (local), with a disk cache
and a simple rate limit. The cache makes `make eval` repeatable at zero cost."""

import hashlib
import json
import time
from dataclasses import dataclass

import requests

from nda.config import CONFIG


@dataclass
class Reply:
    text: str
    tokens_in: int
    tokens_out: int
    seconds: float
    cached: bool = False


_last_call = 0.0


def _wait_for_slot() -> None:
    global _last_call
    gap = time.time() - _last_call
    if gap < CONFIG.llm_min_interval:
        time.sleep(CONFIG.llm_min_interval - gap)
    _last_call = time.time()


def _call_gemini(prompt: str) -> Reply:
    from google import genai
    from google.genai import types

    client = genai.Client(api_key=CONFIG.gemini_api_key)
    start = time.time()
    response = client.models.generate_content(
        model=CONFIG.llm_model,
        contents=prompt,
        config=types.GenerateContentConfig(temperature=0, response_mime_type="application/json"),
    )
    usage = response.usage_metadata
    return Reply(response.text, usage.prompt_token_count or 0, usage.candidates_token_count or 0, time.time() - start)


def _call_ollama(prompt: str) -> Reply:
    start = time.time()
    r = requests.post(
        "http://127.0.0.1:11434/api/generate",
        json={
            "model": CONFIG.llm_model,
            "prompt": prompt,
            "format": "json",
            "stream": False,
            "options": {"temperature": 0},
        },
        timeout=600,
    )
    r.raise_for_status()
    body = r.json()
    return Reply(body["response"], body.get("prompt_eval_count", 0), body.get("eval_count", 0), time.time() - start)


def ask_llm(prompt: str) -> Reply:
    key = hashlib.sha256(f"{CONFIG.llm_provider}|{CONFIG.llm_model}|{prompt}".encode()).hexdigest()
    path = CONFIG.cache_dir / "llm" / f"{key}.json"
    if path.exists():
        return Reply(**{**json.loads(path.read_text(encoding="utf-8")), "cached": True})

    call = _call_gemini if CONFIG.llm_provider == "gemini" else _call_ollama
    attempts = 12
    for attempt in range(attempts):
        _wait_for_slot()
        try:
            reply = call(prompt)
            break
        except Exception as error:  # rate limits, overload (503) and timeouts: wait and retry
            daily_quota_gone = "RESOURCE_EXHAUSTED" in str(error) and "per day" in str(error).lower()
            if attempt == attempts - 1 or daily_quota_gone:
                raise
            wait = min(15 * (attempt + 1), 90)
            print(f"  llm error ({str(error)[:80]}), retrying in {wait}s", flush=True)
            time.sleep(wait)

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({k: v for k, v in reply.__dict__.items() if k != "cached"}), encoding="utf-8")
    return reply
