import os
import json
import random
import requests
import time
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from typing import Optional


def _rate_limit_code(response: requests.Response) -> str:
    try:
        body = response.json()
    except ValueError:
        return ""
    error = body.get("error", {}) if isinstance(body, dict) else {}
    if not isinstance(error, dict):
        return ""
    return str(error.get("code") or error.get("type") or "").strip().lower()


def _retry_after_seconds(response: requests.Response):
    retry_after = response.headers.get("Retry-After")
    if not retry_after:
        return None
    try:
        return max(0.0, float(retry_after))
    except ValueError:
        try:
            retry_at = parsedate_to_datetime(retry_after)
        except (TypeError, ValueError, OverflowError):
            return None
        if retry_at.tzinfo is None:
            retry_at = retry_at.replace(tzinfo=timezone.utc)
        return max(0.0, (retry_at - datetime.now(timezone.utc)).total_seconds())


def _raise_for_ollama_status(response: requests.Response, model: str) -> None:
    if response.ok:
        return

    try:
        body = response.json()
    except ValueError:
        body = {}
    detail = body.get("error") if isinstance(body, dict) else None
    if detail:
        raise RuntimeError(
            f"Ollama model '{model}' returned HTTP {response.status_code}: {str(detail)[:1000]}"
        )
    response.raise_for_status()


def _post_with_rate_limit_retries(
    url: str,
    *,
    provider: str,
    headers: dict,
    payload: dict,
    timeout: int,
) -> requests.Response:
    max_attempts = 4
    quota_errors = {
        "insufficient_quota",
        "billing_hard_limit_reached",
        "billing_not_active",
        "usage_limit_reached",
    }

    for attempt in range(max_attempts):
        response = requests.post(url, headers=headers, json=payload, timeout=timeout)
        if response.status_code != 429:
            response.raise_for_status()
            return response

        code = _rate_limit_code(response)
        if code in quota_errors:
            raise RuntimeError(
                f"{provider} reports that this API account has no available quota or reached a billing "
                "limit. Check the API project's billing and usage limits; retrying will not resolve this."
            )
        if attempt == max_attempts - 1:
            raise RuntimeError(
                f"{provider} rate limit persisted after {max_attempts} attempts. Wait and try again, "
                "or keep concurrent LLM requests set to 1."
            )

        delay = _retry_after_seconds(response)
        if delay is None:
            delay = min(2**attempt + random.uniform(0, 0.25), 8)
        if delay > 30:
            raise RuntimeError(
                f"{provider} asked the app to wait {delay:.0f} seconds before retrying. "
                "Wait and try again, or check your API rate limits."
            )
        time.sleep(delay)

    raise RuntimeError(f"{provider} request failed after retrying rate limits.")


def generate_text(
    prompt: str,
    system_prompt: str = "You are a helpful assistant.",
    temperature: float = 0.2,
    provider_override: Optional[str] = None,
) -> str:
    provider = (provider_override or os.getenv("LLM_PROVIDER", "ollama")).strip().lower()

    if provider == "openai":
        api_key = os.getenv("OPENAI_API_KEY", "").strip()
        model = os.getenv("OPENAI_MODEL", "gpt-4o-mini").strip()
        if not api_key:
            raise ValueError("OPENAI_API_KEY is missing in .env")
        resp = _post_with_rate_limit_retries(
            "https://api.openai.com/v1/chat/completions",
            provider="OpenAI",
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
            payload={
                "model": model,
                "temperature": temperature,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": prompt},
                ],
            },
            timeout=120,
        )
        return resp.json()["choices"][0]["message"]["content"].strip()

    if provider == "groq":
        api_key = os.getenv("GROQ_API_KEY", "").strip()
        model = os.getenv("GROQ_MODEL", "openai/gpt-oss-20b").strip()
        if not api_key:
            raise ValueError("GROQ_API_KEY is missing in .env")
        resp = _post_with_rate_limit_retries(
            "https://api.groq.com/openai/v1/chat/completions",
            provider="Groq",
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
            payload={
                "model": model,
                "temperature": temperature,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": prompt},
                ],
            },
            timeout=120,
        )
        return resp.json()["choices"][0]["message"]["content"].strip()

    # Default: Ollama local server
    base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/")
    model = os.getenv("OLLAMA_MODEL", "qwen3.5:4b").strip()
    timeout = 180
    try:
        resp = requests.post(
            f"{base_url}/api/chat",
            json={
                "model": model,
                "stream": False,
                "think": False,
                "options": {"temperature": temperature, "num_predict": 512},
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": prompt},
                ],
            },
            timeout=timeout,
        )
    except requests.exceptions.ReadTimeout as exc:
        raise TimeoutError(
            f"Ollama model '{model}' did not finish within {timeout} seconds. "
            "Try processing fewer chunks or use a faster local model."
        ) from exc
    _raise_for_ollama_status(resp, model)
    data = resp.json()
    return data.get("message", {}).get("content", "").strip()


def try_parse_json_array(raw: str):
    cleaned = raw.strip()
    if cleaned.startswith("```"):
        lines = cleaned.splitlines()
        cleaned = "\n".join(line for line in lines if not line.strip().startswith("```")).strip()
    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, list):
            return parsed
    except json.JSONDecodeError:
        pass
    start = cleaned.find("[")
    end = cleaned.rfind("]")
    if start != -1 and end != -1 and end > start:
        try:
            parsed = json.loads(cleaned[start : end + 1])
            if isinstance(parsed, list):
                return parsed
        except json.JSONDecodeError:
            pass
    return []
