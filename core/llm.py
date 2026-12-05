"""Thin wrapper around the Anthropic SDK used by the trial matcher.

Without a key, `available()` is False and callers use their offline engine instead.
"""
from __future__ import annotations

import json
from typing import Iterator

from .config import env

MODEL = env("MEDLAB_MODEL", "claude-opus-5-5")
FALLBACK_BETA = "server-side-fallback-2026-07-01"


def available() -> bool:
    return bool(env("ANTHROPIC_API_KEY") or env("ANTHROPIC_AUTH_TOKEN"))


def _client():
    import anthropic

    # Pin the public endpoint so a stray ANTHROPIC_BASE_URL from another tool doesn't reroute calls.
    return anthropic.Anthropic(base_url=env("MEDLAB_ANTHROPIC_BASE_URL", "https://api.anthropic.com"), max_retries=3)


class Refused(RuntimeError):
    pass


def stream_text(system: str, prompt: str, effort: str = "medium", max_tokens: int = 4000) -> Iterator[str]:
    """Yield the reply as it streams. Server-side refusal fallback is on ("default" routing)."""
    client = _client()
    with client.beta.messages.stream(
        model=MODEL,
        max_tokens=max_tokens,
        betas=[FALLBACK_BETA],
        fallbacks="default",
        output_config={"effort": effort},
        system=system,
        messages=[{"role": "user", "content": prompt}],
    ) as stream:
        for text in stream.text_stream:
            yield text
        final = stream.get_final_message()
    if final.stop_reason == "refusal":
        raise Refused("The model declined this turn.")


def json_call(system: str, prompt: str, schema: dict, effort: str = "high", max_tokens: int = 8000) -> dict:
    """One structured-output call; returns the parsed JSON object."""
    client = _client()
    with client.beta.messages.stream(
        model=MODEL,
        max_tokens=max_tokens,
        betas=[FALLBACK_BETA],
        fallbacks="default",
        output_config={"effort": effort, "format": {"type": "json_schema", "schema": schema}},
        system=system,
        messages=[{"role": "user", "content": prompt}],
    ) as stream:
        final = stream.get_final_message()
    if final.stop_reason == "refusal":
        raise Refused("The model declined this request.")
    text = "".join(b.text for b in final.content if b.type == "text")
    return json.loads(text)
