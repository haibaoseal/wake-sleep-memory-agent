"""First-token measurements for local generation and streamed chat responses."""

from __future__ import annotations

import time
from typing import Any


class FirstGeneratedToken:
    """Transformers sends the prompt first, followed by generated tokens on CPU."""

    def __init__(self, started: float) -> None:
        self.started = started
        self.seen_prompt = False
        self.first_token_ms: float | None = None

    def put(self, tokens: Any) -> None:
        if not self.seen_prompt:
            self.seen_prompt = True
        elif self.first_token_ms is None:
            self.first_token_ms = (time.perf_counter() - self.started) * 1000

    def end(self) -> None:
        pass

    def elapsed_ms(self) -> float:
        if self.first_token_ms is None:
            raise ValueError("Generation ended before emitting a token")
        return self.first_token_ms


def stream_completion(
    client: Any, model: str, prompt: str, max_tokens: int, temperature: float
) -> tuple[str, float]:
    started = time.perf_counter()
    parts: list[str] = []
    first_text_ms = None
    with client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        max_tokens=max_tokens,
        temperature=temperature,
        stream=True,
    ) as stream:
        for chunk in stream:
            content = chunk.choices[0].delta.content if chunk.choices else None
            if content:
                if first_text_ms is None:
                    first_text_ms = (time.perf_counter() - started) * 1000
                parts.append(content)
    if first_text_ms is None:
        raise ValueError("Completion ended before returning text")
    return "".join(parts).strip(), first_text_ms
