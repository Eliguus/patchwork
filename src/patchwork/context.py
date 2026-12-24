"""Factor D: shorten old tool output as the context fills."""

from __future__ import annotations

from typing import Any

START_AT = 0.6  # share of the usable context at which shortening begins
KEEP_RECENT = 4  # newest tool outputs that are never touched
KEEP_CHARS = 200
MARK = "[old output shortened]"


def shorten_oldest(messages: list[dict[str, Any]]) -> bool:
    """Shorten the oldest long tool output in place. False when nothing is left to shorten."""
    tool = [m for m in messages if m["role"] == "tool"]
    for m in tool[:-KEEP_RECENT]:
        if len(m["content"]) > KEEP_CHARS + len(MARK) + 1:
            m["content"] = f"{m['content'][:KEEP_CHARS]}\n{MARK}"
            return True
    return False


def fit(messages: list[dict[str, Any]], count, usable: int) -> int:
    """Shorten old outputs until the prompt is under half of ``usable`` tokens.

    Works in one batch when the threshold is crossed, because every change to old messages
    makes the model server process the prompt again. ``count`` returns the prompt's tokens.
    """
    tokens = count()
    if tokens <= START_AT * usable:
        return tokens
    while tokens > 0.5 * usable and shorten_oldest(messages):
        tokens = count()
    return tokens
