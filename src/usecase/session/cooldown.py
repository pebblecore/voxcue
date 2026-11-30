# src/usecase/session/cooldown.py
from __future__ import annotations


class CooldownTracker:
    def __init__(self, window_seconds: float = 45.0) -> None:
        self._window = window_seconds
        self._last_seen: dict[str, float] = {}

    def is_blocked(self, canonical_key: str, now: float) -> bool:
        last = self._last_seen.get(canonical_key)
        if last is None:
            return False
        return (now - last) < self._window

    def record(self, canonical_key: str, now: float) -> None:
        self._last_seen[canonical_key] = now
