# src/usecase/session/cooldown.py
from __future__ import annotations


class CooldownTracker:
    """Rastreia cooldown por chave canonica com suporte a liberacao por item descartado."""

    def __init__(self, window_seconds: float = 45.0) -> None:
        self._window = window_seconds
        self._last_seen: dict[str, tuple[float, str | None]] = {}

    def is_blocked(self, canonical_key: str, now: float) -> bool:
        entry = self._last_seen.get(canonical_key)
        if entry is None:
            return False
        last_ts, _owner = entry
        return (now - last_ts) < self._window

    def record(self, canonical_key: str, now: float, owner_id: str | None = None) -> None:
        self._last_seen[canonical_key] = (now, owner_id)

    def release(self, canonical_key: str, *, owner_id: str | None = None) -> bool:
        entry = self._last_seen.get(canonical_key)
        if entry is None:
            return False
        _last_ts, stored_owner = entry
        if owner_id is not None and stored_owner != owner_id:
            return False
        del self._last_seen[canonical_key]
        return True

    def release_owner(self, owner_id: str) -> int:
        keys = [k for k, (_ts, stored_owner) in self._last_seen.items() if stored_owner == owner_id]
        for key in keys:
            del self._last_seen[key]
        return len(keys)
