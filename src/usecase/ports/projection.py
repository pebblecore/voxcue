# src/usecase/ports/projection.py
from __future__ import annotations

from typing import Protocol

from src.domain.bible.models import BibleReference


class ProjectionError(Exception):
    """Erro base tipado da camada de projecao."""


class ProjectionOfflineError(ProjectionError):
    """Software de projecao inacessivel."""


class ProjectionTimeoutError(ProjectionError):
    """Timeout ao aguardar resposta do software de projecao."""


class ProjectionAuthError(ProjectionError):
    """Token invalido ou permissao negada na API do projetor."""


class VerseLimitExceededError(ProjectionError):
    """Quantidade de versiculos acima do teto suportado pelo adapter."""


class ProjectionPort(Protocol):
    async def show_verses(self, ref: BibleReference) -> None: ...
    async def next_slide(self) -> None: ...
    async def previous_slide(self) -> None: ...
    async def clear_screen(self) -> None: ...
    async def health_check(self) -> bool: ...
