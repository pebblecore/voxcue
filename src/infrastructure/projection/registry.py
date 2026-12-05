# src/infrastructure/projection/registry.py
from __future__ import annotations

import logging
from collections.abc import Callable, Mapping
from typing import Any

from src.config import validate_non_placeholder_host
from src.domain.bible.models import BibleReference
from src.infrastructure.projection.holyrics_adapter import HolyricsAdapter
from src.usecase.ports.projection import ProjectionAuthError, ProjectionError, ProjectionPort

logger = logging.getLogger(__name__)

PLACEHOLDER_TOKENS = frozenset({"", "PREENCHER_TOKEN_LOCAL", "CHANGEME", "SEU_TOKEN_AQUI"})

ProjectionAdapterFactory = Callable[[Mapping[str, Any]], ProjectionPort]


class ProjectionRegistryError(ProjectionError):
    """Erro de configuracao ou resolucao de adapter no ProjectionAdapterRegistry."""


class UnknownProjectionAdapterError(ProjectionRegistryError):
    """Adapter solicitado na configuracao nao consta no registro."""


class NullProjectionAdapter(ProjectionPort):
    """Adapter local sem efeito externo para ensaio de operacao (dry-run)."""

    def __init__(self) -> None:
        self.last_reference: BibleReference | None = None
        self.slide_offset: int = 0

    async def show_verses(self, ref: BibleReference) -> None:
        self.last_reference = ref
        self.slide_offset = 0
        logger.info("[NullProjection] show_verses: %s", ref.format_display())

    async def next_slide(self) -> None:
        self.slide_offset += 1
        logger.info("[NullProjection] next_slide (offset=%d)", self.slide_offset)

    async def previous_slide(self) -> None:
        self.slide_offset = max(0, self.slide_offset - 1)
        logger.info("[NullProjection] previous_slide (offset=%d)", self.slide_offset)

    async def clear_screen(self) -> None:
        self.last_reference = None
        self.slide_offset = 0
        logger.info("[NullProjection] clear_screen")

    async def health_check(self) -> bool:
        return True


class UnconfiguredProjectionAdapter(ProjectionPort):
    """Adapter de espera usado no modo desktop plug-and-play antes do token ser informado."""

    _MSG = (
        "Token do Holyrics ainda nao configurado. Clique em 'Configurar' no topo do painel "
        "e cole o token gerado na API Server do Holyrics."
    )

    async def show_verses(self, ref: BibleReference) -> None:
        del ref
        raise ProjectionAuthError(self._MSG)

    async def next_slide(self) -> None:
        raise ProjectionAuthError(self._MSG)

    async def previous_slide(self) -> None:
        raise ProjectionAuthError(self._MSG)

    async def clear_screen(self) -> None:
        raise ProjectionAuthError(self._MSG)

    async def health_check(self) -> bool:
        return False


def build_holyrics_adapter(raw_cfg: Mapping[str, Any]) -> HolyricsAdapter:
    """Valida parametros obrigatorios (fail-closed) e instancia o HolyricsAdapter."""
    raw_host = str(raw_cfg.get("host", "127.0.0.1"))
    try:
        host = validate_non_placeholder_host(raw_host, "projection.holyrics.host")
    except ValueError as exc:
        raise ProjectionRegistryError(str(exc)) from exc

    raw_port = raw_cfg.get("port", 8091)
    try:
        port = int(raw_port)
    except (TypeError, ValueError) as exc:
        raise ProjectionRegistryError(f"projection.holyrics.port invalida: {raw_port!r}.") from exc
    if port < 1 or port > 65535:
        raise ProjectionRegistryError(
            f"projection.holyrics.port fora do intervalo TCP (1..65535): {port}."
        )

    token = str(raw_cfg.get("token", "")).strip()
    if token.upper() in PLACEHOLDER_TOKENS:
        raise ProjectionRegistryError(
            "projection.holyrics.token nao configurado. Preencha o token gerado na API Server "
            "do Holyrics em config.yaml."
        )

    raw_timeout = raw_cfg.get("timeout_seconds", 2.0)
    try:
        timeout_seconds = float(raw_timeout)
    except (TypeError, ValueError) as exc:
        raise ProjectionRegistryError(
            f"projection.holyrics.timeout_seconds invalido: {raw_timeout!r}."
        ) from exc
    if timeout_seconds <= 0.0:
        raise ProjectionRegistryError("projection.holyrics.timeout_seconds deve ser positivo.")

    raw_max_verses = raw_cfg.get("max_verses_per_request", 100)
    try:
        max_verses = int(raw_max_verses)
    except (TypeError, ValueError) as exc:
        raise ProjectionRegistryError(
            f"projection.holyrics.max_verses_per_request invalido: {raw_max_verses!r}."
        ) from exc
    if max_verses < 1 or max_verses > 100:
        raise ProjectionRegistryError(
            "projection.holyrics.max_verses_per_request deve estar entre 1 e 100."
        )

    raw_version = raw_cfg.get("bible_version")
    bible_version = str(raw_version).strip() or None if raw_version is not None else None

    return HolyricsAdapter(
        host=host,
        port=port,
        token=token,
        timeout_seconds=timeout_seconds,
        max_verses_per_request=max_verses,
        bible_version=bible_version,
    )


def build_null_adapter(_raw_cfg: Mapping[str, Any]) -> NullProjectionAdapter:
    return NullProjectionAdapter()


class ProjectionAdapterRegistry:
    """Registro desacoplado de fabricas ProjectionPort (Holyrics v1 + futuros adapters).

    Para plugar OBS, FreeShow ou tela WebSocket propria sem alterar use cases:
        registry.register("freeshow", build_freeshow_adapter)
    """

    def __init__(self) -> None:
        self._factories: dict[str, ProjectionAdapterFactory] = {}

    @property
    def available_adapters(self) -> tuple[str, ...]:
        return tuple(sorted(self._factories.keys()))

    def is_registered(self, name: str) -> bool:
        return self._normalize_key(name) in self._factories

    def register(
        self,
        name: str,
        factory: ProjectionAdapterFactory,
        *,
        overwrite: bool = False,
    ) -> None:
        key = self._normalize_key(name)
        if not key:
            raise ValueError("Nome do adapter de projecao nao pode ser vazio.")
        if key in self._factories and not overwrite:
            raise ValueError(
                f"Adapter '{key}' ja esta registrado. Passe overwrite=True para substituir."
            )
        self._factories[key] = factory

    def unregister(self, name: str) -> None:
        key = self._normalize_key(name)
        self._factories.pop(key, None)

    def create(
        self,
        name: str,
        adapter_config: Mapping[str, Any] | None = None,
    ) -> ProjectionPort:
        key = self._normalize_key(name)
        factory = self._factories.get(key)
        if factory is None:
            known = ", ".join(self.available_adapters) or "nenhum"
            raise UnknownProjectionAdapterError(
                f"Adapter de projecao '{name}' desconhecido. Disponiveis: [{known}]."
            )
        return factory(adapter_config or {})

    def create_from_projection_section(
        self,
        projection_section: Mapping[str, Any],
        *,
        allow_unconfigured_holyrics: bool = False,
    ) -> tuple[str, ProjectionPort]:
        """Resolve active_adapter e seu sub-bloco correspondente a partir de config.yaml."""
        raw_active = projection_section.get("active_adapter", "holyrics")
        active_key = self._normalize_key(str(raw_active))
        if not active_key:
            raise ProjectionRegistryError("projection.active_adapter nao pode ser vazio.")

        sub_cfg = projection_section.get(active_key, {})
        if sub_cfg is None:
            sub_cfg = {}
        if not isinstance(sub_cfg, Mapping):
            raise ProjectionRegistryError(
                f"Secao de configuracao 'projection.{active_key}' deve ser um mapeamento YAML."
            )

        if allow_unconfigured_holyrics and active_key == "holyrics":
            token = str(sub_cfg.get("token", "")).strip()
            if token.upper() in PLACEHOLDER_TOKENS:
                return active_key, UnconfiguredProjectionAdapter()

        adapter = self.create(active_key, sub_cfg)
        return active_key, adapter

    @staticmethod
    def _normalize_key(name: str) -> str:
        return name.strip().lower()


def create_default_projection_registry() -> ProjectionAdapterRegistry:
    """Cria o registro padrao com Holyrics v1 e NullProjectionAdapter para dry-run."""
    registry = ProjectionAdapterRegistry()
    registry.register("holyrics", build_holyrics_adapter)
    registry.register("null", build_null_adapter)
    return registry
