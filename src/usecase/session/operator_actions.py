# src/usecase/session/operator_actions.py
from __future__ import annotations

from dataclasses import dataclass

from src.domain.bible.catalog import BibleCatalog
from src.domain.bible.models import BibleReference
from src.usecase.ports.projection import ProjectionPort
from src.usecase.session.queue_manager import (
    ItemNotPendingError,
    ProjectionState,
    QueueItem,
    SessionOrchestrator,
)


class OperatorItemNotFoundError(LookupError):
    """Item solicitado pelo operador nao existe ou nao esta mais pendente."""


class OperatorInvalidAdjustmentError(ValueError):
    """Ajuste de capitulo ou intervalo viola os limites canonicos do catalogo."""


@dataclass(frozen=True, slots=True)
class ProjectionStageSnapshot:
    state: ProjectionState
    active_reference: BibleReference | None


class OperatorActionsUseCase:
    """Casos de uso explicitos acionados pelo operador humano ao vivo."""

    def __init__(
        self,
        catalog: BibleCatalog,
        orchestrator: SessionOrchestrator,
        projection: ProjectionPort,
    ) -> None:
        self._catalog = catalog
        self._orchestrator = orchestrator
        self._projection = projection

    def stage_snapshot(self) -> ProjectionStageSnapshot:
        return ProjectionStageSnapshot(
            state=self._orchestrator.state,
            active_reference=self._orchestrator.active_reference,
        )

    def adjust_interval(
        self,
        item_id: str,
        chapter: int,
        verse_start: int,
        verse_end: int,
    ) -> QueueItem:
        try:
            return self._orchestrator.adjust_interval(
                item_id=item_id,
                chapter=chapter,
                verse_start=verse_start,
                verse_end=verse_end,
            )
        except (KeyError, ItemNotPendingError) as exc:
            raise OperatorItemNotFoundError(
                f"Sugestao '{item_id}' nao encontrada ou nao esta pendente na sessao."
            ) from exc
        except ValueError as exc:
            raise OperatorInvalidAdjustmentError(str(exc)) from exc

    def step_interval(
        self,
        item_id: str,
        *,
        start_delta: int = 0,
        end_delta: int = 0,
    ) -> QueueItem:
        """Aplica incremento/decremento (-1/+1) respeitando os limites do capitulo."""
        target = next(
            (it for it in self._orchestrator.pending_items if it.item_id == item_id),
            None,
        )
        if target is None:
            raise OperatorItemNotFoundError(f"Sugestao '{item_id}' nao esta pendente na fila.")
        if target.reference is None:
            raise OperatorInvalidAdjustmentError(
                "Comandos de navegacao nao possuem intervalo de versiculos."
            )

        ref = target.reference
        book = self._catalog.get_book(ref.book_id)
        if book is None:
            raise OperatorInvalidAdjustmentError(f"Livro invalido: {ref.book_id}")

        max_verse = book.chapter_verses[ref.chapter - 1]
        new_start = max(1, min(max_verse, ref.verse_start + start_delta))
        new_end = max(1, min(max_verse, ref.verse_end + end_delta))

        if start_delta != 0 and new_start > new_end:
            new_end = new_start
        elif end_delta != 0 and new_end < new_start:
            new_start = new_end

        return self.adjust_interval(
            item_id=item_id,
            chapter=ref.chapter,
            verse_start=new_start,
            verse_end=new_end,
        )

    async def confirm_pending_item(self, item_id: str) -> QueueItem:
        pending_ids = {it.item_id for it in self._orchestrator.pending_items}
        if item_id not in pending_ids:
            raise OperatorItemNotFoundError(f"Sugestao '{item_id}' nao esta mais pendente na fila.")
        try:
            return await self._orchestrator.confirm_item(item_id)
        except (KeyError, ItemNotPendingError) as exc:
            raise OperatorItemNotFoundError(f"Sugestao '{item_id}' nao encontrada.") from exc

    def discard_pending_item(self, item_id: str) -> QueueItem:
        try:
            return self._orchestrator.discard_item(item_id)
        except (KeyError, ItemNotPendingError) as exc:
            raise OperatorItemNotFoundError(f"Sugestao '{item_id}' nao encontrada.") from exc

    async def manual_next_slide(self) -> ProjectionStageSnapshot:
        await self._projection.next_slide()
        return self.stage_snapshot()

    async def manual_previous_slide(self) -> ProjectionStageSnapshot:
        await self._projection.previous_slide()
        return self.stage_snapshot()

    async def manual_clear_screen(self) -> ProjectionStageSnapshot:
        await self._projection.clear_screen()
        self._orchestrator.state = ProjectionState.IDLE
        self._orchestrator.active_reference = None
        return self.stage_snapshot()

    async def manual_project_reference(
        self,
        book_id: int,
        chapter: int,
        verse_start: int,
        verse_end: int | None = None,
    ) -> ProjectionStageSnapshot:
        validated = self._catalog.build_validated_reference(
            book_id=book_id,
            chapter=chapter,
            verse_start=verse_start,
            verse_end=verse_end,
        )
        if validated.reference is None:
            raise OperatorInvalidAdjustmentError(
                f"Referencia invalida ({validated.reject_reason}): {validated.detail}"
            )

        await self._projection.show_verses(validated.reference)
        self._orchestrator.state = ProjectionState.DISPLAYING
        self._orchestrator.active_reference = validated.reference
        return self.stage_snapshot()
