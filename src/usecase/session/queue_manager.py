# src/usecase/session/queue_manager.py
from __future__ import annotations

import uuid
from dataclasses import dataclass, replace
from enum import StrEnum

from src.domain.bible.catalog import BibleCatalog
from src.domain.bible.models import BibleReference, VoiceCommand
from src.domain.parser.state_machine import TranscriptParser
from src.usecase.ports.projection import ProjectionPort
from src.usecase.ports.transcript_source import TranscriptSegment
from src.usecase.session.cooldown import CooldownTracker


class ProjectionState(StrEnum):
    IDLE = "IDLE"
    DISPLAYING = "DISPLAYING"


class SuggestionStatus(StrEnum):
    DRAFT_PARTIAL = "DRAFT_PARTIAL"
    PENDING = "PENDING"
    PROJECTED = "PROJECTED"
    DISCARDED = "DISCARDED"


class ItemNotPendingError(LookupError):
    """Item solicitado nao esta mais pendente na fila."""


ELIGIBLE_PENDING_STATUSES = frozenset({SuggestionStatus.PENDING, SuggestionStatus.DRAFT_PARTIAL})


@dataclass(slots=True)
class QueueItem:
    item_id: str
    segment_id: str
    created_at: float
    status: SuggestionStatus
    reference: BibleReference | None = None
    command: VoiceCommand | None = None
    operator_modified: bool = False
    source_text: str | None = None


class SessionOrchestrator:
    def __init__(
        self,
        catalog: BibleCatalog,
        parser: TranscriptParser,
        projection: ProjectionPort,
        cooldown_seconds: float = 45.0,
        ignore_commands_when_idle: bool = True,
        require_operator_confirm_for_commands: bool = True,
    ) -> None:
        self._catalog = catalog
        self._parser = parser
        self._projection = projection
        self._cooldown = CooldownTracker(cooldown_seconds)
        self._ignore_commands_when_idle = ignore_commands_when_idle
        self._require_operator_confirm_for_commands = require_operator_confirm_for_commands

        self.state: ProjectionState = ProjectionState.IDLE
        self.active_reference: BibleReference | None = None
        self._items: dict[str, QueueItem] = {}
        self._by_segment: dict[str, str] = {}
        self._last_processed_final_ts: float = 0.0

    @property
    def require_operator_confirm_for_commands(self) -> bool:
        return self._require_operator_confirm_for_commands

    def set_projection(self, projection: ProjectionPort) -> None:
        self._projection = projection

    def set_require_operator_confirm_for_commands(self, enabled: bool) -> None:
        self._require_operator_confirm_for_commands = enabled

    @property
    def pending_items(self) -> list[QueueItem]:
        active = [it for it in self._items.values() if it.status in ELIGIBLE_PENDING_STATUSES]
        return sorted(active, key=lambda x: x.created_at, reverse=True)

    def _require_eligible_item(self, item_id: str) -> QueueItem:
        item = self._items[item_id]
        if item.status not in ELIGIBLE_PENDING_STATUSES:
            raise ItemNotPendingError(
                f"Sugestao '{item_id}' ja finalizada com status '{item.status}'."
            )
        return item

    def ingest_segment(self, segment: TranscriptSegment) -> QueueItem | None:
        # Ignora segmentos finais fora de ordem anteriores a acao ja consolidada
        if segment.is_final and segment.timestamp < self._last_processed_final_ts:
            return None

        existing_id = self._by_segment.get(segment.segment_id)
        if (
            existing_id is None
            and not segment.is_final
            and segment.timestamp < self._last_processed_final_ts
        ):
            return None

        if existing_id is not None:
            existing = self._items[existing_id]
            # Nunca sobrescreve nem regride item ja editado, consolidado, projetado ou descartado
            if existing.operator_modified or existing.status in (
                SuggestionStatus.PENDING,
                SuggestionStatus.PROJECTED,
                SuggestionStatus.DISCARDED,
            ):
                return existing

        parsed = self._parser.parse(segment.text)

        if parsed.reference is not None:
            ref = parsed.reference
            if self._cooldown.is_blocked(ref.canonical_key, segment.timestamp):
                if existing_id is not None:
                    existing_draft = self._items[existing_id]
                    if existing_draft.status == SuggestionStatus.DRAFT_PARTIAL:
                        existing_draft.status = SuggestionStatus.DISCARDED
                return None

            status = (
                SuggestionStatus.PENDING if segment.is_final else SuggestionStatus.DRAFT_PARTIAL
            )
            item = self._upsert_item(segment=segment, status=status, reference=ref, command=None)
            if segment.is_final:
                self._cooldown.record(
                    ref.canonical_key,
                    segment.timestamp,
                    owner_id=item.item_id,
                )
                self._last_processed_final_ts = max(
                    self._last_processed_final_ts, segment.timestamp
                )
            return item

        if parsed.command is not None and segment.is_final:
            if self.state == ProjectionState.IDLE and self._ignore_commands_when_idle:
                return None
            self._last_processed_final_ts = max(self._last_processed_final_ts, segment.timestamp)
            return self._upsert_item(
                segment=segment,
                status=SuggestionStatus.PENDING,
                reference=None,
                command=parsed.command,
            )

        return None

    async def ingest_segment_async(self, segment: TranscriptSegment) -> QueueItem | None:
        """Ingere segmento e executa comando automatico apenas se configurado e DISPLAYING."""
        item = self.ingest_segment(segment)
        if (
            item is not None
            and item.command is not None
            and item.status == SuggestionStatus.PENDING
            and not self._require_operator_confirm_for_commands
            and self.state == ProjectionState.DISPLAYING
        ):
            return await self.confirm_item(item.item_id)
        return item

    def adjust_interval(
        self, item_id: str, chapter: int, verse_start: int, verse_end: int
    ) -> QueueItem:
        item = self._require_eligible_item(item_id)
        if item.reference is None:
            raise ValueError("Apenas sugestoes de referencia aceitam edicao de intervalo.")

        validated = self._catalog.build_validated_reference(
            book_id=item.reference.book_id,
            chapter=chapter,
            verse_start=verse_start,
            verse_end=verse_end,
        )
        if validated.reference is None:
            raise ValueError(f"Intervalo invalido ({validated.reject_reason}): {validated.detail}")

        updated = replace(
            item,
            reference=validated.reference,
            status=SuggestionStatus.PENDING,
            operator_modified=True,
        )
        self._items[item_id] = updated
        return updated

    async def confirm_item(self, item_id: str) -> QueueItem:
        item = self._require_eligible_item(item_id)
        if item.reference is not None:
            await self._projection.show_verses(item.reference)
            self.state = ProjectionState.DISPLAYING
            self.active_reference = item.reference
            self._cooldown.record(
                item.reference.canonical_key,
                item.created_at,
                owner_id=item.item_id,
            )
        elif item.command == VoiceCommand.NEXT:
            await self._projection.next_slide()
        elif item.command == VoiceCommand.PREVIOUS:
            await self._projection.previous_slide()
        elif item.command == VoiceCommand.CLEAR:
            await self._projection.clear_screen()
            self.state = ProjectionState.IDLE
            self.active_reference = None

        item.status = SuggestionStatus.PROJECTED
        return item

    def discard_item(self, item_id: str) -> QueueItem:
        item = self._require_eligible_item(item_id)
        item.status = SuggestionStatus.DISCARDED
        self._cooldown.release_owner(item.item_id)
        if item.reference is not None:
            self._cooldown.release(item.reference.canonical_key, owner_id=item.item_id)
        return item

    def _upsert_item(
        self,
        segment: TranscriptSegment,
        status: SuggestionStatus,
        reference: BibleReference | None,
        command: VoiceCommand | None,
    ) -> QueueItem:
        existing_id = self._by_segment.get(segment.segment_id)
        if existing_id is not None:
            item = self._items[existing_id]
            item.reference = reference
            item.command = command
            item.status = status
            item.source_text = segment.text
            return item

        item_id = uuid.uuid4().hex[:12]
        item = QueueItem(
            item_id=item_id,
            segment_id=segment.segment_id,
            created_at=segment.timestamp,
            status=status,
            reference=reference,
            command=command,
            source_text=segment.text,
        )
        self._items[item_id] = item
        self._by_segment[segment.segment_id] = item_id
        return item
