# tests/unit/usecase/test_session_orchestrator.py
from __future__ import annotations

import pytest

from src.domain.bible.catalog import BibleCatalog, BookEntry
from src.domain.bible.models import BibleReference, VoiceCommand
from src.domain.parser.state_machine import TranscriptParser
from src.usecase.ports.projection import ProjectionPort
from src.usecase.ports.transcript_source import TranscriptSegment
from src.usecase.session.operator_actions import (
    OperatorActionsUseCase,
    OperatorInvalidAdjustmentError,
    OperatorItemNotFoundError,
)
from src.usecase.session.queue_manager import (
    ItemNotPendingError,
    ProjectionState,
    SessionOrchestrator,
    SuggestionStatus,
)


class RecordingProjectionStub(ProjectionPort):
    """Stub em memoria de ProjectionPort para testes unitarios rapidos."""

    def __init__(self) -> None:
        self.shown_references: list[BibleReference] = []
        self.next_count: int = 0
        self.previous_count: int = 0
        self.clear_count: int = 0
        self.healthy: bool = True

    async def show_verses(self, ref: BibleReference) -> None:
        self.shown_references.append(ref)

    async def next_slide(self) -> None:
        self.next_count += 1

    async def previous_slide(self) -> None:
        self.previous_count += 1

    async def clear_screen(self) -> None:
        self.clear_count += 1

    async def health_check(self) -> bool:
        return self.healthy


@pytest.fixture
def unit_catalog() -> BibleCatalog:
    return BibleCatalog(
        books=[
            BookEntry(19, "Salmos", ("salmo", "salmos"), (6, 12, 8)),
            BookEntry(43, "João", ("joao",), (51, 25, 36), requires_context_without_verse=True),
            BookEntry(45, "Romanos", ("romanos",), (32, 29, 31, 25, 21, 23, 25, 39)),
        ]
    )


@pytest.fixture
def session_env(
    unit_catalog: BibleCatalog,
) -> tuple[SessionOrchestrator, OperatorActionsUseCase, RecordingProjectionStub]:
    stub = RecordingProjectionStub()
    orchestrator = SessionOrchestrator(
        catalog=unit_catalog,
        parser=TranscriptParser(unit_catalog),
        projection=stub,
        cooldown_seconds=45.0,
        ignore_commands_when_idle=True,
        require_operator_confirm_for_commands=True,
    )
    operator = OperatorActionsUseCase(
        catalog=unit_catalog,
        orchestrator=orchestrator,
        projection=stub,
    )
    return orchestrator, operator, stub


def test_cooldown_blocks_duplicates_within_window_and_releases_after(
    session_env: tuple[SessionOrchestrator, OperatorActionsUseCase, RecordingProjectionStub],
) -> None:
    orchestrator, _operator, _stub = session_env

    first = orchestrator.ingest_segment(
        TranscriptSegment("seg-1", "João capítulo três versículo dezesseis", 100.0, True, 0.95)
    )
    assert first is not None
    assert first.status == SuggestionStatus.PENDING

    # Parcial e final com mesma chave canonica 20s depois -> bloqueados pelo cooldown de 45s
    dup_partial = orchestrator.ingest_segment(
        TranscriptSegment("seg-2p", "João três dezesseis", 118.0, False, 0.85)
    )
    assert dup_partial is None

    dup = orchestrator.ingest_segment(
        TranscriptSegment("seg-2", "João três dezesseis", 120.0, True, 0.96)
    )
    assert dup is None
    assert len(orchestrator.pending_items) == 1

    # Intervalo diferente no mesmo capitulo -> permitido normalmente
    diff_range = orchestrator.ingest_segment(
        TranscriptSegment("seg-3", "João três do dezesseis ao dezoito", 125.0, True, 0.94)
    )
    assert diff_range is not None
    assert len(orchestrator.pending_items) == 2

    # Apos 45.1s do registro inicial -> liberado novamente
    after_window = orchestrator.ingest_segment(
        TranscriptSegment("seg-4", "João três dezesseis", 145.1, True, 0.95)
    )
    assert after_window is not None
    assert len(orchestrator.pending_items) == 3


def test_discard_releases_cooldown_for_legitimate_recitation(
    session_env: tuple[SessionOrchestrator, OperatorActionsUseCase, RecordingProjectionStub],
) -> None:
    orchestrator, operator, _stub = session_env

    item = orchestrator.ingest_segment(
        TranscriptSegment("seg-d1", "João três dezesseis", 200.0, True, 0.95)
    )
    assert item is not None
    operator.discard_pending_item(item.item_id)
    assert orchestrator.pending_items == []

    # Re-citacao apenas 5s depois deve ser aceita normalmente apos o descarte
    recited = orchestrator.ingest_segment(
        TranscriptSegment("seg-d2", "João capítulo três versículo dezesseis", 205.0, True, 0.96)
    )
    assert recited is not None
    assert recited.item_id != item.item_id
    assert len(orchestrator.pending_items) == 1


def test_partial_to_final_consolidation_and_monotonic_protection(
    session_env: tuple[SessionOrchestrator, OperatorActionsUseCase, RecordingProjectionStub],
) -> None:
    orchestrator, operator, _stub = session_env

    partial = orchestrator.ingest_segment(
        TranscriptSegment("seg-10", "Romanos oito vinte e oito", 200.0, False, 0.80)
    )
    assert partial is not None
    assert partial.status == SuggestionStatus.DRAFT_PARTIAL

    # Final do mesmo segment_id promove o mesmo item sem duplicar card
    final = orchestrator.ingest_segment(
        TranscriptSegment("seg-10", "Romanos oito do vinte e oito ao trinta", 201.2, True, 0.95)
    )
    assert final is not None
    assert final.item_id == partial.item_id
    assert final.status == SuggestionStatus.PENDING
    assert final.reference is not None
    assert final.reference.format_display() == "Romanos 8:28-30"

    # Parcial atrasada do mesmo segment_id NAO regride item ja consolidado como PENDING
    late_partial_before_edit = orchestrator.ingest_segment(
        TranscriptSegment("seg-10", "Romanos oito vinte e oito", 201.3, False, 0.70)
    )
    assert late_partial_before_edit is not None
    assert late_partial_before_edit.status == SuggestionStatus.PENDING
    assert late_partial_before_edit.reference is not None
    assert late_partial_before_edit.reference.format_display() == "Romanos 8:28-30"

    # Operador edita fim para 31; eventos atrasados do mesmo segment_id nao regridem a edicao
    edited = operator.step_interval(final.item_id, end_delta=1)
    assert edited.operator_modified is True
    assert edited.reference is not None
    assert edited.reference.format_display() == "Romanos 8:28-31"

    late_overwrite = orchestrator.ingest_segment(
        TranscriptSegment("seg-10", "Romanos oito vinte e oito", 201.5, False, 0.70)
    )
    assert late_overwrite is not None
    assert late_overwrite.reference is not None
    assert late_overwrite.reference.format_display() == "Romanos 8:28-31"

    # Apos descarte, parcial atrasada do mesmo segment_id NAO ressuscita o item
    operator.discard_pending_item(final.item_id)
    after_discard = orchestrator.ingest_segment(
        TranscriptSegment("seg-10", "Romanos oito vinte e oito", 202.0, False, 0.80)
    )
    assert after_discard is not None
    assert after_discard.status == SuggestionStatus.DISCARDED
    assert orchestrator.pending_items == []


def test_out_of_order_final_and_stale_partial_are_ignored(
    session_env: tuple[SessionOrchestrator, OperatorActionsUseCase, RecordingProjectionStub],
) -> None:
    orchestrator, _operator, _stub = session_env

    orchestrator.ingest_segment(
        TranscriptSegment("seg-new", "Salmo um versículo um", 500.0, True, 0.95)
    )
    stale_final = orchestrator.ingest_segment(
        TranscriptSegment("seg-old", "João três dezesseis", 495.0, True, 0.95)
    )
    stale_partial = orchestrator.ingest_segment(
        TranscriptSegment("seg-old-p", "João três dezesseis", 495.0, False, 0.85)
    )
    assert stale_final is None
    assert stale_partial is None
    assert len(orchestrator.pending_items) == 1


async def test_voice_commands_respect_idle_and_displaying_states(
    session_env: tuple[SessionOrchestrator, OperatorActionsUseCase, RecordingProjectionStub],
) -> None:
    orchestrator, operator, stub = session_env

    # Em IDLE, comando NEXT e ignorado
    assert orchestrator.state == ProjectionState.IDLE
    idle_cmd = orchestrator.ingest_segment(
        TranscriptSegment("seg-c1", "próximo versículo", 300.0, True, 0.92)
    )
    assert idle_cmd is None
    assert stub.next_count == 0

    # Projeta referencia para entrar em DISPLAYING
    ref_item = orchestrator.ingest_segment(
        TranscriptSegment("seg-r1", "Salmo um do um ao três", 305.0, True, 0.97)
    )
    assert ref_item is not None
    await operator.confirm_pending_item(ref_item.item_id)
    assert orchestrator.state == ProjectionState.DISPLAYING
    assert len(stub.shown_references) == 1

    # Em DISPLAYING, comando NEXT entra como PENDING (sem disparar antes do operador confirmar)
    live_next = orchestrator.ingest_segment(
        TranscriptSegment("seg-c2", "pode passar para o próximo versículo", 310.0, True, 0.93)
    )
    assert live_next is not None
    assert live_next.command == VoiceCommand.NEXT
    assert stub.next_count == 0

    await operator.confirm_pending_item(live_next.item_id)
    assert stub.next_count == 1

    # Comando CLEAR confirmado limpa tela e retorna estado para IDLE
    live_clear = orchestrator.ingest_segment(
        TranscriptSegment("seg-c3", "limpar tela", 315.0, True, 0.95)
    )
    assert live_clear is not None
    assert live_clear.command == VoiceCommand.CLEAR
    await operator.confirm_pending_item(live_clear.item_id)
    assert stub.clear_count == 1
    assert orchestrator.state == ProjectionState.IDLE
    assert orchestrator.active_reference is None


async def test_auto_commands_when_confirm_disabled_only_execute_in_displaying(
    unit_catalog: BibleCatalog,
) -> None:
    stub = RecordingProjectionStub()
    orchestrator = SessionOrchestrator(
        catalog=unit_catalog,
        parser=TranscriptParser(unit_catalog),
        projection=stub,
        cooldown_seconds=45.0,
        ignore_commands_when_idle=False,
        require_operator_confirm_for_commands=False,
    )

    # Mesmo com ignore_commands_when_idle=False, em IDLE o comando NAO executa automaticamente
    idle_cmd = await orchestrator.ingest_segment_async(
        TranscriptSegment("seg-ac1", "próximo versículo", 10.0, True, 0.95)
    )
    assert stub.next_count == 0
    if idle_cmd is not None:
        assert idle_cmd.status == SuggestionStatus.PENDING

    # Referencia biblica NUNCA e projetada automaticamente mesmo com confirmacao de comandos off
    ref_item = await orchestrator.ingest_segment_async(
        TranscriptSegment("seg-ac2", "Salmo um do um ao três", 20.0, True, 0.95)
    )
    assert ref_item is not None
    assert ref_item.status == SuggestionStatus.PENDING
    assert stub.shown_references == []

    # Confirma referencia para entrar em DISPLAYING
    await orchestrator.confirm_item(ref_item.item_id)
    assert orchestrator.state == ProjectionState.DISPLAYING

    # Agora em DISPLAYING, NEXT, PREVIOUS e CLEAR executam automaticamente
    auto_next = await orchestrator.ingest_segment_async(
        TranscriptSegment("seg-ac3", "próximo versículo", 30.0, True, 0.95)
    )
    assert auto_next is not None
    assert auto_next.status == SuggestionStatus.PROJECTED
    assert stub.next_count == 1

    auto_prev = await orchestrator.ingest_segment_async(
        TranscriptSegment("seg-ac4", "volta um versículo", 35.0, True, 0.95)
    )
    assert auto_prev is not None
    assert auto_prev.status == SuggestionStatus.PROJECTED
    assert stub.previous_count == 1

    auto_clear = await orchestrator.ingest_segment_async(
        TranscriptSegment("seg-ac5", "limpar tela", 40.0, True, 0.95)
    )
    assert auto_clear is not None
    assert auto_clear.status == SuggestionStatus.PROJECTED
    assert stub.clear_count == 1
    assert orchestrator.state == ProjectionState.IDLE


async def test_only_pending_items_are_eligible_for_edit_confirm_discard(
    session_env: tuple[SessionOrchestrator, OperatorActionsUseCase, RecordingProjectionStub],
) -> None:
    orchestrator, operator, stub = session_env

    item = orchestrator.ingest_segment(
        TranscriptSegment("seg-el1", "Salmo um versículo um", 400.0, True, 0.96)
    )
    assert item is not None

    # Confirma -> PROJECTED: editar, confirmar ou descartar novamente falha
    await operator.confirm_pending_item(item.item_id)
    with pytest.raises(ItemNotPendingError):
        orchestrator.adjust_interval(item.item_id, 1, 1, 2)
    with pytest.raises(OperatorItemNotFoundError):
        operator.adjust_interval(item.item_id, 1, 1, 2)
    with pytest.raises(OperatorItemNotFoundError):
        await operator.confirm_pending_item(item.item_id)
    with pytest.raises(OperatorItemNotFoundError):
        operator.discard_pending_item(item.item_id)

    # Descarta -> DISCARDED: editar, confirmar ou descartar novamente falha
    item2 = orchestrator.ingest_segment(
        TranscriptSegment("seg-el2", "Salmo dois versículo um", 410.0, True, 0.96)
    )
    assert item2 is not None
    operator.discard_pending_item(item2.item_id)
    with pytest.raises(OperatorItemNotFoundError):
        operator.adjust_interval(item2.item_id, 2, 1, 2)
    with pytest.raises(OperatorItemNotFoundError):
        await operator.confirm_pending_item(item2.item_id)
    with pytest.raises(OperatorItemNotFoundError):
        operator.discard_pending_item(item2.item_id)
    assert len(stub.shown_references) == 1


async def test_operator_step_clamping_and_validation_errors(
    session_env: tuple[SessionOrchestrator, OperatorActionsUseCase, RecordingProjectionStub],
) -> None:
    orchestrator, operator, stub = session_env

    # Salmo 1 possui apenas 6 versiculos no catalogo
    item = orchestrator.ingest_segment(
        TranscriptSegment("seg-s1", "Salmo um versículo um", 400.0, True, 0.96)
    )
    assert item is not None

    # Decrementar inicio abaixo de 1 faz clamp seguro em 1:1
    clamped_low = operator.step_interval(item.item_id, start_delta=-1)
    assert clamped_low.reference is not None
    assert (clamped_low.reference.verse_start, clamped_low.reference.verse_end) == (1, 1)

    # Avancar inicio acima do fim empurra verse_end junto (1:1 -> 2:2)
    pushed = operator.step_interval(item.item_id, start_delta=1)
    assert pushed.reference is not None
    assert (pushed.reference.verse_start, pushed.reference.verse_end) == (2, 2)

    # Tentar salto acima do limite de 6 versiculos faz clamp em 6
    clamped_high = operator.step_interval(item.item_id, end_delta=20)
    assert clamped_high.reference is not None
    assert (clamped_high.reference.verse_start, clamped_high.reference.verse_end) == (2, 6)

    # Edicao absoluta fora do catalogo falha fechado com erro tipado
    with pytest.raises(OperatorInvalidAdjustmentError):
        operator.adjust_interval(item.item_id, chapter=1, verse_start=1, verse_end=99)

    # Confirmar duas vezes o mesmo item levanta OperatorItemNotFoundError
    await operator.confirm_pending_item(item.item_id)
    with pytest.raises(OperatorItemNotFoundError):
        await operator.confirm_pending_item(item.item_id)

    # Projecao e limpeza manuais diretas
    stage = await operator.manual_project_reference(book_id=43, chapter=3, verse_start=16)
    assert stage.state == ProjectionState.DISPLAYING
    assert stage.active_reference is not None
    assert stage.active_reference.format_display() == "João 3:16"
    assert len(stub.shown_references) == 2

    cleared_stage = await operator.manual_clear_screen()
    assert cleared_stage.state == ProjectionState.IDLE
    assert cleared_stage.active_reference is None
