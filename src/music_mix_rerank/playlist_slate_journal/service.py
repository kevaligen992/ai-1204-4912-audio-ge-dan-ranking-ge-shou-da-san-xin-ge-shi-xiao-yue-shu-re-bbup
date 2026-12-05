"""Service facade orchestrating slate commit, cross-module state propagation, and audit reconciliation."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from music_mix_rerank.artist_spacing_guard.service import ArtistSpacingService
from music_mix_rerank.core.playlist_db import PlaylistDatabase
from music_mix_rerank.indie_track_uplifter.contracts import QuotaReservation
from music_mix_rerank.indie_track_uplifter.service import IndieQuotaService
from music_mix_rerank.mood_diversity_solver.contracts import SolvedPlaylistSlate
from music_mix_rerank.playlist_slate_journal.contracts import (
    JournalCommitReceipt,
    JournalReconciliationReport,
    JournalRepairAction,
    JournalRepairReport,
    JournalReplayRecord,
)
from music_mix_rerank.playlist_slate_journal.journal_ledger import (
    build_reconciliation_report,
    compute_consumed_by_tier,
    compute_consumed_by_tier_from_payload,
    count_exposures_for_slate,
    derive_slate_id,
    fetch_journal_header_by_request_id,
    fetch_replay_record,
    find_orphan_ledger_slates,
    find_unledgered_slates,
    insert_slate_journal_rows,
    persist_atomic_replay_snapshot,
    schedule_has_budgets,
)

#: One-sided records are adjudicated with the slate journal (落单台账) as the
#: authoritative side: a journaled slate must have its quota deduction (补齐),
#: while a deduction without a journaled slate is rolled back (退回).
AUTHORITATIVE_SIDE = "slate_journal"


class PlaylistSlateJournalService:
    """Commits solved slates atomically, idempotently, and with verifiable cross-table reconciliation."""

    def __init__(
        self,
        db: PlaylistDatabase,
        spacing_service: ArtistSpacingService,
        quota_service: IndieQuotaService,
        snapshot_dir: str | Path | None = None,
    ) -> None:
        self.db = db
        self.spacing_service = spacing_service
        self.quota_service = quota_service
        self.snapshot_dir = Path(snapshot_dir) if snapshot_dir else None

    def commit_slate(
        self,
        slate: SolvedPlaylistSlate,
        request_ts: str,
        catalog_version: str,
        spacing_policy_version: str,
        quota_reservation: QuotaReservation,
    ) -> JournalCommitReceipt:
        """Commit a slate in ONE immediate transaction: quota decrement + exposures + journal rows.

        Idempotent on ``request_id``: a retry of an already-committed request returns
        the original receipt without consuming quota or recording exposures again.
        A quota overdraft (e.g. losing a last-slot race) raises QuotaOverdraftError
        and rolls the whole commit back, leaving budget, exposures, and journal
        untouched.
        """
        existing = self.receipt_for_request(slate.request_id)
        if existing is not None:
            return existing

        track_ids = [item.track_id for item in slate.items]
        slate_id = derive_slate_id(
            request_id=slate.request_id,
            listener_id=slate.listener_id,
            request_ts=request_ts,
            track_ids=track_ids,
        )
        tracked_tiers = set(quota_reservation.slots_by_tier.keys())
        consumed_by_tier = compute_consumed_by_tier(slate, tracked_tiers)
        played_pairs = [(item.artist_id, item.track_id) for item in slate.items]

        committed: dict[str, Any] | None = None
        with self.db.transaction(immediate=True) as conn:
            # Re-check inside the write transaction: a concurrent commit of the same
            # request may have landed while this one waited on the write lock.
            if fetch_journal_header_by_request_id(conn, slate.request_id) is not None:
                committed = None
            else:
                quota_status = self.quota_service.commit_consumption(
                    schedule_id=quota_reservation.schedule_id,
                    slate_id=slate_id,
                    allocated_by_tier=quota_reservation.slots_by_tier,
                    consumed_by_tier=consumed_by_tier,
                    conn=conn,
                )
                exposures_written = self.spacing_service.record_committed_slate_exposures(
                    listener_id=slate.listener_id,
                    slate_id=slate_id,
                    played_items=played_pairs,
                    played_at=request_ts,
                    conn=conn,
                )
                insert_slate_journal_rows(
                    conn=conn,
                    slate_id=slate_id,
                    slate=slate,
                    request_ts=request_ts,
                    catalog_version=catalog_version,
                    spacing_policy_version=spacing_policy_version,
                    budget_version=quota_status.budget_version,
                    reconciled=quota_status.conserved,
                )
                committed = {
                    "budget_version": quota_status.budget_version,
                    "quota_conserved": quota_status.conserved,
                    "quota_conservation": quota_status.to_dict(),
                    "exposures_written": exposures_written,
                }

        if committed is None:
            # Lost the same-request race; the other commit's receipt is authoritative.
            receipt = self.receipt_for_request(slate.request_id)
            if receipt is None:  # pragma: no cover - defensive, cannot happen after commit
                raise RuntimeError(f"Commit race for request {slate.request_id} left no journal entry")
            return receipt

        # The WAL commit above is authoritative; the JSON snapshot is a derived audit
        # artifact. A filesystem failure here must not fail the landed order — the
        # snapshot is rebuilt lazily by _ensure_snapshot on any later read.
        try:
            snapshot_str = self._write_snapshot(
                slate_id=slate_id,
                request_ts=request_ts,
                catalog_version=catalog_version,
                spacing_policy_version=spacing_policy_version,
                budget_version=int(committed["budget_version"]),
                slate_payload=slate.to_dict(),
                quota_conservation=dict(committed["quota_conservation"]),
            )
        except OSError:
            snapshot_str = None

        return JournalCommitReceipt(
            slate_id=slate_id,
            request_id=slate.request_id,
            listener_id=slate.listener_id,
            request_ts=request_ts,
            catalog_version=catalog_version,
            spacing_policy_version=spacing_policy_version,
            budget_version=int(committed["budget_version"]),
            total_tracks=len(slate.items),
            indie_tracks=sum(1 for item in slate.items if item.is_indie),
            exposures_recorded=int(committed["exposures_written"]),
            quota_conserved=bool(committed["quota_conserved"]),
            snapshot_path=snapshot_str,
        )

    def receipt_for_request(self, request_id: str) -> JournalCommitReceipt | None:
        """Reconstruct the original commit receipt for a request id, or None if never committed."""
        conn = self.db.connect()
        try:
            header = fetch_journal_header_by_request_id(conn, request_id)
            if header is None:
                return None
            exposures = count_exposures_for_slate(conn, str(header["slate_id"]))
        finally:
            conn.close()

        snapshot_str = self._ensure_snapshot(str(header["slate_id"]))
        return JournalCommitReceipt(
            slate_id=str(header["slate_id"]),
            request_id=str(header["request_id"]),
            listener_id=str(header["listener_id"]),
            request_ts=str(header["request_ts"]),
            catalog_version=str(header["catalog_version"]),
            spacing_policy_version=str(header["spacing_policy_version"]),
            budget_version=int(header["budget_version"]),
            total_tracks=int(header["total_tracks"]),
            indie_tracks=int(header["indie_tracks"]),
            exposures_recorded=exposures,
            quota_conserved=bool(header["reconciled"]),
            snapshot_path=snapshot_str,
        )

    def replay_slate(self, slate_id: str) -> JournalReplayRecord | None:
        """Load a previously committed playlist slate for audit inspection."""
        return fetch_replay_record(self.db, slate_id)

    def replay_by_request_id(self, request_id: str) -> JournalReplayRecord | None:
        """Load a committed slate by its logical request id (idempotent retry entry point)."""
        conn = self.db.connect()
        try:
            header = fetch_journal_header_by_request_id(conn, request_id)
        finally:
            conn.close()
        if header is None:
            return None
        return fetch_replay_record(self.db, str(header["slate_id"]))

    def list_recent_slates(self, limit: int = 20) -> list[dict[str, Any]]:
        """List recent journal headers ordered newest first."""
        conn = self.db.connect()
        try:
            rows = conn.execute(
                """
                SELECT slate_id, request_id, listener_id, request_ts,
                       catalog_version, spacing_policy_version, budget_version,
                       total_tracks, indie_tracks, reconciled, created_at
                FROM slate_journal
                ORDER BY rowid DESC
                LIMIT ?
                """,
                (max(1, limit),),
            ).fetchall()
        finally:
            conn.close()
        return [dict(row) for row in rows]

    def reconcile(self, schedule_id: str) -> JournalReconciliationReport:
        """Reconcile all journaled slates against slate_items, artist exposures, and indie quota conservation."""
        quota_status = self.quota_service.audit_conservation(schedule_id)
        return build_reconciliation_report(self.db, schedule_id, quota_status)

    def repair_one_sided_records(self, schedule_id: str) -> JournalRepairReport:
        """Adjudicate one-sided deduction/journal records with the slate journal as authoritative.

        - Ledger rows whose slate never landed in the journal (orphan deductions)
          are rolled back: budgets restored, ledger rows deleted (退回).
        - Journaled slates with no ledger rows have their deduction completed from
          the persisted audit payload (补齐); if the remaining budget cannot cover
          the completion, the slate is reported as unresolved instead.
        """
        conn = self.db.connect()
        try:
            orphan_slates = find_orphan_ledger_slates(conn, schedule_id)
            unledgered = find_unledgered_slates(conn) if schedule_has_budgets(conn, schedule_id) else []
        finally:
            conn.close()

        actions: list[JournalRepairAction] = []
        unresolved: list[str] = []

        for slate_id in orphan_slates:
            try:
                refunded = self.quota_service.refund_slate_consumption(schedule_id, slate_id)
            except ValueError as exc:
                unresolved.append(f"{slate_id}: cannot refund orphan deduction ({exc})")
                continue
            actions.append(
                JournalRepairAction(
                    slate_id=slate_id,
                    action="refunded_orphan_deduction",
                    detail="ledger deduction has no journaled slate; budget restored and ledger rows removed",
                    refunded_by_tier=refunded,
                )
            )

        for slate_id in unledgered:
            replay = self.replay_slate(slate_id)
            if replay is None:  # pragma: no cover - defensive, journal row existed moments ago
                unresolved.append(f"{slate_id}: journal entry vanished during repair")
                continue
            budgets = self.quota_service.load_budgets(schedule_id)
            tracked_tiers = {budget.tier_id for budget in budgets}
            consumed = compute_consumed_by_tier_from_payload(replay.audit_payload, tracked_tiers)
            try:
                with self.db.transaction(immediate=True) as tx_conn:
                    self.quota_service.commit_consumption(
                        schedule_id=schedule_id,
                        slate_id=slate_id,
                        allocated_by_tier=consumed,
                        consumed_by_tier=consumed,
                        conn=tx_conn,
                    )
            except ValueError as exc:
                unresolved.append(f"{slate_id}: cannot complete missing deduction ({exc})")
                continue
            actions.append(
                JournalRepairAction(
                    slate_id=slate_id,
                    action="completed_missing_deduction",
                    detail="journaled slate had no quota ledger rows; deduction recomputed from audit payload",
                    completed_by_tier={tier: n for tier, n in consumed.items() if n > 0},
                )
            )

        post = self.reconcile(schedule_id)
        return JournalRepairReport(
            schedule_id=schedule_id,
            authoritative_side=AUTHORITATIVE_SIDE,
            actions=tuple(actions),
            unresolved=tuple(unresolved),
            post_repair_all_checks_passed=post.all_checks_passed,
        )

    def _write_snapshot(
        self,
        slate_id: str,
        request_ts: str,
        catalog_version: str,
        spacing_policy_version: str,
        budget_version: int,
        slate_payload: dict[str, Any],
        quota_conservation: dict[str, Any] | None = None,
    ) -> str | None:
        """Write the atomic JSON audit snapshot after a successful commit."""
        if self.snapshot_dir is None:
            return None
        if quota_conservation is None:
            status = self.quota_service.audit_conservation_for_slate(slate_id)
            quota_conservation = status.to_dict() if status is not None else None
        payload: dict[str, Any] = {
            "slate_id": slate_id,
            "request_ts": request_ts,
            "catalog_version": catalog_version,
            "spacing_policy_version": spacing_policy_version,
            "budget_version": budget_version,
            "quota_conservation": quota_conservation,
            "slate": slate_payload,
        }
        return str(persist_atomic_replay_snapshot(self.snapshot_dir, slate_id, payload))

    def _ensure_snapshot(self, slate_id: str) -> str | None:
        """Return the snapshot path for a committed slate, rebuilding the file if it is missing.

        Covers crash recovery when the process died after the WAL commit but before
        the snapshot write: the journal row (authoritative) is used to regenerate
        the audit artifact with the original track order.
        """
        if self.snapshot_dir is None:
            return None
        target = self.snapshot_dir / f"{slate_id}.json"
        if target.is_file():
            return str(target)
        replay = self.replay_slate(slate_id)
        if replay is None:
            return None
        return self._write_snapshot(
            slate_id=replay.slate_id,
            request_ts=replay.request_ts,
            catalog_version=replay.catalog_version,
            spacing_policy_version=replay.spacing_policy_version,
            budget_version=replay.budget_version,
            slate_payload=replay.audit_payload,
        )
