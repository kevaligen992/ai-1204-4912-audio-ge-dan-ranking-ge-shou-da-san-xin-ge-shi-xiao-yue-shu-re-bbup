"""Robustness tests for slate commit: idempotent retry, last-slot race, crash recovery, one-sided repair."""

from __future__ import annotations

import json
import sqlite3
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

from music_mix_rerank.api import dispatch
from music_mix_rerank.artist_spacing_guard import ArtistSpacingService
from music_mix_rerank.cli import run_playlist_pipeline, seed_workspace_state
from music_mix_rerank.core.playlist_db import (
    DEFAULT_DATA_DIR,
    PlaylistDatabase,
    load_mix_policy,
)
from music_mix_rerank.indie_track_uplifter import IndieQuotaService, QuotaOverdraftError
from music_mix_rerank.mood_diversity_solver import (
    MoodDiversitySolverService,
    SolvedPlaylistItem,
    SolvedPlaylistSlate,
)
from music_mix_rerank.playlist_slate_journal import PlaylistSlateJournalService


def _item(
    position: int,
    track_id: str,
    artist_id: str,
    *,
    is_indie: bool = False,
    indie_tier: str = "catalog",
    quota_filled: bool = False,
) -> SolvedPlaylistItem:
    return SolvedPlaylistItem(
        position=position,
        track_id=track_id,
        title=f"Track {track_id}",
        artist_id=artist_id,
        genre="indie_folk",
        mood="calm_night",
        is_indie=is_indie,
        indie_tier=indie_tier,
        is_new_release=is_indie,
        base_relevance=0.8,
        coherence_score=0.9,
        diversity_score=1.0,
        final_score=0.9,
        spacing_rule="PASS_CLEAN",
        quota_filled=quota_filled,
    )


def _slate(request_id: str, listener_id: str, items: list[SolvedPlaylistItem]) -> SolvedPlaylistSlate:
    return SolvedPlaylistSlate(
        request_id=request_id,
        listener_id=listener_id,
        target_mood="calm_night",
        items=tuple(items),
        indie_slots_reserved={},
        indie_slots_fulfilled={},
    )


class TestSlateCommitRobustness(unittest.TestCase):
    """M7 commit guarantees: one receipt per request, atomic last-slot race, crash recovery, repair."""

    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory(prefix="test_robust_")
        self.root = Path(self.tmp.name)
        self.db = PlaylistDatabase(self.root / "robust.sqlite3")
        self.policy = load_mix_policy()
        self.spacing = ArtistSpacingService.from_policy_dict(self.db, self.policy)
        self.quota = IndieQuotaService.from_policy_dict(self.db, self.policy)
        self.schedule_id = "sch_robust"
        self.quota.seed_schedule(
            {
                "schedule_id": self.schedule_id,
                "budget_version": 1,
                "tiers": [
                    {"tier_id": "debut_indie", "weight": 0.5, "initial_budget": 10},
                    {"tier_id": "rising_indie", "weight": 0.5, "initial_budget": 10},
                ],
            },
            overwrite=True,
        )
        self.snapshot_dir = self.root / "snapshots"
        self.journal = PlaylistSlateJournalService(
            db=self.db,
            spacing_service=self.spacing,
            quota_service=self.quota,
            snapshot_dir=self.snapshot_dir,
        )

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def _debut_slate(self, request_id: str, listener_id: str, track_suffix: str) -> SolvedPlaylistSlate:
        return _slate(
            request_id,
            listener_id,
            [
                _item(1, f"trk_indie_{track_suffix}", f"art_indie_{track_suffix}",
                      is_indie=True, indie_tier="debut_indie", quota_filled=True),
                _item(2, f"trk_cat_{track_suffix}", f"art_cat_{track_suffix}"),
            ],
        )

    def _commit(self, slate: SolvedPlaylistSlate, slots: dict[str, int]):
        reservation = self.quota.reserve_for_slate(
            self.schedule_id, slate_size=len(slate.items), override_total_slots=sum(slots.values())
        )
        # Force the reservation to the exact tier split the test scenario needs.
        reservation.slots_by_tier.update(slots)
        return self.journal.commit_slate(
            slate=slate,
            request_ts="2026-12-04T10:00:00Z",
            catalog_version="cat-v1",
            spacing_policy_version="spacing-v1",
            quota_reservation=reservation,
        )

    def _journal_count(self) -> int:
        conn = self.db.connect()
        try:
            return int(conn.execute("SELECT COUNT(*) AS c FROM slate_journal").fetchone()["c"])
        finally:
            conn.close()

    def _exposure_count(self) -> int:
        conn = self.db.connect()
        try:
            return int(conn.execute("SELECT COUNT(*) AS c FROM artist_exposures").fetchone()["c"])
        finally:
            conn.close()

    # ---- 1. Idempotent retry: same request returns original playlist, no new quota/exposure ----

    def test_retry_same_request_returns_original_receipt_without_new_consumption(self) -> None:
        slate = _slate(
            "req_idem_1",
            "usr_idem",
            [
                _item(1, "trk_a", "art_a", is_indie=True, indie_tier="debut_indie", quota_filled=True),
                _item(2, "trk_b", "art_b", is_indie=True, indie_tier="rising_indie", quota_filled=True),
                _item(3, "trk_c", "art_c"),
            ],
        )
        reservation = self.quota.reserve_for_slate(self.schedule_id, slate_size=3, override_total_slots=2)
        first = self.journal.commit_slate(slate, "2026-12-04T10:00:00Z", "cat-v1", "spacing-v1", reservation)
        budget_after_first = {b.tier_id: (b.consumed_budget, b.remaining_budget) for b in self.quota.load_budgets(self.schedule_id)}
        exposures_after_first = self._exposure_count()

        # Retry with the same request_id but a *different* payload: first write wins.
        mutated = _slate("req_idem_1", "usr_idem", [_item(1, "trk_zzz", "art_zzz")])
        second = self.journal.commit_slate(mutated, "2026-12-04T10:00:00Z", "cat-v1", "spacing-v1", reservation)

        self.assertEqual(second.slate_id, first.slate_id)
        self.assertEqual(second.budget_version, first.budget_version)
        self.assertEqual(second.total_tracks, 3)
        self.assertEqual(self._journal_count(), 1)
        self.assertEqual(self._exposure_count(), exposures_after_first)
        budget_after_retry = {b.tier_id: (b.consumed_budget, b.remaining_budget) for b in self.quota.load_budgets(self.schedule_id)}
        self.assertEqual(budget_after_retry, budget_after_first)
        replay = self.journal.replay_slate(first.slate_id)
        assert replay is not None
        self.assertEqual([i["track_id"] for i in replay.items], ["trk_a", "trk_b", "trk_c"])

    # ---- 2. Last-slot race: exactly one order lands, loser fails whole with balance unchanged ----

    def test_stale_reservation_loses_last_slot_and_rolls_back_entirely(self) -> None:
        self.quota.seed_schedule(
            {
                "schedule_id": self.schedule_id,
                "budget_version": 1,
                "tiers": [
                    {"tier_id": "debut_indie", "weight": 1.0, "initial_budget": 1},
                    {"tier_id": "rising_indie", "weight": 0.0, "initial_budget": 0},
                ],
            },
            overwrite=True,
        )
        # Both orders reserve while the last seat is still free.
        stale_reservation = self.quota.reserve_for_slate(self.schedule_id, slate_size=2, override_total_slots=1)
        self.assertEqual(stale_reservation.slots_by_tier.get("debut_indie"), 1)

        winner = self._debut_slate("req_race_win", "usr_w", "w")
        loser = self._debut_slate("req_race_lose", "usr_l", "l")
        self.journal.commit_slate(winner, "2026-12-04T10:00:00Z", "cat-v1", "spacing-v1", stale_reservation)

        with self.assertRaises(QuotaOverdraftError):
            self.journal.commit_slate(loser, "2026-12-04T10:05:00Z", "cat-v1", "spacing-v1", stale_reservation)

        budgets = {b.tier_id: b for b in self.quota.load_budgets(self.schedule_id)}
        self.assertEqual(budgets["debut_indie"].consumed_budget, 1)
        self.assertEqual(budgets["debut_indie"].remaining_budget, 0)
        self.assertEqual(self._journal_count(), 1)
        self.assertEqual(self._exposure_count(), 2)  # only the winner's two tracks
        self.assertIsNone(self.journal.replay_by_request_id("req_race_lose"))
        report = self.journal.reconcile(self.schedule_id)
        self.assertTrue(report.all_checks_passed, report.discrepancies)

    def test_concurrent_last_slot_race_exactly_one_commit_lands(self) -> None:
        self.quota.seed_schedule(
            {
                "schedule_id": self.schedule_id,
                "budget_version": 1,
                "tiers": [
                    {"tier_id": "debut_indie", "weight": 1.0, "initial_budget": 1},
                    {"tier_id": "rising_indie", "weight": 0.0, "initial_budget": 0},
                ],
            },
            overwrite=True,
        )
        reservation = self.quota.reserve_for_slate(self.schedule_id, slate_size=2, override_total_slots=1)
        barrier = threading.Barrier(2)
        outcomes: dict[str, object] = {}

        def _racer(name: str, request_id: str) -> None:
            slate = self._debut_slate(request_id, f"usr_{name}", name)
            barrier.wait(timeout=10)
            try:
                receipt = self.journal.commit_slate(
                    slate, "2026-12-04T10:00:00Z", "cat-v1", "spacing-v1", reservation
                )
                outcomes[name] = receipt
            except QuotaOverdraftError as exc:
                outcomes[name] = exc

        threads = [
            threading.Thread(target=_racer, args=("alpha", "req_race_alpha")),
            threading.Thread(target=_racer, args=("beta", "req_race_beta")),
        ]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=30)

        receipts = [o for o in outcomes.values() if not isinstance(o, QuotaOverdraftError)]
        failures = [o for o in outcomes.values() if isinstance(o, QuotaOverdraftError)]
        self.assertEqual(len(receipts), 1, f"expected exactly one winner, got {outcomes}")
        self.assertEqual(len(failures), 1, f"expected exactly one overdraft loser, got {outcomes}")

        budgets = {b.tier_id: b for b in self.quota.load_budgets(self.schedule_id)}
        self.assertEqual(budgets["debut_indie"].consumed_budget, 1)
        self.assertEqual(budgets["debut_indie"].remaining_budget, 0)
        self.assertEqual(self._journal_count(), 1)
        self.assertEqual(self._exposure_count(), 2)
        self.assertTrue(self.journal.reconcile(self.schedule_id).all_checks_passed)

    # ---- 3. Crash mid-commit: all-or-nothing rollback, then clean retry ----

    def test_mid_commit_crash_rolls_back_quota_exposures_and_journal(self) -> None:
        slate = self._debut_slate("req_crash", "usr_crash", "c")
        reservation = self.quota.reserve_for_slate(self.schedule_id, slate_size=2, override_total_slots=1)

        with mock.patch(
            "music_mix_rerank.playlist_slate_journal.service.insert_slate_journal_rows",
            side_effect=RuntimeError("simulated crash after quota decrement"),
        ):
            with self.assertRaises(RuntimeError):
                self.journal.commit_slate(slate, "2026-12-04T10:00:00Z", "cat-v1", "spacing-v1", reservation)

        budgets = {b.tier_id: b for b in self.quota.load_budgets(self.schedule_id)}
        self.assertEqual(budgets["debut_indie"].consumed_budget, 0)
        self.assertEqual(budgets["debut_indie"].remaining_budget, 10)
        self.assertEqual(self._journal_count(), 0)
        self.assertEqual(self._exposure_count(), 0)
        conn = self.db.connect()
        try:
            ledger_rows = int(conn.execute("SELECT COUNT(*) AS c FROM indie_quota_ledger").fetchone()["c"])
        finally:
            conn.close()
        self.assertEqual(ledger_rows, 0)

        # Recovery: the same request retries and commits cleanly.
        receipt = self.journal.commit_slate(slate, "2026-12-04T10:00:00Z", "cat-v1", "spacing-v1", reservation)
        self.assertEqual(receipt.total_tracks, 2)
        self.assertTrue(self.journal.reconcile(self.schedule_id).all_checks_passed)

    def test_crash_after_commit_before_snapshot_recovers_original_order(self) -> None:
        slate = _slate(
            "req_snaploss",
            "usr_snap",
            [
                _item(1, "trk_s1", "art_s1", is_indie=True, indie_tier="debut_indie", quota_filled=True),
                _item(2, "trk_s2", "art_s2"),
                _item(3, "trk_s3", "art_s3"),
            ],
        )
        reservation = self.quota.reserve_for_slate(self.schedule_id, slate_size=3, override_total_slots=1)

        # Process dies after the WAL commit but before the snapshot write completes.
        with mock.patch.object(
            PlaylistSlateJournalService, "_write_snapshot", side_effect=RuntimeError("simulated power loss")
        ):
            with self.assertRaises(RuntimeError):
                self.journal.commit_slate(slate, "2026-12-04T10:00:00Z", "cat-v1", "spacing-v1", reservation)
        self.assertEqual(list(self.snapshot_dir.glob("*.json")), [])

        # Recovery: retrying the same request returns the original receipt and rebuilds the snapshot.
        receipt = self.journal.receipt_for_request("req_snaploss")
        assert receipt is not None
        self.assertEqual(receipt.total_tracks, 3)
        self.assertIsNotNone(receipt.snapshot_path)
        snapshot_file = Path(str(receipt.snapshot_path))
        self.assertTrue(snapshot_file.is_file())
        payload = json.loads(snapshot_file.read_text(encoding="utf-8"))
        self.assertEqual([i["track_id"] for i in payload["slate"]["items"]], ["trk_s1", "trk_s2", "trk_s3"])

        replay = self.journal.replay_slate(receipt.slate_id)
        assert replay is not None
        self.assertEqual([i["track_id"] for i in replay.items], ["trk_s1", "trk_s2", "trk_s3"])
        self.assertTrue(self.journal.reconcile(self.schedule_id).all_checks_passed)

    # ---- 4. One-sided records: journal is authoritative; complete or refund the other side ----

    def test_orphan_ledger_deduction_is_refunded(self) -> None:
        # Simulated legacy crash: quota deducted + ledger rows written, journal never landed.
        self.quota.commit_consumption(
            schedule_id=self.schedule_id,
            slate_id="slate_ghost",
            allocated_by_tier={"debut_indie": 2, "rising_indie": 0},
            consumed_by_tier={"debut_indie": 2, "rising_indie": 0},
        )
        before = self.journal.reconcile(self.schedule_id)
        self.assertFalse(before.all_checks_passed)
        self.assertEqual(before.orphan_ledger_slates, ("slate_ghost",))

        report = self.journal.repair_one_sided_records(self.schedule_id)
        self.assertEqual(report.authoritative_side, "slate_journal")
        self.assertEqual(len(report.actions), 1)
        self.assertEqual(report.actions[0].action, "refunded_orphan_deduction")
        self.assertEqual(report.actions[0].refunded_by_tier, {"debut_indie": 2})
        self.assertTrue(report.post_repair_all_checks_passed)

        budgets = {b.tier_id: b for b in self.quota.load_budgets(self.schedule_id)}
        self.assertEqual(budgets["debut_indie"].consumed_budget, 0)
        self.assertEqual(budgets["debut_indie"].remaining_budget, 10)
        self.assertTrue(self.journal.reconcile(self.schedule_id).all_checks_passed)

    def test_missing_deduction_is_completed_from_journal_payload(self) -> None:
        slate = _slate(
            "req_half",
            "usr_half",
            [
                _item(1, "trk_h1", "art_h1", is_indie=True, indie_tier="debut_indie", quota_filled=True),
                _item(2, "trk_h2", "art_h2", is_indie=True, indie_tier="rising_indie", quota_filled=True),
                _item(3, "trk_h3", "art_h3"),
            ],
        )
        reservation = self.quota.reserve_for_slate(self.schedule_id, slate_size=3, override_total_slots=2)
        receipt = self.journal.commit_slate(slate, "2026-12-04T10:00:00Z", "cat-v1", "spacing-v1", reservation)

        # Simulated loss of the deduction side: ledger rows gone, budgets restored.
        with self.db.transaction(immediate=True) as conn:
            conn.execute("DELETE FROM indie_quota_ledger WHERE slate_id = ?", (receipt.slate_id,))
            conn.execute(
                """
                UPDATE indie_quota_budgets
                SET consumed_budget = 0, remaining_budget = initial_budget
                WHERE schedule_id = ?
                """,
                (self.schedule_id,),
            )
        before = self.journal.reconcile(self.schedule_id)
        self.assertFalse(before.all_checks_passed)
        self.assertEqual(before.unledgered_slates, (receipt.slate_id,))

        report = self.journal.repair_one_sided_records(self.schedule_id)
        self.assertEqual(len(report.actions), 1)
        self.assertEqual(report.actions[0].action, "completed_missing_deduction")
        self.assertEqual(report.actions[0].completed_by_tier, {"debut_indie": 1, "rising_indie": 1})
        self.assertTrue(report.post_repair_all_checks_passed)

        budgets = {b.tier_id: b for b in self.quota.load_budgets(self.schedule_id)}
        self.assertEqual(budgets["debut_indie"].consumed_budget, 1)
        self.assertEqual(budgets["rising_indie"].consumed_budget, 1)
        self.assertTrue(self.journal.reconcile(self.schedule_id).all_checks_passed)

    def test_unrepairable_completion_is_reported_unresolved(self) -> None:
        slate = self._debut_slate("req_stuck", "usr_stuck", "s")
        reservation = self.quota.reserve_for_slate(self.schedule_id, slate_size=2, override_total_slots=1)
        receipt = self.journal.commit_slate(slate, "2026-12-04T10:00:00Z", "cat-v1", "spacing-v1", reservation)

        # Deduction side lost AND the tier budget was independently drained to zero.
        with self.db.transaction(immediate=True) as conn:
            conn.execute("DELETE FROM indie_quota_ledger WHERE slate_id = ?", (receipt.slate_id,))
            conn.execute(
                """
                UPDATE indie_quota_budgets
                SET consumed_budget = initial_budget, remaining_budget = 0
                WHERE schedule_id = ? AND tier_id = 'debut_indie'
                """,
                (self.schedule_id,),
            )
        report = self.journal.repair_one_sided_records(self.schedule_id)
        self.assertEqual(report.actions, ())
        self.assertEqual(len(report.unresolved), 1)
        self.assertIn(receipt.slate_id, report.unresolved[0])
        self.assertFalse(report.post_repair_all_checks_passed)


class TestPipelineAndHttpRobustness(unittest.TestCase):
    """End-to-end idempotency and conflict mapping through the existing rerank entry points."""

    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory(prefix="test_robust_e2e_")
        self.root = Path(self.tmp.name)
        self.db_path = self.root / "e2e.sqlite3"
        self.policy = load_mix_policy()

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def _pipeline_payload(self, request_id: str, listener_id: str) -> dict:
        return {
            "request_id": request_id,
            "listener_id": listener_id,
            "request_ts": "2026-12-04T10:00:00Z",
            "target_mood": "calm_night",
            "slate_size": 8,
            "blocked_artists": ["art_muted_star"],
            "listener_acoustic_profile": dict(self.policy["acoustic_affinity"]["corpus_mean"]),
        }

    def test_pipeline_retry_returns_original_playlist_without_new_consumption(self) -> None:
        db = PlaylistDatabase(self.db_path)
        seeded = seed_workspace_state(db, self.policy, DEFAULT_DATA_DIR, overwrite_quota=True)
        payload = self._pipeline_payload("req_pipe_idem", "usr_7781")

        first = run_playlist_pipeline(
            request_payload=payload,
            tracks=seeded["tracks"],
            schedule_id=seeded["schedule_id"],
            db=db,
            policy=self.policy,
            snapshot_dir=self.root / "snapshots",
            catalog_version=seeded["catalog_version"],
        )
        self.assertNotIn("idempotent_replay", first)
        first_order = [i["track_id"] for i in first["solved_slate"]["items"]]
        consumed_first = first["reconciliation"]["quota_consumed"]
        exposures_first = first["reconciliation"]["exposure_count"]

        second = run_playlist_pipeline(
            request_payload=payload,
            tracks=seeded["tracks"],
            schedule_id=seeded["schedule_id"],
            db=db,
            policy=self.policy,
            snapshot_dir=self.root / "snapshots",
            catalog_version=seeded["catalog_version"],
        )
        self.assertTrue(second["idempotent_replay"])
        self.assertEqual(
            [i["track_id"] for i in second["solved_slate"]["items"]],
            first_order,
            "retry must return the originally committed track order",
        )
        self.assertEqual(second["commit_receipt"]["slate_id"], first["commit_receipt"]["slate_id"])
        self.assertEqual(second["commit_receipt"]["budget_version"], first["commit_receipt"]["budget_version"])
        self.assertEqual(second["reconciliation"]["quota_consumed"], consumed_first)
        self.assertEqual(second["reconciliation"]["exposure_count"], exposures_first)
        self.assertTrue(second["reconciliation"]["all_checks_passed"])

    def test_pipeline_last_slot_race_one_200_one_overdraft(self) -> None:
        db = PlaylistDatabase(self.db_path)
        quota_svc = IndieQuotaService.from_policy_dict(db, self.policy)
        # Only one indie seat left in the entire schedule.
        quota_svc.seed_schedule(
            {
                "schedule_id": "indie_q4_week49",
                "budget_version": 1,
                "tiers": [
                    {"tier_id": "debut_indie", "weight": 1.0, "initial_budget": 1},
                    {"tier_id": "rising_indie", "weight": 0.0, "initial_budget": 0},
                    {"tier_id": "regional_indie", "weight": 0.0, "initial_budget": 0},
                ],
            },
            overwrite=True,
        )
        seeded = seed_workspace_state(db, self.policy, DEFAULT_DATA_DIR, overwrite_quota=False)

        # Hold both pipelines after reservation but before commit so both believe the seat is free.
        barrier = threading.Barrier(2)
        original_solve = MoodDiversitySolverService.solve_playlist

        def _gated_solve(self_svc, *args, **kwargs):
            barrier.wait(timeout=20)
            return original_solve(self_svc, *args, **kwargs)

        outcomes: dict[str, object] = {}

        def _run(name: str, request_id: str, listener_id: str) -> None:
            try:
                outcomes[name] = run_playlist_pipeline(
                    request_payload=self._pipeline_payload(request_id, listener_id),
                    tracks=seeded["tracks"],
                    schedule_id=seeded["schedule_id"],
                    db=db,
                    policy=self.policy,
                    snapshot_dir=self.root / "snapshots",
                    catalog_version=seeded["catalog_version"],
                )
            except QuotaOverdraftError as exc:
                outcomes[name] = exc

        with mock.patch.object(MoodDiversitySolverService, "solve_playlist", _gated_solve):
            threads = [
                threading.Thread(target=_run, args=("a", "req_pipe_race_a", "usr_7781")),
                threading.Thread(target=_run, args=("b", "req_pipe_race_b", "usr_9024")),
            ]
            for t in threads:
                t.start()
            for t in threads:
                t.join(timeout=60)

        winners = [o for o in outcomes.values() if not isinstance(o, QuotaOverdraftError)]
        losers = [o for o in outcomes.values() if isinstance(o, QuotaOverdraftError)]
        self.assertEqual(len(winners), 1, f"expected exactly one landed order, got {outcomes}")
        self.assertEqual(len(losers), 1, f"expected exactly one overdraft, got {outcomes}")

        quota_audit = quota_svc.audit_conservation(seeded["schedule_id"])
        self.assertEqual(quota_audit.total_consumed, 1)
        self.assertEqual(quota_audit.total_remaining, 0)
        self.assertTrue(quota_audit.conserved)

    def test_http_retry_same_request_and_conflict_mapping(self) -> None:
        body = {
            "request_id": "http_retry_1",
            "listener_id": "usr_7781",
            "request_ts": "2026-12-04T10:00:00Z",
            "slate_size": 6,
            "blocked_artists": ["art_muted_star"],
        }
        status_1, resp_1 = dispatch("POST", "/api/v1/rerank", body, db_path=self.db_path)
        self.assertEqual(status_1, 200)
        self.assertNotIn("idempotent_replay", resp_1)

        status_2, resp_2 = dispatch("POST", "/api/v1/rerank", body, db_path=self.db_path)
        self.assertEqual(status_2, 200)
        self.assertTrue(resp_2["idempotent_replay"])
        self.assertEqual(resp_2["commit_receipt"]["slate_id"], resp_1["commit_receipt"]["slate_id"])
        self.assertEqual(
            [i["track_id"] for i in resp_2["solved_slate"]["items"]],
            [i["track_id"] for i in resp_1["solved_slate"]["items"]],
        )
        self.assertEqual(resp_2["reconciliation"]["quota_consumed"], resp_1["reconciliation"]["quota_consumed"])
        self.assertEqual(resp_2["reconciliation"]["exposure_count"], resp_1["reconciliation"]["exposure_count"])

        # Quota overdraft surfaces as HTTP 409 conflict, not a generic 400/500.
        with mock.patch(
            "music_mix_rerank.api.run_playlist_pipeline",
            side_effect=QuotaOverdraftError("indie_q4_week49", "debut_indie", 1, 0),
        ):
            status_3, resp_3 = dispatch(
                "POST",
                "/api/v1/rerank",
                {**body, "request_id": "http_conflict_1"},
                db_path=self.db_path,
            )
        self.assertEqual(status_3, 409)
        self.assertEqual(resp_3["error"], "quota_overdraft")
        self.assertEqual(resp_3["tier_id"], "debut_indie")

    def test_http_journal_repair_route(self) -> None:
        status, body = dispatch("POST", "/api/v1/journal/repair", {}, db_path=self.db_path)
        self.assertEqual(status, 200)
        self.assertIn("repair", body)
        self.assertEqual(body["repair"]["authoritative_side"], "slate_journal")
        self.assertTrue(body["repair"]["post_repair_all_checks_passed"])


if __name__ == "__main__":
    unittest.main()
