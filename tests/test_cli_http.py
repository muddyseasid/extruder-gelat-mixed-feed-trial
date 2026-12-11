"""Unit tests for CLI subcommands and HTTP API endpoints."""

from __future__ import annotations

import json
import threading
import unittest
from urllib.request import urlopen

from extruder_gelat_accum.cli import execute_cli
from extruder_gelat_accum.extrude_ver_ledger import build_default_rule_version
from extruder_gelat_accum.gelat_parity_probe import generate_synthetic_extruder_lot
from extruder_gelat_accum.http_api import (
    API_PREFIX,
    ExtruderHttpRouter,
    create_http_server,
)
from extruder_gelat_accum.pipeline import ExtruderGelatPipeline


class TestCliAndHttpApi(unittest.TestCase):
    def test_cli_accept_passes_both_acceptance_items(self) -> None:
        code, payload = execute_cli(["accept", "--count", "40", "--seed", "9908"])
        self.assertEqual(code, 0)
        assert payload is not None
        self.assertTrue(payload["all_passed"])
        acc1 = payload["acceptance_1_multi_species"]
        acc2 = payload["acceptance_2_changeover"]
        self.assertTrue(acc1["passed"])
        self.assertTrue(acc1["species_isolation"]["passed"])
        self.assertTrue(acc1["masked_rows_zero_contribution"])
        self.assertTrue(acc1["shadow_trial_no_production_contamination"])
        self.assertTrue(acc2["passed"])
        self.assertEqual(acc2["chosen_strategy"], "long_window")
        self.assertTrue(acc2["evidence_persisted"])
        self.assertTrue(acc2["latency_budget_ok"])
        self.assertTrue(acc2["memory_budget_ok"])
        self.assertTrue(payload["concurrent_changeover_single_winner"])

    def test_cli_demo_and_run_alias_succeed_with_parity_summary(self) -> None:
        code, payload = execute_cli(["demo", "--count", "24", "--seed", "9908"])
        self.assertEqual(code, 0)
        assert payload is not None
        self.assertTrue(payload["parity_all_passed"])
        self.assertLessEqual(float(payload["parity_max_delta"]), 1e-12)
        self.assertEqual(payload["active_version"], "cond-v1")

        code_run, payload_run = execute_cli(["run", "--count", "16", "--seed", "9908"])
        self.assertEqual(code_run, 0)
        assert payload_run is not None
        self.assertTrue(payload_run["parity_all_passed"])

    def test_cli_bench_reports_throughput_and_memory(self) -> None:
        code, payload = execute_cli(["bench", "--items", "100", "--batches", "5"])
        self.assertEqual(code, 0)
        assert payload is not None
        self.assertEqual(payload["items"], 100)
        self.assertGreater(float(payload["throughput_items_per_sec"]), 0.0)
        self.assertGreater(float(payload["peak_memory_kb"]), 0.0)

    def test_cli_fault_replay_and_fuzz_alias_pass(self) -> None:
        code, payload = execute_cli(["fault-replay", "--seed", "9908"])
        self.assertEqual(code, 0)
        assert payload is not None
        self.assertTrue(payload["all_passed"])
        self.assertTrue(payload["conflict_caught"])
        self.assertTrue(payload["rollback_isolated"])

        code_fuzz, payload_fuzz = execute_cli(["fuzz", "--seed", "19"])
        self.assertEqual(code_fuzz, 0)
        assert payload_fuzz is not None
        self.assertTrue(payload_fuzz["all_passed"])

    def test_http_healthz_routes_and_unknown_404(self) -> None:
        pipeline = ExtruderGelatPipeline(":memory:")
        try:
            router = ExtruderHttpRouter(pipeline)
            st_h, body_h = router.dispatch("GET", "/healthz")
            self.assertEqual(st_h, 200)
            self.assertEqual(body_h["status"], "ok")

            st_r, body_r = router.dispatch("GET", "/routes")
            self.assertEqual(st_r, 200)
            self.assertEqual(body_r["prefix"], API_PREFIX)
            self.assertGreaterEqual(len(body_r["routes"]), 6)

            st_404, body_404 = router.dispatch("GET", "/api/v1/extruder/nonexistent")
            self.assertEqual(st_404, 404)
            self.assertEqual(body_404["error"], "not_found")
        finally:
            pipeline.close()

    def test_http_lots_ledger_and_audit_flow_with_idempotency(self) -> None:
        pipeline = ExtruderGelatPipeline(":memory:")
        try:
            router = ExtruderHttpRouter(pipeline)
            wm = 1_735_000_000_000
            raw = generate_synthetic_extruder_lot(count=18, watermark_ts_ms=wm, seed=9908)
            req = json.dumps(
                {
                    "lot_key": "LOT-HTTP-01",
                    "watermark_ts_ms": wm,
                    "samples": [s.to_dict() for s in raw],
                }
            ).encode("utf-8")

            st1, b1 = router.dispatch("POST", f"{API_PREFIX}/lots", req)
            self.assertEqual(st1, 200)
            self.assertFalse(b1["already_committed"])
            self.assertGreater(b1["active_count"], 0)
            self.assertEqual(b1["quarantined_count"], 1)
            self.assertEqual(b1["future_rejected_count"], 1)

            st2, b2 = router.dispatch("POST", f"{API_PREFIX}/lots", req)
            self.assertEqual(st2, 200)
            self.assertTrue(b2["already_committed"])

            st_l, body_l = router.dispatch("GET", f"{API_PREFIX}/ledger")
            self.assertEqual(st_l, 200)
            self.assertEqual(body_l["active_version"]["version_id"], "cond-v1")

            st_a, body_a = router.dispatch("GET", f"{API_PREFIX}/audit?limit=5")
            self.assertEqual(st_a, 200)
            self.assertEqual(body_a["ledger"]["committed_lots"], 1)
        finally:
            pipeline.close()

    def test_http_rollback_and_optimistic_lock_conflict_status(self) -> None:
        pipeline = ExtruderGelatPipeline(":memory:")
        try:
            pipeline.upgrade_version(build_default_rule_version("cond-v2", 2))
            router = ExtruderHttpRouter(pipeline)

            bad_req = json.dumps(
                {"target_version_id": "cond-v1", "expected_version_seq": 1}
            ).encode("utf-8")
            st_conflict, body_conflict = router.dispatch(
                "POST", f"{API_PREFIX}/rollback", bad_req
            )
            self.assertEqual(st_conflict, 409)
            self.assertEqual(body_conflict["error"], "version_conflict")

            ok_req = json.dumps(
                {"target_version_id": "cond-v1", "expected_version_seq": 2}
            ).encode("utf-8")
            st_ok, body_ok = router.dispatch("POST", f"{API_PREFIX}/rollback", ok_req)
            self.assertEqual(st_ok, 200)
            self.assertEqual(body_ok["active_version"]["version_id"], "cond-v1")
        finally:
            pipeline.close()

    def test_http_shadow_endpoint_isolates_production_torque(self) -> None:
        pipeline = ExtruderGelatPipeline(":memory:")
        try:
            router = ExtruderHttpRouter(pipeline)
            wm = 1_735_000_000_000
            raw = generate_synthetic_extruder_lot(count=10, watermark_ts_ms=wm, include_noise=False)
            req = json.dumps(
                {
                    "lot_key": "LOT-SHADOW-01",
                    "watermark_ts_ms": wm,
                    "trial_rule": {
                        "version_id": "cond-trial-1",
                        "gelat_baseline": 84.5,
                        "moisture_baseline": 26.2,
                        "gelat_scale": 4.0,
                        "moisture_scale": 2.5,
                    },
                    "samples": [s.to_dict() for s in raw],
                }
            ).encode("utf-8")
            status, body = router.dispatch("POST", f"{API_PREFIX}/shadow", req)
            self.assertEqual(status, 200)
            self.assertTrue(body["evaluation"]["production_untouched"])
            self.assertTrue(body["evaluation"]["shadow_isolated"])
            self.assertEqual(body["production_step_count_after"], 0)

            st_ledger, ledger = router.dispatch("GET", f"{API_PREFIX}/ledger")
            self.assertEqual(st_ledger, 200)
            self.assertEqual(ledger["shadow_version_id"], body["evaluation"]["shadow_version_id"])
        finally:
            pipeline.close()

    def test_http_changeover_endpoint_arbitrates_and_persists(self) -> None:
        pipeline = ExtruderGelatPipeline(":memory:")
        try:
            router = ExtruderHttpRouter(pipeline)
            req = json.dumps({"lot_key": "CO-HTTP-1"}).encode("utf-8")
            status, body = router.dispatch("POST", f"{API_PREFIX}/changeover", req)
            self.assertEqual(status, 200)
            self.assertEqual(body["record"]["strategy"], "long_window")
            self.assertIn("digest", body["record"])
            self.assertIn("evidence", body["record"])

            st_audit, audit = router.dispatch("GET", f"{API_PREFIX}/audit?limit=5")
            self.assertEqual(st_audit, 200)
            self.assertTrue(audit["ledger"]["recent_changeovers"])
        finally:
            pipeline.close()

    def test_ephemeral_localhost_http_server_healthz_smoke(self) -> None:
        pipeline = ExtruderGelatPipeline(":memory:")
        server = create_http_server("127.0.0.1", 0, pipeline)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with urlopen(f"http://127.0.0.1:{port}/healthz", timeout=2) as resp:
                self.assertEqual(resp.status, 200)
                data = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(data["status"], "ok")
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)
            pipeline.close()


if __name__ == "__main__":
    unittest.main()
