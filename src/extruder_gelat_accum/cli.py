"""Command-line interface for extruder gelatinization alignment, benchmarks, and HTTP serving."""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Sequence

from extruder_gelat_accum.gelat_parity_probe import (
    GelatParityProbe,
    generate_synthetic_extruder_lot,
)
from extruder_gelat_accum.http_api import create_http_server
from extruder_gelat_accum.pipeline import ExtruderGelatPipeline


def run_acceptance(seed: int = 9908, count: int = 48) -> dict[str, object]:
    """Verify the multi-species changeover acceptance items jointly.

    Acceptance 1 — mixed-species isolation:
      * aqua/livestock mixed lot equals each species processed as its own whole batch;
      * PAD/PURGE/sentinel/future masked rows contribute exactly zero per species;
      * a trial recipe accumulates in an isolated shadow slot without moving the
        production step_count or cumulative_params;
      * concurrent changeover writers produce exactly one winner (optimistic lock reproduces).

    Acceptance 2 — changeover ruling:
      * long-window (low waste, slow changeover) vs fast-cut (fast, mixing risk) is
        arbitrated with the unsafe fast cut disqualified, and the ruling is persisted
        with evidence and a stable digest;
      * changeover ruling latency stays within budget and puffing memory stays in budget.
    """
    from dataclasses import replace

    import threading

    from extruder_gelat_accum.extrude_ver_ledger import (
        ExtrudeVersionLedger,
        LedgerConflictError,
        build_default_rule_version,
    )

    wm = 1_735_000_000_000
    probe = GelatParityProbe()
    raw = generate_synthetic_extruder_lot(
        count=count, watermark_ts_ms=wm, seed=seed, include_noise=False
    )
    noisy = generate_synthetic_extruder_lot(
        count=count, watermark_ts_ms=wm, seed=seed, include_noise=True
    )
    mixed = [
        replace(row, species="AQUA" if idx % 2 == 0 else "LIVESTOCK")
        for idx, row in enumerate(raw)
    ]
    mixed_noisy = [
        replace(row, species="AQUA" if idx % 2 == 0 else "LIVESTOCK")
        for idx, row in enumerate(noisy)
    ]

    # --- Acceptance 1a: species isolation equals independent whole batches ---
    species_report = probe.run_species_isolation_parity(mixed, watermark_ts_ms=wm)

    pipeline = ExtruderGelatPipeline(":memory:")
    try:
        clean_summary = pipeline.process_lot("ACCEPT-CLEAN", mixed, watermark_ts_ms=wm)
        noisy_summary = pipeline.process_lot("ACCEPT-NOISY", mixed_noisy, watermark_ts_ms=wm)
        clean_by_species = {a.species_id: a for a in clean_summary.species_alignments}
        noisy_by_species = {a.species_id: a for a in noisy_summary.species_alignments}
        mask_ok = True
        for species_id, clean_alignment in clean_by_species.items():
            noisy_alignment = noisy_by_species.get(species_id)
            if noisy_alignment is None:
                mask_ok = False
                break
            delta = max(
                (abs(a - b) for a, b in zip(clean_alignment.mean_gradient,
                                            noisy_alignment.mean_gradient)),
                default=0.0,
            )
            if delta > 1e-12 or clean_alignment.digest != noisy_alignment.digest:
                mask_ok = False
        mask_zero_contribution = (
            mask_ok and noisy_summary.masked_count >= 1
            and noisy_summary.future_rejected_count >= 1
        )

        # --- Acceptance 1b: shadow trial does not move production torque ---
        before = pipeline.accumulator.snapshot()
        trial = build_default_rule_version("cond-trial-accept", 2)
        shadow_result = pipeline.evaluate_shadow_recipe(
            trial, "ACCEPT-TRIAL", mixed, watermark_ts_ms=wm
        )
        after = pipeline.accumulator.snapshot()
        shadow_ok = (
            shadow_result["evaluation"]["production_untouched"]
            and shadow_result["evaluation"]["shadow_isolated"]
            and before.step_count == after.step_count
            and before.cumulative_params == after.cumulative_params
        )

        # --- Acceptance 2: changeover ruling + evidence persisted ---
        ruling = pipeline.arbitrate_changeover("ACCEPT-CHANGEOVER")
        audit = pipeline.audit_report()
    finally:
        pipeline.close()

    species_ok = bool(species_report["all_passed"])
    changeover_record = ruling["record"]
    evidence = changeover_record["evidence"]
    changeover_ok = (
        changeover_record["strategy"] == "long_window"
        and evidence["scores"]["long_window"] < evidence["scores"]["fast_cut"]
        and "fast_cut" in evidence["disqualifications"]
    )
    evidence_persisted = bool(audit["ledger"]["recent_changeovers"])

    # --- Acceptance 2b: changeover ruling latency + puffing memory budget ---
    bench = probe.run_streaming_benchmark(items=max(120, count * 2), batches=8, seed=seed)
    latency_ok = bench.p95_batch_ms < 250.0
    memory_ok = bench.memory_growth_ratio < 6.0

    # --- Acceptance 1c: concurrent changeover writers, exactly one winner ---
    ledger = ExtrudeVersionLedger(":memory:")
    outcomes: list[str] = []
    lock = threading.Lock()
    try:
        base = ledger.get_active_version()

        def _attempt(name: str) -> None:
            try:
                ledger.register_and_activate_version(
                    build_default_rule_version(name, 2),
                    expected_version_seq=base.version_seq,
                )
                result = "ok"
            except LedgerConflictError:
                result = "conflict"
            with lock:
                outcomes.append(result)

        threads = [
            threading.Thread(target=_attempt, args=(f"cond-accept-{i}",))
            for i in range(3)
        ]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=5)
    finally:
        ledger.close()
    concurrent_ok = outcomes.count("ok") == 1 and outcomes.count("conflict") == 2

    group1_ok = species_ok and mask_zero_contribution and shadow_ok
    group2_ok = changeover_ok and evidence_persisted and latency_ok and memory_ok
    all_ok = group1_ok and group2_ok and concurrent_ok

    return {
        "acceptance_1_multi_species": {
            "passed": group1_ok,
            "species_isolation": {
                "passed": species_ok,
                "max_species_delta": species_report["max_species_delta"],
                "species": species_report["species"],
            },
            "masked_rows_zero_contribution": mask_zero_contribution,
            "shadow_trial_no_production_contamination": shadow_ok,
        },
        "acceptance_2_changeover": {
            "passed": group2_ok,
            "chosen_strategy": changeover_record["strategy"],
            "scores": evidence["scores"],
            "disqualifications": evidence["disqualifications"],
            "digest": changeover_record["digest"],
            "evidence_persisted": evidence_persisted,
            "p95_batch_ms": bench.p95_batch_ms,
            "latency_budget_ok": latency_ok,
            "memory_growth_ratio": bench.memory_growth_ratio,
            "memory_budget_ok": memory_ok,
        },
        "concurrent_changeover_single_winner": concurrent_ok,
        "all_passed": all_ok,
    }


def build_arg_parser() -> argparse.ArgumentParser:
    """Construct the top-level CLI parser with demo, bench, fault-replay, and serve."""
    parser = argparse.ArgumentParser(
        prog="extruder_gelat_accum",
        description="Feed extruder die-plate gelatinization micro-batch gradient alignment CLI",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    demo_cmd = sub.add_parser(
        "demo",
        aliases=["run"],
        help="Run end-to-end synthetic extruder lot alignment and 6-mode parity check",
    )
    demo_cmd.add_argument("--count", type=int, default=48, help="Synthetic active sample count")
    demo_cmd.add_argument("--seed", type=int, default=9908, help="Deterministic RNG seed")
    demo_cmd.add_argument("--db", type=str, default=":memory:", help="SQLite ledger path")

    bench_cmd = sub.add_parser(
        "bench",
        help="Measure streaming throughput, P95 latency, and tracemalloc O(N) memory",
    )
    bench_cmd.add_argument("--items", type=int, default=800, help="Total streaming items")
    bench_cmd.add_argument("--batches", type=int, default=16, help="Number of micro-batches")
    bench_cmd.add_argument("--seed", type=int, default=9908, help="Deterministic RNG seed")

    replay_cmd = sub.add_parser(
        "fault-replay",
        aliases=["fuzz"],
        help="Verify 6-mode parity, optimistic-lock conflicts, rollback isolation, and retraction",
    )
    replay_cmd.add_argument("--seed", type=int, default=9908, help="Deterministic RNG seed")

    serve_cmd = sub.add_parser(
        "serve",
        help="Start the stdlib ThreadingHTTPServer exposing /api/v1/extruder endpoints",
    )
    serve_cmd.add_argument("--host", type=str, default="0.0.0.0", help="Bind host address")
    serve_cmd.add_argument("--port", type=int, default=8000, help="Bind TCP port")
    serve_cmd.add_argument(
        "--db",
        type=str,
        default=os.environ.get("EXTRUDER_DB_PATH", ":memory:"),
        help="SQLite WAL ledger file path",
    )

    accept_cmd = sub.add_parser(
        "accept",
        help="Verify mixed-species isolation and changeover acceptance together",
    )
    accept_cmd.add_argument("--seed", type=int, default=9908, help="Deterministic RNG seed")
    accept_cmd.add_argument("--count", type=int, default=48, help="Samples per acceptance lot")
    return parser


def execute_cli(argv: Sequence[str] | None = None) -> tuple[int, dict[str, object] | None]:
    """Execute a CLI subcommand and return (exit_code, structured_json_result)."""
    parser = build_arg_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.command in ("demo", "run"):
        pipeline = ExtruderGelatPipeline(db_path=args.db)
        try:
            result = pipeline.run_demo(count=args.count, seed=args.seed)
        finally:
            pipeline.close()
        return (0 if result["parity_all_passed"] else 1), result

    if args.command == "bench":
        probe = GelatParityProbe()
        report = probe.run_streaming_benchmark(
            items=args.items,
            batches=args.batches,
            seed=args.seed,
        )
        return 0, report.to_dict()

    if args.command in ("fault-replay", "fuzz"):
        probe = GelatParityProbe()
        report = probe.run_fault_replay(seed=args.seed)
        return (0 if report.all_passed else 1), report.to_dict()

    if args.command == "serve":
        pipeline = ExtruderGelatPipeline(db_path=args.db)
        server = create_http_server(host=args.host, port=args.port, pipeline=pipeline)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            server.server_close()
            pipeline.close()
        return 0, None

    if args.command == "accept":
        result = run_acceptance(seed=args.seed, count=args.count)
        return (0 if result["all_passed"] else 1), result

    parser.error(f"Unsupported command: {args.command}")
    return 2, None


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point printing structured JSON diagnostics to stdout."""
    exit_code, payload = execute_cli(argv)
    if payload is not None:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
