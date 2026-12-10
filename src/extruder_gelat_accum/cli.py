"""Command-line interface for extruder gelatinization alignment, benchmarks, and HTTP serving."""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Sequence

from extruder_gelat_accum.gelat_parity_probe import GelatParityProbe
from extruder_gelat_accum.http_api import create_http_server
from extruder_gelat_accum.pipeline import ExtruderGelatPipeline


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
