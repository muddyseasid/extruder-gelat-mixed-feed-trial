"""Package module entry point (`python3 -m extruder_gelat_accum`)."""

from __future__ import annotations

import os
import sys
from typing import Sequence

from extruder_gelat_accum.cli import main


def resolve_default_argv(raw_argv: Sequence[str]) -> list[str]:
    """Provide a safe default `demo` command when invoked without explicit arguments."""
    if raw_argv:
        return list(raw_argv)
    default_cmd = os.environ.get("EXTRUDER_DEFAULT_CMD", "demo").strip()
    if default_cmd in {"demo", "run", "bench", "fault-replay", "fuzz"}:
        return [default_cmd]
    return ["demo"]


def run_entrypoint(raw_argv: Sequence[str] | None = None) -> int:
    """Run the CLI entrypoint with normalized arguments and graceful error reporting."""
    argv = resolve_default_argv(sys.argv[1:] if raw_argv is None else raw_argv)
    try:
        return main(argv)
    except KeyboardInterrupt:
        return 130
    except Exception as exc:  # pragma: no cover - defensive top-level guard
        sys.stderr.write(f"extruder_gelat_accum error: {exc}\n")
        return 1


if __name__ == "__main__":
    raise SystemExit(run_entrypoint())
