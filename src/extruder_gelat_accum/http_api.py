"""Standard-library ThreadingHTTPServer and JSON router for the extruder alignment API."""

from __future__ import annotations

import json
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Mapping
from urllib.parse import parse_qs, urlparse

from extruder_gelat_accum.changeover_arbiter import ChangeoverCandidate
from extruder_gelat_accum.extrude_ver_ledger import (
    ExtrudeRuleVersion,
    LedgerConflictError,
    LedgerNotFoundError,
)
from extruder_gelat_accum.pipeline import ExtruderGelatPipeline

API_PREFIX = "/api/v1/extruder"

REGISTERED_ROUTES: tuple[dict[str, str], ...] = (
    {"method": "GET", "path": "/healthz", "summary": "Liveness and active rule version check"},
    {"method": "GET", "path": "/routes", "summary": "List available HTTP endpoints"},
    {"method": "POST", "path": f"{API_PREFIX}/lots", "summary": "Ingest and align a die-plate lot"},
    {"method": "GET", "path": f"{API_PREFIX}/ledger", "summary": "Inspect rule versions and accumulator"},
    {"method": "GET", "path": f"{API_PREFIX}/audit", "summary": "Read WAL ledger audit and snapshots"},
    {"method": "POST", "path": f"{API_PREFIX}/rollback", "summary": "Roll back active conditioning rule"},
    {"method": "POST", "path": f"{API_PREFIX}/shadow", "summary": "Trial a recipe in an isolated shadow slot"},
    {"method": "POST", "path": f"{API_PREFIX}/changeover", "summary": "Arbitrate and record changeover strategy"},
)


class ExtruderHttpRouter:
    """Pure-Python request dispatcher decoupled from socket transport for fast testing."""

    def __init__(self, pipeline: ExtruderGelatPipeline) -> None:
        self._pipeline = pipeline

    def dispatch(
        self,
        method: str,
        raw_path: str,
        body: bytes = b"",
    ) -> tuple[int, dict[str, Any]]:
        parsed = urlparse(raw_path)
        path = parsed.path.rstrip("/") or "/"
        query = parse_qs(parsed.query)
        upper_method = method.upper()

        try:
            if upper_method == "GET" and path == "/healthz":
                ver = self._pipeline.active_version()
                return int(HTTPStatus.OK), {
                    "status": "ok",
                    "service": "extruder_gelat_accum",
                    "active_version": ver.version_id,
                    "version_seq": ver.version_seq,
                }

            if upper_method == "GET" and path == "/routes":
                return int(HTTPStatus.OK), {
                    "prefix": API_PREFIX,
                    "routes": list(REGISTERED_ROUTES),
                }

            if upper_method == "GET" and path == f"{API_PREFIX}/ledger":
                return int(HTTPStatus.OK), self._pipeline.ledger_state()

            if upper_method == "GET" and path == f"{API_PREFIX}/audit":
                limit_vals = query.get("limit", ["10"])
                limit = max(1, min(100, int(limit_vals[0])))
                return int(HTTPStatus.OK), self._pipeline.audit_report(recent_limit=limit)

            if upper_method == "POST" and path == f"{API_PREFIX}/lots":
                payload = self._decode_json(body)
                summary = self._pipeline.process_lot_payload(payload)
                return int(HTTPStatus.OK), summary.to_dict()

            if upper_method == "POST" and path == f"{API_PREFIX}/rollback":
                payload = self._decode_json(body)
                target_ver = str(payload["target_version_id"])
                exp_seq_raw = payload.get("expected_version_seq")
                exp_seq = int(exp_seq_raw) if exp_seq_raw is not None else None
                result = self._pipeline.rollback_version(
                    target_version_id=target_ver,
                    expected_version_seq=exp_seq,
                )
                return int(HTTPStatus.OK), result

            if upper_method == "POST" and path == f"{API_PREFIX}/shadow":
                payload = self._decode_json(body)
                trial_rule = self._rule_from_payload(payload["trial_rule"])
                samples = self._samples_from_payload(payload)
                result = self._pipeline.evaluate_shadow_recipe(
                    trial_rule=trial_rule,
                    lot_key=str(payload["lot_key"]),
                    samples=samples,
                    watermark_ts_ms=int(payload["watermark_ts_ms"]),
                )
                return int(HTTPStatus.OK), result

            if upper_method == "POST" and path == f"{API_PREFIX}/changeover":
                payload = self._decode_json(body)
                candidates_raw = payload.get("candidates")
                candidates = None
                if candidates_raw is not None:
                    candidates = tuple(
                        ChangeoverCandidate(
                            strategy=str(c["strategy"]),
                            window_ms=int(c["window_ms"]),
                            waste_segments=int(c["waste_segments"]),
                            changeover_ms=float(c["changeover_ms"]),
                            mix_risk=float(c["mix_risk"]),
                        )
                        for c in candidates_raw
                    )
                result = self._pipeline.arbitrate_changeover(
                    lot_key=str(payload.get("lot_key", "CHANGEOVER-DEFAULT")),
                    candidates=candidates,
                )
                return int(HTTPStatus.OK), result

            return int(HTTPStatus.NOT_FOUND), {
                "error": "not_found",
                "method": upper_method,
                "path": path,
            }
        except LedgerConflictError as exc:
            return int(HTTPStatus.CONFLICT), {"error": "version_conflict", "detail": str(exc)}
        except LedgerNotFoundError as exc:
            return int(HTTPStatus.NOT_FOUND), {"error": "resource_not_found", "detail": str(exc)}
        except (KeyError, ValueError, TypeError, json.JSONDecodeError) as exc:
            return int(HTTPStatus.BAD_REQUEST), {"error": "invalid_request", "detail": str(exc)}

    @staticmethod
    def _decode_json(body: bytes) -> dict[str, Any]:
        if not body:
            raise ValueError("Request body must contain a JSON object")
        decoded = json.loads(body.decode("utf-8"))
        if not isinstance(decoded, dict):
            raise ValueError("JSON body must be an object")
        return decoded

    @staticmethod
    def _rule_from_payload(payload: Mapping[str, Any]) -> ExtrudeRuleVersion:
        """Build a trial rule version from a JSON object (version_seq optional)."""
        if not isinstance(payload, Mapping):
            raise ValueError("trial_rule must be a JSON object")
        return ExtrudeRuleVersion(
            version_id=str(payload["version_id"]),
            version_seq=int(payload.get("version_seq", 99)),
            gelat_baseline=float(payload["gelat_baseline"]),
            moisture_baseline=float(payload["moisture_baseline"]),
            gelat_scale=float(payload["gelat_scale"]),
            moisture_scale=float(payload["moisture_scale"]),
            outlier_z_limit=float(payload.get("outlier_z_limit", 3.2)),
            softmax_temp=float(payload.get("softmax_temp", 1.0)),
            torque_clip_norm=float(payload.get("torque_clip_norm", 6.0)),
            decay_factor=float(payload.get("decay_factor", 0.92)),
            is_active=False,
            notes=str(payload.get("notes", "shadow trial")),
        )

    @staticmethod
    def _samples_from_payload(payload: Mapping[str, Any]) -> list[object]:
        from extruder_gelat_accum.barrel_lot_intake import parse_raw_sample

        raw_list = payload.get("samples", [])
        if not isinstance(raw_list, list):
            raise ValueError("samples must be a JSON array")
        default_lot = str(payload.get("lot_key", "lot-default"))
        return [parse_raw_sample(item, default_lot_id=default_lot) for item in raw_list]


class ExtruderHttpServer(ThreadingHTTPServer):
    """ThreadingHTTPServer bound to an ExtruderHttpRouter instance."""

    allow_reuse_address = True

    def __init__(
        self,
        server_address: tuple[str, int],
        router: ExtruderHttpRouter,
    ) -> None:
        self.router = router
        super().__init__(server_address, _ExtruderRequestHandler)


class _ExtruderRequestHandler(BaseHTTPRequestHandler):
    """HTTP/1.1 request adapter forwarding GET/POST calls to ExtruderHttpRouter."""

    server: ExtruderHttpServer

    def log_message(self, format: str, *args: object) -> None:  # noqa: A002
        return

    def _write_json(self, status_code: int, payload: dict[str, Any]) -> None:
        raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status_code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self) -> None:  # noqa: N802
        code, payload = self.server.router.dispatch("GET", self.path)
        self._write_json(code, payload)

    def do_POST(self) -> None:  # noqa: N802
        length = int(self.headers.get("Content-Length", "0"))
        body = self.rfile.read(length) if length > 0 else b""
        code, payload = self.server.router.dispatch("POST", self.path, body)
        self._write_json(code, payload)


def create_http_server(
    host: str,
    port: int,
    pipeline: ExtruderGelatPipeline,
) -> ExtruderHttpServer:
    """Create a configured ThreadingHTTPServer exposing the extruder alignment API."""
    router = ExtruderHttpRouter(pipeline)
    return ExtruderHttpServer((host, port), router)
