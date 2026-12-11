"""Pure standard-library HTTP JSON API for shipwreck timber PEG consolidation ranking."""

from __future__ import annotations

import json
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import urlparse

from wreck_peg_rank.hull_archive.contracts import BatchConflictError, OptimisticLockError, ShardRetractedError
from wreck_peg_rank.soak_ranker.contracts import RuleEpochMismatchError

from .pipeline import WreckPegPipeline

ROUTES_SPEC: list[dict[str, str]] = [
    {"method": "GET", "path": "/healthz", "summary": "Service health and archive heartbeat"},
    {"method": "GET", "path": "/routes", "summary": "List available JSON API endpoints"},
    {"method": "POST", "path": "/wreck/peg/rank", "summary": "Ingest timber PEG batch and rerank"},
    {"method": "GET", "path": "/wreck/archive", "summary": "Inspect rule epochs, checkpoints, shards"},
    {"method": "POST", "path": "/wreck/shards/retract", "summary": "Retract tank shard and rollback"},
    {"method": "POST", "path": "/wreck/rules", "summary": "Register or update PEG rule epoch"},
]


class WreckPegHTTPServer(ThreadingHTTPServer):
    """ThreadingHTTPServer carrying a shared WreckPegPipeline instance."""

    allow_reuse_address = True

    def __init__(self, server_address: tuple[str, int], pipeline: WreckPegPipeline) -> None:
        self.pipeline = pipeline
        super().__init__(server_address, WreckPegRequestHandler)


class WreckPegRequestHandler(BaseHTTPRequestHandler):
    """JSON request router for shipwreck PEG consolidation operations."""

    server: WreckPegHTTPServer

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        return

    def _send_json(self, status: int, payload: dict[str, Any]) -> None:
        raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def _read_json_body(self) -> dict[str, Any]:
        length_header = self.headers.get("Content-Length", "0")
        try:
            length = int(length_header)
        except ValueError as exc:
            raise ValueError("Invalid Content-Length header") from exc
        if length < 0 or length > 8 * 1024 * 1024:
            raise ValueError("Payload size out of allowed bounds")
        raw = self.rfile.read(length) if length > 0 else b"{}"
        try:
            parsed = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError("Malformed JSON request body") from exc
        if not isinstance(parsed, dict):
            raise ValueError("JSON request body must be an object")
        return parsed

    def do_GET(self) -> None:  # noqa: N802
        path = urlparse(self.path).path
        if path == "/healthz":
            summary = self.server.pipeline.archive_summary()
            self._send_json(
                HTTPStatus.OK,
                {
                    "status": "ok",
                    "service": "wreck_peg_rank",
                    "journal_mode": summary["journal_mode"],
                    "batch_count": summary["batch_count"],
                    "active_shards": len(summary["active_shards"]),
                },
            )
            return

        if path == "/routes":
            self._send_json(HTTPStatus.OK, {"routes": ROUTES_SPEC})
            return

        if path == "/wreck/archive":
            self._send_json(HTTPStatus.OK, self.server.pipeline.archive_summary())
            return

        self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown route: GET {path}"})

    def do_POST(self) -> None:  # noqa: N802
        path = urlparse(self.path).path
        try:
            body = self._read_json_body()
        except ValueError as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
            return

        try:
            if path == "/wreck/peg/rank":
                batch_id = str(body.get("batch_id", "")).strip()
                records = body.get("records")
                if not isinstance(records, list):
                    raise ValueError("'records' must be a JSON list")
                result = self.server.pipeline.process_batch(
                    batch_id=batch_id,
                    raw_records=records,
                    rule_epoch=str(body.get("rule_epoch", "peg-v2.1")),
                    shard_id=body.get("shard_id"),
                    batch_size=int(body.get("batch_size", 8)),
                    verify_equivalence=bool(body.get("verify_equivalence", False)),
                    on_retracted=str(body.get("on_retracted", "error")),
                )
                self._send_json(HTTPStatus.OK, result)
                return

            if path == "/wreck/shards/retract":
                shard_id = str(body.get("shard_id", "")).strip()
                if not shard_id:
                    raise ValueError("'shard_id' is required")
                reason = str(body.get("reason", "contaminated_bath_retraction"))
                result = self.server.pipeline.retract_shard(shard_id=shard_id, reason=reason)
                self._send_json(HTTPStatus.OK, result)
                return

            if path == "/wreck/rules":
                rule_epoch = str(body.get("rule_epoch", "")).strip()
                weights = body.get("initial_weights")
                if not rule_epoch or not isinstance(weights, list) or not weights:
                    raise ValueError("'rule_epoch' and non-empty 'initial_weights' are required")
                record = self.server.pipeline.register_rule_epoch(
                    rule_epoch=rule_epoch,
                    initial_weights=[float(w) for w in weights],
                    learning_rate=float(body.get("learning_rate", 0.08)),
                    l2_penalty=float(body.get("l2_penalty", 0.015)),
                    max_grad_norm=float(body.get("max_grad_norm", 1.5)),
                )
                self._send_json(HTTPStatus.CREATED, record.to_dict())
                return

            self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown route: POST {path}"})
        except ShardRetractedError as exc:
            self._send_json(HTTPStatus.CONFLICT, exc.to_dict())
        except (BatchConflictError, OptimisticLockError) as exc:
            self._send_json(HTTPStatus.CONFLICT, {"error": str(exc)})
        except KeyError as exc:
            self._send_json(HTTPStatus.NOT_FOUND, {"error": str(exc)})
        except (ValueError, TypeError, RuleEpochMismatchError) as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})


def create_http_server(
    host: str = "127.0.0.1",
    port: int = 8080,
    db_path: str = ":memory:",
) -> WreckPegHTTPServer:
    """Create a configured WreckPegHTTPServer backed by a WreckPegPipeline."""
    pipeline = WreckPegPipeline(db_path=db_path)
    return WreckPegHTTPServer((host, port), pipeline)
