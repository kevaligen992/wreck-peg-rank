"""Integration tests for WreckPegPipeline, CLI commands, and HTTP JSON API endpoints."""

from __future__ import annotations

import io
import json
import tempfile
import threading
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from wreck_peg_rank.cli import main as cli_main
from wreck_peg_rank.conserve_audit import generate_synthetic_specimens
from wreck_peg_rank.http_api import create_http_server
from wreck_peg_rank.pipeline import WreckPegPipeline


class TestApiAndCli(unittest.TestCase):
    def _http_json(
        self,
        url: str,
        method: str = "GET",
        body: dict | None = None,
    ) -> tuple[int, dict]:
        data = None if body is None else json.dumps(body).encode("utf-8")
        headers = {"Content-Type": "application/json"} if data is not None else {}
        req = Request(url, data=data, headers=headers, method=method)
        try:
            with urlopen(req, timeout=5) as resp:
                return resp.status, json.loads(resp.read().decode("utf-8"))
        except HTTPError as err:
            return err.code, json.loads(err.read().decode("utf-8"))

    def test_cli_demo_and_fault_replay_outputs(self) -> None:
        buf_demo = io.StringIO()
        with redirect_stdout(buf_demo):
            rc_demo = cli_main(["demo"])
        self.assertEqual(rc_demo, 0)
        demo_data = json.loads(buf_demo.getvalue())
        self.assertTrue(demo_data["five_state_audit"]["equivalent"])

        buf_fault = io.StringIO()
        with redirect_stdout(buf_fault):
            rc_fault = cli_main(["fault-replay"])
        self.assertEqual(rc_fault, 0)
        fault_data = json.loads(buf_fault.getvalue())
        self.assertTrue(fault_data["exact_rollback_match"])
        self.assertEqual(fault_data["max_weight_diff"], 0.0)

    def test_cli_bench_outputs_throughput_p95_and_peak_kb(self) -> None:
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = cli_main(["bench", "--specimens", "120", "--batch-size", "16"])
        self.assertEqual(rc, 0)
        data = json.loads(buf.getvalue())
        self.assertEqual(data["specimens"], 120)
        self.assertGreater(data["throughput_per_sec"], 0.0)
        self.assertGreater(data["peak_kb"], 0.0)

    def test_pipeline_late_shard_retraction_matches_clean_baseline(self) -> None:
        specs = generate_synthetic_specimens(count=15, rule_epoch="peg-v2.1", seed=909)
        s1, s2, s3 = specs[:5], specs[5:10], specs[10:15]
        live = WreckPegPipeline(":memory:")
        ref = WreckPegPipeline(":memory:")
        try:
            live.process_batch("b1", s1, shard_id="tank-1")
            live.process_batch("b2", s2, shard_id="tank-2")
            live.process_batch("b3", s3, shard_id="tank-3")
            live.retract_shard("tank-2", reason="late_salinity_spike")

            ref.process_batch("b1", s1, shard_id="tank-1")
            ref.process_batch("b3", s3, shard_id="tank-3")

            c_live = live.store.get_checkpoint("peg-v2.1")
            c_ref = ref.store.get_checkpoint("peg-v2.1")
            assert c_live is not None and c_ref is not None
            self.assertEqual(c_live.weights, c_ref.weights)
        finally:
            live.close()
            ref.close()

    def test_http_api_health_routes_rank_archive_and_retract(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = str(Path(tmpdir) / "api_test.sqlite3")
            server = create_http_server(host="127.0.0.1", port=0, db_path=db_path)
            port = server.server_address[1]
            thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True)
            thread.start()
            base = f"http://127.0.0.1:{port}"
            try:
                status, health = self._http_json(f"{base}/healthz")
                self.assertEqual(status, 200)
                self.assertEqual(health["status"], "ok")
                self.assertEqual(health["journal_mode"], "wal")

                status, routes = self._http_json(f"{base}/routes")
                self.assertEqual(status, 200)
                route_paths = {r["path"] for r in routes["routes"]}
                self.assertIn("/wreck/peg/rank", route_paths)

                sample_records = [r.to_dict() for r in generate_synthetic_specimens(6, seed=31)]
                status, ranked = self._http_json(
                    f"{base}/wreck/peg/rank",
                    method="POST",
                    body={
                        "batch_id": "http-batch-1",
                        "shard_id": "http-shard-1",
                        "rule_epoch": "peg-v2.1",
                        "batch_size": 3,
                        "records": sample_records,
                    },
                )
                self.assertEqual(status, 200)
                self.assertFalse(ranked["replayed"])
                self.assertEqual(len(ranked["ranked_plans"]), 6)

                # Replay exact same batch idempotently.
                status, replayed = self._http_json(
                    f"{base}/wreck/peg/rank",
                    method="POST",
                    body={
                        "batch_id": "http-batch-1",
                        "shard_id": "http-shard-1",
                        "rule_epoch": "peg-v2.1",
                        "batch_size": 3,
                        "records": sample_records,
                    },
                )
                self.assertEqual(status, 200)
                self.assertTrue(replayed["replayed"])

                # Retract shard and inspect archive.
                status, ret = self._http_json(
                    f"{base}/wreck/shards/retract",
                    method="POST",
                    body={"shard_id": "http-shard-1", "reason": "sensor_calibration_drift"},
                )
                self.assertEqual(status, 200)
                self.assertEqual(ret["remaining_active_shards"], [])

                status, archive = self._http_json(f"{base}/wreck/archive")
                self.assertEqual(status, 200)
                self.assertIn("http-shard-1", archive["retracted_shards"])
            finally:
                server.shutdown()
                server.server_close()
                server.pipeline.close()
                thread.join(timeout=2)

    def test_http_api_register_rule_and_conflict_status_codes(self) -> None:
        server = create_http_server(host="127.0.0.1", port=0, db_path=":memory:")
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True)
        thread.start()
        base = f"http://127.0.0.1:{port}"
        try:
            status, created = self._http_json(
                f"{base}/wreck/rules",
                method="POST",
                body={
                    "rule_epoch": "peg-v3.0",
                    "initial_weights": [0.3, -0.2, 0.25, 0.1, 0.28, 0.15, -0.2],
                    "learning_rate": 0.05,
                },
            )
            self.assertEqual(status, 201)
            self.assertEqual(created["rule_epoch"], "peg-v3.0")

            recs_a = [r.to_dict() for r in generate_synthetic_specimens(3, seed=5)]
            recs_b = [r.to_dict() for r in generate_synthetic_specimens(3, seed=6)]
            st1, _ = self._http_json(
                f"{base}/wreck/peg/rank",
                method="POST",
                body={"batch_id": "dup-id", "records": recs_a},
            )
            st2, _ = self._http_json(
                f"{base}/wreck/peg/rank",
                method="POST",
                body={"batch_id": "dup-id", "records": recs_b},
            )
            self.assertEqual(st1, 200)
            self.assertEqual(st2, 409)
        finally:
            server.shutdown()
            server.server_close()
            server.pipeline.close()
            thread.join(timeout=2)

    def test_http_api_handles_not_found_and_bad_request(self) -> None:
        server = create_http_server(host="127.0.0.1", port=0, db_path=":memory:")
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True)
        thread.start()
        base = f"http://127.0.0.1:{port}"
        try:
            st_404, _ = self._http_json(f"{base}/unknown/path")
            self.assertEqual(st_404, 404)
            st_400, _ = self._http_json(
                f"{base}/wreck/peg/rank",
                method="POST",
                body={"batch_id": "", "records": "not-a-list"},
            )
            self.assertEqual(st_400, 400)
        finally:
            server.shutdown()
            server.server_close()
            server.pipeline.close()
            thread.join(timeout=2)


if __name__ == "__main__":
    unittest.main()
