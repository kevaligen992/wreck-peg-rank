"""Command-line interface for demo, O(N) benchmark, fault-replay, and HTTP serving."""

from __future__ import annotations

import argparse
import json
import os
from typing import Sequence

from wreck_peg_rank.conserve_audit.service import (
    generate_synthetic_specimens,
    run_linear_benchmark,
    run_multi_slot_recovery_benchmark,
)
from wreck_peg_rank.timber_intake.contracts import TimberPlanRecord

from .http_api import create_http_server
from .pipeline import WreckPegPipeline


def run_demo() -> dict:
    """Execute a complete conservation ranking pass plus five-state equivalence check."""
    records = generate_synthetic_specimens(count=18, rule_epoch="peg-v2.1", seed=1418)
    records.append(TimberPlanRecord(
        "", "PAD-SLOT", "TANK-00-PAD", 60.0, 200.0, 0.35, 400.0, 35.0, 25.0, 120.0, 50.0,
        is_padding=True, shard_id="tank-shard-01",
    ))
    records.append(TimberPlanRecord(
        "HULL-DRIFT-99", "PEG-1500-MID", "TANK-04-S99", 96.0, 920.0, 0.03, 1500.0, 45.0, 35.0, 140.0, 80.0,
        shard_id="tank-shard-04",
    ))
    pipeline = WreckPegPipeline(db_path=":memory:")
    try:
        result = pipeline.process_batch(
            "demo-batch-001", records, rule_epoch="peg-v2.1", shard_id="demo-shard-01",
            batch_size=5, verify_equivalence=True,
        )
        return {
            "command": "demo", "batch_id": result["batch_id"], "intake": result["intake"],
            "decay_gate": result["decay_gate"], "step": result["step"],
            "five_state_audit": result["five_state_audit"], "top_3_plans": result["ranked_plans"][:3],
            "archive": pipeline.archive_summary(),
        }
    finally:
        pipeline.close()


def run_fault_replay() -> dict:
    """Demonstrate late-arriving tank shard retraction and exact rollback equivalence."""
    all_specs = generate_synthetic_specimens(count=18, rule_epoch="peg-v2.1", seed=2026)
    shard_a, shard_b_faulty, shard_c = all_specs[:6], all_specs[6:12], all_specs[12:18]
    live_pipe = WreckPegPipeline(db_path=":memory:")
    clean_pipe = WreckPegPipeline(db_path=":memory:")
    try:
        live_pipe.process_batch("b-01", shard_a, shard_id="tank-shard-A", batch_size=3)
        live_pipe.process_batch("b-02", shard_b_faulty, shard_id="tank-shard-B", batch_size=3)
        live_pipe.process_batch("b-03", shard_c, shard_id="tank-shard-C", batch_size=3)
        rollback_report = live_pipe.retract_shard("tank-shard-B", reason="pump_salinity_spike_detected")

        clean_pipe.process_batch("b-01", shard_a, shard_id="tank-shard-A", batch_size=3)
        clean_pipe.process_batch("b-03", shard_c, shard_id="tank-shard-C", batch_size=3)
        live_ckpt = live_pipe.store.get_checkpoint("peg-v2.1")
        clean_ckpt = clean_pipe.store.get_checkpoint("peg-v2.1")
        assert live_ckpt is not None and clean_ckpt is not None
        max_diff = max(abs(a - b) for a, b in zip(live_ckpt.weights, clean_ckpt.weights))
        return {
            "command": "fault-replay",
            "retracted_shard": rollback_report["retracted_shard_id"],
            "remaining_active_shards": rollback_report["remaining_active_shards"],
            "rollback_weights": [round(w, 12) for w in live_ckpt.weights],
            "clean_reference_weights": [round(w, 12) for w in clean_ckpt.weights],
            "max_weight_diff": max_diff,
            "exact_rollback_match": max_diff <= 1e-12,
        }
    finally:
        live_pipe.close()
        clean_pipe.close()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="wreck_peg_rank", description="Waterlogged shipwreck timber PEG consolidation ranking engine")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("demo", help="Run end-to-end PEG ranking and five-state equivalence demo")
    bench_p = sub.add_parser("bench", help="Run O(N) throughput, P95, and tracemalloc benchmark")
    bench_p.add_argument("--specimens", type=int, default=600, help="Number of timber records")
    bench_p.add_argument("--batch-size", type=int, default=24, help="Micro-batch partition size")
    bench_p.add_argument("--epoch", default="peg-v2.1", help="Rule epoch identifier")
    recovery_p = sub.add_parser(
        "recovery-bench", help="Benchmark multi-slot retraction recovery vs ordered replay (1.2x cap)",
    )
    recovery_p.add_argument("--slots", type=int, default=12, help="Number of soak slots")
    recovery_p.add_argument("--batches-per-slot", type=int, default=3, help="Batches archived per slot")
    recovery_p.add_argument("--records-per-batch", type=int, default=24, help="Records per batch")
    recovery_p.add_argument("--batch-size", type=int, default=8, help="Micro-batch partition size")
    sub.add_parser("fault-replay", help="Replay contaminated tank shard retraction and rollback")
    serve_p = sub.add_parser("serve", help="Start pure-stdlib HTTP JSON API server")
    serve_p.add_argument("--host", default="127.0.0.1", help="Bind host address")
    serve_p.add_argument("--port", type=int, default=18557, help="Bind port number")
    serve_p.add_argument("--db", default=os.environ.get("WRECK_PEG_DB", ":memory:"), help="SQLite archive path")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "demo":
        print(json.dumps(run_demo(), ensure_ascii=False, indent=2))
        return 0
    if args.command == "bench":
        report = run_linear_benchmark(args.specimens, args.batch_size, args.epoch)
        print(json.dumps(report.to_dict(), ensure_ascii=False, indent=2))
        return 0
    if args.command == "recovery-bench":
        report = run_multi_slot_recovery_benchmark(
            slot_count=args.slots,
            batches_per_slot=args.batches_per_slot,
            records_per_batch=args.records_per_batch,
            batch_size=args.batch_size,
        )
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 0 if report["within_cap"] else 2
    if args.command == "fault-replay":
        print(json.dumps(run_fault_replay(), ensure_ascii=False, indent=2))
        return 0
    if args.command == "serve":
        server = create_http_server(host=args.host, port=args.port, db_path=args.db)
        print(json.dumps({"status": "listening", "host": args.host, "port": args.port, "db": args.db}), flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            server.server_close()
            server.pipeline.close()
        return 0
    return 1
