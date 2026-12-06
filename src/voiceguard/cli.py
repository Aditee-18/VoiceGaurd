from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from voiceguard.engine import VoiceGuardEngine
from voiceguard.generator import generate_scale_batch, generate_test_calls


def _load_external_calls(path: Path) -> list[dict[str, Any]]:
    raw_text = path.read_text(encoding="utf-8").strip()
    if not raw_text:
        return []
    if path.suffix.lower() == ".jsonl":
        return [json.loads(line) for line in raw_text.splitlines() if line.strip()]
    parsed = json.loads(raw_text)
    return parsed if isinstance(parsed, list) else [parsed]


def run_evaluation(
    policy_path: str | None = None,
    input_path: str | None = None,
    scale_calls: int = 5000,
    workers: int = 1,
    output_json: str | None = None,
) -> int:
    engine = VoiceGuardEngine(policy_source=policy_path)

    if input_path:
        calls = _load_external_calls(Path(input_path))
        report = engine.audit_batch(calls, workers=workers, keep_results=True)
        print(f"Audited {report.total_calls} external calls in {report.total_elapsed_sec:.3f}s")
        print(f"Passed: {report.passed_calls} | Failed: {report.failed_calls}")
        print(
            f"Latency (ms) -> p50: {report.p50_ms:.3f}, p95: {report.p95_ms:.3f}, p99: {report.p99_ms:.3f}"
        )
        if output_json:
            Path(output_json).write_text(report.model_dump_json(indent=2), encoding="utf-8")
        return 0

    labeled = generate_test_calls(seed=42, repeat=1)
    tp = fp = fn = tn = 0
    for payload, expected_rules in labeled:
        result = engine.audit_call(payload)
        found_rules = {v.rule_id for v in result.violations}
        expect_violation = len(expected_rules) > 0
        got_violation = len(found_rules) > 0

        if expect_violation and expected_rules.issubset(found_rules):
            tp += 1
        elif expect_violation:
            fn += 1
        elif got_violation:
            fp += 1
        else:
            tn += 1

    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)

    print("=== VoiceGuard Sample Evaluation ===")
    print(f"Test Scenarios    : {len(labeled)} (TP={tp}, TN={tn}, FP={fp}, FN={fn})")
    print(f"Precision / Recall: {precision:.2%} / {recall:.2%}")

    batch = generate_scale_batch(count=scale_calls, seed=7)
    bench = engine.audit_batch(batch, workers=workers, keep_results=False)
    print("\n=== VoiceGuard Scale Benchmark ===")
    print(f"Batch Size        : {bench.total_calls} calls (workers={workers})")
    print(f"Elapsed Time      : {bench.total_elapsed_sec:.3f} s")
    print(f"Throughput        : {bench.throughput_calls_per_sec:,.1f} calls/sec")
    print(f"Projected 100k    : {bench.projected_100k_minutes:.2f} minutes for 100,000 daily calls")
    print(
        f"Latency (ms)      : p50={bench.p50_ms:.3f} | p95={bench.p95_ms:.3f} | p99={bench.p99_ms:.3f}"
    )
    print(
        f"Tier Breakdown    : Tier1={bench.tier1_violations} | Tier2={bench.tier2_violations}"
    )

    if output_json:
        Path(output_json).write_text(bench.model_dump_json(indent=2), encoding="utf-8")

    return 0 if fn == 0 and fp == 0 else 1


def main() -> None:
    parser = argparse.ArgumentParser(description="VoiceGuard AI Voice Agent Safety Auditor")
    parser.add_argument("--policy", type=str, default=None, help="Path to custom policies YAML file")
    parser.add_argument("--input", type=str, default=None, help="Path to JSON or JSONL call file")
    parser.add_argument("--scale-calls", type=int, default=5000, help="Sample calls for benchmark")
    parser.add_argument("--workers", type=int, default=1, help="Worker thread count for batch audit")
    parser.add_argument("--output-json", type=str, default=None, help="Optional output report path")
    args = parser.parse_args()
    raise SystemExit(
        run_evaluation(
            policy_path=args.policy,
            input_path=args.input,
            scale_calls=args.scale_calls,
            workers=args.workers,
            output_json=args.output_json,
        )
    )


if __name__ == "__main__":
    main()
