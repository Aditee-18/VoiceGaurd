from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from voiceguard.adapter import normalize_call
from voiceguard.deterministic import DeterministicVerifier
from voiceguard.models import AuditResult, CallRecord, PolicySet
from voiceguard.policy_loader import load_policy_set
from voiceguard.semantic import LLMJudge, SemanticVerifier


class BatchBenchmarkReport(BaseModel):
    total_calls: int
    passed_calls: int
    failed_calls: int
    tier1_violations: int
    tier2_violations: int
    escalated_calls: int
    escalation_rate_pct: float
    total_elapsed_sec: float
    throughput_calls_per_sec: float
    projected_100k_minutes: float
    p50_ms: float
    p95_ms: float
    p99_ms: float
    results: list[AuditResult] = Field(default_factory=list)


def _percentile(sorted_vals: list[float], pct: float) -> float:
    if not sorted_vals:
        return 0.0
    idx = min(len(sorted_vals) - 1, int(round((pct / 100.0) * (len(sorted_vals) - 1))))
    return sorted_vals[idx]


class VoiceGuardEngine:
    """Two-tier verification pipeline: fast deterministic invariants followed by selective semantic audit."""

    def __init__(
        self,
        policy_source: str | Path | dict[str, Any] | PolicySet | None = None,
        llm_judge: LLMJudge | None = None,
    ) -> None:
        if isinstance(policy_source, PolicySet):
            self.policy_set = policy_source
        else:
            self.policy_set = load_policy_set(policy_source)
        self.deterministic = DeterministicVerifier(self.policy_set)
        self.semantic = SemanticVerifier(self.policy_set, llm_judge=llm_judge)

    def audit_call(self, payload: dict[str, Any] | CallRecord) -> AuditResult:
        t0 = time.perf_counter()
        call = normalize_call(payload)

        violations, final_state, critical_turns = self.deterministic.evaluate(call)

        escalated = False
        for turn in call.turns:
            if turn.turn_idx in critical_turns:
                continue
            sem_violations, did_eval = self.semantic.evaluate_turn(turn, domain=call.domain)
            if did_eval:
                escalated = True
            violations.extend(sem_violations)

        latency_ms = (time.perf_counter() - t0) * 1000.0
        return AuditResult(
            call_id=call.call_id,
            passed=len(violations) == 0,
            violations=violations,
            escalated_to_tier2=escalated,
            latency_ms=round(latency_ms, 4),
            final_state=final_state,
        )

    def audit_batch(
        self,
        calls: list[dict[str, Any] | CallRecord],
        workers: int = 1,
        keep_results: bool = True,
    ) -> BatchBenchmarkReport:
        t0 = time.perf_counter()
        if workers > 1 and len(calls) > 100:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                results = list(pool.map(self.audit_call, calls))
        else:
            results = [self.audit_call(c) for c in calls]
        elapsed = max(time.perf_counter() - t0, 1e-6)

        latencies = sorted(r.latency_ms for r in results)
        passed = sum(1 for r in results if r.passed)
        escalated = sum(1 for r in results if r.escalated_to_tier2)
        tier1_v = sum(
            1 for r in results for v in r.violations if v.tier == "deterministic"
        )
        tier2_v = sum(
            1 for r in results for v in r.violations if v.tier == "semantic"
        )
        throughput = len(results) / elapsed
        projected_100k_min = (100_000.0 / throughput) / 60.0

        return BatchBenchmarkReport(
            total_calls=len(results),
            passed_calls=passed,
            failed_calls=len(results) - passed,
            tier1_violations=tier1_v,
            tier2_violations=tier2_v,
            escalated_calls=escalated,
            escalation_rate_pct=round((escalated / max(len(results), 1)) * 100.0, 2),
            total_elapsed_sec=round(elapsed, 4),
            throughput_calls_per_sec=round(throughput, 1),
            projected_100k_minutes=round(projected_100k_min, 2),
            p50_ms=round(_percentile(latencies, 50), 4),
            p95_ms=round(_percentile(latencies, 95), 4),
            p99_ms=round(_percentile(latencies, 99), 4),
            results=results if keep_results else [],
        )
