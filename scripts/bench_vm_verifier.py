"""Benchmark ArchVM.run_fast throughput and Stage 1+2 / Stage 3 verifier latency."""

from __future__ import annotations

import statistics
import sys
import time

import numpy as np

from bytecode_arch.gen.ast_nodes import to_python_source
from bytecode_arch.gen.curriculum import TaskSpec, generate_task
from bytecode_arch.verify.verifier import verify_spec_recovery
from bytecode_arch.vm.engine import ArchVM


def _percentile(values: list[float], pct: float) -> float:
    return float(np.percentile(np.array(values, dtype=np.float64), pct))


def bench_vm_throughput(tasks: list[TaskSpec], repeats: int = 200) -> float:
    """Measure ArchVM.run_fast throughput in instructions/sec across sample inputs."""
    sample_inputs: list[tuple[TaskSpec, tuple[int, ...], int]] = []
    for task in tasks:
        vec = tuple((idx * 0x13579BDF + 17) & 0xFFFFFFFF for idx in range(task.arity))
        res = ArchVM.run(task.program, vec, max_steps=task.max_steps)
        sample_inputs.append((task, vec, res.steps))

    total_insns = sum(steps for _, _, steps in sample_inputs) * repeats
    t0 = time.perf_counter()
    for _ in range(repeats):
        for task, vec, _ in sample_inputs:
            ArchVM.run_fast(task.program, vec, max_steps=task.max_steps)
    elapsed = time.perf_counter() - t0
    return total_insns / elapsed if elapsed > 0 else 0.0


def main() -> int:
    tiers = ("easy", "medium", "hard")
    tasks: list[TaskSpec] = []
    codes: list[str] = []

    print("Generating 90 Mode A tasks (30 easy, 30 medium, 30 hard)...")
    for tier in tiers:
        for ep in range(30):
            task = generate_task("bench", tier, ep, mode="spec_recovery")
            tasks.append(task)
            codes.append(to_python_source(task.clean_program))

    insns_per_sec = bench_vm_throughput(tasks, repeats=200)
    print(f"ArchVM.run_fast throughput: {insns_per_sec:,.0f} insns/sec ({insns_per_sec / 1e6:.2f} M insns/sec)")

    # Warmup
    verify_spec_recovery(tasks[0], codes[0], use_z3=False)

    stage12_latencies: list[float] = []
    for task, code in zip(tasks, codes):
        t0 = time.perf_counter()
        res = verify_spec_recovery(task, code, use_z3=False)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        if not res.verified:
            print(f"ERROR: Ground truth failed Stage 1+2 on {task.task_id}: {res.error}")
            return 1
        stage12_latencies.append(dt_ms)

    mean_12 = statistics.mean(stage12_latencies)
    p95_12 = _percentile(stage12_latencies, 95.0)
    print(f"Stage 1+2 (AST Guard + 64 Test Vectors, n={len(tasks)}): mean={mean_12:.3f} ms, p95={p95_12:.3f} ms")

    # Stage 3 (with Z3)
    stage3_latencies: list[float] = []
    z3_statuses: dict[str, int] = {}
    for task, code in zip(tasks, codes):
        t0 = time.perf_counter()
        res = verify_spec_recovery(task, code, use_z3=True, z3_timeout_ms=100)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        if not res.verified:
            print(f"ERROR: Ground truth failed Stage 3 on {task.task_id}: {res.error} (cex={res.counterexample})")
            return 1
        status = res.z3_status or "none"
        z3_statuses[status] = z3_statuses.get(status, 0) + 1
        stage3_latencies.append(dt_ms)

    mean_3 = statistics.mean(stage3_latencies)
    p95_3 = _percentile(stage3_latencies, 95.0)
    print(
        f"Stage 1+2+3 (with Z3, n={len(tasks)}): mean={mean_3:.3f} ms, p95={p95_3:.3f} ms, "
        f"z3_statuses={z3_statuses}"
    )

    if mean_12 >= 5.0:
        print(f"FAIL: Stage 1+2 mean latency {mean_12:.3f} ms >= 5.0 ms target")
        return 1

    print("PASS: Stage 1+2 mean latency < 5.0 ms")
    return 0


if __name__ == "__main__":
    sys.exit(main())
