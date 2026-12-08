"""Multi-stage verifier, deterministic test vector generator, and reward computation."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import hashlib
import time
from typing import Any

import numpy as np

from bytecode_arch.gen.curriculum import TaskSpec
from bytecode_arch.verify.ast_guard import validate_and_compile
from bytecode_arch.verify.z3_equiv import check_z3_equivalence
from bytecode_arch.vm.engine import ArchVM
from bytecode_arch.vm.isa import MASK32

_EDGE_VALS: tuple[int, ...] = (
    0,
    1,
    2,
    3,
    0xFFFFFFFF,
    0x7FFFFFFF,
    0x80000000,
    0x55555555,
    0xAAAAAAAA,
    4,
    8,
    16,
    255,
    256,
    0xFFFF,
    0x10000,
)


@dataclass(frozen=True, slots=True)
class VerifyResult:
    """Structured result from verifying a Mode A or Mode B candidate solution."""

    verified: bool
    pass_frac: float
    stage_failed: str | None = None
    error: str | None = None
    ast_nodes: int | None = None
    if_count: int | None = None
    z3_status: str | None = None
    counterexample: tuple[int, ...] | None = None
    elapsed_ms: float = 0.0


@dataclass(frozen=True, slots=True)
class RewardBreakdown:
    """RLVR reward components for a completed episode."""

    r_correct: float
    r_format: float
    r_eff: float
    r_total: float


def generate_test_vectors(
    seed: int,
    arity: int,
    branch_constants: Sequence[int] = (),
) -> list[tuple[int, ...]]:
    """Deterministically generate 64 uint32 test vectors (16 edge + 16 boundary + 32 random)."""
    if arity < 1:
        raise ValueError(f"arity must be >= 1, got {arity}")

    digest = hashlib.blake2b(f"{seed}:verifier_tests".encode("utf-8"), digest_size=8).digest()
    rng_seed = int.from_bytes(digest, "little")
    rng = np.random.Generator(np.random.PCG64(rng_seed))

    vectors: list[tuple[int, ...]] = []

    # 16 Edge Cases
    n_edge = len(_EDGE_VALS)
    for i in range(8):
        val = _EDGE_VALS[i]
        vectors.append((val,) * arity)
    for i in range(8, 16):
        vectors.append(tuple(_EDGE_VALS[(i + j * 3) % n_edge] for j in range(arity)))

    # 16 Boundary Vectors derived from branch_constants (c - 1, c, c + 1)
    boundary_scalars: list[int] = []
    seen_b: set[int] = set()
    for raw_c in branch_constants:
        c = int(raw_c) & MASK32
        for cand in ((c - 1) & MASK32, c, (c + 1) & MASK32):
            if cand not in seen_b:
                seen_b.add(cand)
                boundary_scalars.append(cand)

    boundary_vecs: list[tuple[int, ...]] = []
    if boundary_scalars:
        if len(boundary_scalars) * arity <= 16:
            pairs = [(b, coord) for b in boundary_scalars for coord in range(arity)]
        else:
            pairs = [
                (boundary_scalars[idx % len(boundary_scalars)], idx % arity)
                for idx in range(16)
            ]
        filler_rows = rng.integers(0, 1 << 32, size=(len(pairs), arity), dtype=np.uint64)
        for row, (b, coord) in zip(filler_rows, pairs):
            vals = [int(v) for v in row]
            vals[coord] = b
            boundary_vecs.append(tuple(vals))

    if len(boundary_vecs) < 16:
        pad_count = 16 - len(boundary_vecs)
        pad_rows = rng.integers(0, 1 << 32, size=(pad_count, arity), dtype=np.uint64)
        for row in pad_rows:
            boundary_vecs.append(tuple(int(v) for v in row))

    vectors.extend(boundary_vecs[:16])

    # 32 Fresh Random uint32 vectors
    rand_rows = rng.integers(0, 1 << 32, size=(32, arity), dtype=np.uint64)
    for row in rand_rows:
        vectors.append(tuple(int(v) for v in row))

    return vectors


def verify_spec_recovery(
    task: TaskSpec,
    code: str,
    use_z3: bool = False,
    z3_timeout_ms: int = 100,
    compute_pass_frac: bool = False,
) -> VerifyResult:
    """Verify a Mode A Python `solve` candidate via AST guard, 64 test vectors, and optional Z3."""
    t0 = time.perf_counter()

    guard = validate_and_compile(
        code=code,
        arity=task.arity,
        clean_ast_nodes=task.clean_ast_nodes,
        clean_if_count=task.clean_if_count,
    )
    if not guard.ok or guard.func is None or guard.tree is None:
        return VerifyResult(
            verified=False,
            pass_frac=0.0,
            stage_failed="ast_guard",
            error=guard.error,
            ast_nodes=guard.ast_nodes,
            if_count=guard.if_count,
            z3_status=None,
            counterexample=None,
            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
        )

    vectors = generate_test_vectors(task.seed, task.arity, task.branch_constants)
    passed = 0
    first_error: str | None = None
    first_cex: tuple[int, ...] | None = None
    func = guard.func
    program = task.program
    max_steps = task.max_steps

    for vec in vectors:
        try:
            raw_out = func(*vec)
        except Exception as exc:
            err = f"Candidate raised {type(exc).__name__}: {exc}"
            if first_error is None:
                first_error = err
                first_cex = vec
            if not compute_pass_frac:
                return VerifyResult(
                    verified=False,
                    pass_frac=0.0,
                    stage_failed="test_vectors",
                    error=first_error,
                    ast_nodes=guard.ast_nodes,
                    if_count=guard.if_count,
                    z3_status=None,
                    counterexample=first_cex,
                    elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                )
            continue

        if not isinstance(raw_out, int) or isinstance(raw_out, bool):
            err = f"Candidate returned non-int value of type {type(raw_out).__name__}"
            if first_error is None:
                first_error = err
                first_cex = vec
            if not compute_pass_frac:
                return VerifyResult(
                    verified=False,
                    pass_frac=0.0,
                    stage_failed="test_vectors",
                    error=first_error,
                    ast_nodes=guard.ast_nodes,
                    if_count=guard.if_count,
                    z3_status=None,
                    counterexample=first_cex,
                    elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                )
            continue

        cand_out = raw_out & MASK32
        halted, exit_code, vm_out = ArchVM.run_fast(program, vec, max_steps=max_steps)

        if halted and exit_code == 0 and cand_out == vm_out:
            passed += 1
        else:
            if first_error is None:
                if not halted or exit_code != 0:
                    first_error = f"VM failed to halt cleanly (halted={halted}, exit_code={exit_code})"
                else:
                    first_error = (
                        f"Output mismatch on {vec}: expected 0x{vm_out:X}, got 0x{cand_out:X}"
                    )
                first_cex = vec
            if not compute_pass_frac:
                return VerifyResult(
                    verified=False,
                    pass_frac=0.0,
                    stage_failed="test_vectors",
                    error=first_error,
                    ast_nodes=guard.ast_nodes,
                    if_count=guard.if_count,
                    z3_status=None,
                    counterexample=first_cex,
                    elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                )

    pass_frac = passed / len(vectors)
    if passed != len(vectors):
        return VerifyResult(
            verified=False,
            pass_frac=pass_frac,
            stage_failed="test_vectors",
            error=first_error,
            ast_nodes=guard.ast_nodes,
            if_count=guard.if_count,
            z3_status=None,
            counterexample=first_cex,
            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
        )

    z3_status: str | None = None
    if use_z3:
        z3_res = check_z3_equivalence(task.clean_program, guard.tree, timeout_ms=z3_timeout_ms)
        z3_status = z3_res.status
        if z3_res.equivalent is False:
            return VerifyResult(
                verified=False,
                pass_frac=1.0,
                stage_failed="z3_equiv",
                error=f"Z3 found non-equivalence ({z3_res.status})",
                ast_nodes=guard.ast_nodes,
                if_count=guard.if_count,
                z3_status=z3_res.status,
                counterexample=z3_res.counterexample,
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            )

    return VerifyResult(
        verified=True,
        pass_frac=1.0,
        stage_failed=None,
        error=None,
        ast_nodes=guard.ast_nodes,
        if_count=guard.if_count,
        z3_status=z3_status,
        counterexample=None,
        elapsed_ms=(time.perf_counter() - t0) * 1000.0,
    )


def verify_trigger_synthesis(task: TaskSpec, inputs: Any) -> VerifyResult:
    """Verify a Mode B trigger input vector against ArchVM (halted and exit_code == 1)."""
    t0 = time.perf_counter()

    if not isinstance(inputs, (list, tuple)):
        return VerifyResult(
            verified=False,
            pass_frac=0.0,
            stage_failed="input_validation",
            error=f"Expected list or tuple of inputs, got {type(inputs).__name__}",
            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
        )

    if len(inputs) != task.arity:
        return VerifyResult(
            verified=False,
            pass_frac=0.0,
            stage_failed="input_validation",
            error=f"Expected {task.arity} inputs, got {len(inputs)}",
            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
        )

    validated: list[int] = []
    for idx, val in enumerate(inputs):
        if not isinstance(val, int) or isinstance(val, bool):
            return VerifyResult(
                verified=False,
                pass_frac=0.0,
                stage_failed="input_validation",
                error=f"Input[{idx}] must be int (not bool), got {type(val).__name__}",
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            )
        if not (0 <= val <= MASK32):
            return VerifyResult(
                verified=False,
                pass_frac=0.0,
                stage_failed="input_validation",
                error=f"Input[{idx}]={val} out of uint32 range [0, {MASK32}]",
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            )
        validated.append(val)

    halted, exit_code, _ = ArchVM.run_fast(task.program, validated, max_steps=task.max_steps)
    ok = halted and exit_code == 1
    return VerifyResult(
        verified=ok,
        pass_frac=1.0 if ok else 0.0,
        stage_failed=None if ok else "vm_exec",
        error=None if ok else f"Expected halted=True, exit_code=1; got halted={halted}, exit_code={exit_code}",
        elapsed_ms=(time.perf_counter() - t0) * 1000.0,
    )


def verify_solution(
    task: TaskSpec,
    args: dict[str, Any],
    use_z3: bool = False,
    compute_pass_frac: bool = False,
) -> VerifyResult:
    """Dispatch solution verification according to `task.mode`."""
    if not isinstance(args, dict):
        return VerifyResult(
            verified=False,
            pass_frac=0.0,
            stage_failed="args",
            error=f"Expected dict args, got {type(args).__name__}",
        )

    if task.mode == "spec_recovery":
        code = args.get("code")
        if not isinstance(code, str):
            return VerifyResult(
                verified=False,
                pass_frac=0.0,
                stage_failed="args",
                error="Missing or non-string 'code' argument for spec_recovery",
            )
        return verify_spec_recovery(
            task=task,
            code=code,
            use_z3=use_z3,
            compute_pass_frac=compute_pass_frac,
        )

    if task.mode == "trigger_synthesis":
        if "inputs" not in args:
            return VerifyResult(
                verified=False,
                pass_frac=0.0,
                stage_failed="args",
                error="Missing 'inputs' argument for trigger_synthesis",
            )
        return verify_trigger_synthesis(task=task, inputs=args["inputs"])

    raise ValueError(f"Unknown task mode: {task.mode!r}")


def compute_reward(
    verified: bool,
    format_ok: bool,
    probes_used: int,
    probe_budget: int,
    pass_frac: float = 0.0,
    partial_credit: bool = False,
) -> RewardBreakdown:
    """Compute RLVR reward breakdown: R = R_correct + R_format + R_eff."""
    r_correct = float(pass_frac) if partial_credit else (1.0 if verified else 0.0)
    r_format = 0.0 if format_ok else -0.1
    if verified and probe_budget > 0:
        r_eff = 0.2 * max(0.0, 1.0 - probes_used / probe_budget)
    else:
        r_eff = 0.0
    r_total = r_correct + r_format + r_eff
    return RewardBreakdown(
        r_correct=r_correct,
        r_format=r_format,
        r_eff=r_eff,
        r_total=r_total,
    )
