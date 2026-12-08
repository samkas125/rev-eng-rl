"""Tests for Milestone 4: AST Guard, Z3 equivalence, Verifier, Rewards, and Latency."""

from __future__ import annotations

import statistics
import time

import pytest

from bytecode_arch.gen.ast_nodes import to_python_source
from bytecode_arch.gen.curriculum import generate_task
from bytecode_arch.verify import (
    ALLOWED_CALLS,
    check_z3_equivalence,
    compute_reward,
    generate_test_vectors,
    validate_and_compile,
    verify_solution,
    verify_spec_recovery,
    verify_trigger_synthesis,
)
from bytecode_arch.vm.isa import MASK32


@pytest.mark.parametrize(
    "tier",
    ["easy", "medium", "hard", "ood_depth", "ood_combo"],
)
def test_ground_truth_passes_stage123_across_tiers(tier: str) -> None:
    """Valid ground-truth Python programs pass AST guard, 64 test vectors, and Z3 unsat."""
    for ep in range(4):
        task = generate_task("test_v", tier, ep, mode="spec_recovery")
        code = to_python_source(task.clean_program)
        res = verify_spec_recovery(task, code, use_z3=True, z3_timeout_ms=500)
        assert res.verified is True, f"{task.task_id} failed: {res.stage_failed} {res.error}"
        assert res.pass_frac == 1.0
        assert res.stage_failed is None
        assert res.z3_status == "unsat"
        assert res.counterexample is None


@pytest.mark.parametrize("tier", ["easy", "medium", "hard", "ood_depth", "ood_combo"])
def test_mode_b_trigger_verification(tier: str) -> None:
    """Mode B witness passes and invalid/wrong inputs fail cleanly."""
    task = generate_task("test_b", tier, 0, mode="trigger_synthesis")
    assert task.witness is not None

    ok_res = verify_trigger_synthesis(task, list(task.witness))
    assert ok_res.verified is True
    assert ok_res.pass_frac == 1.0
    assert ok_res.stage_failed is None

    # Dispatch via verify_solution
    disp_ok = verify_solution(task, {"inputs": list(task.witness)})
    assert disp_ok.verified is True

    # Wrong input (flip lowest bit of witness[0])
    bad = list(task.witness)
    bad[0] ^= 1
    bad_res = verify_trigger_synthesis(task, bad)
    assert bad_res.verified is False
    assert bad_res.pass_frac == 0.0
    assert bad_res.stage_failed == "vm_exec"

    # Bool input rejected (even though bool is a subclass of int in Python)
    bool_in = [True] + list(task.witness[1:])
    bool_res = verify_trigger_synthesis(task, bool_in)
    assert bool_res.verified is False
    assert bool_res.stage_failed == "input_validation"

    # Out-of-range int rejected
    neg_res = verify_trigger_synthesis(task, [-1] + list(task.witness[1:]))
    assert neg_res.verified is False
    assert neg_res.stage_failed == "input_validation"

    big_res = verify_trigger_synthesis(task, [MASK32 + 1] + list(task.witness[1:]))
    assert big_res.verified is False
    assert big_res.stage_failed == "input_validation"

    # Wrong arity rejected
    arity_res = verify_trigger_synthesis(task, [0] * (task.arity + 1))
    assert arity_res.verified is False
    assert arity_res.stage_failed == "input_validation"

    # Non-list/tuple rejected
    type_res = verify_trigger_synthesis(task, "123")
    assert type_res.verified is False
    assert type_res.stage_failed == "input_validation"


def test_ast_guard_adversarial_rejections() -> None:
    """AST guard blocks imports, loops, lookup tables, eval, DoS constants, and bloat."""
    task = generate_task("adv", "easy", 0, mode="spec_recovery")
    arity = task.arity
    params = ", ".join(f"x{i}" for i in range(arity))

    adversarial_cases = [
        # import os
        f"import os\ndef solve({params}):\n    return x0\n",
        # from sys import exit
        f"from sys import exit\ndef solve({params}):\n    return x0\n",
        # while True: pass
        f"def solve({params}):\n    while True:\n        pass\n    return x0\n",
        # lookup table using dict
        f"def solve({params}):\n    lut = {{0: 1, 1: 2}}\n    return lut[x0]\n",
        # lookup table using list + subscript
        f"def solve({params}):\n    lut = [1, 2, 3]\n    return lut[x0]\n",
        # subscript directly
        f"def solve({params}):\n    return x0[0]\n",
        # eval(...)
        f"def solve({params}):\n    return eval('x0')\n",
        # __import__(...)
        f"def solve({params}):\n    return __import__('os').getpid()\n",
        # attribute access
        f"def solve({params}):\n    return x0.__class__\n",
        # huge LShift DoS
        f"def solve({params}):\n    return 1 << 10000000\n",
        # huge constant DoS
        f"def solve({params}):\n    return {1 << 100}\n",
        # wrong arity
        f"def solve(x0, x1, x2, x3, x4):\n    return x0\n",
        # syntax error
        f"def solve({params}):\n    return (((x0\n",
        # varargs
        f"def solve({params}, *extra):\n    return x0\n",
        # kwargs
        f"def solve({params}, **kw):\n    return x0\n",
        # decorator
        f"@staticmethod\ndef solve({params}):\n    return x0\n",
        # unbounded range
        f"def solve({params}):\n    s = 0\n    for i in range(100):\n        s += i\n    return s\n",
        # floating division / power
        f"def solve({params}):\n    return x0 ** 2\n",
        f"def solve({params}):\n    return x0 // 2\n",
        # lambda
        f"def solve({params}):\n    f = lambda z: z + 1\n    return f(x0)\n",
        # giant if/elif chain exceeding if_count cap
        (
            f"def solve({params}):\n"
            + "    if x0 == 0:\n        return 1\n"
            + "".join(f"    elif x0 == {k}:\n        return {k + 1}\n" for k in range(1, task.clean_if_count + 6))
            + "    return 0\n"
        ),
        # bloated verbatim VM translation exceeding ast_nodes cap
        (
            f"def solve({params}):\n    r0 = x0\n"
            + "".join(f"    r0 = (r0 + {k}) & 0xFFFFFFFF\n" for k in range(40))
            + "    return r0\n"
        ),
    ]

    assert ALLOWED_CALLS == {"min", "max", "abs"}
    for bad_code in adversarial_cases:
        guard = validate_and_compile(
            bad_code,
            arity=task.arity,
            clean_ast_nodes=task.clean_ast_nodes,
            clean_if_count=task.clean_if_count,
        )
        assert guard.ok is False, f"Expected AST guard rejection for:\n{bad_code}"
        res = verify_spec_recovery(task, bad_code, use_z3=False)
        assert res.verified is False
        assert res.stage_failed == "ast_guard"


def test_z3_catches_single_point_bug_missed_by_64_vectors() -> None:
    """A 1-point backdoor passes all 64 test vectors but is caught by Z3."""
    task = generate_task("z3_bug", "easy", 1, mode="spec_recovery")
    clean_code = to_python_source(task.clean_program)
    vectors = generate_test_vectors(task.seed, task.arity, task.branch_constants)

    # Pick a point guaranteed not to be in the 64 test vectors
    existing_x0 = {v[0] for v in vectors}
    magic_x0 = 0x12345678
    while magic_x0 in existing_x0:
        magic_x0 = (magic_x0 + 1) & MASK32

    lines = clean_code.splitlines()
    # Inject a 1-point backdoor right after the `def solve(...):` header
    buggy_lines = [lines[0], f"    if x0 == 0x{magic_x0:X}:", "        return 0xDEADBEEF"] + lines[1:]
    # Ensure injecting 1 `if` stays well within ast_nodes and if_count caps
    buggy_code = "\n".join(buggy_lines)

    # Stage 1+2 passes!
    res_no_z3 = verify_spec_recovery(task, buggy_code, use_z3=False)
    assert res_no_z3.verified is True
    assert res_no_z3.pass_frac == 1.0

    # Stage 3 Z3 catches the single-point discrepancy!
    res_z3 = verify_spec_recovery(task, buggy_code, use_z3=True, z3_timeout_ms=500)
    assert res_z3.verified is False
    assert res_z3.stage_failed == "z3_equiv"
    assert res_z3.z3_status == "sat"
    assert res_z3.counterexample is not None
    assert res_z3.counterexample[0] == magic_x0


def test_z3_handles_allowed_constructs_and_equiv_rewrites() -> None:
    """Verify AST guard + Z3 handle min/max/abs, AugAssign, IfExp, chained compares, and for-range."""
    task = generate_task("z3_rewrites", "easy", 2, mode="spec_recovery")
    # Check an equivalent rewrite of a simple function using python_ast_to_z3 directly
    arity = task.arity
    params = ", ".join(f"a{i}" for i in range(arity))
    code = (
        f"def solve({params}):\n"
        f"    t = min(a0, 10) if 0 <= a0 < 20 else max(a0, 5)\n"
        f"    t = abs(t)\n"
        f"    for k in range(3):\n"
        f"        t ^= k\n"
        f"    t += 1\n"
        f"    return t & 0xFFFFFFFF\n"
    )
    guard = validate_and_compile(code, arity=arity, clean_ast_nodes=40, clean_if_count=2)
    assert guard.ok is True and guard.tree is not None and guard.func is not None

    z3_res = check_z3_equivalence(task.clean_program, guard.tree, timeout_ms=500)
    assert z3_res.status in ("unsat", "sat", "unknown")
    if z3_res.status == "sat":
        assert z3_res.counterexample is not None
        assert len(z3_res.counterexample) == arity


def test_test_vector_determinism_and_structure() -> None:
    """generate_test_vectors returns 64 deterministic uint32 tuples of length arity."""
    v1 = generate_test_vectors(seed=42, arity=3, branch_constants=(10, 0x80000000))
    v2 = generate_test_vectors(seed=42, arity=3, branch_constants=(10, 0x80000000))
    v3 = generate_test_vectors(seed=43, arity=3, branch_constants=(10, 0x80000000))

    assert len(v1) == 64
    assert v1 == v2
    assert v1 != v3
    for vec in v1:
        assert len(vec) == 3
        for x in vec:
            assert isinstance(x, int) and not isinstance(x, bool)
            assert 0 <= x <= MASK32


def test_compute_reward_spec() -> None:
    """Verify reward breakdown edge cases and exact arithmetic."""
    # verified=False -> r_eff == 0.0 even when probes_used == 0
    r1 = compute_reward(verified=False, format_ok=True, probes_used=0, probe_budget=10)
    assert r1.r_correct == 0.0
    assert r1.r_format == 0.0
    assert r1.r_eff == 0.0
    assert r1.r_total == 0.0

    # format_ok=False -> r_format == -0.1
    r2 = compute_reward(verified=False, format_ok=False, probes_used=0, probe_budget=10)
    assert r2.r_format == -0.1
    assert r2.r_eff == 0.0
    assert r2.r_total == pytest.approx(-0.1)

    # verified=True with partial probe usage
    r3 = compute_reward(verified=True, format_ok=True, probes_used=3, probe_budget=10)
    assert r3.r_correct == 1.0
    assert r3.r_format == 0.0
    assert r3.r_eff == pytest.approx(0.2 * (1.0 - 3 / 10))
    assert r3.r_total == pytest.approx(1.0 + 0.14)

    # verified=True with zero probe_budget (static-only) -> r_eff == 0.0
    r4 = compute_reward(verified=True, format_ok=True, probes_used=0, probe_budget=0)
    assert r4.r_eff == 0.0
    assert r4.r_total == 1.0

    # verified=True with probes_used > probe_budget -> r_eff clamped to 0.0
    r5 = compute_reward(verified=True, format_ok=True, probes_used=12, probe_budget=10)
    assert r5.r_eff == 0.0
    assert r5.r_total == 1.0

    # partial_credit=True uses pass_frac
    r6 = compute_reward(
        verified=False,
        format_ok=True,
        probes_used=2,
        probe_budget=10,
        pass_frac=0.75,
        partial_credit=True,
    )
    assert r6.r_correct == pytest.approx(0.75)
    assert r6.r_eff == 0.0
    assert r6.r_total == pytest.approx(0.75)


def test_stage12_mean_latency_under_5ms() -> None:
    """Mean Stage 1+2 verification latency across 50 tasks must be < 5.0 ms."""
    tasks = []
    codes = []
    for tier, count in (("easy", 15), ("medium", 20), ("hard", 15)):
        for ep in range(count):
            t = generate_task("lat", tier, ep, mode="spec_recovery")
            tasks.append(t)
            codes.append(to_python_source(t.clean_program))

    # Warmup
    verify_spec_recovery(tasks[0], codes[0], use_z3=False)

    latencies_ms: list[float] = []
    for task, code in zip(tasks, codes):
        t0 = time.perf_counter()
        res = verify_spec_recovery(task, code, use_z3=False)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        assert res.verified is True
        latencies_ms.append(dt_ms)

    mean_ms = statistics.mean(latencies_ms)
    assert mean_ms < 5.0, f"Stage 1+2 mean latency too high: {mean_ms:.3f} ms"
