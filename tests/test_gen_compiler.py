"""Tests for Clean AST, procedural synthesis, Z3 translation, and CFG compiler."""

from __future__ import annotations

import json

import numpy as np
import pytest
import z3

from bytecode_arch.gen import (
    BasicBlock,
    BinOp,
    CleanProgram,
    Cond,
    Const,
    ForRange,
    IfStmt,
    IRHalt,
    IRInsn,
    IRProgram,
    Let,
    LocalVar,
    ReturnStmt,
    TriggerHalt,
    Var,
    clean_ast_stats,
    clean_to_z3,
    compile_clean_program,
    compile_to_ir,
    eval_clean_program,
    generate_task,
    lower_ir_to_program,
    synthesize_spec_recovery,
    synthesize_trigger_synthesis,
    to_python_source,
)
from bytecode_arch.vm import MASK32, ArchVM, Opcode


def _edge_and_random_inputs(
    rng: np.random.Generator, arity: int, count: int = 16
) -> list[list[int]]:
    edge_vals = [0, 1, 2, 0x7FFFFFFF, 0x80000000, MASK32]
    inputs: list[list[int]] = []
    for idx in range(min(4, count)):
        val = edge_vals[idx % len(edge_vals)]
        inputs.append([val if j == 0 else edge_vals[(idx + j) % len(edge_vals)] for j in range(arity)])
    while len(inputs) < count:
        row = rng.integers(0, 1 << 32, size=arity, dtype=np.uint64)
        inputs.append([int(v) for v in row])
    return inputs


def _eval_z3_concrete(
    z3_expr: z3.BitVecRef,
    z3_vars: list[z3.BitVecRef],
    inputs: list[int],
) -> int:
    subs = [(var, z3.BitVecVal(val & MASK32, 32)) for var, val in zip(z3_vars, inputs)]
    simplified = z3.simplify(z3.substitute(z3_expr, *subs))
    return int(simplified.as_long()) & MASK32


def test_500_mode_a_spec_recovery_programs() -> None:
    rng = np.random.default_rng(12345)
    for i in range(500):
        arity = (i % 4) + 1
        depth = 2 + (i % 5)  # 2..6
        allow_loop = (i % 3 == 0)
        prog = synthesize_spec_recovery(rng, arity=arity, depth=depth, allow_loop=allow_loop)

        assert prog.mode == "spec_recovery"
        assert prog.arity == arity
        assert prog.witness is None

        # Verify Python source executes and AST stats parse cleanly
        py_src = to_python_source(prog)
        ns: dict[str, object] = {}
        exec(py_src, ns)
        solve_fn = ns["solve"]
        node_count, if_count = clean_ast_stats(prog)
        assert node_count > 0
        assert if_count >= 0

        # Compile to ArchVM Program and check R6/R7 remain untouched
        ir = compile_to_ir(prog)
        for blk in ir.blocks.values():
            for insn in blk.insns:
                if insn.op == Opcode.MOV:
                    assert insn.a < 6 and insn.b < 6
                elif insn.op == Opcode.LOADI:
                    assert insn.a < 6
                elif insn.op == Opcode.LOAD:
                    assert insn.a < 6 and insn.b < 6
                elif insn.op == Opcode.STORE:
                    assert insn.a < 6 and insn.c < 6
                elif insn.op in {
                    Opcode.ADD,
                    Opcode.SUB,
                    Opcode.MUL,
                    Opcode.MOD,
                    Opcode.XOR,
                    Opcode.AND,
                    Opcode.OR,
                    Opcode.SHL,
                    Opcode.SHR,
                }:
                    assert insn.a < 6 and insn.b < 6 and insn.c < 6

        vm_prog = lower_ir_to_program(ir)
        assert vm_prog.live_pcs | vm_prog.dead_pcs == frozenset(range(len(vm_prog.instructions)))
        assert not (vm_prog.live_pcs & vm_prog.dead_pcs)

        # Build Z3 expression once per program (verify on a subset of inputs for speed + full coverage)
        z3_vars = [z3.BitVec(f"x{k}", 32) for k in range(arity)]
        z3_expr = clean_to_z3(prog, z3_vars)

        test_inputs = _edge_and_random_inputs(rng, arity, count=16)
        for idx, inp in enumerate(test_inputs):
            exit_code, expected_val = eval_clean_program(prog, inp)
            assert exit_code == 0

            py_val = solve_fn(*inp)  # type: ignore[operator]
            assert py_val == expected_val

            halted, vm_exit, vm_val = ArchVM.run_fast(vm_prog, inp)
            assert halted is True
            assert vm_exit == 0
            assert vm_val == expected_val

            if idx < 4:
                z3_val = _eval_z3_concrete(z3_expr, z3_vars, inp)
                assert z3_val == expected_val


def test_500_mode_b_trigger_synthesis_programs() -> None:
    rng = np.random.default_rng(67890)
    for i in range(500):
        arity = (i % 4) + 1
        depth = 2 + (i % 4)  # 2..5
        prog = synthesize_trigger_synthesis(rng, arity=arity, depth=depth)

        assert prog.mode == "trigger_synthesis"
        assert prog.arity == arity
        assert prog.witness is not None
        assert len(prog.witness) == arity

        vm_prog = compile_clean_program(prog)
        halted, vm_exit, _ = ArchVM.run_fast(vm_prog, list(prog.witness))
        assert halted is True
        assert vm_exit == 1

        ast_exit, _ = eval_clean_program(prog, list(prog.witness))
        assert ast_exit == 1

        test_inputs = _edge_and_random_inputs(rng, arity, count=16)
        for inp in test_inputs:
            expected_exit, _ = eval_clean_program(prog, inp)
            halted, vm_exit, _ = ArchVM.run_fast(vm_prog, inp)
            assert halted is True
            assert vm_exit == expected_exit


def test_clean_program_json_roundtrip() -> None:
    rng = np.random.default_rng(42)
    prog_a = synthesize_spec_recovery(rng, arity=3, depth=4, allow_loop=True)
    prog_b = synthesize_trigger_synthesis(rng, arity=3, depth=4)

    for prog in (prog_a, prog_b):
        raw_json = json.dumps(prog.to_dict())
        restored = CleanProgram.from_dict(json.loads(raw_json))
        assert restored == prog


def test_non_degeneracy_filter_on_mode_a() -> None:
    rng = np.random.default_rng(999)
    for arity in range(1, 5):
        prog = synthesize_spec_recovery(rng, arity=arity, depth=4, allow_loop=(arity % 2 == 0))
        samples = rng.integers(0, 1 << 32, size=(32, arity), dtype=np.uint64)
        outputs = {eval_clean_program(prog, [int(v) for v in row])[1] for row in samples}
        assert len(outputs) >= 4

        # Check every coordinate influences the output on at least one sample
        for coord in range(arity):
            observed_change = False
            for row in samples[:16]:
                base_inp = [int(v) for v in row]
                _, base_out = eval_clean_program(prog, base_inp)
                for delta in (1, 0x12345678, MASK32):
                    alt_inp = list(base_inp)
                    alt_inp[coord] = (alt_inp[coord] ^ delta) & MASK32
                    _, alt_out = eval_clean_program(prog, alt_inp)
                    if alt_out != base_out:
                        observed_change = True
                        break
                if observed_change:
                    break
            assert observed_change, f"Output did not depend on x_{coord}"


def test_deep_expression_register_spilling_and_edge_semantics() -> None:
    # Right-heavy deep binary tree of depth > 6 to force register spilling in MEM[..31]
    expr: BinOp | Var | Const = Var(0)
    for k in range(1, 12):
        expr = BinOp("add", Var(k % 2), BinOp("xor", expr, Const(k * 131 + 7)))

    prog = CleanProgram(
        mode="spec_recovery",
        arity=2,
        stmts=(
            Let("a", BinOp("mod", Var(0), Const(0))),  # mod by 0 -> 0
            Let("b", BinOp("mod", Var(0), Var(1))),    # dynamic mod including 0
            Let("c", BinOp("shl", Var(0), Const(35))), # shift masked & 31 -> 3
            Let("d", BinOp("shr", Const(-1), Const(4))),
            IfStmt(
                cond=Cond("ge", LocalVar("c"), LocalVar("d")),
                then_body=(ReturnStmt(BinOp("add", LocalVar("a"), expr)),),
                else_body=(
                    ForRange(
                        "i",
                        3,
                        (Let("b", BinOp("add", LocalVar("b"), LocalVar("i"))),),
                    ),
                ),
            ),
            ReturnStmt(BinOp("xor", LocalVar("b"), expr)),
        ),
    )

    vm_prog = compile_clean_program(prog)
    ns: dict[str, object] = {}
    exec(to_python_source(prog), ns)
    solve_fn = ns["solve"]
    z3_vars = [z3.BitVec("x0", 32), z3.BitVec("x1", 32)]
    z3_expr = clean_to_z3(prog, z3_vars)

    # Verify early-return path merging in Z3 with a Solver check on concrete cases
    cases = [
        [0, 0],
        [1, 0],
        [0xFFFFFFFF, 0],
        [0x80000000, 7],
        [0x12345678, 0x9ABCDEF0],
    ]
    for inp in cases:
        _, ast_val = eval_clean_program(prog, inp)
        halted, vm_exit, vm_val = ArchVM.run_fast(vm_prog, inp)
        assert halted is True and vm_exit == 0
        assert vm_val == ast_val
        assert solve_fn(*inp) == ast_val  # type: ignore[operator]
        assert _eval_z3_concrete(z3_expr, z3_vars, inp) == ast_val


def test_ir_dead_blocks_marked_in_lower_ir() -> None:
    ir = IRProgram(
        arity=1,
        entry_label="entry",
        blocks={
            "entry": BasicBlock(
                label="entry",
                insns=[IRInsn(Opcode.LOADI, 0, 42, 0)],
                term=IRHalt(0),
                is_dead=False,
            ),
            "dead_blk": BasicBlock(
                label="dead_blk",
                insns=[IRInsn(Opcode.LOADI, 0, 99, 0)],
                term=IRHalt(1),
                is_dead=True,
            ),
        },
        block_order=["entry", "dead_blk"],
    )
    prog = lower_ir_to_program(ir)
    assert prog.live_pcs == frozenset({0, 1})
    assert prog.dead_pcs == frozenset({2, 3})
    halted, exit_code, ret = ArchVM.run_fast(prog, [0])
    assert (halted, exit_code, ret) == (True, 0, 42)


def test_z3_trigger_synthesis_satisfiability() -> None:
    rng = np.random.default_rng(777)
    prog = synthesize_trigger_synthesis(rng, arity=3, depth=3)
    assert prog.witness is not None

    z3_vars = [z3.BitVec(f"x{i}", 32) for i in range(prog.arity)]
    z3_out = clean_to_z3(prog, z3_vars)

    solver = z3.Solver()
    for v, w in zip(z3_vars, prog.witness):
        solver.add(v == z3.BitVecVal(w, 32))
    solver.add(z3_out == z3.BitVecVal(1, 32))
    assert solver.check() == z3.sat

    # Also verify non-witness point returns 0 in Z3
    solver2 = z3.Solver()
    for v, w in zip(z3_vars, prog.witness):
        solver2.add(v == z3.BitVecVal(w ^ 1, 32))
    solver2.add(z3_out == z3.BitVecVal(0, 32))
    assert solver2.check() == z3.sat


def test_easy_tier0_calibration_and_r5_zero_base() -> None:
    insn_counts: list[int] = []
    for episode_id in range(20):
        task = generate_task("eval_id", "easy", episode_id)
        n_insns = len(task.program.instructions)
        insn_counts.append(n_insns)
        assert n_insns <= 45, f"easy task {episode_id} too long: {n_insns} insns"

        if task.witness is not None:
            assert all(1 <= w < (1 << 10) for w in task.witness)
        if task.mode == "spec_recovery":
            assert task.clean_if_count == 0

        # Verify clean IR uses only R0..R5 (leaving R6, R7 untouched) and R5 only written once at entry
        clean_ir = compile_to_ir(task.clean_program)
        r5_writes = 0
        for blk in clean_ir.blocks.values():
            for insn in blk.insns:
                if insn.op == Opcode.MOV:
                    assert insn.a < 6 and insn.b < 6
                    if insn.a == 5:
                        r5_writes += 1
                elif insn.op == Opcode.LOADI:
                    assert insn.a < 6
                    if insn.a == 5:
                        r5_writes += 1
                elif insn.op == Opcode.LOAD:
                    assert insn.a < 5 and insn.b == 5
                elif insn.op == Opcode.STORE:
                    assert insn.a == 5 and insn.c < 6
                elif insn.op in {
                    Opcode.ADD,
                    Opcode.SUB,
                    Opcode.MUL,
                    Opcode.MOD,
                    Opcode.XOR,
                    Opcode.AND,
                    Opcode.OR,
                    Opcode.SHL,
                    Opcode.SHR,
                }:
                    assert insn.a < 5 and insn.b < 5 and insn.c < 5
        assert r5_writes == 1

    mean_insns = sum(insn_counts) / len(insn_counts)
    assert mean_insns <= 28.0, f"easy mean insns {mean_insns:.2f} > 28"
