"""Tests for CFG liveness, 5 composable obfuscation passes, 10k differential fuzzing, and curriculum."""

from __future__ import annotations

import json

import numpy as np
import pytest

from bytecode_arch.gen import (
    TIER_CONFIGS,
    BasicBlock,
    CleanProgram,
    IRBranchLT,
    IRBranchNonZero,
    IRBranchZero,
    IRHalt,
    IRInsn,
    IRJump,
    IRProgram,
    PASS_REGISTRY,
    TaskSpec,
    apply_obfuscation_pipeline,
    compile_to_ir,
    compute_block_dead_regs,
    compute_liveness,
    derive_episode_seed,
    eval_clean_program,
    generate_task,
    insn_reads_writes,
    lower_ir_to_program,
    pass_cff,
    pass_const_unfold,
    pass_dead_code,
    pass_opaque_pred,
    pass_reg_rename,
    synthesize_spec_recovery,
    synthesize_trigger_synthesis,
    term_reads,
)
from bytecode_arch.vm import MASK32, ArchVM, Opcode


def _sample_inputs(rng: np.random.Generator, arity: int, count: int) -> list[list[int]]:
    edge_vals = (0, 1, 2, 0x7FFFFFFF, 0x80000000, MASK32)
    out: list[list[int]] = []
    for idx in range(min(4, count)):
        out.append([edge_vals[(idx + j) % len(edge_vals)] for j in range(arity)])
    if count > len(out):
        rem = count - len(out)
        rand_rows = rng.integers(0, 1 << 32, size=(rem, arity), dtype=np.uint64)
        for row in rand_rows:
            out.append([int(v) for v in row])
    return out


def test_liveness_helpers() -> None:
    assert insn_reads_writes(IRInsn(Opcode.MOV, 2, 5, 0)) == ({5}, {2})
    assert insn_reads_writes(IRInsn(Opcode.LOADI, 3, 1234, 0)) == (set(), {3})
    assert insn_reads_writes(IRInsn(Opcode.LOAD, 1, 4, 7)) == ({4}, {1})
    assert insn_reads_writes(IRInsn(Opcode.STORE, 2, 10, 6)) == ({2, 6}, set())
    assert insn_reads_writes(IRInsn(Opcode.ADD, 0, 1, 2)) == ({1, 2}, {0})
    assert insn_reads_writes(IRInsn(Opcode.XOR, 4, 4, 3)) == ({4, 3}, {4})

    assert term_reads(IRHalt(0)) == {0}
    assert term_reads(IRHalt(1)) == set()
    assert term_reads(IRJump("b")) == set()
    assert term_reads(IRBranchZero(3, "t", "f")) == {3}
    assert term_reads(IRBranchNonZero(5, "t", "f")) == {5}
    assert term_reads(IRBranchLT(2, 4, "t", "f")) == {2, 4}

    ir = IRProgram(
        arity=2,
        entry_label="entry",
        blocks={
            "entry": BasicBlock(
                label="entry",
                insns=[IRInsn(Opcode.ADD, 2, 0, 1)],
                term=IRBranchZero(2, "left", "right"),
            ),
            "left": BasicBlock(
                label="left",
                insns=[IRInsn(Opcode.MOV, 0, 1, 0)],
                term=IRHalt(0),
            ),
            "right": BasicBlock(
                label="right",
                insns=[IRInsn(Opcode.LOADI, 0, 99, 0)],
                term=IRHalt(0),
            ),
            "dead": BasicBlock(
                label="dead",
                insns=[IRInsn(Opcode.ADD, 7, 6, 5)],
                term=IRHalt(0),
                is_dead=True,
            ),
        },
        block_order=["entry", "left", "right", "dead"],
    )
    live_in, live_out = compute_liveness(ir)
    assert set(live_in.keys()) == {"entry", "left", "right"}
    assert live_out["entry"] == {1}
    assert live_in["entry"] == {0, 1}
    assert live_in["left"] == {1}
    assert live_in["right"] == set()

    dead_after = compute_block_dead_regs(ir.blocks["entry"], live_out["entry"])
    assert dead_after == [{0, 3, 4, 5, 6, 7}]


@pytest.mark.parametrize("pass_name", list(PASS_REGISTRY.keys()))
def test_individual_passes_both_modes(pass_name: str) -> None:
    rng = np.random.default_rng(1001 + hash(pass_name) % 1000)

    for mode in ("spec_recovery", "trigger_synthesis"):
        for i in range(10):
            arity = (i % 4) + 1
            if mode == "spec_recovery":
                clean = synthesize_spec_recovery(rng, arity=arity, depth=3, allow_loop=(i % 2 == 0))
            else:
                clean = synthesize_trigger_synthesis(rng, arity=arity, depth=3, witness_bits=16)

            clean_ir = compile_to_ir(clean)
            clean_prog = lower_ir_to_program(clean_ir)

            obf_ir = PASS_REGISTRY[pass_name](clean_ir, rng, mode)
            obf_prog = lower_ir_to_program(obf_ir)

            assert obf_prog.instructions != clean_prog.instructions

            if pass_name in ("dead_code", "opaque_pred"):
                assert len(obf_prog.dead_pcs) > 0
                decoy_halts = [
                    obf_prog.instructions[pc]
                    for pc in obf_prog.dead_pcs
                    if obf_prog.instructions[pc].op == Opcode.HALT
                ]
                assert len(decoy_halts) > 0
                expected_decoy_code = 1 if mode == "trigger_synthesis" else 0
                assert all(ins.a == expected_decoy_code for ins in decoy_halts)

            if clean.witness is not None:
                halted, exit_code, _ = ArchVM.run_fast(obf_prog, list(clean.witness), max_steps=1024)
                assert halted is True
                assert exit_code == 1

            for inp in _sample_inputs(rng, arity, 16):
                exp_exit, exp_val = eval_clean_program(clean, inp)
                halted, exit_code, ret_val = ArchVM.run_fast(obf_prog, inp, max_steps=1024)
                assert halted is True
                assert exit_code == exp_exit
                if exp_exit == 0:
                    assert ret_val == exp_val


def test_const_unfold_aliasing_safety() -> None:
    # Construct ADD/XOR where dst == a or dst == b, both with and without enough dead regs
    rng = np.random.default_rng(2026)
    ir = IRProgram(
        arity=2,
        entry_label="entry",
        blocks={
            "entry": BasicBlock(
                label="entry",
                insns=[
                    IRInsn(Opcode.ADD, 0, 0, 1),  # R0 = x0 + x1; R2..R7 dead -> MBA safe
                    IRInsn(Opcode.XOR, 0, 0, 1),  # R0 = R0 ^ x1; R2..R7 dead -> MBA safe
                ],
                term=IRHalt(0),
            )
        },
        block_order=["entry"],
    )
    for _ in range(20):
        obf_ir = pass_const_unfold(ir, rng, "spec_recovery")
        obf_prog = lower_ir_to_program(obf_ir)
        for x0, x1 in _sample_inputs(rng, 2, 16):
            expected = (((x0 + x1) & MASK32) ^ x1) & MASK32
            halted, code, val = ArchVM.run_fast(obf_prog, [x0, x1])
            assert (halted, code, val) == (True, 0, expected)

    # Now make R2..R7 all live across ADD R0, R0, R1 so MBA must NOT be applied
    ir_tight = IRProgram(
        arity=2,
        entry_label="entry",
        blocks={
            "entry": BasicBlock(
                label="entry",
                insns=[
                    IRInsn(Opcode.LOADI, 2, 1, 0),
                    IRInsn(Opcode.LOADI, 3, 2, 0),
                    IRInsn(Opcode.LOADI, 4, 3, 0),
                    IRInsn(Opcode.LOADI, 5, 4, 0),
                    IRInsn(Opcode.LOADI, 6, 5, 0),
                    IRInsn(Opcode.LOADI, 7, 6, 0),
                    IRInsn(Opcode.ADD, 0, 0, 1),
                    IRInsn(Opcode.ADD, 0, 0, 2),
                    IRInsn(Opcode.ADD, 0, 0, 3),
                    IRInsn(Opcode.ADD, 0, 0, 4),
                    IRInsn(Opcode.ADD, 0, 0, 5),
                    IRInsn(Opcode.ADD, 0, 0, 6),
                    IRInsn(Opcode.ADD, 0, 0, 7),
                ],
                term=IRHalt(0),
            )
        },
        block_order=["entry"],
    )
    for _ in range(10):
        obf_ir = pass_const_unfold(ir_tight, rng, "spec_recovery")
        obf_prog = lower_ir_to_program(obf_ir)
        for x0, x1 in _sample_inputs(rng, 2, 12):
            expected = (x0 + x1 + 1 + 2 + 3 + 4 + 5 + 6) & MASK32
            halted, code, val = ArchVM.run_fast(obf_prog, [x0, x1])
            assert (halted, code, val) == (True, 0, expected)


def test_cff_mem_fallback_when_all_regs_used() -> None:
    rng = np.random.default_rng(3030)
    # Build a CFG where every register 0..7 is used in non-entry blocks, forcing MEM[63] fallback
    ir = IRProgram(
        arity=2,
        entry_label="entry",
        blocks={
            "entry": BasicBlock(
                label="entry",
                insns=[
                    IRInsn(Opcode.LOADI, 5, 0, 0),
                    IRInsn(Opcode.STORE, 5, 0, 0),
                    IRInsn(Opcode.STORE, 5, 1, 1),
                ],
                term=IRJump("blk1"),
            ),
            "blk1": BasicBlock(
                label="blk1",
                insns=[
                    IRInsn(Opcode.LOADI, 2, 10, 0),
                    IRInsn(Opcode.LOADI, 3, 20, 0),
                    IRInsn(Opcode.LOADI, 4, 30, 0),
                    IRInsn(Opcode.LOADI, 6, 40, 0),
                    IRInsn(Opcode.LOADI, 7, 50, 0),
                    IRInsn(Opcode.LOADI, 5, 0, 0),
                    IRInsn(Opcode.LOAD, 0, 5, 0),
                    IRInsn(Opcode.ADD, 0, 0, 7),
                    IRInsn(Opcode.STORE, 5, 2, 0),
                ],
                term=IRJump("blk2"),
            ),
            "blk2": BasicBlock(
                label="blk2",
                insns=[
                    IRInsn(Opcode.LOADI, 5, 0, 0),
                    IRInsn(Opcode.LOAD, 0, 5, 2),
                    IRInsn(Opcode.LOAD, 1, 5, 1),
                    IRInsn(Opcode.XOR, 0, 0, 1),
                ],
                term=IRHalt(0),
            ),
        },
        block_order=["entry", "blk1", "blk2"],
    )
    obf_ir = pass_cff(ir, rng, "spec_recovery")
    obf_prog = lower_ir_to_program(obf_ir)
    assert any(ins.op == Opcode.STORE and ins.b == 63 for ins in obf_prog.instructions)
    for x0, x1 in _sample_inputs(rng, 2, 16):
        expected = (((x0 + 50) & MASK32) ^ x1) & MASK32
        halted, code, val = ArchVM.run_fast(obf_prog, [x0, x1])
        assert (halted, code, val) == (True, 0, expected)


def test_10000_program_differential_fuzz() -> None:
    """Fuzz 10,000 random programs x 16 inputs across single and stacked pass combos."""
    rng = np.random.default_rng(20261208)
    all_passes = ["reg_rename", "const_unfold", "dead_code", "opaque_pred", "cff"]

    # Pre-build representative clean programs? No, synthesize fresh clean programs in pool + variety
    # Synthesizing 500 fresh CleanPrograms and applying 20 distinct pass pipelines each = 10,000
    # Wait: let's synthesize 2,000 distinct CleanPrograms and apply 5 pipelines each = 10,000 programs!
    # Or synthesize 10,000? Let's check speed: 10,000 syntheses of Mode A + Mode B is very fast too!
    mismatches = 0
    for i in range(10_000):
        mode = "spec_recovery" if (i % 2 == 0) else "trigger_synthesis"
        arity = (i % 4) + 1
        depth = 2 + (i % 4)  # 2..5
        if mode == "spec_recovery":
            clean = synthesize_spec_recovery(
                rng, arity=arity, depth=depth, allow_loop=(i % 5 == 0)
            )
        else:
            clean = synthesize_trigger_synthesis(rng, arity=arity, depth=depth, witness_bits=16)

        if i < 2000:
            passes = [all_passes[i % len(all_passes)]]
        elif i < 5000:
            passes = rng.choice(all_passes, size=2, replace=False).tolist()
        elif i < 8000:
            k = 3 + (i % 2)
            passes = rng.choice(all_passes, size=k, replace=False).tolist()
        else:
            passes = list(all_passes)
            rng.shuffle(passes)

        ir = compile_to_ir(clean)
        obf_ir = apply_obfuscation_pipeline(ir, passes, rng, mode=mode)
        obf_prog = lower_ir_to_program(obf_ir)

        if clean.witness is not None:
            halted, exit_code, _ = ArchVM.run_fast(obf_prog, list(clean.witness), max_steps=2048)
            if not halted or exit_code != 1:
                mismatches += 1
                break

        for inp in _sample_inputs(rng, arity, 16):
            exp_exit, exp_val = eval_clean_program(clean, inp)
            halted, exit_code, ret_val = ArchVM.run_fast(obf_prog, inp, max_steps=2048)
            if not halted or exit_code != exp_exit or (exp_exit == 0 and ret_val != exp_val):
                mismatches += 1
                break
        if mismatches:
            break

    assert mismatches == 0


def test_500_programs_64_inputs_differential() -> None:
    """Verify 500 stacked-obfuscation programs across 64 inputs each with 0 mismatches."""
    rng = np.random.default_rng(777888)
    all_passes = ["reg_rename", "const_unfold", "dead_code", "opaque_pred", "cff"]
    for i in range(500):
        mode = "spec_recovery" if (i % 2 == 0) else "trigger_synthesis"
        arity = (i % 4) + 1
        depth = 2 + (i % 4)
        if mode == "spec_recovery":
            clean = synthesize_spec_recovery(rng, arity=arity, depth=depth, allow_loop=(i % 3 == 0))
        else:
            clean = synthesize_trigger_synthesis(rng, arity=arity, depth=depth, witness_bits=20)

        k = 2 + (i % 4)  # 2..5 passes
        passes = rng.choice(all_passes, size=k, replace=False).tolist()
        obf_ir = apply_obfuscation_pipeline(compile_to_ir(clean), passes, rng, mode=mode)
        obf_prog = lower_ir_to_program(obf_ir)

        if clean.witness is not None:
            halted, exit_code, _ = ArchVM.run_fast(obf_prog, list(clean.witness), max_steps=2048)
            assert halted is True and exit_code == 1

        for inp in _sample_inputs(rng, arity, 64):
            exp_exit, exp_val = eval_clean_program(clean, inp)
            halted, exit_code, ret_val = ArchVM.run_fast(obf_prog, inp, max_steps=2048)
            assert halted is True
            assert exit_code == exp_exit
            if exp_exit == 0:
                assert ret_val == exp_val


def test_curriculum_deterministic_seeding_and_disjointness() -> None:
    t1 = generate_task("train", "medium", 42)
    t2 = generate_task("train", "medium", 42)
    assert t1 == t2

    seen_seeds: set[int] = set()
    for split in ("train", "eval_id", "eval_ood"):
        for tier in TIER_CONFIGS:
            for ep in range(50):
                s = derive_episode_seed(split, tier, ep)
                assert s not in seen_seeds
                seen_seeds.add(s)


def test_all_5_curriculum_tiers_and_roundtrip() -> None:
    expected_budgets = {
        "easy": (6, 4, 10, 512),
        "medium": (8, 6, 12, 512),
        "hard": (10, 8, 14, 512),
        "ood_depth": (10, 8, 14, 1024),
        "ood_combo": (10, 8, 14, 1024),
    }

    rng = np.random.default_rng(555)
    for tier, (b, d, t, max_steps) in expected_budgets.items():
        for ep, mode in enumerate(("spec_recovery", "trigger_synthesis")):
            spec = generate_task("eval", tier, ep, mode=mode)
            assert spec.tier == tier
            assert spec.mode == mode
            assert spec.probe_budget == b
            assert spec.max_disasm == d
            assert spec.max_turns == t
            assert spec.max_steps == max_steps

            if tier == "easy":
                assert len(spec.passes) <= 1
                assert set(spec.passes) <= {"reg_rename", "dead_code"}
            elif tier == "medium":
                assert len(spec.passes) == 2
                assert set(spec.passes) <= {"reg_rename", "dead_code", "const_unfold", "opaque_pred"}
            elif tier == "hard":
                assert len(spec.passes) == 2
                assert "cff" in spec.passes
            elif tier == "ood_depth":
                assert 3 <= len(spec.passes) <= 4
                assert len(set(spec.passes)) == len(spec.passes)
            elif tier == "ood_combo":
                assert {"cff", "opaque_pred", "const_unfold"} <= set(spec.passes)

            # Verify halting within spec.max_steps
            if spec.witness is not None:
                halted, code, _ = ArchVM.run_fast(
                    spec.program, list(spec.witness), max_steps=spec.max_steps
                )
                assert halted is True and code == 1

            for inp in _sample_inputs(rng, spec.arity, 8):
                exp_exit, exp_val = eval_clean_program(spec.clean_program, inp)
                halted, code, val = ArchVM.run_fast(spec.program, inp, max_steps=spec.max_steps)
                assert halted is True
                assert code == exp_exit
                if exp_exit == 0:
                    assert val == exp_val

            # JSON roundtrip
            raw = json.dumps(spec.to_dict())
            restored = TaskSpec.from_dict(json.loads(raw))
            assert restored == spec
