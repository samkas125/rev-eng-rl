"""Unit tests for ArchVM ISA, disassembler, execution engine, and watchpoints."""

from __future__ import annotations

import json

import pytest

from bytecode_arch.vm import (
    DEFAULT_MAX_STEPS,
    MASK32,
    MEM_MASK,
    MEM_SIZE,
    NUM_REGS,
    ArchVM,
    ExecResult,
    Instruction,
    Opcode,
    Program,
    WatchHit,
    WatchResult,
    disassemble,
)


def _run_both(program: Program, inputs: list[int], max_steps: int = DEFAULT_MAX_STEPS) -> ExecResult:
    """Execute via both ArchVM.run and ArchVM.run_fast and assert parity."""
    res = ArchVM.run(program, inputs, max_steps=max_steps)
    fast_res = ArchVM.run_fast(program, inputs, max_steps=max_steps)
    assert fast_res == (res.halted, res.exit_code, res.return_val)
    return res


def test_isa_constants_and_opcodes() -> None:
    assert MASK32 == 0xFFFFFFFF
    assert NUM_REGS == 8
    assert MEM_SIZE == 64
    assert MEM_MASK == 63
    assert DEFAULT_MAX_STEPS == 512

    expected = [
        ("MOV", 0),
        ("LOADI", 1),
        ("LOAD", 2),
        ("STORE", 3),
        ("ADD", 4),
        ("SUB", 5),
        ("MUL", 6),
        ("MOD", 7),
        ("XOR", 8),
        ("AND", 9),
        ("OR", 10),
        ("SHL", 11),
        ("SHR", 12),
        ("JMP", 13),
        ("JZ", 14),
        ("JNZ", 15),
        ("JLT", 16),
        ("HALT", 17),
    ]
    assert len(Opcode) == 18
    for name, val in expected:
        assert Opcode[name] == val


def test_mov_and_loadi_masking() -> None:
    prog = Program(
        instructions=(
            Instruction.loadi(2, 0x1_0000_0042),
            Instruction.mov(0, 2),
            Instruction.halt(0),
        ),
        arity=0,
    )
    assert prog.instructions[0].b == 0x42
    assert prog.fast_insns[0] == (Opcode.LOADI, 2, 0x42, 0)
    res = _run_both(prog, [])
    assert res == ExecResult(
        halted=True,
        exit_code=0,
        return_val=0x42,
        steps=3,
        final_pc=2,
        unique_pcs=3,
        last_branch_pc=None,
    )


def test_input_masking_and_arity_validation() -> None:
    prog = Program(instructions=(Instruction.halt(0),), arity=2)
    res = _run_both(prog, [0x1_0000_0007, -1])
    assert res.halted is True
    assert res.return_val == 7

    with pytest.raises(ValueError):
        ArchVM.run(prog, [1])
    with pytest.raises(ValueError):
        ArchVM.run_fast(prog, [1, 2, 3])
    with pytest.raises(ValueError):
        ArchVM.run_watchpoint(prog, [1], watch_pc=0, regs=["R0"])


def test_arithmetic_uint32_wraparound() -> None:
    # ADD wraparound: 0xFFFFFFFF + 5 == 4
    add_prog = Program(
        instructions=(
            Instruction(Opcode.ADD, 0, 0, 1),
            Instruction.halt(0),
        ),
        arity=2,
    )
    assert _run_both(add_prog, [0xFFFFFFFF, 5]).return_val == 4

    # SUB wraparound: 2 - 5 == 0xFFFFFFFD
    sub_prog = Program(
        instructions=(
            Instruction(Opcode.SUB, 0, 0, 1),
            Instruction.halt(0),
        ),
        arity=2,
    )
    assert _run_both(sub_prog, [2, 5]).return_val == 0xFFFFFFFD

    # MUL wraparound: 0x10000 * 0x10001 == 0x10000
    mul_prog = Program(
        instructions=(
            Instruction(Opcode.MUL, 0, 0, 1),
            Instruction.halt(0),
        ),
        arity=2,
    )
    assert _run_both(mul_prog, [0x10000, 0x10001]).return_val == 0x10000


def test_mod_and_div_by_zero_semantics() -> None:
    prog = Program(
        instructions=(
            Instruction(Opcode.MOD, 0, 0, 1),
            Instruction.halt(0),
        ),
        arity=2,
    )
    assert _run_both(prog, [29, 7]).return_val == 1
    assert _run_both(prog, [29, 0]).return_val == 0


def test_bitwise_and_shift_semantics() -> None:
    # XOR, AND, OR
    bit_prog = Program(
        instructions=(
            Instruction(Opcode.XOR, 2, 0, 1),
            Instruction(Opcode.AND, 3, 0, 1),
            Instruction(Opcode.OR, 4, 2, 3),
            Instruction.mov(0, 4),
            Instruction.halt(0),
        ),
        arity=2,
    )
    assert _run_both(bit_prog, [0xF0F0, 0x0FF0]).return_val == (0xF0F0 | 0x0FF0)

    # SHL wraparound and shift masking (& 31)
    shl_prog = Program(
        instructions=(
            Instruction(Opcode.SHL, 0, 0, 1),
            Instruction.halt(0),
        ),
        arity=2,
    )
    assert _run_both(shl_prog, [0x80000001, 1]).return_val == 2
    assert _run_both(shl_prog, [0x12345678, 32]).return_val == 0x12345678
    assert _run_both(shl_prog, [3, 33]).return_val == 6

    # Logical SHR on 0x80000000 and shift masking (& 31)
    shr_prog = Program(
        instructions=(
            Instruction(Opcode.SHR, 0, 0, 1),
            Instruction.halt(0),
        ),
        arity=2,
    )
    assert _run_both(shr_prog, [0x80000000, 1]).return_val == 0x40000000
    assert _run_both(shr_prog, [0x80000000, 32]).return_val == 0x80000000
    assert _run_both(shr_prog, [0x80000000, 33]).return_val == 0x40000000


def test_load_store_memory_wraparound() -> None:
    # Store to (base + off) & 63 = (60 + 8) & 63 = 4, load from (2 + 2) & 63 = 4
    # Also test negative offset wraparound: (0 + (-1)) & 63 = 63, load from (63 + 0) = 63
    prog = Program(
        instructions=(
            Instruction.loadi(2, 60),
            Instruction.loadi(3, 0xCAFEBABE),
            Instruction.store(2, 8, 3),
            Instruction.loadi(4, 2),
            Instruction.load(5, 4, 2),
            Instruction.loadi(6, 0),
            Instruction.store(6, -1, 5),
            Instruction.loadi(7, 63),
            Instruction.load(0, 7, 0),
            Instruction.halt(0),
        ),
        arity=0,
    )
    res = _run_both(prog, [])
    assert res.halted is True
    assert res.return_val == 0xCAFEBABE


def test_control_flow_jmp_jz_jnz_jlt_and_halt_codes() -> None:
    # Test JMP, JZ, JNZ, unsigned JLT, and HALT 1
    prog = Program(
        instructions=(
            Instruction.jz(0, 2),      # 0: if R0 == 0 -> 2
            Instruction.jmp(5),        # 1: else -> 5
            Instruction.halt(0),       # 2: return 0
            Instruction.halt(99),      # 3: unreachable
            Instruction.halt(99),      # 4: unreachable
            Instruction.jnz(1, 7),     # 5: if R1 != 0 -> 7
            Instruction.halt(0),       # 6: return R0
            Instruction.jlt(0, 1, 9),  # 7: unsigned R0 < R1 -> 9
            Instruction.halt(0),       # 8: return R0
            Instruction.halt(1),       # 9: trigger!
        ),
        arity=2,
    )
    # R0=0 -> JZ jumps to 2 -> HALT 0
    r0 = _run_both(prog, [0, 5])
    assert (r0.halted, r0.exit_code, r0.last_branch_pc) == (True, 0, 0)

    # R0=1, R1=0 -> JZ not taken, JMP 5, JNZ not taken -> HALT 0 at pc 6
    r1 = _run_both(prog, [1, 0])
    assert (r1.halted, r1.exit_code, r1.last_branch_pc) == (True, 0, 5)

    # Unsigned JLT: 1 < 0xFFFFFFFF -> True -> HALT 1 at pc 9
    r2 = _run_both(prog, [1, 0xFFFFFFFF])
    assert (r2.halted, r2.exit_code, r2.final_pc, r2.last_branch_pc) == (True, 1, 9, 7)

    # Unsigned JLT: 0xFFFFFFFF < 1 -> False -> HALT 0 at pc 8
    r3 = _run_both(prog, [0xFFFFFFFF, 1])
    assert (r3.halted, r3.exit_code, r3.final_pc, r3.last_branch_pc) == (True, 0, 8, 7)


def test_max_steps_timeout() -> None:
    # Infinite loop: R0 += 1; JMP 0
    prog = Program(
        instructions=(
            Instruction.loadi(1, 1),
            Instruction(Opcode.ADD, 0, 0, 1),
            Instruction.jmp(1),
        ),
        arity=1,
    )
    res = _run_both(prog, [10], max_steps=11)
    assert res.halted is False
    assert res.exit_code == -1
    assert res.steps == 11
    # Step 0: LOADI R1, 1 -> pc=1
    # Steps 1..10: 5 iterations of (ADD, JMP) -> R0 = 15, pc = 1
    assert res.return_val == 15
    assert res.final_pc == 1
    assert res.unique_pcs == 3
    assert res.last_branch_pc == 2

    res_zero = _run_both(prog, [10], max_steps=0)
    assert (res_zero.halted, res_zero.exit_code, res_zero.steps) == (False, -1, 0)


def test_oob_pc_fault() -> None:
    # Jump past end
    prog_hi = Program(instructions=(Instruction.jmp(5),), arity=0)
    res_hi = _run_both(prog_hi, [])
    assert (res_hi.halted, res_hi.exit_code, res_hi.final_pc, res_hi.steps) == (False, -2, 5, 1)

    # Jump to negative PC
    prog_neg = Program(instructions=(Instruction.jmp(-1),), arity=0)
    res_neg = _run_both(prog_neg, [])
    assert (res_neg.halted, res_neg.exit_code, res_neg.final_pc, res_neg.steps) == (False, -2, -1, 1)

    # Fall off end without HALT
    prog_fall = Program(instructions=(Instruction.loadi(0, 99),), arity=0)
    res_fall = _run_both(prog_fall, [])
    assert (res_fall.halted, res_fall.exit_code, res_fall.return_val, res_fall.final_pc) == (
        False,
        -2,
        99,
        1,
    )


def test_watchpoint_logging_and_truncation() -> None:
    # Loop R0 from 0 to 10 (10 iterations hitting watch_pc=2)
    prog = Program(
        instructions=(
            Instruction.loadi(1, 1),         # 0
            Instruction.loadi(2, 10),        # 1
            Instruction(Opcode.ADD, 0, 0, 1),  # 2: watch_pc
            Instruction(Opcode.JLT, 0, 2, 2),  # 3: loop back while R0 < 10
            Instruction.halt(0),             # 4
        ),
        arity=1,
    )

    # 10 hits > max_hits=8 -> truncated=True, hits length 8
    w_trunc = ArchVM.run_watchpoint(prog, [0], watch_pc=2, regs=["R0", "R2"], max_hits=8)
    assert isinstance(w_trunc, WatchResult)
    assert w_trunc.halted is True
    assert w_trunc.exit_code == 0
    assert w_trunc.return_val == 10
    assert w_trunc.truncated is True
    assert len(w_trunc.hits) == 8
    assert w_trunc.hits[0] == {"step": 2, "regs": {"R0": 0, "R2": 10}}
    assert w_trunc.hits[7] == {"step": 16, "regs": {"R0": 7, "R2": 10}}

    # Exact fit (4 hits <= max_hits=8) -> truncated=False
    w_ok = ArchVM.run_watchpoint(prog, [6], watch_pc=2, regs=["R0"], max_hits=8)
    assert w_ok.truncated is False
    assert len(w_ok.hits) == 4
    assert [h["regs"]["R0"] for h in w_ok.hits] == [6, 7, 8, 9]

    # Exactly max_hits hits -> truncated=False
    w_exact = ArchVM.run_watchpoint(prog, [2], watch_pc=2, regs=["R0"], max_hits=8)
    assert w_exact.truncated is False
    assert len(w_exact.hits) == 8

    # WatchHit dataclass check
    wh = WatchHit(step=2, regs={"R0": 0})
    assert wh.to_dict() == {"step": 2, "regs": {"R0": 0}}

    # Invalid register name raises ValueError
    with pytest.raises(ValueError):
        ArchVM.run_watchpoint(prog, [0], watch_pc=2, regs=["R8"])


def test_watchpoint_timeout_and_oob() -> None:
    prog_loop = Program(instructions=(Instruction.jmp(0),), arity=0)
    w_to = ArchVM.run_watchpoint(prog_loop, [], watch_pc=0, regs=["R0"], max_hits=2, max_steps=5)
    assert (w_to.halted, w_to.exit_code, w_to.steps, w_to.truncated) == (False, -1, 5, True)
    assert len(w_to.hits) == 2

    prog_oob = Program(instructions=(Instruction.jmp(9),), arity=0)
    w_oob = ArchVM.run_watchpoint(prog_oob, [], watch_pc=0, regs=["R0"])
    assert (w_oob.halted, w_oob.exit_code, w_oob.steps, w_oob.truncated) == (False, -2, 1, False)
    assert len(w_oob.hits) == 1


def test_disassemble_formatting_and_slicing() -> None:
    prog = Program(
        instructions=(
            Instruction.loadi(4, 0x33),
            Instruction.loadi(6, 1),
            Instruction.mov(1, 0),
            Instruction.load(2, 1, 4),
            Instruction.store(1, 4, 2),
            Instruction(Opcode.ADD, 0, 1, 2),
            Instruction.jmp(9),
            Instruction.jz(0, 9),
            Instruction.jnz(0, 9),
            Instruction.jlt(0, 1, 10),
            Instruction.halt(0),
        ),
        arity=1,
    )
    full = disassemble(prog)
    lines = full.splitlines()
    assert len(lines) == 11
    assert lines[0] == "00: LOADI R4, 0x33"
    assert lines[1] == "01: LOADI R6, 1"
    assert lines[2] == "02: MOV   R1, R0"
    assert lines[3] == "03: LOAD  R2, [R1 + 4]"
    assert lines[4] == "04: STORE R1, 4, R2"
    assert lines[5] == "05: ADD   R0, R1, R2"
    assert lines[6] == "06: JMP   9"
    assert lines[7] == "07: JZ    R0, 9"
    assert lines[8] == "08: JNZ   R0, 9"
    assert lines[9] == "09: JLT   R0, R1, 10"
    assert lines[10] == "10: HALT  0"

    # Clamped slicing
    sliced = disassemble(prog, start_pc=-5, end_pc=2)
    assert sliced == "00: LOADI R4, 0x33\n01: LOADI R6, 1"
    assert disassemble(prog, start_pc=5, end_pc=5) == ""
    assert disassemble(prog, start_pc=10, end_pc=99) == "10: HALT  0"

    # 3-digit PC padding when len >= 101
    big_prog = Program(instructions=(Instruction.halt(0),) * 101, arity=0)
    big_lines = disassemble(big_prog, start_pc=0, end_pc=2).splitlines()
    assert big_lines == ["000: HALT  0", "001: HALT  0"]


def test_program_json_roundtrip() -> None:
    prog = Program(
        instructions=(
            Instruction.loadi(2, 0xDEADBEEF),
            Instruction(Opcode.XOR, 0, 0, 2),
            Instruction.loadi(3, 0x12345678),
            Instruction.halt(0),
        ),
        arity=1,
        live_pcs=frozenset({0, 1, 3}),
        dead_pcs=frozenset({2}),
    )
    payload = json.dumps(prog.to_dict())
    restored = Program.from_dict(json.loads(payload))
    assert restored == prog
    assert restored.fast_insns == prog.fast_insns
    assert _run_both(restored, [0xCAFE0000]).return_val == (0xCAFE0000 ^ 0xDEADBEEF)
