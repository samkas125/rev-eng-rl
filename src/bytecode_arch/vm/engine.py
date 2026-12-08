"""Pure-Python execution engine and watchpoint tracer for ArchVM."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from bytecode_arch.vm.isa import (
    DEFAULT_MAX_STEPS,
    MASK32,
    MEM_MASK,
    MEM_SIZE,
    NUM_REGS,
    Opcode,
    Program,
)

_REG_INDEX: dict[str, int] = {f"R{i}": i for i in range(NUM_REGS)}

_OP_MOV = int(Opcode.MOV)
_OP_LOADI = int(Opcode.LOADI)
_OP_LOAD = int(Opcode.LOAD)
_OP_STORE = int(Opcode.STORE)
_OP_ADD = int(Opcode.ADD)
_OP_SUB = int(Opcode.SUB)
_OP_MUL = int(Opcode.MUL)
_OP_MOD = int(Opcode.MOD)
_OP_XOR = int(Opcode.XOR)
_OP_AND = int(Opcode.AND)
_OP_OR = int(Opcode.OR)
_OP_SHL = int(Opcode.SHL)
_OP_SHR = int(Opcode.SHR)
_OP_JMP = int(Opcode.JMP)
_OP_JZ = int(Opcode.JZ)
_OP_JNZ = int(Opcode.JNZ)
_OP_JLT = int(Opcode.JLT)
_OP_HALT = int(Opcode.HALT)


@dataclass(frozen=True, slots=True)
class ExecResult:
    """Result of a full ArchVM execution."""

    halted: bool
    exit_code: int
    return_val: int
    steps: int
    final_pc: int
    unique_pcs: int
    last_branch_pc: int | None


@dataclass(frozen=True, slots=True)
class WatchHit:
    """Single register snapshot recorded when PC reaches a watchpoint."""

    step: int
    regs: dict[str, int]

    def to_dict(self) -> dict[str, object]:
        return {"step": self.step, "regs": dict(self.regs)}


@dataclass(frozen=True, slots=True)
class WatchResult:
    """Result of an ArchVM execution with a PC watchpoint."""

    halted: bool
    exit_code: int
    return_val: int
    steps: int
    hits: list[dict[str, object]]
    truncated: bool


def _init_registers(program: Program, inputs: Sequence[int]) -> list[int]:
    """Validate inputs against program arity and initialize R0..R7."""
    if program.arity < 0 or program.arity > NUM_REGS:
        raise ValueError(f"Invalid program arity {program.arity}; expected 0..{NUM_REGS}")
    if len(inputs) != program.arity:
        raise ValueError(f"Expected {program.arity} inputs, got {len(inputs)}")
    regs = [0] * NUM_REGS
    for idx, val in enumerate(inputs):
        regs[idx] = int(val) & MASK32
    return regs


def _exec_step(
    insn: tuple[int, int, int, int],
    pc: int,
    regs: list[int],
    mem: list[int],
) -> tuple[bool, int, int, int | None]:
    """Execute one decoded instruction.

    Returns (halted, exit_code, next_pc, branch_pc).
    """
    op, a, b, c = insn
    if op == _OP_MOV:
        regs[a] = regs[b]
        return False, 0, pc + 1, None
    if op == _OP_LOADI:
        regs[a] = b & MASK32
        return False, 0, pc + 1, None
    if op == _OP_LOAD:
        regs[a] = mem[(regs[b] + c) & MEM_MASK]
        return False, 0, pc + 1, None
    if op == _OP_STORE:
        mem[(regs[a] + b) & MEM_MASK] = regs[c]
        return False, 0, pc + 1, None
    if op == _OP_ADD:
        regs[a] = (regs[b] + regs[c]) & MASK32
        return False, 0, pc + 1, None
    if op == _OP_SUB:
        regs[a] = (regs[b] - regs[c]) & MASK32
        return False, 0, pc + 1, None
    if op == _OP_MUL:
        regs[a] = (regs[b] * regs[c]) & MASK32
        return False, 0, pc + 1, None
    if op == _OP_MOD:
        rc = regs[c]
        regs[a] = (regs[b] % rc) if rc != 0 else 0
        return False, 0, pc + 1, None
    if op == _OP_XOR:
        regs[a] = regs[b] ^ regs[c]
        return False, 0, pc + 1, None
    if op == _OP_AND:
        regs[a] = regs[b] & regs[c]
        return False, 0, pc + 1, None
    if op == _OP_OR:
        regs[a] = regs[b] | regs[c]
        return False, 0, pc + 1, None
    if op == _OP_SHL:
        regs[a] = (regs[b] << (regs[c] & 31)) & MASK32
        return False, 0, pc + 1, None
    if op == _OP_SHR:
        regs[a] = regs[b] >> (regs[c] & 31)
        return False, 0, pc + 1, None
    if op == _OP_JMP:
        return False, 0, a, pc
    if op == _OP_JZ:
        return False, 0, (b if regs[a] == 0 else pc + 1), pc
    if op == _OP_JNZ:
        return False, 0, (b if regs[a] != 0 else pc + 1), pc
    if op == _OP_JLT:
        return False, 0, (c if regs[a] < regs[b] else pc + 1), pc
    if op == _OP_HALT:
        return True, a, pc, None
    raise ValueError(f"Invalid opcode: {op}")


class ArchVM:
    """Deterministic 32-bit unsigned wrapping register virtual machine."""

    @staticmethod
    def run(
        program: Program,
        inputs: Sequence[int],
        max_steps: int = DEFAULT_MAX_STEPS,
    ) -> ExecResult:
        """Execute program on concrete inputs with full execution metadata."""
        reg_vals = _init_registers(program, inputs)
        mem = [0] * MEM_SIZE
        insns = program.fast_insns
        n_insns = len(insns)

        pc = 0
        steps = 0
        visited_pcs: set[int] = set()
        last_branch_pc: int | None = None

        while True:
            if pc < 0 or pc >= n_insns:
                return ExecResult(
                    halted=False,
                    exit_code=-2,
                    return_val=reg_vals[0],
                    steps=steps,
                    final_pc=pc,
                    unique_pcs=len(visited_pcs),
                    last_branch_pc=last_branch_pc,
                )
            if steps >= max_steps:
                return ExecResult(
                    halted=False,
                    exit_code=-1,
                    return_val=reg_vals[0],
                    steps=steps,
                    final_pc=pc,
                    unique_pcs=len(visited_pcs),
                    last_branch_pc=last_branch_pc,
                )

            visited_pcs.add(pc)
            steps += 1
            halted, exit_code, next_pc, branch_pc = _exec_step(
                insns[pc], pc, reg_vals, mem
            )
            if branch_pc is not None:
                last_branch_pc = branch_pc
            if halted:
                return ExecResult(
                    halted=True,
                    exit_code=exit_code,
                    return_val=reg_vals[0],
                    steps=steps,
                    final_pc=pc,
                    unique_pcs=len(visited_pcs),
                    last_branch_pc=last_branch_pc,
                )
            pc = next_pc

    @staticmethod
    def run_fast(
        program: Program,
        inputs: Sequence[int],
        max_steps: int = DEFAULT_MAX_STEPS,
    ) -> tuple[bool, int, int]:
        """Fast verification path returning (halted, exit_code, return_val)."""
        arity = program.arity
        if arity < 0 or arity > NUM_REGS:
            raise ValueError(f"Invalid program arity {arity}; expected 0..{NUM_REGS}")
        if len(inputs) != arity:
            raise ValueError(f"Expected {arity} inputs, got {len(inputs)}")

        mask32 = MASK32
        regs = [0, 0, 0, 0, 0, 0, 0, 0]
        for idx, val in enumerate(inputs):
            regs[idx] = int(val) & mask32
        mem = [0] * MEM_SIZE
        insns = program.fast_insns
        n_insns = len(insns)

        pc = 0
        steps = 0

        while True:
            if pc < 0 or pc >= n_insns:
                return (False, -2, regs[0])
            if steps >= max_steps:
                return (False, -1, regs[0])

            steps += 1
            op, a, b, c = insns[pc]

            if op == 0:  # MOV
                regs[a] = regs[b]
                pc += 1
            elif op == 1:  # LOADI
                regs[a] = b & mask32
                pc += 1
            elif op == 2:  # LOAD
                regs[a] = mem[(regs[b] + c) & 63]
                pc += 1
            elif op == 3:  # STORE
                mem[(regs[a] + b) & 63] = regs[c]
                pc += 1
            elif op == 4:  # ADD
                regs[a] = (regs[b] + regs[c]) & mask32
                pc += 1
            elif op == 5:  # SUB
                regs[a] = (regs[b] - regs[c]) & mask32
                pc += 1
            elif op == 6:  # MUL
                regs[a] = (regs[b] * regs[c]) & mask32
                pc += 1
            elif op == 7:  # MOD
                rc = regs[c]
                regs[a] = (regs[b] % rc) if rc != 0 else 0
                pc += 1
            elif op == 8:  # XOR
                regs[a] = regs[b] ^ regs[c]
                pc += 1
            elif op == 9:  # AND
                regs[a] = regs[b] & regs[c]
                pc += 1
            elif op == 10:  # OR
                regs[a] = regs[b] | regs[c]
                pc += 1
            elif op == 11:  # SHL
                regs[a] = (regs[b] << (regs[c] & 31)) & mask32
                pc += 1
            elif op == 12:  # SHR
                regs[a] = regs[b] >> (regs[c] & 31)
                pc += 1
            elif op == 13:  # JMP
                pc = a
            elif op == 14:  # JZ
                pc = b if regs[a] == 0 else pc + 1
            elif op == 15:  # JNZ
                pc = b if regs[a] != 0 else pc + 1
            elif op == 16:  # JLT
                pc = c if regs[a] < regs[b] else pc + 1
            elif op == 17:  # HALT
                return (True, a, regs[0])
            else:
                raise ValueError(f"Invalid opcode: {op}")

    @staticmethod
    def run_watchpoint(
        program: Program,
        inputs: Sequence[int],
        watch_pc: int,
        regs: Sequence[str],
        max_hits: int = 8,
        max_steps: int = DEFAULT_MAX_STEPS,
    ) -> WatchResult:
        """Execute program while logging watched registers whenever PC hits watch_pc."""
        if max_hits < 0:
            raise ValueError(f"max_hits must be non-negative, got {max_hits}")

        watched: list[tuple[str, int]] = []
        for reg_name in regs:
            idx = _REG_INDEX.get(reg_name)
            if idx is None:
                raise ValueError(f"Invalid register name {reg_name!r}; expected R0..R7")
            watched.append((reg_name, idx))

        reg_vals = _init_registers(program, inputs)
        mem = [0] * MEM_SIZE
        insns = program.fast_insns
        n_insns = len(insns)

        pc = 0
        steps = 0
        hits: list[dict[str, object]] = []
        truncated = False

        while True:
            if pc < 0 or pc >= n_insns:
                return WatchResult(
                    halted=False,
                    exit_code=-2,
                    return_val=reg_vals[0],
                    steps=steps,
                    hits=hits,
                    truncated=truncated,
                )
            if steps >= max_steps:
                return WatchResult(
                    halted=False,
                    exit_code=-1,
                    return_val=reg_vals[0],
                    steps=steps,
                    hits=hits,
                    truncated=truncated,
                )

            if pc == watch_pc:
                if len(hits) < max_hits:
                    hit = WatchHit(
                        step=steps,
                        regs={name: reg_vals[idx] for name, idx in watched},
                    )
                    hits.append(hit.to_dict())
                else:
                    truncated = True

            steps += 1
            halted, exit_code, next_pc, _ = _exec_step(insns[pc], pc, reg_vals, mem)
            if halted:
                return WatchResult(
                    halted=True,
                    exit_code=exit_code,
                    return_val=reg_vals[0],
                    steps=steps,
                    hits=hits,
                    truncated=truncated,
                )
            pc = next_pc
