"""ISA definitions, Program representation, and disassembler for ArchVM."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import IntEnum
from typing import Any

MASK32: int = 0xFFFFFFFF
NUM_REGS: int = 8
MEM_SIZE: int = 64
MEM_MASK: int = 63
DEFAULT_MAX_STEPS: int = 512


class Opcode(IntEnum):
    """18-opcode register VM instruction set."""

    MOV = 0
    LOADI = 1
    LOAD = 2
    STORE = 3
    ADD = 4
    SUB = 5
    MUL = 6
    MOD = 7
    XOR = 8
    AND = 9
    OR = 10
    SHL = 11
    SHR = 12
    JMP = 13
    JZ = 14
    JNZ = 15
    JLT = 16
    HALT = 17


_ALU_OPCODES = frozenset(
    {
        Opcode.ADD,
        Opcode.SUB,
        Opcode.MUL,
        Opcode.MOD,
        Opcode.XOR,
        Opcode.AND,
        Opcode.OR,
        Opcode.SHL,
        Opcode.SHR,
    }
)


@dataclass(frozen=True, slots=True)
class Instruction:
    """Single ArchVM instruction with canonical 4-slot encoding (op, a, b, c)."""

    op: Opcode
    a: int = 0
    b: int = 0
    c: int = 0

    def __post_init__(self) -> None:
        op = Opcode(self.op)
        a = int(self.a)
        b = int(self.b)
        c = int(self.c)
        if op == Opcode.LOADI:
            b &= MASK32
        object.__setattr__(self, "op", op)
        object.__setattr__(self, "a", a)
        object.__setattr__(self, "b", b)
        object.__setattr__(self, "c", c)

    def to_tuple(self) -> tuple[int, int, int, int]:
        """Return compact integer 4-tuple for fast VM execution."""
        b = self.b & MASK32 if self.op == Opcode.LOADI else self.b
        return (int(self.op), int(self.a), int(b), int(self.c))

    def to_dict(self) -> dict[str, int | str]:
        """Serialize instruction to a JSON-compatible dictionary."""
        return {
            "op": self.op.name,
            "a": self.a,
            "b": self.b,
            "c": self.c,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Instruction:
        """Deserialize instruction from a dictionary."""
        raw_op = data["op"]
        op = Opcode[raw_op] if isinstance(raw_op, str) else Opcode(int(raw_op))
        return cls(
            op=op,
            a=int(data.get("a", 0)),
            b=int(data.get("b", 0)),
            c=int(data.get("c", 0)),
        )

    @classmethod
    def mov(cls, dst: int, src: int) -> Instruction:
        return cls(Opcode.MOV, dst, src, 0)

    @classmethod
    def loadi(cls, dst: int, imm32: int) -> Instruction:
        return cls(Opcode.LOADI, dst, imm32 & MASK32, 0)

    @classmethod
    def load(cls, dst: int, base: int, off: int = 0) -> Instruction:
        return cls(Opcode.LOAD, dst, base, off)

    @classmethod
    def store(cls, base: int, off: int, src: int) -> Instruction:
        return cls(Opcode.STORE, base, off, src)

    @classmethod
    def jmp(cls, target_pc: int) -> Instruction:
        return cls(Opcode.JMP, target_pc, 0, 0)

    @classmethod
    def jz(cls, reg: int, target_pc: int) -> Instruction:
        return cls(Opcode.JZ, reg, target_pc, 0)

    @classmethod
    def jnz(cls, reg: int, target_pc: int) -> Instruction:
        return cls(Opcode.JNZ, reg, target_pc, 0)

    @classmethod
    def jlt(cls, r1: int, r2: int, target_pc: int) -> Instruction:
        return cls(Opcode.JLT, r1, r2, target_pc)

    @classmethod
    def halt(cls, code: int = 0) -> Instruction:
        return cls(Opcode.HALT, code, 0, 0)


@dataclass
class Program:
    """Flat ArchVM bytecode program with precomputed fast instruction tuples."""

    instructions: tuple[Instruction, ...]
    arity: int
    fast_insns: tuple[tuple[int, int, int, int], ...] = field(default=())
    live_pcs: frozenset[int] = field(default_factory=frozenset)
    dead_pcs: frozenset[int] = field(default_factory=frozenset)

    def __post_init__(self) -> None:
        self.instructions = tuple(self.instructions)
        self.arity = int(self.arity)
        if not self.fast_insns and self.instructions:
            self.fast_insns = tuple(ins.to_tuple() for ins in self.instructions)
        else:
            self.fast_insns = tuple(
                (int(op), int(a), int(b) & MASK32 if int(op) == Opcode.LOADI else int(b), int(c))
                for op, a, b, c in self.fast_insns
            )
        self.live_pcs = frozenset(self.live_pcs)
        self.dead_pcs = frozenset(self.dead_pcs)

    def to_dict(self) -> dict[str, Any]:
        """Serialize program to a JSON-compatible dictionary."""
        return {
            "arity": self.arity,
            "instructions": [ins.to_dict() for ins in self.instructions],
            "live_pcs": sorted(self.live_pcs),
            "dead_pcs": sorted(self.dead_pcs),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Program:
        """Deserialize program from a dictionary."""
        instructions = tuple(Instruction.from_dict(item) for item in data["instructions"])
        return cls(
            instructions=instructions,
            arity=int(data["arity"]),
            live_pcs=frozenset(int(pc) for pc in data.get("live_pcs", ())),
            dead_pcs=frozenset(int(pc) for pc in data.get("dead_pcs", ())),
        )


def _format_instruction(ins: Instruction) -> str:
    """Format a single instruction mnemonic and operands."""
    op = ins.op
    if op == Opcode.MOV:
        return f"MOV   R{ins.a}, R{ins.b}"
    if op == Opcode.LOADI:
        imm = ins.b & MASK32
        imm_str = str(imm) if imm <= 15 else f"0x{imm:X}"
        return f"LOADI R{ins.a}, {imm_str}"
    if op == Opcode.LOAD:
        return f"LOAD  R{ins.a}, [R{ins.b} + {ins.c}]"
    if op == Opcode.STORE:
        return f"STORE R{ins.a}, {ins.b}, R{ins.c}"
    if op in _ALU_OPCODES:
        return f"{op.name:<5} R{ins.a}, R{ins.b}, R{ins.c}"
    if op == Opcode.JMP:
        return f"JMP   {ins.a}"
    if op == Opcode.JZ:
        return f"JZ    R{ins.a}, {ins.b}"
    if op == Opcode.JNZ:
        return f"JNZ   R{ins.a}, {ins.b}"
    if op == Opcode.JLT:
        return f"JLT   R{ins.a}, R{ins.b}, {ins.c}"
    if op == Opcode.HALT:
        return f"HALT  {ins.a}"
    raise ValueError(f"Unknown opcode: {op}")


def disassemble(program: Program, start_pc: int = 0, end_pc: int | None = None) -> str:
    """Disassemble program instructions in [start_pc, end_pc) into readable text."""
    n = len(program.instructions)
    lo = max(0, start_pc)
    hi = n if end_pc is None else min(n, end_pc)
    if lo >= hi:
        return ""
    width = max(2, len(str(max(0, n - 1))))
    lines = [
        f"{pc:0{width}d}: {_format_instruction(program.instructions[pc])}"
        for pc in range(lo, hi)
    ]
    return "\n".join(lines)
