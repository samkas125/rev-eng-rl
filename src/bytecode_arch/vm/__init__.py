"""ArchVM ISA, disassembler, and execution engine."""

from bytecode_arch.vm.engine import ArchVM, ExecResult, WatchHit, WatchResult
from bytecode_arch.vm.isa import (
    DEFAULT_MAX_STEPS,
    MASK32,
    MEM_MASK,
    MEM_SIZE,
    NUM_REGS,
    Instruction,
    Opcode,
    Program,
    disassemble,
)

__all__ = [
    "MASK32",
    "NUM_REGS",
    "MEM_SIZE",
    "MEM_MASK",
    "DEFAULT_MAX_STEPS",
    "Opcode",
    "Instruction",
    "Program",
    "disassemble",
    "ExecResult",
    "WatchHit",
    "WatchResult",
    "ArchVM",
]
