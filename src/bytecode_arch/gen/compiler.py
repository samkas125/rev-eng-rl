"""CFG intermediate representation and lowering compiler from CleanProgram to ArchVM Program."""

from __future__ import annotations

from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Union

from bytecode_arch.gen.ast_nodes import (
    BinOp,
    CleanProgram,
    Cond,
    Const,
    Expr,
    ForRange,
    IfStmt,
    Let,
    LocalVar,
    ReturnStmt,
    Stmt,
    TriggerHalt,
    Var,
)
from bytecode_arch.vm.isa import MASK32, Instruction, Opcode, Program

COMPILER_MEM_LIMIT: int = 32  # MEM[0..31] for compiler; MEM[32..63] reserved for obfuscation
EXPR_REGS: tuple[int, ...] = (0, 1, 2, 3, 4, 5)  # R0..R5; keep R6, R7 free

_BINOP_TO_OPCODE: dict[str, Opcode] = {
    "add": Opcode.ADD,
    "sub": Opcode.SUB,
    "mul": Opcode.MUL,
    "mod": Opcode.MOD,
    "xor": Opcode.XOR,
    "and": Opcode.AND,
    "or": Opcode.OR,
    "shl": Opcode.SHL,
    "shr": Opcode.SHR,
}


@dataclass(frozen=True, slots=True)
class IRInsn:
    """Single non-branching IR instruction."""

    op: Opcode
    a: int = 0
    b: int = 0
    c: int = 0


@dataclass(frozen=True, slots=True)
class IRJump:
    """Unconditional jump terminator."""

    target: str


@dataclass(frozen=True, slots=True)
class IRBranchZero:
    """Branch to true_label if reg == 0 else false_label."""

    reg: int
    true_label: str
    false_label: str


@dataclass(frozen=True, slots=True)
class IRBranchNonZero:
    """Branch to true_label if reg != 0 else false_label."""

    reg: int
    true_label: str
    false_label: str


@dataclass(frozen=True, slots=True)
class IRBranchLT:
    """Branch to true_label if regs[a] < regs[b] (unsigned) else false_label."""

    a: int
    b: int
    true_label: str
    false_label: str


@dataclass(frozen=True, slots=True)
class IRHalt:
    """Program halt terminator with exit code."""

    code: int = 0


IRTerminator = Union[IRJump, IRBranchZero, IRBranchNonZero, IRBranchLT, IRHalt]


@dataclass
class BasicBlock:
    """CFG basic block containing linear instructions and a single terminator."""

    label: str
    insns: list[IRInsn] = field(default_factory=list)
    term: IRTerminator = field(default_factory=lambda: IRHalt(0))
    is_dead: bool = False


@dataclass
class IRProgram:
    """Control-flow graph program representation."""

    arity: int
    entry_label: str
    blocks: dict[str, BasicBlock]
    block_order: list[str]


class _CompilerState:
    def __init__(self, arity: int) -> None:
        self.arity = arity
        self.local_slots: dict[str, int] = {}
        self.next_local_slot = arity
        self.min_spill_slot = COMPILER_MEM_LIMIT - 1
        self.active_spills: list[int] = []
        self.label_counter = 0
        self.blocks: dict[str, BasicBlock] = {}
        self.block_order: list[str] = []

    def fresh_label(self, prefix: str) -> str:
        lbl = f"{prefix}_{self.label_counter}"
        self.label_counter += 1
        self.block_order.append(lbl)
        return lbl

    def alloc_local(self, name: str) -> int:
        if name in self.local_slots:
            return self.local_slots[name]
        slot = self.next_local_slot
        if slot > self.min_spill_slot:
            raise MemoryError(
                f"Compiler local slots exhausted MEM[0..{COMPILER_MEM_LIMIT - 1}]"
            )
        self.next_local_slot += 1
        self.local_slots[name] = slot
        return slot

    def alloc_spill(self) -> int:
        # Find highest free slot from COMPILER_MEM_LIMIT - 1 down to next_local_slot
        slot = COMPILER_MEM_LIMIT - 1
        while slot in self.active_spills:
            slot -= 1
        if slot < self.next_local_slot:
            raise MemoryError(
                f"Compiler spill slots collided with locals in MEM[0..{COMPILER_MEM_LIMIT - 1}]"
            )
        self.min_spill_slot = min(self.min_spill_slot, slot)
        self.active_spills.append(slot)
        return slot

    def free_spill(self, slot: int) -> None:
        self.active_spills.remove(slot)

    def finish_block(self, label: str, insns: list[IRInsn], term: IRTerminator) -> None:
        self.blocks[label] = BasicBlock(label=label, insns=insns, term=term, is_dead=False)

    def compile_expr(self, expr: Expr, avail: Sequence[int], insns: list[IRInsn]) -> int:
        """Compile expr into avail[0] using only registers in avail (R0..R5)."""
        dst = avail[0]
        if isinstance(expr, Const):
            insns.append(IRInsn(Opcode.LOADI, dst, expr.val & MASK32, 0))
            return dst
        if isinstance(expr, Var):
            if expr.idx >= self.arity:
                raise ValueError(f"Var({expr.idx}) out of bounds for arity {self.arity}")
            insns.append(IRInsn(Opcode.LOADI, dst, 0, 0))
            insns.append(IRInsn(Opcode.LOAD, dst, dst, expr.idx))
            return dst
        if isinstance(expr, LocalVar):
            if expr.name not in self.local_slots:
                raise KeyError(f"Undefined local variable {expr.name!r}")
            slot = self.local_slots[expr.name]
            insns.append(IRInsn(Opcode.LOADI, dst, 0, 0))
            insns.append(IRInsn(Opcode.LOAD, dst, dst, slot))
            return dst
        if isinstance(expr, BinOp):
            alu_op = _BINOP_TO_OPCODE[expr.op]
            if len(avail) >= 3 or not isinstance(expr.right, BinOp):
                r_left = self.compile_expr(expr.left, avail, insns)
                r_right = self.compile_expr(expr.right, avail[1:], insns)
                insns.append(IRInsn(alu_op, dst, r_left, r_right))
                return dst

            # len(avail) == 2 and right is non-leaf: spill left result to MEM[spill_slot]
            r0, r1 = avail[0], avail[1]
            self.compile_expr(expr.left, (r0, r1), insns)
            spill_slot = self.alloc_spill()
            insns.append(IRInsn(Opcode.LOADI, r1, 0, 0))
            insns.append(IRInsn(Opcode.STORE, r1, spill_slot, r0))
            self.compile_expr(expr.right, (r0, r1), insns)
            insns.append(IRInsn(Opcode.LOADI, r1, 0, 0))
            insns.append(IRInsn(Opcode.LOAD, r1, r1, spill_slot))
            self.free_spill(spill_slot)
            # left is in r1, right is in r0
            insns.append(IRInsn(alu_op, r0, r1, r0))
            return r0
        raise TypeError(f"Unsupported Expr node: {type(expr)!r}")

    def compile_cond(
        self,
        cond: Cond,
        insns: list[IRInsn],
        true_label: str,
        false_label: str,
    ) -> IRTerminator:
        self.compile_expr(cond.left, EXPR_REGS, insns)
        self.compile_expr(cond.right, EXPR_REGS[1:], insns)
        if cond.op == "eq":
            insns.append(IRInsn(Opcode.SUB, 0, 0, 1))
            return IRBranchZero(reg=0, true_label=true_label, false_label=false_label)
        if cond.op == "ne":
            insns.append(IRInsn(Opcode.SUB, 0, 0, 1))
            return IRBranchNonZero(reg=0, true_label=true_label, false_label=false_label)
        if cond.op == "lt":
            return IRBranchLT(a=0, b=1, true_label=true_label, false_label=false_label)
        if cond.op == "ge":
            return IRBranchLT(a=0, b=1, true_label=false_label, false_label=true_label)
        raise ValueError(f"Unknown Cond op: {cond.op!r}")

    def compile_stmts(
        self,
        stmts: Sequence[Stmt],
        start_label: str,
        start_insns: list[IRInsn],
    ) -> tuple[str | None, list[IRInsn]]:
        cur_label: str | None = start_label
        cur_insns = start_insns

        for stmt in stmts:
            if cur_label is None:
                break
            if isinstance(stmt, Let):
                slot = self.alloc_local(stmt.name)
                self.compile_expr(stmt.expr, EXPR_REGS, cur_insns)
                cur_insns.append(IRInsn(Opcode.LOADI, 1, 0, 0))
                cur_insns.append(IRInsn(Opcode.STORE, 1, slot, 0))
            elif isinstance(stmt, ReturnStmt):
                self.compile_expr(stmt.expr, EXPR_REGS, cur_insns)
                self.finish_block(cur_label, cur_insns, IRHalt(0))
                cur_label = None
                cur_insns = []
            elif isinstance(stmt, TriggerHalt):
                cur_insns.append(IRInsn(Opcode.LOADI, 0, 0, 0))
                self.finish_block(cur_label, cur_insns, IRHalt(stmt.code))
                cur_label = None
                cur_insns = []
            elif isinstance(stmt, IfStmt):
                then_lbl = self.fresh_label("then")
                if stmt.else_body:
                    else_lbl = self.fresh_label("else")
                    term = self.compile_cond(stmt.cond, cur_insns, then_lbl, else_lbl)
                    self.finish_block(cur_label, cur_insns, term)

                    then_end, then_insns = self.compile_stmts(stmt.then_body, then_lbl, [])
                    else_end, else_insns = self.compile_stmts(stmt.else_body, else_lbl, [])

                    if then_end is not None or else_end is not None:
                        join_lbl = self.fresh_label("endif")
                        if then_end is not None:
                            self.finish_block(then_end, then_insns, IRJump(join_lbl))
                        if else_end is not None:
                            self.finish_block(else_end, else_insns, IRJump(join_lbl))
                        cur_label = join_lbl
                        cur_insns = []
                    else:
                        cur_label = None
                        cur_insns = []
                else:
                    join_lbl = self.fresh_label("endif")
                    term = self.compile_cond(stmt.cond, cur_insns, then_lbl, join_lbl)
                    self.finish_block(cur_label, cur_insns, term)

                    then_end, then_insns = self.compile_stmts(stmt.then_body, then_lbl, [])
                    if then_end is not None:
                        self.finish_block(then_end, then_insns, IRJump(join_lbl))
                    cur_label = join_lbl
                    cur_insns = []
            elif isinstance(stmt, ForRange):
                slot = self.alloc_local(stmt.var_name)
                hdr_lbl = self.fresh_label("loop_hdr")
                body_lbl = self.fresh_label("loop_body")
                exit_lbl = self.fresh_label("loop_exit")

                cur_insns.append(IRInsn(Opcode.LOADI, 0, 0, 0))
                cur_insns.append(IRInsn(Opcode.LOADI, 1, 0, 0))
                cur_insns.append(IRInsn(Opcode.STORE, 1, slot, 0))
                self.finish_block(cur_label, cur_insns, IRJump(hdr_lbl))

                hdr_insns = [
                    IRInsn(Opcode.LOADI, 0, 0, 0),
                    IRInsn(Opcode.LOAD, 0, 0, slot),
                    IRInsn(Opcode.LOADI, 1, stmt.count & MASK32, 0),
                ]
                self.finish_block(hdr_lbl, hdr_insns, IRBranchLT(0, 1, body_lbl, exit_lbl))

                body_end, body_insns = self.compile_stmts(stmt.body, body_lbl, [])
                if body_end is not None:
                    body_insns.extend(
                        [
                            IRInsn(Opcode.LOADI, 0, 0, 0),
                            IRInsn(Opcode.LOAD, 0, 0, slot),
                            IRInsn(Opcode.LOADI, 1, 1, 0),
                            IRInsn(Opcode.ADD, 0, 0, 1),
                            IRInsn(Opcode.LOADI, 1, 0, 0),
                            IRInsn(Opcode.STORE, 1, slot, 0),
                        ]
                    )
                    self.finish_block(body_end, body_insns, IRJump(hdr_lbl))

                cur_label = exit_lbl
                cur_insns = []
            else:
                raise TypeError(f"Unsupported Stmt node: {type(stmt)!r}")

        return cur_label, cur_insns


def compile_to_ir(prog: CleanProgram) -> IRProgram:
    """Compile a CleanProgram AST into a CFG IRProgram."""
    state = _CompilerState(prog.arity)
    entry_label = state.fresh_label("entry")

    entry_insns: list[IRInsn] = [IRInsn(Opcode.LOADI, 5, 0, 0)]
    for i in range(prog.arity):
        entry_insns.append(IRInsn(Opcode.STORE, 5, i, i))

    end_label, end_insns = state.compile_stmts(prog.stmts, entry_label, entry_insns)
    if end_label is not None:
        # Fallback halt if program fell off end without explicit ReturnStmt/TriggerHalt
        end_insns.append(IRInsn(Opcode.LOADI, 0, 0, 0))
        state.finish_block(end_label, end_insns, IRHalt(0))

    return IRProgram(
        arity=prog.arity,
        entry_label=entry_label,
        blocks=state.blocks,
        block_order=state.block_order,
    )


def _term_size(term: IRTerminator, n_insns: int, next_label: str | None) -> int:
    if isinstance(term, IRHalt):
        return 1
    if isinstance(term, IRJump):
        if term.target == next_label and n_insns > 0:
            return 0
        return 1
    if isinstance(term, (IRBranchZero, IRBranchNonZero, IRBranchLT)):
        return 1 if term.false_label == next_label else 2
    raise TypeError(f"Unsupported IRTerminator: {type(term)!r}")


def _term_successors(term: IRTerminator) -> tuple[str, ...]:
    if isinstance(term, IRHalt):
        return ()
    if isinstance(term, IRJump):
        return (term.target,)
    if isinstance(term, (IRBranchZero, IRBranchNonZero, IRBranchLT)):
        return (term.true_label, term.false_label)
    raise TypeError(f"Unsupported IRTerminator: {type(term)!r}")


def lower_ir_to_program(ir: IRProgram) -> Program:
    """Lower a CFG IRProgram to a flat ArchVM Program with live_pcs and dead_pcs."""
    if ir.entry_label not in ir.blocks:
        raise ValueError(f"Entry label {ir.entry_label!r} not found in IR blocks")

    block_start: dict[str, int] = {}
    block_end: dict[str, int] = {}
    cur_pc = 0
    n_blocks = len(ir.block_order)

    for idx, label in enumerate(ir.block_order):
        block = ir.blocks[label]
        next_label = ir.block_order[idx + 1] if idx + 1 < n_blocks else None
        size = len(block.insns) + _term_size(block.term, len(block.insns), next_label)
        block_start[label] = cur_pc
        block_end[label] = cur_pc + size
        cur_pc += size

    instructions: list[Instruction] = []
    for idx, label in enumerate(ir.block_order):
        block = ir.blocks[label]
        next_label = ir.block_order[idx + 1] if idx + 1 < n_blocks else None
        for insn in block.insns:
            instructions.append(Instruction(insn.op, insn.a, insn.b, insn.c))

        term = block.term
        if isinstance(term, IRHalt):
            instructions.append(Instruction.halt(term.code))
        elif isinstance(term, IRJump):
            if not (term.target == next_label and len(block.insns) > 0):
                instructions.append(Instruction.jmp(block_start[term.target]))
        elif isinstance(term, IRBranchZero):
            instructions.append(Instruction.jz(term.reg, block_start[term.true_label]))
            if term.false_label != next_label:
                instructions.append(Instruction.jmp(block_start[term.false_label]))
        elif isinstance(term, IRBranchNonZero):
            instructions.append(Instruction.jnz(term.reg, block_start[term.true_label]))
            if term.false_label != next_label:
                instructions.append(Instruction.jmp(block_start[term.false_label]))
        elif isinstance(term, IRBranchLT):
            instructions.append(Instruction.jlt(term.a, term.b, block_start[term.true_label]))
            if term.false_label != next_label:
                instructions.append(Instruction.jmp(block_start[term.false_label]))
        else:
            raise TypeError(f"Unsupported IRTerminator: {type(term)!r}")

    # BFS reachability from entry_label, ignoring blocks marked is_dead
    reachable: set[str] = set()
    if not ir.blocks[ir.entry_label].is_dead:
        reachable.add(ir.entry_label)
        queue: deque[str] = deque([ir.entry_label])
        while queue:
            lbl = queue.popleft()
            for succ in _term_successors(ir.blocks[lbl].term):
                if succ in ir.blocks and not ir.blocks[succ].is_dead and succ not in reachable:
                    reachable.add(succ)
                    queue.append(succ)

    live_pcs: set[int] = set()
    dead_pcs: set[int] = set()
    for label in ir.block_order:
        pcs = range(block_start[label], block_end[label])
        if label in reachable:
            live_pcs.update(pcs)
        else:
            dead_pcs.update(pcs)

    return Program(
        instructions=tuple(instructions),
        arity=ir.arity,
        live_pcs=frozenset(live_pcs),
        dead_pcs=frozenset(dead_pcs),
    )


def compile_clean_program(prog: CleanProgram) -> Program:
    """Compile a CleanProgram AST directly to a flat ArchVM Program."""
    return lower_ir_to_program(compile_to_ir(prog))
