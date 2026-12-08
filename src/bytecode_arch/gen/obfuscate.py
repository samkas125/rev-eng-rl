"""Five composable semantics-preserving CFG obfuscation passes and liveness analysis."""

from __future__ import annotations

from collections import deque
from collections.abc import Callable, Sequence

import numpy as np

from bytecode_arch.gen.compiler import (
    BasicBlock,
    IRBranchLT,
    IRBranchNonZero,
    IRBranchZero,
    IRHalt,
    IRInsn,
    IRJump,
    IRProgram,
    IRTerminator,
)
from bytecode_arch.vm.isa import MASK32, NUM_REGS, Opcode

ALL_REGS: frozenset[int] = frozenset(range(NUM_REGS))

_ALU_OPCODES: frozenset[Opcode] = frozenset(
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


def insn_reads_writes(insn: IRInsn) -> tuple[set[int], set[int]]:
    """Return (reads, writes) register sets for a non-branching IR instruction."""
    op = insn.op
    if op == Opcode.MOV:
        return ({insn.b}, {insn.a})
    if op == Opcode.LOADI:
        return (set(), {insn.a})
    if op == Opcode.LOAD:
        return ({insn.b}, {insn.a})
    if op == Opcode.STORE:
        return ({insn.a, insn.c}, set())
    if op in _ALU_OPCODES:
        return ({insn.b, insn.c}, {insn.a})
    raise ValueError(f"Unsupported non-branching IR opcode: {op!r}")


def term_reads(term: IRTerminator) -> set[int]:
    """Return the set of registers read by an IR terminator."""
    if isinstance(term, IRHalt):
        return {0} if term.code == 0 else set()
    if isinstance(term, IRJump):
        return set()
    if isinstance(term, (IRBranchZero, IRBranchNonZero)):
        return {term.reg}
    if isinstance(term, IRBranchLT):
        return {term.a, term.b}
    raise TypeError(f"Unsupported IRTerminator: {type(term)!r}")


def _term_successors(term: IRTerminator) -> tuple[str, ...]:
    if isinstance(term, IRHalt):
        return ()
    if isinstance(term, IRJump):
        return (term.target,)
    if isinstance(term, (IRBranchZero, IRBranchNonZero, IRBranchLT)):
        return (term.true_label, term.false_label)
    raise TypeError(f"Unsupported IRTerminator: {type(term)!r}")


def _reachable_live_blocks(ir: IRProgram) -> list[str]:
    """Return reachable non-dead block labels in BFS order from entry_label."""
    if ir.entry_label not in ir.blocks or ir.blocks[ir.entry_label].is_dead:
        return []
    visited: set[str] = {ir.entry_label}
    order: list[str] = [ir.entry_label]
    queue: deque[str] = deque([ir.entry_label])
    while queue:
        lbl = queue.popleft()
        for succ in _term_successors(ir.blocks[lbl].term):
            if succ in ir.blocks and not ir.blocks[succ].is_dead and succ not in visited:
                visited.add(succ)
                order.append(succ)
                queue.append(succ)
    return order


def compute_liveness(ir: IRProgram) -> tuple[dict[str, set[int]], dict[str, set[int]]]:
    """Compute backward register liveness over reachable non-dead blocks.

    Returns (live_in, live_out) mappings keyed by reachable block label.
    """
    reachable = _reachable_live_blocks(ir)
    reachable_set = set(reachable)
    live_in: dict[str, set[int]] = {lbl: set() for lbl in reachable}
    live_out: dict[str, set[int]] = {lbl: set() for lbl in reachable}

    changed = True
    while changed:
        changed = False
        for lbl in reversed(reachable):
            block = ir.blocks[lbl]
            out_regs: set[int] = set()
            for succ in _term_successors(block.term):
                if succ in reachable_set:
                    out_regs |= live_in[succ]

            cur = set(out_regs) | term_reads(block.term)
            for insn in reversed(block.insns):
                reads, writes = insn_reads_writes(insn)
                cur = (cur - writes) | reads

            if out_regs != live_out[lbl] or cur != live_in[lbl]:
                live_out[lbl] = out_regs
                live_in[lbl] = cur
                changed = True

    return live_in, live_out


def compute_block_dead_regs(block: BasicBlock, live_out: set[int]) -> list[set[int]]:
    """Return dead_after[i] = {0..7} - live_after[i] for each instruction i in block."""
    n = len(block.insns)
    if n == 0:
        return []
    dead_after: list[set[int]] = [set() for _ in range(n)]
    live = set(live_out) | term_reads(block.term)
    for i in range(n - 1, -1, -1):
        dead_after[i] = set(ALL_REGS - live)
        reads, writes = insn_reads_writes(block.insns[i])
        live = (live - writes) | reads
    return dead_after


def _clone_ir(ir: IRProgram) -> IRProgram:
    blocks = {
        lbl: BasicBlock(
            label=blk.label,
            insns=list(blk.insns),
            term=blk.term,
            is_dead=blk.is_dead,
        )
        for lbl, blk in ir.blocks.items()
    }
    return IRProgram(
        arity=ir.arity,
        entry_label=ir.entry_label,
        blocks=blocks,
        block_order=list(ir.block_order),
    )


def _fresh_label(blocks: dict[str, BasicBlock], prefix: str) -> str:
    idx = 0
    while f"{prefix}_{idx}" in blocks:
        idx += 1
    return f"{prefix}_{idx}"


def _prefer_non_r7(regs: Sequence[int]) -> list[int]:
    """Order candidate scratch registers so R7 (preferred CFF state reg) is chosen last."""
    non_r7 = [r for r in regs if r != 7]
    return non_r7 + ([7] if 7 in regs else [])


def _make_decoy_insns(rng: np.random.Generator, count: int) -> list[IRInsn]:
    """Build plausible-looking arithmetic instructions for unreachable decoy blocks."""
    insns: list[IRInsn] = []
    alu_ops = (Opcode.ADD, Opcode.SUB, Opcode.MUL, Opcode.XOR, Opcode.OR, Opcode.AND)
    for _ in range(count):
        roll = float(rng.random())
        dst = int(rng.integers(0, 6))
        if roll < 0.35:
            imm = int(rng.integers(1, 1 << 32, dtype=np.uint64)) & MASK32
            insns.append(IRInsn(Opcode.LOADI, dst, imm, 0))
        else:
            op = alu_ops[int(rng.integers(0, len(alu_ops)))]
            ra = int(rng.integers(0, 6))
            rb = int(rng.integers(0, 6))
            insns.append(IRInsn(op, dst, ra, rb))
    return insns


def _sample_u32(rng: np.random.Generator) -> int:
    return int(rng.integers(0, 1 << 32, dtype=np.uint64)) & MASK32


def pass_reg_rename(
    ir: IRProgram,
    rng: np.random.Generator,
    mode: str = "spec_recovery",
) -> IRProgram:
    """Permute physical registers across the CFG with cycle-safe entry marshalling."""
    del mode  # unused by reg_rename
    work = _clone_ir(ir)

    used_regs: set[int] = set(range(work.arity))
    for blk in work.blocks.values():
        for insn in blk.insns:
            reads, writes = insn_reads_writes(insn)
            used_regs |= reads | writes
        used_regs |= term_reads(blk.term)

    identity = list(range(NUM_REGS))
    perm = list(identity)
    for _ in range(64):
        rng.shuffle(perm)
        if perm != identity and (not used_regs or any(perm[r] != r for r in used_regs)):
            break
    if perm == identity:
        perm = [1, 2, 3, 4, 5, 0, 7, 6]

    for blk in work.blocks.values():
        new_insns: list[IRInsn] = []
        for insn in blk.insns:
            op = insn.op
            if op == Opcode.MOV:
                new_insns.append(IRInsn(op, perm[insn.a], perm[insn.b], 0))
            elif op == Opcode.LOADI:
                new_insns.append(IRInsn(op, perm[insn.a], insn.b, 0))
            elif op == Opcode.LOAD:
                new_insns.append(IRInsn(op, perm[insn.a], perm[insn.b], insn.c))
            elif op == Opcode.STORE:
                new_insns.append(IRInsn(op, perm[insn.a], insn.b, perm[insn.c]))
            elif op in _ALU_OPCODES:
                new_insns.append(IRInsn(op, perm[insn.a], perm[insn.b], perm[insn.c]))
            else:
                raise ValueError(f"Unsupported opcode: {op!r}")

        term = blk.term
        if isinstance(term, IRBranchZero):
            blk.term = IRBranchZero(perm[term.reg], term.true_label, term.false_label)
        elif isinstance(term, IRBranchNonZero):
            blk.term = IRBranchNonZero(perm[term.reg], term.true_label, term.false_label)
        elif isinstance(term, IRBranchLT):
            blk.term = IRBranchLT(perm[term.a], perm[term.b], term.true_label, term.false_label)
        elif isinstance(term, IRHalt):
            if term.code == 0 and perm[0] != 0:
                new_insns.append(IRInsn(Opcode.MOV, 0, perm[0], 0))
        elif not isinstance(term, IRJump):
            raise TypeError(f"Unsupported IRTerminator: {type(term)!r}")

        blk.insns = new_insns

    # Build cycle-safe entry prologue copying R0..R(arity-1) -> R_{perm[0]}..R_{perm[arity-1]}
    entry_insns: list[IRInsn] = []
    src_set = set(range(work.arity))
    dst_set = {perm[i] for i in range(work.arity)}

    if not (src_set & dst_set):
        for i in range(work.arity):
            entry_insns.append(IRInsn(Opcode.MOV, perm[i], i, 0))
    else:
        tmp = min(ALL_REGS - (src_set | dst_set))
        pending: dict[int, int] = {i: perm[i] for i in range(work.arity) if perm[i] != i}
        while pending:
            ready = [src for src, dst in pending.items() if dst not in pending]
            if ready:
                for src in ready:
                    dst = pending.pop(src)
                    entry_insns.append(IRInsn(Opcode.MOV, dst, src, 0))
                continue
            start = next(iter(pending))
            cycle = [start]
            cur = pending[start]
            while cur != start:
                cycle.append(cur)
                cur = pending[cur]
            entry_insns.append(IRInsn(Opcode.MOV, tmp, cycle[0], 0))
            m = len(cycle)
            for k in range(m - 1, 0, -1):
                entry_insns.append(IRInsn(Opcode.MOV, cycle[(k + 1) % m], cycle[k], 0))
            entry_insns.append(IRInsn(Opcode.MOV, cycle[1], tmp, 0))
            for node in cycle:
                del pending[node]

    new_entry_label = _fresh_label(work.blocks, "rename_entry")
    work.blocks[new_entry_label] = BasicBlock(
        label=new_entry_label,
        insns=entry_insns,
        term=IRJump(work.entry_label),
        is_dead=False,
    )
    work.block_order = [new_entry_label] + work.block_order
    work.entry_label = new_entry_label
    return work


def _unfold_loadi(
    dst: int,
    const_val: int,
    scratch: int,
    rng: np.random.Generator,
) -> list[IRInsn]:
    c = const_val & MASK32
    choice = int(rng.choice(3, p=(0.4, 0.4, 0.2)))
    if choice == 0:
        a = _sample_u32(rng)
        b = c ^ a
        return [
            IRInsn(Opcode.LOADI, dst, a, 0),
            IRInsn(Opcode.LOADI, scratch, b, 0),
            IRInsn(Opcode.XOR, dst, dst, scratch),
        ]
    if choice == 1:
        a = _sample_u32(rng)
        b = (c - a) & MASK32
        return [
            IRInsn(Opcode.LOADI, dst, a, 0),
            IRInsn(Opcode.LOADI, scratch, b, 0),
            IRInsn(Opcode.ADD, dst, dst, scratch),
        ]
    a = _sample_u32(rng)
    k = int(rng.integers(3, 256))
    b = (c - ((a * k) & MASK32)) & MASK32
    return [
        IRInsn(Opcode.LOADI, dst, a, 0),
        IRInsn(Opcode.LOADI, scratch, k, 0),
        IRInsn(Opcode.MUL, dst, dst, scratch),
        IRInsn(Opcode.LOADI, scratch, b, 0),
        IRInsn(Opcode.ADD, dst, dst, scratch),
    ]


def pass_const_unfold(
    ir: IRProgram,
    rng: np.random.Generator,
    mode: str = "spec_recovery",
) -> IRProgram:
    """Unfold LOADI constants and substitute ADD/XOR with MBA identities when dead regs allow."""
    del mode
    work = _clone_ir(ir)
    _, live_out = compute_liveness(work)

    changed = False
    first_fallback_loc: tuple[str, int] | None = None

    for lbl in work.block_order:
        blk = work.blocks[lbl]
        if blk.is_dead or lbl not in live_out:
            continue
        dead_after = compute_block_dead_regs(blk, live_out[lbl])
        new_insns: list[IRInsn] = []

        for i, insn in enumerate(blk.insns):
            if insn.op == Opcode.LOADI:
                dst = insn.a
                dead = _prefer_non_r7(sorted(dead_after[i] - {dst}))
                if dead:
                    if first_fallback_loc is None:
                        first_fallback_loc = (lbl, len(new_insns))
                    c_val = insn.b & MASK32
                    if c_val != 0 or float(rng.random()) < 0.35:
                        pool = dead[:-1] if len(dead) > 1 and dead[-1] == 7 else dead
                        s = pool[int(rng.integers(0, len(pool)))]
                        new_insns.extend(_unfold_loadi(dst, c_val, s, rng))
                        changed = True
                        continue
            elif insn.op == Opcode.ADD and float(rng.random()) < 0.45:
                dst, a, b = insn.a, insn.b, insn.c
                avail = _prefer_non_r7(sorted(dead_after[i] - {dst, a, b}))
                if len(avail) >= 3:
                    s1, s2, s3 = avail[0], avail[1], avail[2]
                    new_insns.extend(
                        [
                            IRInsn(Opcode.XOR, s1, a, b),
                            IRInsn(Opcode.AND, s2, a, b),
                            IRInsn(Opcode.LOADI, s3, 1, 0),
                            IRInsn(Opcode.SHL, s2, s2, s3),
                            IRInsn(Opcode.ADD, dst, s1, s2),
                        ]
                    )
                    changed = True
                    continue
            elif insn.op == Opcode.XOR and float(rng.random()) < 0.45:
                dst, a, b = insn.a, insn.b, insn.c
                avail = _prefer_non_r7(sorted(dead_after[i] - {dst, a, b}))
                if len(avail) >= 2:
                    s1, s2 = avail[0], avail[1]
                    new_insns.extend(
                        [
                            IRInsn(Opcode.OR, s1, a, b),
                            IRInsn(Opcode.AND, s2, a, b),
                            IRInsn(Opcode.SUB, dst, s1, s2),
                        ]
                    )
                    changed = True
                    continue

            new_insns.append(insn)

        blk.insns = new_insns

    # Guarantee at least one LOADI unfold if any eligible LOADI existed
    if not changed and first_fallback_loc is not None:
        fb_lbl, fb_idx = first_fallback_loc
        fb_blk = work.blocks[fb_lbl]
        _, fb_live_out = compute_liveness(work)
        fb_dead_after = compute_block_dead_regs(fb_blk, fb_live_out[fb_lbl])
        fb_insn = fb_blk.insns[fb_idx]
        dead = _prefer_non_r7(sorted(fb_dead_after[fb_idx] - {fb_insn.a}))
        if dead:
            rep = _unfold_loadi(fb_insn.a, fb_insn.b, dead[0], rng)
            fb_blk.insns = fb_blk.insns[:fb_idx] + rep + fb_blk.insns[fb_idx + 1 :]

    return work


def _make_dead_insns_for_reg(
    r_dead: int,
    live_regs: Sequence[int],
    rng: np.random.Generator,
) -> list[IRInsn]:
    roll = float(rng.random())
    if roll < 0.25:
        slot = int(rng.integers(32, 48))
        val_reg = live_regs[int(rng.integers(0, len(live_regs)))] if live_regs else r_dead
        return [
            IRInsn(Opcode.LOADI, r_dead, 0, 0),
            IRInsn(Opcode.STORE, r_dead, slot, val_reg),
        ]
    if roll < 0.55 or not live_regs:
        return [IRInsn(Opcode.LOADI, r_dead, _sample_u32(rng), 0)]
    if roll < 0.75:
        src = live_regs[int(rng.integers(0, len(live_regs)))]
        return [IRInsn(Opcode.MOV, r_dead, src, 0)]
    op = (Opcode.ADD, Opcode.SUB, Opcode.XOR, Opcode.MUL, Opcode.AND, Opcode.OR)[
        int(rng.integers(0, 6))
    ]
    ra = live_regs[int(rng.integers(0, len(live_regs)))]
    rb = live_regs[int(rng.integers(0, len(live_regs)))]
    return [IRInsn(op, r_dead, ra, rb)]


def pass_dead_code(
    ir: IRProgram,
    rng: np.random.Generator,
    mode: str = "spec_recovery",
) -> IRProgram:
    """Insert dead register/MEM[32..47] instructions and unreachable decoy blocks."""
    work = _clone_ir(ir)
    _, live_out = compute_liveness(work)

    for lbl in list(work.block_order):
        blk = work.blocks[lbl]
        if blk.is_dead or lbl not in live_out:
            continue

        if not blk.insns:
            live_at_exit = sorted(live_out[lbl] | term_reads(blk.term))
            dead_at_exit = _prefer_non_r7(sorted(ALL_REGS - set(live_at_exit)))
            if dead_at_exit:
                pool = dead_at_exit[:-1] if len(dead_at_exit) > 1 and dead_at_exit[-1] == 7 else dead_at_exit
                r_dead = pool[int(rng.integers(0, len(pool)))]
                blk.insns.extend(_make_dead_insns_for_reg(r_dead, live_at_exit, rng))
            continue

        dead_after = compute_block_dead_regs(blk, live_out[lbl])
        eligible_indices = [i for i, d in enumerate(dead_after) if d]
        if not eligible_indices:
            continue

        n_inserts = min(len(eligible_indices), int(rng.integers(1, 4)))
        chosen_indices = sorted(
            rng.choice(eligible_indices, size=n_inserts, replace=False).tolist(),
            reverse=True,
        )
        new_insns = list(blk.insns)
        for idx in chosen_indices:
            dead_list = _prefer_non_r7(sorted(dead_after[idx]))
            live_here = sorted(ALL_REGS - dead_after[idx])
            pool = dead_list[:-1] if len(dead_list) > 1 and dead_list[-1] == 7 else dead_list
            r_dead = pool[int(rng.integers(0, len(pool)))]
            junk = _make_dead_insns_for_reg(r_dead, live_here, rng)
            new_insns[idx + 1 : idx + 1] = junk
        blk.insns = new_insns

    # Append 1-2 unreachable decoy blocks
    n_decoys = int(rng.integers(1, 3))
    decoy_halt_code = 1 if mode == "trigger_synthesis" else 0
    for _ in range(n_decoys):
        decoy_lbl = _fresh_label(work.blocks, "decoy_dead")
        decoy_insns = _make_decoy_insns(rng, int(rng.integers(2, 5)))
        work.blocks[decoy_lbl] = BasicBlock(
            label=decoy_lbl,
            insns=decoy_insns,
            term=IRHalt(decoy_halt_code),
            is_dead=True,
        )
        work.block_order.append(decoy_lbl)

    return work


def _build_opaque_predicate(
    r1: int,
    r2: int,
    rx: int,
    ry: int,
    suffix_label: str,
    decoy_label: str,
    rng: np.random.Generator,
) -> tuple[list[IRInsn], IRTerminator]:
    """Emit one of 4 exact uint32 opaque predicates routing live edge to suffix_label."""
    kind = int(rng.integers(0, 4))
    invert_branch = bool(rng.random() < 0.35)

    if kind == 0:
        # (x * (x + 1)) & 1 == 0  (always true)
        insns = [
            IRInsn(Opcode.LOADI, r2, 1, 0),
            IRInsn(Opcode.ADD, r1, rx, r2),
            IRInsn(Opcode.MUL, r1, rx, r1),
            IRInsn(Opcode.AND, r1, r1, r2),
        ]
        term: IRTerminator = (
            IRBranchNonZero(r1, decoy_label, suffix_label)
            if invert_branch
            else IRBranchZero(r1, suffix_label, decoy_label)
        )
        return insns, term

    if kind == 1:
        # ((x | (x ^ 0xFFFFFFFF)) ^ 0xFFFFFFFF) == 0  (always true)
        insns = [
            IRInsn(Opcode.LOADI, r2, MASK32, 0),
            IRInsn(Opcode.XOR, r1, rx, r2),
            IRInsn(Opcode.OR, r1, rx, r1),
            IRInsn(Opcode.XOR, r1, r1, r2),
        ]
        term = (
            IRBranchNonZero(r1, decoy_label, suffix_label)
            if invert_branch
            else IRBranchZero(r1, suffix_label, decoy_label)
        )
        return insns, term

    if kind == 2:
        # ((x ^ y) ^ y) ^ x == 0  (always true)
        insns = [
            IRInsn(Opcode.XOR, r1, rx, ry),
            IRInsn(Opcode.XOR, r2, r1, ry),
            IRInsn(Opcode.XOR, r1, r2, rx),
        ]
        term = (
            IRBranchNonZero(r1, decoy_label, suffix_label)
            if invert_branch
            else IRBranchZero(r1, suffix_label, decoy_label)
        )
        return insns, term

    # kind == 3: (((x & 1) + (x & 1)) ^ 1) != 0  (always non-zero; == 0 is always false)
    insns = [
        IRInsn(Opcode.LOADI, r2, 1, 0),
        IRInsn(Opcode.AND, r1, rx, r2),
        IRInsn(Opcode.ADD, r1, r1, r1),
        IRInsn(Opcode.XOR, r1, r1, r2),
    ]
    term = (
        IRBranchZero(r1, decoy_label, suffix_label)
        if invert_branch
        else IRBranchNonZero(r1, suffix_label, decoy_label)
    )
    return insns, term


def pass_opaque_pred(
    ir: IRProgram,
    rng: np.random.Generator,
    mode: str = "spec_recovery",
) -> IRProgram:
    """Split 1-3 live blocks with exact uint32 opaque predicates routing dead edges to decoys."""
    work = _clone_ir(ir)
    _, live_out = compute_liveness(work)

    # Identify live blocks with at least one split point having >= 2 dead registers
    candidates: list[tuple[int, str, list[int], list[set[int]]]] = []
    for lbl in work.block_order:
        blk = work.blocks[lbl]
        if blk.is_dead or lbl not in live_out:
            continue
        if len(blk.insns) == 0:
            continue
        dead_after = compute_block_dead_regs(blk, live_out[lbl])
        valid_splits = [i for i, d in enumerate(dead_after) if len(d) >= 2]
        if valid_splits:
            candidates.append((len(blk.insns), lbl, valid_splits, dead_after))

    # Fallback: split an empty block if no non-empty block had >= 2 dead regs
    if not candidates:
        for lbl in work.block_order:
            blk = work.blocks[lbl]
            if blk.is_dead or lbl not in live_out:
                continue
            dead_set = ALL_REGS - (live_out[lbl] | term_reads(blk.term))
            if len(dead_set) >= 2:
                candidates.append((0, lbl, [-1], [set(dead_set)]))

    if not candidates:
        return work

    # Prefer larger blocks
    candidates.sort(key=lambda item: item[0], reverse=True)
    n_splits = min(len(candidates), int(rng.integers(1, 4)))
    decoy_halt_code = 1 if mode == "trigger_synthesis" else 0

    for _, lbl, valid_splits, dead_after in candidates[:n_splits]:
        blk = work.blocks[lbl]
        # Prefer splitting near the middle of the block
        mid_choice = valid_splits[len(valid_splits) // 2]
        if len(valid_splits) > 2:
            lo = max(0, len(valid_splits) // 4)
            hi = min(len(valid_splits), (3 * len(valid_splits)) // 4 + 1)
            mid_choice = valid_splits[int(rng.integers(lo, hi))]

        if mid_choice == -1:
            dead_pool = _prefer_non_r7(sorted(dead_after[0]))
            prefix_insns: list[IRInsn] = []
            suffix_insns: list[IRInsn] = list(blk.insns)
            live_here = live_out[lbl] | term_reads(blk.term)
        else:
            dead_pool = _prefer_non_r7(sorted(dead_after[mid_choice]))
            prefix_insns = list(blk.insns[: mid_choice + 1])
            suffix_insns = list(blk.insns[mid_choice + 1 :])
            live_here = ALL_REGS - dead_after[mid_choice]

        # Keep R7 free when >= 3 dead regs are available
        scratch_pool = dead_pool[:-1] if len(dead_pool) >= 3 and dead_pool[-1] == 7 else dead_pool
        r1, r2 = scratch_pool[0], scratch_pool[1]

        other_regs = sorted(ALL_REGS - {r1, r2})
        live_others = [r for r in other_regs if r in live_here]
        if live_others:
            rx = live_others[int(rng.integers(0, len(live_others)))]
            ry = live_others[int(rng.integers(0, len(live_others)))]
        else:
            rx = other_regs[int(rng.integers(0, len(other_regs)))]
            ry = rx

        suffix_lbl = _fresh_label(work.blocks, f"{lbl}_cont")
        work.blocks[suffix_lbl] = BasicBlock(
            label=suffix_lbl,
            insns=suffix_insns,
            term=blk.term,
            is_dead=False,
        )

        decoy_lbl = _fresh_label(work.blocks, "opaque_decoy")
        work.blocks[decoy_lbl] = BasicBlock(
            label=decoy_lbl,
            insns=_make_decoy_insns(rng, int(rng.integers(2, 5))),
            term=IRHalt(decoy_halt_code),
            is_dead=True,
        )

        pred_insns, pred_term = _build_opaque_predicate(
            r1, r2, rx, ry, suffix_lbl, decoy_lbl, rng
        )
        blk.insns = prefix_insns + pred_insns
        blk.term = pred_term

        pos = work.block_order.index(lbl)
        if isinstance(pred_term, (IRBranchZero, IRBranchNonZero)) and pred_term.false_label == decoy_lbl:
            work.block_order[pos + 1 : pos + 1] = [decoy_lbl, suffix_lbl]
        else:
            work.block_order[pos + 1 : pos + 1] = [suffix_lbl, decoy_lbl]

    return work


def _collect_mem_slots_used(ir: IRProgram) -> set[int]:
    slots: set[int] = set()
    for blk in ir.blocks.values():
        for insn in blk.insns:
            if insn.op == Opcode.STORE:
                slots.add(insn.b & 63)
            elif insn.op == Opcode.LOAD:
                slots.add(insn.c & 63)
    return slots


def _split_for_cff_if_small(work: IRProgram) -> None:
    """Ensure at least 2 non-entry live blocks exist so CFF always builds a dispatcher."""
    reachable = _reachable_live_blocks(work)
    if len(reachable) >= 3:
        return

    if len(reachable) == 1:
        entry = work.blocks[work.entry_label]
        if len(entry.insns) == 0:
            return
        # Keep input-storing prefix in entry if possible
        split_at = min(len(entry.insns), work.arity + 1)
        if split_at >= len(entry.insns):
            split_at = 0
        body_lbl = _fresh_label(work.blocks, "cff_body")
        body_insns = list(entry.insns[split_at:])
        entry.insns = list(entry.insns[:split_at])
        old_term = entry.term
        entry.term = IRJump(body_lbl)
        work.blocks[body_lbl] = BasicBlock(
            label=body_lbl,
            insns=body_insns,
            term=old_term,
            is_dead=False,
        )
        pos = work.block_order.index(work.entry_label)
        work.block_order.insert(pos + 1, body_lbl)
        reachable = _reachable_live_blocks(work)

    if len(reachable) == 2:
        other_lbl = reachable[1]
        other = work.blocks[other_lbl]
        if len(other.insns) >= 2:
            mid = len(other.insns) // 2
            tail_lbl = _fresh_label(work.blocks, "cff_tail")
            work.blocks[tail_lbl] = BasicBlock(
                label=tail_lbl,
                insns=list(other.insns[mid:]),
                term=other.term,
                is_dead=False,
            )
            other.insns = list(other.insns[:mid])
            other.term = IRJump(tail_lbl)
            pos = work.block_order.index(other_lbl)
            work.block_order.insert(pos + 1, tail_lbl)


def pass_cff(
    ir: IRProgram,
    rng: np.random.Generator,
    mode: str = "spec_recovery",
) -> IRProgram:
    """Flatten live non-entry CFG blocks into a binary-search state dispatcher loop."""
    del mode
    work = _clone_ir(ir)
    _split_for_cff_if_small(work)

    reachable = _reachable_live_blocks(work)
    reachable_set = set(reachable)
    non_entry = [lbl for lbl in work.block_order if lbl in reachable_set and lbl != work.entry_label]
    if not non_entry:
        return work

    live_in, live_out = compute_liveness(work)
    live_across: set[int] = set()
    used_in_non_entry: set[int] = set()
    for lbl in non_entry:
        live_across |= live_in[lbl]
        used_in_non_entry |= live_in[lbl] | live_out[lbl] | term_reads(work.blocks[lbl].term)
        for insn in work.blocks[lbl].insns:
            reads, writes = insn_reads_writes(insn)
            used_in_non_entry |= reads | writes

    entry_live_out = live_out[work.entry_label]

    # Try to find a globally free register for the CFF state variable
    r_state: int | None = None
    for cand in (7, 6, 5, 4, 3, 2, 1, 0):
        if cand not in used_in_non_entry and cand not in entry_live_out:
            r_state = cand
            break

    r_cmp: int | None = None
    if r_state is not None:
        for cand in (6, 7, 5, 4, 3, 2, 1, 0):
            if cand != r_state and cand not in live_across:
                r_cmp = cand
                break

    use_mem = r_state is None or r_cmp is None
    need_save_restore = False
    state_slot = 63
    save_slot_state = 62
    save_slot_cmp = 61
    if use_mem:
        used_slots = _collect_mem_slots_used(work)
        free_slots = [s for s in range(63, 47, -1) if s not in used_slots]
        if not free_slots:
            raise RuntimeError("No free MEM[48..63] slot available for CFF state spilling")
        state_slot = free_slots[0]
        disp_regs = [r for r in (7, 6, 5, 4, 3, 2, 1, 0) if r not in live_across]
        if len(disp_regs) >= 2:
            r_state, r_cmp = disp_regs[0], disp_regs[1]
        else:
            if len(free_slots) < 3:
                raise RuntimeError("Insufficient free MEM[48..63] slots for CFF save/restore")
            save_slot_state = free_slots[1]
            save_slot_cmp = free_slots[2]
            # Pick the 2 registers live-in across the fewest non-entry blocks
            reg_counts = sorted(
                range(NUM_REGS),
                key=lambda r: (sum(1 for lbl in non_entry if r in live_in[lbl]), -r),
            )
            r_state, r_cmp = reg_counts[0], reg_counts[1]
            need_save_restore = True

    assert r_state is not None and r_cmp is not None

    # Sample N distinct state IDs and assign them to shuffled non_entry blocks
    n_states = len(non_entry)
    raw_ids: set[int] = set()
    while len(raw_ids) < n_states:
        raw_ids.add(int(rng.integers(10, 0xFFFF)))
    sorted_states = sorted(raw_ids)

    shuffled_blocks = list(non_entry)
    rng.shuffle(shuffled_blocks)
    state_of: dict[str, int] = dict(zip(shuffled_blocks, sorted_states))
    label_of_state: dict[int, str] = {s: lbl for lbl, s in state_of.items()}

    dispatch_lbl = _fresh_label(work.blocks, "cff_dispatch")
    dispatch_blocks: list[str] = []

    leaf_target_of: dict[str, str] = {}
    for target_lbl in non_entry:
        if need_save_restore and (r_state in live_in[target_lbl] or r_cmp in live_in[target_lbl]):
            restore_lbl = _fresh_label(work.blocks, "cff_restore")
            r_insns: list[IRInsn] = []
            if r_state in live_in[target_lbl]:
                r_insns.extend(
                    [
                        IRInsn(Opcode.LOADI, r_state, 0, 0),
                        IRInsn(Opcode.LOAD, r_state, r_state, save_slot_state),
                    ]
                )
            if r_cmp in live_in[target_lbl]:
                r_insns.extend(
                    [
                        IRInsn(Opcode.LOADI, r_cmp, 0, 0),
                        IRInsn(Opcode.LOAD, r_cmp, r_cmp, save_slot_cmp),
                    ]
                )
            work.blocks[restore_lbl] = BasicBlock(
                label=restore_lbl,
                insns=r_insns,
                term=IRJump(target_lbl),
                is_dead=False,
            )
            dispatch_blocks.append(restore_lbl)
            leaf_target_of[target_lbl] = restore_lbl
        else:
            leaf_target_of[target_lbl] = target_lbl

    def build_dispatch_tree(lo: int, hi: int, node_lbl: str | None = None) -> str:
        if hi - lo == 1:
            target_lbl = leaf_target_of[label_of_state[sorted_states[lo]]]
            if node_lbl is None:
                return target_lbl
            insns: list[IRInsn] = []
            if use_mem and node_lbl == dispatch_lbl:
                insns = [
                    IRInsn(Opcode.LOADI, r_state, 0, 0),
                    IRInsn(Opcode.LOAD, r_state, r_state, state_slot),
                ]
            work.blocks[node_lbl] = BasicBlock(
                label=node_lbl,
                insns=insns,
                term=IRJump(target_lbl),
                is_dead=False,
            )
            dispatch_blocks.append(node_lbl)
            return node_lbl

        lbl = node_lbl if node_lbl is not None else _fresh_label(work.blocks, "cff_node")
        # Reserve lbl immediately so recursive children pick distinct names
        work.blocks[lbl] = BasicBlock(label=lbl)
        dispatch_blocks.append(lbl)

        mid = (lo + hi) // 2
        pivot = sorted_states[mid]
        left_lbl = build_dispatch_tree(lo, mid)
        right_lbl = build_dispatch_tree(mid, hi)

        insns = []
        if use_mem and lbl == dispatch_lbl:
            insns.extend(
                [
                    IRInsn(Opcode.LOADI, r_state, 0, 0),
                    IRInsn(Opcode.LOAD, r_state, r_state, state_slot),
                ]
            )
        insns.append(IRInsn(Opcode.LOADI, r_cmp, pivot, 0))
        work.blocks[lbl] = BasicBlock(
            label=lbl,
            insns=insns,
            term=IRBranchLT(r_state, r_cmp, left_lbl, right_lbl),
            is_dead=False,
        )
        return lbl

    build_dispatch_tree(0, n_states, node_lbl=dispatch_lbl)

    def state_update_insns(target_lbl: str) -> list[IRInsn]:
        sid = state_of[target_lbl]
        if not use_mem:
            return [IRInsn(Opcode.LOADI, r_state, sid, 0)]
        dead_here = [r for r in (7, 6, 5, 4, 3, 2, 1, 0) if r not in live_in[target_lbl]]
        if not dead_here:
            raise RuntimeError(f"Need >= 1 dead register on edge to {target_lbl}")
        rb = dead_here[0]
        insns: list[IRInsn] = [IRInsn(Opcode.LOADI, rb, 0, 0)]
        if need_save_restore:
            if r_state in live_in[target_lbl]:
                insns.append(IRInsn(Opcode.STORE, rb, save_slot_state, r_state))
            if r_cmp in live_in[target_lbl]:
                insns.append(IRInsn(Opcode.STORE, rb, save_slot_cmp, r_cmp))
        if len(dead_here) >= 2:
            rv = dead_here[1]
            insns.append(IRInsn(Opcode.LOADI, rv, sid, 0))
            insns.append(IRInsn(Opcode.STORE, rb, state_slot, rv))
        else:
            # Both r_state and r_cmp are already saved above if live in target_lbl
            rv = r_state if r_state != rb else r_cmp
            insns.append(IRInsn(Opcode.LOADI, rv, sid, 0))
            insns.append(IRInsn(Opcode.STORE, rb, state_slot, rv))
        return insns

    trampolines: list[str] = []

    def make_trampoline(target_lbl: str) -> str:
        if target_lbl not in state_of:
            # Dead decoy target (is_dead=True) remains directly linked
            return target_lbl
        t_lbl = _fresh_label(work.blocks, "cff_tramp")
        work.blocks[t_lbl] = BasicBlock(
            label=t_lbl,
            insns=state_update_insns(target_lbl),
            term=IRJump(dispatch_lbl),
            is_dead=False,
        )
        trampolines.append(t_lbl)
        return t_lbl

    for lbl in [work.entry_label] + non_entry:
        blk = work.blocks[lbl]
        term = blk.term
        if isinstance(term, IRHalt):
            continue
        if isinstance(term, IRJump):
            if term.target in state_of:
                blk.insns.extend(state_update_insns(term.target))
                blk.term = IRJump(dispatch_lbl)
        elif isinstance(term, IRBranchZero):
            t_new = make_trampoline(term.true_label)
            f_new = make_trampoline(term.false_label)
            blk.term = IRBranchZero(term.reg, t_new, f_new)
        elif isinstance(term, IRBranchNonZero):
            t_new = make_trampoline(term.true_label)
            f_new = make_trampoline(term.false_label)
            blk.term = IRBranchNonZero(term.reg, t_new, f_new)
        elif isinstance(term, IRBranchLT):
            t_new = make_trampoline(term.true_label)
            f_new = make_trampoline(term.false_label)
            blk.term = IRBranchLT(term.a, term.b, t_new, f_new)
        else:
            raise TypeError(f"Unsupported IRTerminator: {type(term)!r}")

    dead_and_other = [
        lbl
        for lbl in work.block_order
        if lbl != work.entry_label and lbl not in reachable_set
    ]
    work.block_order = (
        [work.entry_label]
        + dispatch_blocks
        + trampolines
        + shuffled_blocks
        + dead_and_other
    )
    return work


PASS_REGISTRY: dict[str, Callable[[IRProgram, np.random.Generator, str], IRProgram]] = {
    "reg_rename": pass_reg_rename,
    "const_unfold": pass_const_unfold,
    "dead_code": pass_dead_code,
    "opaque_pred": pass_opaque_pred,
    "cff": pass_cff,
}


def apply_obfuscation_pipeline(
    ir: IRProgram,
    passes: Sequence[str],
    rng: np.random.Generator,
    mode: str = "spec_recovery",
) -> IRProgram:
    """Apply a sequence of named obfuscation passes to an IRProgram."""
    cur = _clone_ir(ir)
    for name in passes:
        fn = PASS_REGISTRY.get(name)
        if fn is None:
            raise ValueError(
                f"Unknown obfuscation pass {name!r}; expected one of {sorted(PASS_REGISTRY)}"
            )
        cur = fn(cur, rng, mode)
    return cur
