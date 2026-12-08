"""Procedural synthesis of non-degenerate Mode A and witness-first Mode B CleanPrograms."""

from __future__ import annotations

import numpy as np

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
    eval_clean_program,
    eval_expr,
)
from bytecode_arch.vm.isa import MASK32

_MASK_CONSTS: tuple[int, ...] = (
    0xFF,
    0xFFFF,
    0xF0F0,
    0x0F0F,
    0x7FFF,
    0xFF00,
    0x00FF,
    0x55555555,
    0xAAAAAAAA,
    0x0F0F0F0F,
    0x80000000,
)

_ODD_MUL_CONSTS: tuple[int, ...] = (3, 5, 7, 9, 11, 13, 15, 17, 29, 31, 37, 65, 131, 251)
_SMALL_ODD_MUL_CONSTS: tuple[int, ...] = (3, 5, 7)


def _sample_const(rng: np.random.Generator, allow_zero: bool = False) -> Const:
    roll = float(rng.random())
    if roll < 0.70:
        lo = 0 if allow_zero else 1
        return Const(int(rng.integers(lo, 256)))
    if roll < 0.90:
        return Const(int(_MASK_CONSTS[int(rng.integers(0, len(_MASK_CONSTS)))]))
    return Const(int(rng.integers(1, 1 << 32, dtype=np.uint64)))


def _sample_binop_expr(
    rng: np.random.Generator,
    atoms: list[Expr],
    expr_depth: int,
) -> Expr:
    if expr_depth <= 0:
        return atoms[int(rng.integers(0, len(atoms)))]

    left = _sample_binop_expr(rng, atoms, expr_depth - 1) if rng.random() < 0.55 else atoms[int(rng.integers(0, len(atoms)))]
    ops = ("add", "sub", "mul", "xor", "and", "or", "shl", "shr", "mod")
    op = ops[int(rng.integers(0, len(ops)))]

    if op in ("shl", "shr"):
        right: Expr = Const(int(rng.integers(1, 8)))
    elif op == "mod":
        right = Const(int(rng.integers(3, 32)))
    elif op == "mul":
        if rng.random() < 0.65:
            right = Const(int(_ODD_MUL_CONSTS[int(rng.integers(0, len(_ODD_MUL_CONSTS)))]))
        else:
            right = atoms[int(rng.integers(0, len(atoms)))]
    elif op == "and":
        if rng.random() < 0.5:
            right = Const(int(rng.integers(0xFF, 0x10000)))
        else:
            right = atoms[int(rng.integers(0, len(atoms)))]
    else:
        if rng.random() < 0.4:
            right = _sample_const(rng, allow_zero=False)
        else:
            right = _sample_binop_expr(rng, atoms, expr_depth - 1) if rng.random() < 0.35 else atoms[int(rng.integers(0, len(atoms)))]

    return BinOp(op, left, right)


def _collect_cond_consts_expr(expr: Expr, out: list[int]) -> None:
    if isinstance(expr, Const):
        out.append(expr.val)
    elif isinstance(expr, BinOp):
        _collect_cond_consts_expr(expr.left, out)
        _collect_cond_consts_expr(expr.right, out)


def _collect_branch_constants(stmts: tuple[Stmt, ...] | list[Stmt]) -> tuple[int, ...]:
    consts: list[int] = []

    def visit(seq: tuple[Stmt, ...] | list[Stmt]) -> None:
        for s in seq:
            if isinstance(s, IfStmt):
                _collect_cond_consts_expr(s.cond.left, consts)
                _collect_cond_consts_expr(s.cond.right, consts)
                visit(s.then_body)
                visit(s.else_body)
            elif isinstance(s, ForRange):
                visit(s.body)

    visit(stmts)
    return tuple(dict.fromkeys(consts))


def _sample_cond(rng: np.random.Generator, atoms: list[Expr]) -> Cond:
    lhs_base = atoms[int(rng.integers(0, len(atoms)))]
    op = ("lt", "ge", "eq", "ne")[int(rng.integers(0, 4))]

    if op in ("lt", "ge"):
        if rng.random() < 0.5:
            rhs_base = atoms[int(rng.integers(0, len(atoms)))]
            if rhs_base != lhs_base:
                return Cond(op, lhs_base, rhs_base)
        if rng.random() < 0.6:
            mask = int((0xF, 0xFF, 0x3FF, 0xFFFF)[int(rng.integers(0, 4))])
            thresh = int(rng.integers(1, mask))
            return Cond(op, BinOp("and", lhs_base, Const(mask)), Const(thresh))
        return Cond(op, lhs_base, Const(int(rng.integers(1 << 20, 1 << 31))))

    # eq / ne: constrain via small mod or mask so both branches remain reachable
    if rng.random() < 0.5:
        mod_c = int(rng.integers(2, 9))
        rem = int(rng.integers(0, mod_c))
        return Cond(op, BinOp("mod", lhs_base, Const(mod_c)), Const(rem))
    mask = int((1, 3, 7, 15)[int(rng.integers(0, 4))])
    val = int(rng.integers(0, mask + 1))
    return Cond(op, BinOp("and", lhs_base, Const(mask)), Const(val))


def _is_non_degenerate_spec(rng: np.random.Generator, prog: CleanProgram) -> bool:
    arity = prog.arity
    samples = rng.integers(0, 1 << 32, size=(32, arity), dtype=np.uint64)

    outputs: set[int] = set()
    for row in samples:
        _, val = eval_clean_program(prog, [int(v) for v in row])
        outputs.add(val)
    if len(outputs) < 4:
        return False

    # Verify output depends on every declared input coordinate x_0..x_{arity-1}
    base_rows = samples[:12]
    for coord in range(arity):
        changed = False
        for row in base_rows:
            inp = [int(v) for v in row]
            _, base_out = eval_clean_program(prog, inp)
            for _ in range(3):
                perturbed = list(inp)
                perturbed[coord] = int(rng.integers(0, 1 << 32, dtype=np.uint64))
                if perturbed[coord] == inp[coord]:
                    perturbed[coord] ^= 0xA5A55A5A
                _, pert_out = eval_clean_program(prog, perturbed)
                if pert_out != base_out:
                    changed = True
                    break
            if changed:
                break
        if not changed:
            return False

    return True


def synthesize_spec_recovery(
    rng: np.random.Generator,
    arity: int,
    depth: int,
    allow_loop: bool = False,
    allow_branch: bool = True,
) -> CleanProgram:
    """Synthesize a non-degenerate Mode A (`spec_recovery`) CleanProgram."""
    if not (1 <= arity <= 4):
        raise ValueError(f"arity must be in 1..4, got {arity}")
    if depth < 1:
        raise ValueError(f"depth must be >= 1, got {depth}")

    for _ in range(100):
        stmts: list[Stmt] = []
        var_atoms: list[Expr] = [Var(i) for i in range(arity)]
        local_atoms: list[Expr] = []
        let_idx = 0

        # Ensure every input variable participates in initial local computations
        n_initial_lets = (
            max(arity, min(depth + 1, 5)) if allow_branch else max(1, min(arity, 2))
        )
        for k in range(n_initial_lets):
            name = f"v{let_idx}"
            let_idx += 1
            pool = var_atoms + local_atoms
            primary = Var(k % arity)
            partner = pool[int(rng.integers(0, len(pool)))]
            op = ("add", "sub", "xor", "mul", "or")[int(rng.integers(0, 5))]
            if op == "mul":
                rhs: Expr = Const(int(_ODD_MUL_CONSTS[int(rng.integers(0, len(_ODD_MUL_CONSTS)))]))
                expr: Expr = BinOp(op, primary, rhs)
            elif primary == partner and arity == 1:
                expr = BinOp(op, primary, _sample_const(rng, allow_zero=False))
            else:
                expr = BinOp(op, primary, partner)
            if allow_branch and depth >= 3 and rng.random() < 0.6:
                expr = BinOp(
                    ("add", "xor", "sub", "shl", "shr")[int(rng.integers(0, 5))],
                    expr,
                    Const(int(rng.integers(1, 8)))
                    if rng.random() < 0.4
                    else _sample_binop_expr(rng, pool, 1),
                )
            stmts.append(Let(name, expr))
            local_atoms.append(LocalVar(name))

        all_atoms = var_atoms + local_atoms

        if allow_loop:
            acc_name = "acc"
            init_expr = _sample_binop_expr(rng, all_atoms, 1)
            stmts.append(Let(acc_name, init_expr))
            loop_count = int((2, 3, 4)[int(rng.integers(0, 3))])
            loop_atoms: list[Expr] = [LocalVar(acc_name), LocalVar("i")] + all_atoms
            step_op = ("add", "xor", "sub", "mul")[int(rng.integers(0, 4))]
            loop_rhs = _sample_binop_expr(rng, loop_atoms, 1)
            if step_op == "mul":
                loop_rhs = Const(int(_ODD_MUL_CONSTS[int(rng.integers(0, len(_ODD_MUL_CONSTS)))]))
            body_stmt = Let(
                acc_name,
                BinOp(
                    step_op,
                    BinOp("add", LocalVar(acc_name), LocalVar("i")),
                    loop_rhs,
                ),
            )
            stmts.append(ForRange("i", loop_count, (body_stmt,)))
            local_atoms.append(LocalVar(acc_name))
            all_atoms = var_atoms + local_atoms

        # Optional conditional branch
        use_branch = allow_branch and depth >= 2 and (rng.random() < 0.8 or depth >= 3)
        early_return_branch = use_branch and rng.random() < 0.4
        if use_branch:
            cond = _sample_cond(rng, all_atoms)
            expr_d = min(2, max(1, depth - 1))
            then_expr = _sample_binop_expr(rng, all_atoms, expr_d)
            else_expr = _sample_binop_expr(rng, all_atoms, expr_d)
            # Combine with unused inputs if needed so branch stays input-sensitive
            for v in var_atoms:
                if rng.random() < 0.5:
                    then_expr = BinOp(("add", "xor")[int(rng.integers(0, 2))], then_expr, v)
                    else_expr = BinOp(("sub", "xor")[int(rng.integers(0, 2))], else_expr, v)

            if early_return_branch:
                stmts.append(
                    IfStmt(
                        cond=cond,
                        then_body=(ReturnStmt(then_expr),),
                        else_body=(ReturnStmt(else_expr),),
                    )
                )
            else:
                res_name = f"v{let_idx}"
                let_idx += 1
                stmts.append(
                    IfStmt(
                        cond=cond,
                        then_body=(Let(res_name, then_expr),),
                        else_body=(Let(res_name, else_expr),),
                    )
                )
                local_atoms.append(LocalVar(res_name))
                all_atoms = var_atoms + local_atoms

        if not early_return_branch:
            if not allow_branch:
                rhs_atom = local_atoms[1] if len(local_atoms) >= 2 else var_atoms[0]
                acc_expr: Expr = BinOp(
                    ("add", "xor", "sub")[int(rng.integers(0, 3))],
                    local_atoms[0],
                    rhs_atom,
                )
                for v in var_atoms[2:]:
                    mix_op = ("add", "xor", "sub")[int(rng.integers(0, 3))]
                    acc_expr = BinOp(mix_op, acc_expr, v)
            else:
                # Build final return expression incorporating the latest locals & all vars
                acc_expr = local_atoms[-1]
                for v in var_atoms:
                    mix_op = ("add", "xor", "sub")[int(rng.integers(0, 3))]
                    acc_expr = BinOp(mix_op, acc_expr, v)
            if allow_loop and LocalVar("acc") in local_atoms:
                acc_expr = BinOp("xor", acc_expr, LocalVar("acc"))
            stmts.append(ReturnStmt(acc_expr))

        branch_consts = _collect_branch_constants(stmts)
        prog = CleanProgram(
            mode="spec_recovery",
            arity=arity,
            stmts=tuple(stmts),
            witness=None,
            branch_constants=branch_consts,
        )
        if _is_non_degenerate_spec(rng, prog):
            return prog

    raise RuntimeError(
        f"Failed to synthesize non-degenerate spec_recovery program after 100 attempts "
        f"(arity={arity}, depth={depth}, allow_loop={allow_loop})"
    )


def _sample_trigger_constraint_expr(
    rng: np.random.Generator,
    primary_var: Var,
    arity: int,
    expr_depth: int,
    invertible_only: bool = False,
) -> Expr:
    """Build an informative constraint expression g_j(x) rooted in primary_var."""
    cur: Expr = primary_var
    if arity > 1 and rng.random() < 0.7:
        other = Var(int(rng.integers(0, arity)))
        if other == primary_var:
            other = Var((primary_var.idx + 1) % arity)
        mix_op = ("add", "sub", "xor")[int(rng.integers(0, 3))]
        cur = BinOp(mix_op, cur, other)

    for _ in range(expr_depth):
        if invertible_only:
            op = ("add", "sub", "mul", "xor")[int(rng.integers(0, 4))]
        else:
            op = ("add", "sub", "mul", "xor", "and", "or", "shl", "shr")[int(rng.integers(0, 8))]
        if op in ("shl", "shr"):
            rhs: Expr = Const(int(rng.integers(1, 6)))
        elif op == "mul":
            mul_pool = _SMALL_ODD_MUL_CONSTS if invertible_only else _ODD_MUL_CONSTS
            rhs = Const(int(mul_pool[int(rng.integers(0, len(mul_pool)))]))
        elif op == "and":
            rhs = Const(int((0xFFFF, 0xFFF0, 0xFF0F, 0x7FFF)[int(rng.integers(0, 4))]))
        elif op == "or":
            rhs = Const(int(rng.integers(1, 64)))
        else:
            if arity > 1 and rng.random() < 0.45:
                rhs = Var(int(rng.integers(0, arity)))
            else:
                rhs = Const(int(rng.integers(1, 256)))
        cur = BinOp(op, cur, rhs)
    return cur


def synthesize_trigger_synthesis(
    rng: np.random.Generator,
    arity: int,
    depth: int,
    witness_bits: int = 16,
) -> CleanProgram:
    """Synthesize a witness-first Mode B (`trigger_synthesis`) CleanProgram."""
    if not (1 <= arity <= 4):
        raise ValueError(f"arity must be in 1..4, got {arity}")
    if depth < 1:
        raise ValueError(f"depth must be >= 1, got {depth}")
    if not (1 <= witness_bits <= 32):
        raise ValueError(f"witness_bits must be in 1..32, got {witness_bits}")

    hi = 1 << witness_bits
    invertible_only = depth == 1
    if depth == 1:
        m = max(1, min(2, arity))
        expr_depth = 1
    else:
        if depth <= 2:
            m = 2
        elif depth <= 4:
            m = 3
        else:
            m = 4
        # Ensure enough constraints when arity == 4
        m = max(m, min(4, arity))
        expr_depth = min(3, max(1, depth - 1))

    for _ in range(100):
        witness = tuple(int(rng.integers(1, hi, dtype=np.uint64)) for _ in range(arity))

        # Cover all input variables across the m constraint expressions
        var_indices = list(range(arity))
        while len(var_indices) < m:
            var_indices.append(int(rng.integers(0, arity)))
        rng.shuffle(var_indices)

        constraints: list[tuple[Expr, int]] = []
        for idx in var_indices:
            g = _sample_trigger_constraint_expr(
                rng,
                Var(idx),
                arity,
                expr_depth,
                invertible_only=invertible_only,
            )
            target = eval_expr(g, witness)
            constraints.append((g, target))

        body: tuple[Stmt, ...] = (TriggerHalt(1),)
        for g, target in reversed(constraints):
            body = (
                IfStmt(
                    cond=Cond("eq", g, Const(target)),
                    then_body=body,
                    else_body=(TriggerHalt(0),),
                ),
            )

        branch_consts = _collect_branch_constants(body)
        prog = CleanProgram(
            mode="trigger_synthesis",
            arity=arity,
            stmts=body,
            witness=witness,
            branch_constants=branch_consts,
        )

        exit_w, _ = eval_clean_program(prog, witness)
        if exit_w != 1:
            continue

        # Verify 32 random uint32 inputs (distinct from witness) return exit_code == 0
        collision = False
        rand_inputs = rng.integers(0, 1 << 32, size=(32, arity), dtype=np.uint64)
        for row in rand_inputs:
            inp = tuple(int(v) for v in row)
            if inp == witness:
                inp = tuple((v ^ 1) & MASK32 for v in inp)
            code, _ = eval_clean_program(prog, inp)
            if code != 0:
                collision = True
                break
        if not collision:
            return prog

    raise RuntimeError(
        f"Failed to synthesize collision-free trigger_synthesis program after 100 attempts "
        f"(arity={arity}, depth={depth}, witness_bits={witness_bits})"
    )
