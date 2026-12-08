"""Symbolic Z3 BitVec(32) equivalence checker for Mode A candidate solutions."""

from __future__ import annotations

import ast
from collections.abc import Sequence
from dataclasses import dataclass
import time

import z3

from bytecode_arch.gen.ast_nodes import CleanProgram, clean_to_z3
from bytecode_arch.vm.isa import MASK32

_BV0 = z3.BitVecVal(0, 32)
_BV1 = z3.BitVecVal(1, 32)


@dataclass(frozen=True, slots=True)
class Z3EquivResult:
    """Result of Z3 formal equivalence check between clean spec and candidate AST."""

    equivalent: bool | None
    status: str
    counterexample: tuple[int, ...] | None
    elapsed_ms: float


def _as_bv(val: z3.BitVecRef | z3.BoolRef) -> z3.BitVecRef:
    if isinstance(val, z3.BoolRef):
        return z3.If(val, _BV1, _BV0)
    return val


def _as_bool(val: z3.BitVecRef | z3.BoolRef) -> z3.BoolRef:
    if isinstance(val, z3.BoolRef):
        return val
    return val != _BV0


def _extract_const_int(node: ast.AST) -> int:
    if isinstance(node, ast.Constant) and isinstance(node.value, int) and not isinstance(node.value, bool):
        return int(node.value)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        inner = _extract_const_int(node.operand)
        return inner if isinstance(node.op, ast.UAdd) else -inner
    raise ValueError(f"Expected integer constant in range(), got {ast.dump(node)}")


def _apply_binop(op: ast.operator, left: z3.BitVecRef, right: z3.BitVecRef) -> z3.BitVecRef:
    if isinstance(op, ast.Add):
        return left + right
    if isinstance(op, ast.Sub):
        return left - right
    if isinstance(op, ast.Mult):
        return left * right
    if isinstance(op, ast.Mod):
        if isinstance(right, z3.BitVecNumRef):
            if right.as_long() == 0:
                return _BV0
            return z3.URem(left, right)
        return z3.If(right == _BV0, _BV0, z3.URem(left, right))
    if isinstance(op, ast.BitXor):
        return left ^ right
    if isinstance(op, ast.BitAnd):
        return left & right
    if isinstance(op, ast.BitOr):
        return left | right
    if isinstance(op, ast.LShift):
        return left << right
    if isinstance(op, ast.RShift):
        return z3.LShR(left, right)
    raise TypeError(f"Unsupported BinOp: {type(op).__name__}")


def _py_expr_to_z3(node: ast.expr, env: dict[str, z3.BitVecRef]) -> z3.BitVecRef | z3.BoolRef:
    if isinstance(node, ast.Constant):
        if not isinstance(node.value, int) or isinstance(node.value, bool):
            raise TypeError(f"Unsupported constant type: {type(node.value).__name__}")
        return z3.BitVecVal(int(node.value) & MASK32, 32)

    if isinstance(node, ast.Name):
        if node.id not in env:
            raise KeyError(f"Undefined variable in Z3 translation: {node.id!r}")
        return env[node.id]

    if isinstance(node, ast.BinOp):
        left = _as_bv(_py_expr_to_z3(node.left, env))
        right = _as_bv(_py_expr_to_z3(node.right, env))
        return _apply_binop(node.op, left, right)

    if isinstance(node, ast.UnaryOp):
        operand = _py_expr_to_z3(node.operand, env)
        if isinstance(node.op, ast.UAdd):
            return _as_bv(operand)
        if isinstance(node.op, ast.USub):
            return -_as_bv(operand)
        if isinstance(node.op, ast.Invert):
            return ~_as_bv(operand)
        if isinstance(node.op, ast.Not):
            return z3.Not(_as_bool(operand))
        raise TypeError(f"Unsupported UnaryOp: {type(node.op).__name__}")

    if isinstance(node, ast.BoolOp):
        vals = [_py_expr_to_z3(v, env) for v in node.values]
        if all(isinstance(v, z3.BoolRef) for v in vals):
            if isinstance(node.op, ast.And):
                return z3.And(*vals)  # type: ignore[arg-type]
            if isinstance(node.op, ast.Or):
                return z3.Or(*vals)  # type: ignore[arg-type]
        else:
            acc = _as_bv(vals[-1])
            for v in reversed(vals[:-1]):
                vb = _as_bv(v)
                if isinstance(node.op, ast.And):
                    acc = z3.If(vb != _BV0, acc, _BV0)
                elif isinstance(node.op, ast.Or):
                    acc = z3.If(vb != _BV0, vb, acc)
                else:
                    raise TypeError(f"Unsupported BoolOp: {type(node.op).__name__}")
            return acc
        raise TypeError(f"Unsupported BoolOp: {type(node.op).__name__}")

    if isinstance(node, ast.Compare):
        vals = [_as_bv(_py_expr_to_z3(node.left, env))]
        vals.extend(_as_bv(_py_expr_to_z3(comp, env)) for comp in node.comparators)
        clauses: list[z3.BoolRef] = []
        for op, lhs, rhs in zip(node.ops, vals[:-1], vals[1:]):
            if isinstance(op, ast.Eq):
                clauses.append(lhs == rhs)
            elif isinstance(op, ast.NotEq):
                clauses.append(lhs != rhs)
            elif isinstance(op, ast.Lt):
                clauses.append(z3.ULT(lhs, rhs))
            elif isinstance(op, ast.LtE):
                clauses.append(z3.ULE(lhs, rhs))
            elif isinstance(op, ast.Gt):
                clauses.append(z3.UGT(lhs, rhs))
            elif isinstance(op, ast.GtE):
                clauses.append(z3.UGE(lhs, rhs))
            else:
                raise TypeError(f"Unsupported Compare op: {type(op).__name__}")
        return clauses[0] if len(clauses) == 1 else z3.And(*clauses)

    if isinstance(node, ast.IfExp):
        cond = _as_bool(_py_expr_to_z3(node.test, env))
        body = _as_bv(_py_expr_to_z3(node.body, env))
        orelse = _as_bv(_py_expr_to_z3(node.orelse, env))
        return z3.If(cond, body, orelse)

    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
        fn_name = node.func.id
        args = [_as_bv(_py_expr_to_z3(arg, env)) for arg in node.args]
        if fn_name == "min":
            acc = args[0]
            for v in args[1:]:
                acc = z3.If(z3.ULT(acc, v), acc, v)
            return acc
        if fn_name == "max":
            acc = args[0]
            for v in args[1:]:
                acc = z3.If(z3.UGT(acc, v), acc, v)
            return acc
        if fn_name == "abs":
            return args[0]
        raise ValueError(f"Unsupported Call in Z3 translation: {fn_name!r}")

    raise TypeError(f"Unsupported expression AST node: {type(node).__name__}")


def _merge_returns(
    cur_ret: z3.BitVecRef | None,
    cur_has_ret: bool | z3.BoolRef,
    new_ret: z3.BitVecRef | None,
    new_has_ret: bool | z3.BoolRef,
) -> tuple[z3.BitVecRef | None, bool | z3.BoolRef]:
    if new_has_ret is False or new_ret is None:
        return cur_ret, cur_has_ret
    if cur_has_ret is False or cur_ret is None:
        return new_ret, new_has_ret
    if cur_has_ret is True:
        return cur_ret, True
    merged_ret = z3.If(cur_has_ret, cur_ret, new_ret)
    merged_has = True if new_has_ret is True else z3.Or(cur_has_ret, new_has_ret)
    return merged_ret, merged_has


def _py_stmts_to_z3(
    stmts: Sequence[ast.stmt],
    env: dict[str, z3.BitVecRef],
) -> tuple[z3.BitVecRef | None, bool | z3.BoolRef, dict[str, z3.BitVecRef]]:
    ret_val: z3.BitVecRef | None = None
    has_ret: bool | z3.BoolRef = False
    cur_env = dict(env)

    for stmt in stmts:
        if has_ret is True:
            break

        if isinstance(stmt, ast.Pass):
            continue

        if isinstance(stmt, ast.Assign):
            val = _as_bv(_py_expr_to_z3(stmt.value, cur_env))
            for target in stmt.targets:
                assert isinstance(target, ast.Name)
                cur_env[target.id] = val

        elif isinstance(stmt, ast.AugAssign):
            assert isinstance(stmt.target, ast.Name)
            name = stmt.target.id
            if name not in cur_env:
                raise KeyError(f"Undefined variable in AugAssign: {name!r}")
            rhs = _as_bv(_py_expr_to_z3(stmt.value, cur_env))
            cur_env[name] = _apply_binop(stmt.op, cur_env[name], rhs)

        elif isinstance(stmt, ast.Return):
            val = _BV0 if stmt.value is None else _as_bv(_py_expr_to_z3(stmt.value, cur_env))
            ret_val, has_ret = _merge_returns(ret_val, has_ret, val, True)

        elif isinstance(stmt, ast.If):
            c = _as_bool(_py_expr_to_z3(stmt.test, cur_env))
            t_ret, t_has, t_env = _py_stmts_to_z3(stmt.body, cur_env)
            e_ret, e_has, e_env = _py_stmts_to_z3(stmt.orelse, cur_env)

            if t_has is False and e_has is False:
                b_ret: z3.BitVecRef | None = None
                b_has: bool | z3.BoolRef = False
            elif t_has is True and e_has is True:
                assert t_ret is not None and e_ret is not None
                b_ret = z3.If(c, t_ret, e_ret)
                b_has = True
            elif e_has is False:
                assert t_ret is not None
                b_ret = t_ret
                b_has = c if t_has is True else z3.And(c, t_has)
            elif t_has is False:
                assert e_ret is not None
                b_ret = e_ret
                b_has = z3.Not(c) if e_has is True else z3.And(z3.Not(c), e_has)
            else:
                assert t_ret is not None and e_ret is not None
                b_ret = z3.If(c, t_ret, e_ret)
                t_cond = c if t_has is True else z3.And(c, t_has)
                e_cond = z3.Not(c) if e_has is True else z3.And(z3.Not(c), e_has)
                b_has = z3.Or(t_cond, e_cond)

            ret_val, has_ret = _merge_returns(ret_val, has_ret, b_ret, b_has)

            next_env: dict[str, z3.BitVecRef] = {}
            for name in set(t_env) | set(e_env):
                if t_has is True and e_has is not True:
                    if name in e_env:
                        next_env[name] = e_env[name]
                elif e_has is True and t_has is not True:
                    if name in t_env:
                        next_env[name] = t_env[name]
                elif name in t_env and name in e_env:
                    if t_env[name] is e_env[name]:
                        next_env[name] = t_env[name]
                    else:
                        next_env[name] = z3.If(c, t_env[name], e_env[name])
                elif name in t_env:
                    next_env[name] = t_env[name]
                else:
                    next_env[name] = e_env[name]
            cur_env = next_env

        elif isinstance(stmt, ast.For):
            assert isinstance(stmt.target, ast.Name)
            assert isinstance(stmt.iter, ast.Call)
            bounds = [_extract_const_int(arg) for arg in stmt.iter.args]
            for i in range(*bounds):
                if has_ret is True:
                    break
                cur_env[stmt.target.id] = z3.BitVecVal(i & MASK32, 32)
                b_ret, b_has, b_env = _py_stmts_to_z3(stmt.body, cur_env)
                ret_val, has_ret = _merge_returns(ret_val, has_ret, b_ret, b_has)
                cur_env = b_env

        else:
            raise TypeError(f"Unsupported statement AST node: {type(stmt).__name__}")

    return ret_val, has_ret, cur_env


def _python_ast_to_z3_with_ret(
    tree: ast.Module,
    z3_vars: Sequence[z3.BitVecRef],
) -> tuple[z3.BitVecRef, bool | z3.BoolRef]:
    if len(tree.body) != 1 or not isinstance(tree.body[0], ast.FunctionDef):
        raise ValueError("Expected single top-level FunctionDef in candidate AST")
    fn = tree.body[0]
    if len(fn.args.args) != len(z3_vars):
        raise ValueError(f"Expected {len(z3_vars)} parameters, got {len(fn.args.args)}")

    env = {arg.arg: var for arg, var in zip(fn.args.args, z3_vars)}
    ret_val, has_ret, _ = _py_stmts_to_z3(fn.body, env)
    if ret_val is None or has_ret is False:
        raise ValueError("Candidate function has no return path for Z3 symbolic evaluation")
    return ret_val, has_ret


def python_ast_to_z3(tree: ast.Module, z3_vars: list[z3.BitVecRef]) -> z3.BitVecRef:
    """Symbolically execute a validated `solve` Python AST over BitVec(32) inputs."""
    ret_val, _ = _python_ast_to_z3_with_ret(tree, z3_vars)
    return ret_val


def check_z3_equivalence(
    clean_prog: CleanProgram,
    candidate_tree: ast.Module,
    timeout_ms: int = 100,
) -> Z3EquivResult:
    """Prove equivalence or find a concrete uint32 counterexample via Z3."""
    t0 = time.perf_counter()
    z3_vars = [z3.BitVec(f"x{i}", 32) for i in range(clean_prog.arity)]

    try:
        spec_bv = clean_to_z3(clean_prog, z3_vars)
        cand_bv, has_ret = _python_ast_to_z3_with_ret(candidate_tree, z3_vars)
    except (ValueError, KeyError, TypeError):
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return Z3EquivResult(
            equivalent=False,
            status="error",
            counterexample=None,
            elapsed_ms=elapsed_ms,
        )

    solver = z3.Solver()
    solver.set("timeout", int(timeout_ms))
    if has_ret is True:
        solver.add(spec_bv != cand_bv)
    else:
        solver.add(z3.Or(z3.Not(has_ret), spec_bv != cand_bv))

    res = solver.check()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    if res == z3.unsat:
        return Z3EquivResult(
            equivalent=True,
            status="unsat",
            counterexample=None,
            elapsed_ms=elapsed_ms,
        )
    if res == z3.sat:
        model = solver.model()
        cex = tuple(model.eval(v, model_completion=True).as_long() & MASK32 for v in z3_vars)
        return Z3EquivResult(
            equivalent=False,
            status="sat",
            counterexample=cex,
            elapsed_ms=elapsed_ms,
        )
    return Z3EquivResult(
        equivalent=None,
        status="unknown",
        counterexample=None,
        elapsed_ms=elapsed_ms,
    )
