"""Clean structured AST representation, evaluators, Python emitter, and Z3 translator."""

from __future__ import annotations

import ast
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Union

import z3

from bytecode_arch.vm.isa import MASK32

VALID_BINOPS: frozenset[str] = frozenset(
    {"add", "sub", "mul", "mod", "xor", "and", "or", "shl", "shr"}
)
VALID_COND_OPS: frozenset[str] = frozenset({"eq", "ne", "lt", "ge"})
VALID_MODES: frozenset[str] = frozenset({"spec_recovery", "trigger_synthesis"})


@dataclass(frozen=True, slots=True)
class Var:
    """Reference to input variable x_{idx}."""

    idx: int

    def __post_init__(self) -> None:
        idx = int(self.idx)
        if idx < 0:
            raise ValueError(f"Var idx must be non-negative, got {idx}")
        object.__setattr__(self, "idx", idx)


@dataclass(frozen=True, slots=True)
class LocalVar:
    """Reference to a named local or loop variable."""

    name: str

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("LocalVar name must be non-empty")


@dataclass(frozen=True, slots=True)
class Const:
    """Unsigned 32-bit integer constant."""

    val: int

    def __post_init__(self) -> None:
        object.__setattr__(self, "val", int(self.val) & MASK32)


@dataclass(frozen=True, slots=True)
class BinOp:
    """Binary 32-bit unsigned operation."""

    op: str
    left: Expr
    right: Expr

    def __post_init__(self) -> None:
        if self.op not in VALID_BINOPS:
            raise ValueError(f"Invalid BinOp {self.op!r}; expected one of {sorted(VALID_BINOPS)}")


Expr = Union[Var, LocalVar, Const, BinOp]


@dataclass(frozen=True, slots=True)
class Cond:
    """Unsigned 32-bit comparison condition."""

    op: str
    left: Expr
    right: Expr

    def __post_init__(self) -> None:
        if self.op not in VALID_COND_OPS:
            raise ValueError(
                f"Invalid Cond op {self.op!r}; expected one of {sorted(VALID_COND_OPS)}"
            )


@dataclass(frozen=True, slots=True)
class Let:
    """Local variable assignment."""

    name: str
    expr: Expr

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("Let variable name must be non-empty")


@dataclass(frozen=True, slots=True)
class IfStmt:
    """Conditional branch statement."""

    cond: Cond
    then_body: tuple[Stmt, ...]
    else_body: tuple[Stmt, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "then_body", tuple(self.then_body))
        object.__setattr__(self, "else_body", tuple(self.else_body))


@dataclass(frozen=True, slots=True)
class ForRange:
    """Bounded loop `for var_name in range(count):`."""

    var_name: str
    count: int
    body: tuple[Stmt, ...]

    def __post_init__(self) -> None:
        if not self.var_name:
            raise ValueError("ForRange var_name must be non-empty")
        count = int(self.count)
        if count < 1:
            raise ValueError(f"ForRange count must be >= 1, got {count}")
        object.__setattr__(self, "count", count)
        object.__setattr__(self, "body", tuple(self.body))


@dataclass(frozen=True, slots=True)
class ReturnStmt:
    """Return statement (Mode A exit 0 with value)."""

    expr: Expr


@dataclass(frozen=True, slots=True)
class TriggerHalt:
    """Halt statement with explicit exit code (Mode B)."""

    code: int

    def __post_init__(self) -> None:
        object.__setattr__(self, "code", int(self.code))


Stmt = Union[Let, IfStmt, ForRange, ReturnStmt, TriggerHalt]


def _expr_to_dict(expr: Expr) -> dict[str, Any]:
    if isinstance(expr, Var):
        return {"kind": "Var", "idx": expr.idx}
    if isinstance(expr, LocalVar):
        return {"kind": "LocalVar", "name": expr.name}
    if isinstance(expr, Const):
        return {"kind": "Const", "val": expr.val}
    if isinstance(expr, BinOp):
        return {
            "kind": "BinOp",
            "op": expr.op,
            "left": _expr_to_dict(expr.left),
            "right": _expr_to_dict(expr.right),
        }
    raise TypeError(f"Unsupported Expr node: {type(expr)!r}")


def _expr_from_dict(data: dict[str, Any]) -> Expr:
    kind = data["kind"]
    if kind == "Var":
        return Var(idx=int(data["idx"]))
    if kind == "LocalVar":
        return LocalVar(name=str(data["name"]))
    if kind == "Const":
        return Const(val=int(data["val"]))
    if kind == "BinOp":
        return BinOp(
            op=str(data["op"]),
            left=_expr_from_dict(data["left"]),
            right=_expr_from_dict(data["right"]),
        )
    raise ValueError(f"Unknown Expr kind: {kind!r}")


def _cond_to_dict(cond: Cond) -> dict[str, Any]:
    return {
        "op": cond.op,
        "left": _expr_to_dict(cond.left),
        "right": _expr_to_dict(cond.right),
    }


def _cond_from_dict(data: dict[str, Any]) -> Cond:
    return Cond(
        op=str(data["op"]),
        left=_expr_from_dict(data["left"]),
        right=_expr_from_dict(data["right"]),
    )


def _stmt_to_dict(stmt: Stmt) -> dict[str, Any]:
    if isinstance(stmt, Let):
        return {"kind": "Let", "name": stmt.name, "expr": _expr_to_dict(stmt.expr)}
    if isinstance(stmt, IfStmt):
        return {
            "kind": "IfStmt",
            "cond": _cond_to_dict(stmt.cond),
            "then_body": [_stmt_to_dict(s) for s in stmt.then_body],
            "else_body": [_stmt_to_dict(s) for s in stmt.else_body],
        }
    if isinstance(stmt, ForRange):
        return {
            "kind": "ForRange",
            "var_name": stmt.var_name,
            "count": stmt.count,
            "body": [_stmt_to_dict(s) for s in stmt.body],
        }
    if isinstance(stmt, ReturnStmt):
        return {"kind": "ReturnStmt", "expr": _expr_to_dict(stmt.expr)}
    if isinstance(stmt, TriggerHalt):
        return {"kind": "TriggerHalt", "code": stmt.code}
    raise TypeError(f"Unsupported Stmt node: {type(stmt)!r}")


def _stmt_from_dict(data: dict[str, Any]) -> Stmt:
    kind = data["kind"]
    if kind == "Let":
        return Let(name=str(data["name"]), expr=_expr_from_dict(data["expr"]))
    if kind == "IfStmt":
        return IfStmt(
            cond=_cond_from_dict(data["cond"]),
            then_body=[_stmt_from_dict(s) for s in data["then_body"]],
            else_body=[_stmt_from_dict(s) for s in data.get("else_body", ())],
        )
    if kind == "ForRange":
        return ForRange(
            var_name=str(data["var_name"]),
            count=int(data["count"]),
            body=[_stmt_from_dict(s) for s in data["body"]],
        )
    if kind == "ReturnStmt":
        return ReturnStmt(expr=_expr_from_dict(data["expr"]))
    if kind == "TriggerHalt":
        return TriggerHalt(code=int(data["code"]))
    raise ValueError(f"Unknown Stmt kind: {kind!r}")


@dataclass
class CleanProgram:
    """Clean structured AST program prior to compilation and obfuscation."""

    mode: str
    arity: int
    stmts: tuple[Stmt, ...]
    witness: tuple[int, ...] | None = None
    branch_constants: tuple[int, ...] = ()

    def __post_init__(self) -> None:
        if self.mode not in VALID_MODES:
            raise ValueError(f"Invalid mode {self.mode!r}; expected one of {sorted(VALID_MODES)}")
        self.arity = int(self.arity)
        if not (1 <= self.arity <= 4):
            raise ValueError(f"Invalid arity {self.arity}; expected 1..4")
        self.stmts = tuple(self.stmts)
        if self.witness is not None:
            self.witness = tuple(int(v) & MASK32 for v in self.witness)
            if len(self.witness) != self.arity:
                raise ValueError(
                    f"Witness length {len(self.witness)} does not match arity {self.arity}"
                )
        self.branch_constants = tuple(int(c) & MASK32 for c in self.branch_constants)

    def to_dict(self) -> dict[str, Any]:
        """Serialize CleanProgram to a JSON-compatible dictionary."""
        return {
            "mode": self.mode,
            "arity": self.arity,
            "stmts": [_stmt_to_dict(s) for s in self.stmts],
            "witness": list(self.witness) if self.witness is not None else None,
            "branch_constants": list(self.branch_constants),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> CleanProgram:
        """Deserialize CleanProgram from a dictionary."""
        raw_witness = data.get("witness")
        witness = tuple(int(v) for v in raw_witness) if raw_witness is not None else None
        return cls(
            mode=str(data["mode"]),
            arity=int(data["arity"]),
            stmts=tuple(_stmt_from_dict(s) for s in data["stmts"]),
            witness=witness,
            branch_constants=tuple(int(c) for c in data.get("branch_constants", ())),
        )


def eval_expr(expr: Expr, inputs: Sequence[int], env: dict[str, int] | None = None) -> int:
    """Evaluate an AST expression under 32-bit unsigned ArchVM semantics."""
    if isinstance(expr, Var):
        return int(inputs[expr.idx]) & MASK32
    if isinstance(expr, LocalVar):
        if env is None or expr.name not in env:
            raise KeyError(f"Undefined local variable {expr.name!r}")
        return env[expr.name] & MASK32
    if isinstance(expr, Const):
        return expr.val & MASK32
    if isinstance(expr, BinOp):
        a = eval_expr(expr.left, inputs, env)
        b = eval_expr(expr.right, inputs, env)
        op = expr.op
        if op == "add":
            return (a + b) & MASK32
        if op == "sub":
            return (a - b) & MASK32
        if op == "mul":
            return (a * b) & MASK32
        if op == "mod":
            return (a % b) if b != 0 else 0
        if op == "xor":
            return (a ^ b) & MASK32
        if op == "and":
            return (a & b) & MASK32
        if op == "or":
            return (a | b) & MASK32
        if op == "shl":
            return (a << (b & 31)) & MASK32
        if op == "shr":
            return (a & MASK32) >> (b & 31)
        raise ValueError(f"Unknown BinOp: {op!r}")
    raise TypeError(f"Unsupported Expr node: {type(expr)!r}")


def eval_cond(cond: Cond, inputs: Sequence[int], env: dict[str, int] | None = None) -> bool:
    """Evaluate an unsigned 32-bit comparison condition."""
    a = eval_expr(cond.left, inputs, env)
    b = eval_expr(cond.right, inputs, env)
    op = cond.op
    if op == "eq":
        return a == b
    if op == "ne":
        return a != b
    if op == "lt":
        return a < b
    if op == "ge":
        return a >= b
    raise ValueError(f"Unknown Cond op: {op!r}")


def _eval_stmts(
    stmts: Sequence[Stmt],
    inputs: Sequence[int],
    env: dict[str, int],
) -> tuple[int, int] | None:
    for stmt in stmts:
        if isinstance(stmt, Let):
            env[stmt.name] = eval_expr(stmt.expr, inputs, env)
        elif isinstance(stmt, IfStmt):
            branch = stmt.then_body if eval_cond(stmt.cond, inputs, env) else stmt.else_body
            res = _eval_stmts(branch, inputs, env)
            if res is not None:
                return res
        elif isinstance(stmt, ForRange):
            for i in range(stmt.count):
                env[stmt.var_name] = i & MASK32
                res = _eval_stmts(stmt.body, inputs, env)
                if res is not None:
                    return res
        elif isinstance(stmt, ReturnStmt):
            return (0, eval_expr(stmt.expr, inputs, env) & MASK32)
        elif isinstance(stmt, TriggerHalt):
            return (stmt.code, 0)
        else:
            raise TypeError(f"Unsupported Stmt node: {type(stmt)!r}")
    return None


def eval_clean_program(prog: CleanProgram, inputs: Sequence[int]) -> tuple[int, int]:
    """Evaluate a CleanProgram under exact 32-bit unsigned semantics.

    Returns (exit_code, return_val).
    """
    if len(inputs) != prog.arity:
        raise ValueError(f"Expected {prog.arity} inputs, got {len(inputs)}")
    masked_inputs = [int(v) & MASK32 for v in inputs]
    env: dict[str, int] = {}
    res = _eval_stmts(prog.stmts, masked_inputs, env)
    if res is None:
        raise ValueError("CleanProgram fell off end without ReturnStmt or TriggerHalt")
    return res


def _expr_to_py(expr: Expr) -> str:
    if isinstance(expr, Var):
        return f"x{expr.idx}"
    if isinstance(expr, LocalVar):
        return expr.name
    if isinstance(expr, Const):
        return f"0x{expr.val:X}" if expr.val > 255 else str(expr.val)
    if isinstance(expr, BinOp):
        a = _expr_to_py(expr.left)
        b = _expr_to_py(expr.right)
        op = expr.op
        if op == "add":
            return f"(({a} + {b}) & 0xFFFFFFFF)"
        if op == "sub":
            return f"(({a} - {b}) & 0xFFFFFFFF)"
        if op == "mul":
            return f"(({a} * {b}) & 0xFFFFFFFF)"
        if op == "xor":
            return f"(({a} ^ {b}) & 0xFFFFFFFF)"
        if op == "and":
            return f"(({a} & {b}) & 0xFFFFFFFF)"
        if op == "or":
            return f"(({a} | {b}) & 0xFFFFFFFF)"
        if op == "shl":
            return f"(({a} << ({b} & 31)) & 0xFFFFFFFF)"
        if op == "shr":
            return f"(({a} & 0xFFFFFFFF) >> ({b} & 31))"
        if op == "mod":
            if isinstance(expr.right, Const):
                if expr.right.val != 0:
                    c_str = _expr_to_py(expr.right)
                    return f"(({a} & 0xFFFFFFFF) % {c_str})"
                return "0"
            return f"((({a} & 0xFFFFFFFF) % ({b} & 0xFFFFFFFF)) if ({b} & 0xFFFFFFFF) != 0 else 0)"
        raise ValueError(f"Unknown BinOp: {op!r}")
    raise TypeError(f"Unsupported Expr node: {type(expr)!r}")


def _cond_to_py(cond: Cond) -> str:
    a = _expr_to_py(cond.left)
    b = _expr_to_py(cond.right)
    op_map = {"eq": "==", "ne": "!=", "lt": "<", "ge": ">="}
    return f"{a} {op_map[cond.op]} {b}"


def _stmts_to_py(stmts: Sequence[Stmt], indent: int, lines: list[str]) -> None:
    pad = "    " * indent
    if not stmts:
        lines.append(f"{pad}pass")
        return
    for stmt in stmts:
        if isinstance(stmt, Let):
            lines.append(f"{pad}{stmt.name} = {_expr_to_py(stmt.expr)}")
        elif isinstance(stmt, IfStmt):
            lines.append(f"{pad}if {_cond_to_py(stmt.cond)}:")
            _stmts_to_py(stmt.then_body, indent + 1, lines)
            if stmt.else_body:
                lines.append(f"{pad}else:")
                _stmts_to_py(stmt.else_body, indent + 1, lines)
        elif isinstance(stmt, ForRange):
            lines.append(f"{pad}for {stmt.var_name} in range({stmt.count}):")
            _stmts_to_py(stmt.body, indent + 1, lines)
        elif isinstance(stmt, ReturnStmt):
            lines.append(f"{pad}return {_expr_to_py(stmt.expr)}")
        elif isinstance(stmt, TriggerHalt):
            lines.append(f"{pad}return {stmt.code}")
        else:
            raise TypeError(f"Unsupported Stmt node: {type(stmt)!r}")


def to_python_source(prog: CleanProgram) -> str:
    """Generate standalone Python source `def solve(x0, ...):` with exact 32-bit masking."""
    params = ", ".join(f"x{i}" for i in range(prog.arity))
    lines = [f"def solve({params}):"]
    for i in range(prog.arity):
        lines.append(f"    x{i} &= 0xFFFFFFFF")
    _stmts_to_py(prog.stmts, 1, lines)
    return "\n".join(lines)


def clean_ast_stats(prog: CleanProgram) -> tuple[int, int]:
    """Parse generated Python source and return (ast_node_count, if_count)."""
    tree = ast.parse(to_python_source(prog))
    node_count = sum(1 for _ in ast.walk(tree))
    if_count = sum(1 for n in ast.walk(tree) if isinstance(n, (ast.If, ast.IfExp)))
    return (node_count, if_count)


def _expr_to_z3(
    expr: Expr,
    z3_vars: Sequence[z3.BitVecRef],
    env: dict[str, z3.BitVecRef],
) -> z3.BitVecRef:
    if isinstance(expr, Var):
        return z3_vars[expr.idx]
    if isinstance(expr, LocalVar):
        if expr.name not in env:
            raise KeyError(f"Undefined local variable {expr.name!r}")
        return env[expr.name]
    if isinstance(expr, Const):
        return z3.BitVecVal(expr.val & MASK32, 32)
    if isinstance(expr, BinOp):
        a = _expr_to_z3(expr.left, z3_vars, env)
        b = _expr_to_z3(expr.right, z3_vars, env)
        op = expr.op
        if op == "add":
            return a + b
        if op == "sub":
            return a - b
        if op == "mul":
            return a * b
        if op == "mod":
            if isinstance(expr.right, Const):
                if expr.right.val == 0:
                    return z3.BitVecVal(0, 32)
                return z3.URem(a, b)
            return z3.If(b == z3.BitVecVal(0, 32), z3.BitVecVal(0, 32), z3.URem(a, b))
        if op == "xor":
            return a ^ b
        if op == "and":
            return a & b
        if op == "or":
            return a | b
        if op == "shl":
            return a << (b & z3.BitVecVal(31, 32))
        if op == "shr":
            return z3.LShR(a, b & z3.BitVecVal(31, 32))
        raise ValueError(f"Unknown BinOp: {op!r}")
    raise TypeError(f"Unsupported Expr node: {type(expr)!r}")


def _cond_to_z3(
    cond: Cond,
    z3_vars: Sequence[z3.BitVecRef],
    env: dict[str, z3.BitVecRef],
) -> z3.BoolRef:
    a = _expr_to_z3(cond.left, z3_vars, env)
    b = _expr_to_z3(cond.right, z3_vars, env)
    op = cond.op
    if op == "eq":
        return a == b
    if op == "ne":
        return a != b
    if op == "lt":
        return z3.ULT(a, b)
    if op == "ge":
        return z3.UGE(a, b)
    raise ValueError(f"Unknown Cond op: {op!r}")


def _merge_z3_returns(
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


def _stmts_to_z3(
    stmts: Sequence[Stmt],
    z3_vars: Sequence[z3.BitVecRef],
    env: dict[str, z3.BitVecRef],
) -> tuple[z3.BitVecRef | None, bool | z3.BoolRef, dict[str, z3.BitVecRef]]:
    ret_val: z3.BitVecRef | None = None
    has_ret: bool | z3.BoolRef = False
    cur_env = dict(env)

    for stmt in stmts:
        if has_ret is True:
            break
        if isinstance(stmt, Let):
            cur_env[stmt.name] = _expr_to_z3(stmt.expr, z3_vars, cur_env)
        elif isinstance(stmt, ReturnStmt):
            val = _expr_to_z3(stmt.expr, z3_vars, cur_env)
            ret_val, has_ret = _merge_z3_returns(ret_val, has_ret, val, True)
        elif isinstance(stmt, TriggerHalt):
            val = z3.BitVecVal(stmt.code & MASK32, 32)
            ret_val, has_ret = _merge_z3_returns(ret_val, has_ret, val, True)
        elif isinstance(stmt, IfStmt):
            c = _cond_to_z3(stmt.cond, z3_vars, cur_env)
            t_ret, t_has, t_env = _stmts_to_z3(stmt.then_body, z3_vars, cur_env)
            e_ret, e_has, e_env = _stmts_to_z3(stmt.else_body, z3_vars, cur_env)

            # Merge branch return outcomes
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

            ret_val, has_ret = _merge_z3_returns(ret_val, has_ret, b_ret, b_has)

            # Merge fall-through environment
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
        elif isinstance(stmt, ForRange):
            for i in range(stmt.count):
                if has_ret is True:
                    break
                cur_env[stmt.var_name] = z3.BitVecVal(i, 32)
                b_ret, b_has, b_env = _stmts_to_z3(stmt.body, z3_vars, cur_env)
                ret_val, has_ret = _merge_z3_returns(ret_val, has_ret, b_ret, b_has)
                cur_env = b_env
        else:
            raise TypeError(f"Unsupported Stmt node: {type(stmt)!r}")

    return ret_val, has_ret, cur_env


def clean_to_z3(prog: CleanProgram, z3_vars: Sequence[z3.BitVecRef]) -> z3.BitVecRef:
    """Symbolically evaluate a CleanProgram into a Z3 32-bit BitVec expression."""
    if len(z3_vars) != prog.arity:
        raise ValueError(f"Expected {prog.arity} Z3 variables, got {len(z3_vars)}")
    ret_val, has_ret, _ = _stmts_to_z3(prog.stmts, z3_vars, {})
    if ret_val is None or has_ret is False:
        raise ValueError("CleanProgram has no return path for Z3 symbolic evaluation")
    return ret_val
