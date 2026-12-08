"""Strict AST whitelist guard and sandboxed compiler for Mode A candidate solutions."""

from __future__ import annotations

import ast
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from bytecode_arch.vm.isa import MASK32

ALLOWED_CALLS: frozenset[str] = frozenset({"min", "max", "abs"})
MAX_FOR_ITERATIONS: int = 8
MAX_CONST_ABS: int = MASK32
MAX_LSHIFT_CONST: int = 63

_ALLOWED_BINOPS: tuple[type[ast.operator], ...] = (
    ast.Add,
    ast.Sub,
    ast.Mult,
    ast.Mod,
    ast.BitXor,
    ast.BitAnd,
    ast.BitOr,
    ast.LShift,
    ast.RShift,
)

_ALLOWED_UNARYOPS: tuple[type[ast.unaryop], ...] = (
    ast.UAdd,
    ast.USub,
    ast.Invert,
    ast.Not,
)

_ALLOWED_BOOLOPS: tuple[type[ast.boolop], ...] = (
    ast.And,
    ast.Or,
)

_ALLOWED_CMPOPS: tuple[type[ast.cmpop], ...] = (
    ast.Eq,
    ast.NotEq,
    ast.Lt,
    ast.LtE,
    ast.Gt,
    ast.GtE,
)

_ALLOWED_NODES: tuple[type[ast.AST], ...] = (
    ast.Module,
    ast.FunctionDef,
    ast.arguments,
    ast.arg,
    ast.Return,
    ast.Assign,
    ast.AugAssign,
    ast.If,
    ast.IfExp,
    ast.BinOp,
    ast.UnaryOp,
    ast.BoolOp,
    ast.Compare,
    ast.Name,
    ast.Constant,
    ast.Load,
    ast.Store,
    ast.Pass,
    ast.For,
    ast.Call,
    *_ALLOWED_BINOPS,
    *_ALLOWED_UNARYOPS,
    *_ALLOWED_BOOLOPS,
    *_ALLOWED_CMPOPS,
)

_RESERVED_NAMES: frozenset[str] = ALLOWED_CALLS | {"range"}


@dataclass(frozen=True, slots=True)
class ASTGuardResult:
    """Result of validating and compiling a candidate `solve` Python snippet."""

    ok: bool
    error: str | None = None
    func: Callable[..., int] | None = None
    ast_nodes: int = 0
    if_count: int = 0
    tree: ast.Module | None = None


def _extract_const_int(node: ast.AST) -> int | None:
    """Extract an integer literal (optionally signed with unary +/-) from an AST node."""
    if isinstance(node, ast.Constant):
        if isinstance(node.value, int) and not isinstance(node.value, bool):
            return int(node.value)
        return None
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        inner = _extract_const_int(node.operand)
        if inner is None:
            return None
        return inner if isinstance(node.op, ast.UAdd) else -inner
    return None


def _validate_range_call(call: ast.Call) -> str | None:
    """Validate `range(...)` inside `for ... in range(...)` with 0 <= count <= 8."""
    if not (isinstance(call.func, ast.Name) and call.func.id == "range"):
        return "For loop iterator must be a direct range(...) call"
    if call.keywords:
        return "range() in for loop does not allow keyword arguments"
    if not (1 <= len(call.args) <= 3):
        return f"range() expects 1 to 3 arguments, got {len(call.args)}"

    bound_vals: list[int] = []
    for arg in call.args:
        val = _extract_const_int(arg)
        if val is None:
            return "range() arguments must be constant integers"
        if abs(val) > MAX_CONST_ABS:
            return f"range() argument out of bounds: {val}"
        bound_vals.append(val)

    try:
        count = len(range(*bound_vals))
    except ValueError as exc:
        return f"Invalid range() arguments: {exc}"

    if not (0 <= count <= MAX_FOR_ITERATIONS):
        return f"For loop iteration count {count} exceeds limit {MAX_FOR_ITERATIONS}"
    return None


def _validate_ast_structure(tree: ast.Module, arity: int) -> str | None:
    """Validate function signature, AST whitelist, constant bounds, and call restrictions."""
    if len(tree.body) != 1 or not isinstance(tree.body[0], ast.FunctionDef):
        return "Code must contain exactly one top-level function definition `def solve(...):`"

    fn = tree.body[0]
    if fn.name != "solve":
        return f"Top-level function must be named 'solve', got {fn.name!r}"
    if fn.decorator_list:
        return "Decorators are not allowed on 'solve'"
    if fn.returns is not None:
        return "Return type annotations are not allowed"

    args = fn.args
    if args.posonlyargs or args.kwonlyargs or args.vararg is not None or args.kwarg is not None:
        return "Only plain positional parameters are allowed in 'solve'"
    if args.defaults or args.kw_defaults:
        return "Default parameter values are not allowed in 'solve'"
    if len(args.args) != arity:
        return f"Expected {arity} positional parameters in 'solve', got {len(args.args)}"

    param_names: set[str] = set()
    for param in args.args:
        if param.annotation is not None:
            return "Parameter type annotations are not allowed"
        if param.arg.startswith("__") or param.arg in _RESERVED_NAMES:
            return f"Invalid parameter name {param.arg!r}"
        param_names.add(param.arg)

    allowed_range_calls: set[int] = set()
    assigned_names: set[str] = set()

    for node in ast.walk(tree):
        if not isinstance(node, _ALLOWED_NODES):
            return f"Disallowed AST node type: {type(node).__name__}"

        if isinstance(node, ast.Constant):
            val = node.value
            if not isinstance(val, int) or isinstance(val, bool):
                return f"Only integer constants are allowed, got {type(val).__name__}"
            if abs(val) > MAX_CONST_ABS:
                return f"Integer constant {val} exceeds 32-bit magnitude limit"

        elif isinstance(node, ast.For):
            if not isinstance(node.target, ast.Name):
                return "For loop target must be a simple variable name"
            if node.target.id.startswith("__") or node.target.id in _RESERVED_NAMES:
                return f"Invalid loop variable name {node.target.id!r}"
            if node.orelse:
                return "For-else blocks are not allowed"
            if not isinstance(node.iter, ast.Call):
                return "For loop iterator must be range(...)"
            err = _validate_range_call(node.iter)
            if err is not None:
                return err
            allowed_range_calls.add(id(node.iter))
            assigned_names.add(node.target.id)

        elif isinstance(node, ast.Assign):
            if not node.targets:
                return "Empty assignment is not allowed"
            for target in node.targets:
                if not isinstance(target, ast.Name):
                    return "Assignment target must be a simple variable name"
                if target.id.startswith("__") or target.id in _RESERVED_NAMES:
                    return f"Cannot assign to reserved name {target.id!r}"
                assigned_names.add(target.id)

        elif isinstance(node, ast.AugAssign):
            if not isinstance(node.target, ast.Name):
                return "Augmented assignment target must be a simple variable name"
            if node.target.id.startswith("__") or node.target.id in _RESERVED_NAMES:
                return f"Cannot assign to reserved name {node.target.id!r}"
            if isinstance(node.op, ast.LShift):
                shift_val = _extract_const_int(node.value)
                if shift_val is not None and (shift_val < 0 or shift_val > MAX_LSHIFT_CONST):
                    return f"Left shift by constant {shift_val} out of allowed range [0, {MAX_LSHIFT_CONST}]"
            assigned_names.add(node.target.id)

        elif isinstance(node, ast.BinOp) and isinstance(node.op, ast.LShift):
            shift_val = _extract_const_int(node.right)
            if shift_val is not None and (shift_val < 0 or shift_val > MAX_LSHIFT_CONST):
                return f"Left shift by constant {shift_val} out of allowed range [0, {MAX_LSHIFT_CONST}]"

        elif isinstance(node, ast.Call):
            if id(node) in allowed_range_calls:
                continue
            if node.keywords:
                return "Keyword arguments are not allowed in calls"
            if not isinstance(node.func, ast.Name) or node.func.id not in ALLOWED_CALLS:
                fn_name = node.func.id if isinstance(node.func, ast.Name) else type(node.func).__name__
                return f"Disallowed function call: {fn_name!r}"
            if node.func.id == "abs" and len(node.args) != 1:
                return f"abs() expects 1 argument, got {len(node.args)}"
            if node.func.id in ("min", "max") and len(node.args) < 2:
                return f"{node.func.id}() expects at least 2 arguments, got {len(node.args)}"

    # Second pass: verify all Name references are valid parameters, locals, or allowed call targets.
    call_func_ids = {
        id(node.func)
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
    }
    valid_var_names = param_names | assigned_names
    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            if node.id.startswith("__"):
                return f"Disallowed identifier: {node.id!r}"
            if isinstance(node.ctx, ast.Load):
                if id(node) in call_func_ids:
                    continue
                if node.id not in valid_var_names:
                    return f"Reference to undefined or disallowed name: {node.id!r}"

    return None


def validate_and_compile(
    code: str,
    arity: int,
    clean_ast_nodes: int,
    clean_if_count: int,
) -> ASTGuardResult:
    """Validate candidate Python source against strict AST whitelist and complexity caps, then compile."""
    if not isinstance(code, str):
        return ASTGuardResult(ok=False, error="Candidate code must be a string")

    try:
        tree = ast.parse(code, mode="exec")
    except (SyntaxError, ValueError, TypeError) as exc:
        return ASTGuardResult(ok=False, error=f"Syntax error: {exc}")

    ast_nodes = sum(1 for _ in ast.walk(tree))
    if_count = sum(1 for n in ast.walk(tree) if isinstance(n, (ast.If, ast.IfExp)))

    err = _validate_ast_structure(tree, arity)
    if err is not None:
        return ASTGuardResult(
            ok=False,
            error=err,
            ast_nodes=ast_nodes,
            if_count=if_count,
            tree=None,
        )

    max_ast_nodes = max(int(2.5 * clean_ast_nodes + 20), 45)
    if ast_nodes > max_ast_nodes:
        return ASTGuardResult(
            ok=False,
            error=f"AST node count {ast_nodes} exceeds cap {max_ast_nodes}",
            ast_nodes=ast_nodes,
            if_count=if_count,
            tree=None,
        )

    max_if_count = clean_if_count + 3
    if if_count > max_if_count:
        return ASTGuardResult(
            ok=False,
            error=f"Branch count {if_count} exceeds cap {max_if_count}",
            ast_nodes=ast_nodes,
            if_count=if_count,
            tree=None,
        )

    try:
        code_obj = compile(tree, filename="<candidate>", mode="exec")
        namespace: dict[str, Any] = {
            "__builtins__": {
                "min": min,
                "max": max,
                "abs": abs,
                "range": range,
            }
        }
        exec(code_obj, namespace, namespace)
        func = namespace.get("solve")
        if not callable(func):
            return ASTGuardResult(
                ok=False,
                error="Compiled module did not define callable 'solve'",
                ast_nodes=ast_nodes,
                if_count=if_count,
                tree=None,
            )
    except Exception as exc:
        return ASTGuardResult(
            ok=False,
            error=f"Compilation/exec failed: {exc}",
            ast_nodes=ast_nodes,
            if_count=if_count,
            tree=None,
        )

    return ASTGuardResult(
        ok=True,
        error=None,
        func=func,
        ast_nodes=ast_nodes,
        if_count=if_count,
        tree=tree,
    )
