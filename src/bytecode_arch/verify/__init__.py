"""Verification, AST sandbox guard, and Z3 equivalence checking for candidate solutions."""

from bytecode_arch.verify.ast_guard import ALLOWED_CALLS, ASTGuardResult, validate_and_compile
from bytecode_arch.verify.verifier import (
    RewardBreakdown,
    VerifyResult,
    compute_reward,
    generate_test_vectors,
    verify_solution,
    verify_spec_recovery,
    verify_trigger_synthesis,
)
from bytecode_arch.verify.z3_equiv import Z3EquivResult, check_z3_equivalence, python_ast_to_z3

__all__ = [
    "ALLOWED_CALLS",
    "ASTGuardResult",
    "RewardBreakdown",
    "VerifyResult",
    "Z3EquivResult",
    "check_z3_equivalence",
    "compute_reward",
    "generate_test_vectors",
    "python_ast_to_z3",
    "validate_and_compile",
    "verify_solution",
    "verify_spec_recovery",
    "verify_trigger_synthesis",
]
