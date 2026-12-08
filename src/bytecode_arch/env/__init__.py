"""Multi-turn tool-use environment and RL framework adapters for Bytecode Archaeology."""

from bytecode_arch.env.gym_env import BytecodeArchEnv
from bytecode_arch.env.protocol import (
    SYSTEM_PROMPT,
    ParsedAction,
    format_initial_observation,
    format_tool_response,
    parse_action,
)
from bytecode_arch.env.verifiers_adapter import (
    BytecodeArchVerifiersEnv,
    correctness_reward,
    efficiency_reward,
    format_reward,
    load_environment,
    total_reward,
)
from bytecode_arch.env.verl_adapter import (
    BytecodeArchVerlInteraction,
    build_observation_loss_mask,
    task_to_verl_record,
)

__all__ = [
    "SYSTEM_PROMPT",
    "ParsedAction",
    "format_initial_observation",
    "format_tool_response",
    "parse_action",
    "BytecodeArchEnv",
    "BytecodeArchVerifiersEnv",
    "correctness_reward",
    "format_reward",
    "efficiency_reward",
    "total_reward",
    "load_environment",
    "BytecodeArchVerlInteraction",
    "build_observation_loss_mask",
    "task_to_verl_record",
]
