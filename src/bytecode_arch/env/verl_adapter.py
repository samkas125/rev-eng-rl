"""Adapter for `verl` MultiTurnAgentLoop / BaseInteraction and loss masking."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from bytecode_arch.env.gym_env import BytecodeArchEnv
from bytecode_arch.gen.curriculum import TaskSpec

try:
    from verl.interactions.base import BaseInteraction  # type: ignore[import-not-found]

    _HAS_VERL = True
except ImportError:
    BaseInteraction = object  # type: ignore[assignment,misc]
    _HAS_VERL = False


class BytecodeArchVerlInteraction(BaseInteraction):  # type: ignore[misc]
    """Stateful multi-turn interaction adapter compatible with `verl`."""

    def __init__(self, config: dict[str, Any] | None = None, name: str = "bytecode_arch") -> None:
        self.config: dict[str, Any] = dict(config) if config is not None else {}
        self.name = name
        self._sessions: dict[str, BytecodeArchEnv] = {}
        if _HAS_VERL:
            try:
                super().__init__(config=self.config)
            except TypeError:
                pass

    def start_interaction(
        self,
        instance_id: str,
        task_dict: dict[str, Any] | TaskSpec,
        probe_budget_override: int | None = None,
        use_z3: bool = False,
        partial_credit: bool = False,
    ) -> str:
        """Initialize an episode for `instance_id` and return the Turn-0 observation."""
        task = TaskSpec.from_dict(task_dict) if isinstance(task_dict, dict) else task_dict
        env = BytecodeArchEnv()
        obs, _ = env.reset(
            task=task,
            probe_budget_override=probe_budget_override,
            use_z3=use_z3,
            partial_credit=partial_credit,
        )
        self._sessions[instance_id] = env
        return obs

    def _get_env(self, instance_id: str) -> BytecodeArchEnv:
        env = self._sessions.get(instance_id)
        if env is None:
            raise KeyError(f"Unknown interaction instance_id: {instance_id!r}")
        return env

    def generate_response(
        self,
        instance_id: str,
        messages: list[dict[str, str]],
    ) -> tuple[bool, str, float, dict[str, Any]]:
        """Process the latest assistant turn and return (should_terminate, response, reward, info)."""
        env = self._get_env(instance_id)

        assistant_content: str | None = None
        for msg in reversed(messages):
            if msg.get("role") == "assistant":
                assistant_content = msg.get("content", "")
                break
        if assistant_content is None:
            raise ValueError("No assistant message found in `messages`")

        obs, reward, terminated, truncated, info = env.step(assistant_content)
        should_terminate = terminated or truncated
        return should_terminate, obs, reward, info

    def calculate_score(self, instance_id: str) -> float:
        """Return the final R_total score for `instance_id` (0.0 if unfinished)."""
        env = self._get_env(instance_id)
        if env.last_reward_breakdown is None:
            return 0.0
        return float(env.last_reward_breakdown.r_total)

    def finalize_interaction(self, instance_id: str) -> dict[str, Any]:
        """Remove session state for `instance_id` and return the episode trajectory."""
        env = self._sessions.pop(instance_id, None)
        if env is None:
            raise KeyError(f"Unknown interaction instance_id: {instance_id!r}")
        return env.get_trajectory()


def build_observation_loss_mask(
    messages: list[dict[str, str]],
    tokenize_fn: Callable[[str], list[int]],
    format_turn_fn: Callable[[str, str], str] | None = None,
) -> tuple[list[int], list[int]]:
    """Tokenize a multi-turn trajectory with assistant-only loss masking.

    Sets `loss_mask = 1` solely for tokens belonging to `role == "assistant"` turns,
    and `loss_mask = 0` for all `system`, `user`, `tool`, and `<tool_response>` tokens.
    """
    input_ids: list[int] = []
    loss_mask: list[int] = []

    for msg in messages:
        role = msg.get("role", "")
        content = msg.get("content", "")
        rendered = format_turn_fn(role, content) if format_turn_fn is not None else content
        tokens = list(tokenize_fn(rendered))
        mask_val = 1 if role == "assistant" else 0
        input_ids.extend(tokens)
        loss_mask.extend([mask_val] * len(tokens))

    return input_ids, loss_mask
