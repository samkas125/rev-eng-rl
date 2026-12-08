"""Adapter for `verl` MultiTurnAgentLoop / BaseInteraction and loss masking."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from bytecode_arch.env.gym_env import BytecodeArchEnv
from bytecode_arch.env.protocol import SYSTEM_PROMPT, format_initial_observation
from bytecode_arch.gen.curriculum import TaskSpec

try:
    from verl.interactions.base import BaseInteraction  # type: ignore[import-not-found]

    _HAS_VERL = True
except ImportError:
    BaseInteraction = object  # type: ignore[assignment,misc]
    _HAS_VERL = False


def task_to_verl_record(
    task: TaskSpec | dict[str, Any],
    probe_budget_override: int | None = None,
    max_turns_override: int | None = None,
    use_z3: bool = False,
) -> dict[str, Any]:
    """Convert a TaskSpec (or task dict) into a `verl` MultiTurnAgentLoop dataset record."""
    task_obj = TaskSpec.from_dict(task) if isinstance(task, dict) else task
    task_dict = task_obj.to_dict()
    eff_budget = (
        task_obj.probe_budget if probe_budget_override is None else int(probe_budget_override)
    )
    eff_max_turns = (
        task_obj.max_turns if max_turns_override is None else int(max_turns_override)
    )
    return {
        "data_source": "bytecode_arch",
        "prompt": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": format_initial_observation(
                    task_obj,
                    probe_budget=eff_budget,
                    max_turns=eff_max_turns,
                ),
            },
        ],
        "ability": task_obj.mode,
        "reward_model": {
            "style": "rule",
            "ground_truth": {
                "task_id": task_obj.task_id,
                "mode": task_obj.mode,
            },
        },
        "extra_info": {
            "task": task_dict,
            "task_id": task_obj.task_id,
            "tier": task_obj.tier,
            "mode": task_obj.mode,
            "probe_budget_override": probe_budget_override,
            "max_turns_override": max_turns_override,
            "interaction_kwargs": {
                "name": "bytecode_arch",
                "task_dict": task_dict,
                "probe_budget_override": probe_budget_override,
                "max_turns_override": max_turns_override,
                "use_z3": use_z3,
            },
        },
    }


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
        max_turns_override: int | None = None,
        use_z3: bool | None = None,
        partial_credit: bool = False,
    ) -> str:
        """Initialize an episode for `instance_id` and return the Turn-0 observation."""
        if (
            isinstance(task_dict, dict)
            and "extra_info" in task_dict
            and isinstance(task_dict["extra_info"], dict)
            and "task" in task_dict["extra_info"]
        ):
            extra_info = task_dict["extra_info"]
            raw_task = extra_info["task"]
            task = TaskSpec.from_dict(raw_task) if isinstance(raw_task, dict) else raw_task
            if probe_budget_override is None:
                probe_budget_override = extra_info.get("probe_budget_override")
            if max_turns_override is None:
                max_turns_override = extra_info.get("max_turns_override")
        else:
            task = TaskSpec.from_dict(task_dict) if isinstance(task_dict, dict) else task_dict

        if probe_budget_override is None:
            probe_budget_override = self.config.get("probe_budget_override")
        if max_turns_override is None:
            max_turns_override = self.config.get("max_turns_override")
        if use_z3 is None:
            use_z3 = bool(self.config.get("use_z3", False))

        env = BytecodeArchEnv()
        obs, _ = env.reset(
            task=task,
            probe_budget_override=probe_budget_override,
            max_turns_override=max_turns_override,
            use_z3=bool(use_z3),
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
