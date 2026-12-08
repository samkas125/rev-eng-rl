"""Adapter for Prime Intellect `verifiers` MultiTurnEnv."""

from __future__ import annotations

from typing import Any

from bytecode_arch.env.gym_env import BytecodeArchEnv
from bytecode_arch.env.protocol import SYSTEM_PROMPT, format_initial_observation
from bytecode_arch.gen.curriculum import TaskSpec, generate_task

try:
    import verifiers as vf  # type: ignore[import-not-found]

    _HAS_VERIFIERS = True
except ImportError:
    vf = None  # type: ignore[assignment]
    _HAS_VERIFIERS = False

_BaseMultiTurnEnv: type = vf.MultiTurnEnv if _HAS_VERIFIERS else object  # type: ignore[misc]


def _extract_reward_component(state: dict[str, Any], key: str) -> float:
    """Extract a reward component from verifiers state dict."""
    rb = state.get("reward_breakdown")
    if isinstance(rb, dict) and key in rb:
        return float(rb[key])

    env = state.get("env")
    if isinstance(env, BytecodeArchEnv) and env.last_reward_breakdown is not None:
        return float(getattr(env.last_reward_breakdown, key))

    if key == "r_total" and "reward" in state:
        return float(state["reward"])
    return 0.0


def correctness_reward(state: dict[str, Any], **_: Any) -> float:
    """Rubric function returning R_correct from rollout state."""
    return _extract_reward_component(state, "r_correct")


def format_reward(state: dict[str, Any], **_: Any) -> float:
    """Rubric function returning R_format from rollout state."""
    return _extract_reward_component(state, "r_format")


def efficiency_reward(state: dict[str, Any], **_: Any) -> float:
    """Rubric function returning R_eff from rollout state."""
    return _extract_reward_component(state, "r_eff")


def total_reward(state: dict[str, Any], **_: Any) -> float:
    """Rubric function returning R_total from rollout state."""
    return _extract_reward_component(state, "r_total")


class BytecodeArchVerifiersEnv(_BaseMultiTurnEnv):
    """MultiTurnEnv adapter compatible with Prime Intellect `verifiers`."""

    def __init__(
        self,
        split: str = "train",
        tier: str = "easy",
        probe_budget_override: int | None = None,
        max_turns_override: int | None = None,
        use_z3: bool = False,
        partial_credit: bool = False,
        **kwargs: Any,
    ) -> None:
        self.split = split
        self.tier = tier
        self.probe_budget_override = probe_budget_override
        self.max_turns_override = max_turns_override
        self.use_z3 = bool(use_z3)
        self.partial_credit = bool(partial_credit)
        if _HAS_VERIFIERS:
            super().__init__(**kwargs)

    def get_initial_messages(
        self,
        task: TaskSpec,
        probe_budget_override: int | None = None,
        max_turns_override: int | None = None,
    ) -> list[dict[str, str]]:
        """Build initial [system, user] message list for a task."""
        budget = (
            self.probe_budget_override
            if probe_budget_override is None
            else probe_budget_override
        )
        max_turns = (
            self.max_turns_override
            if max_turns_override is None
            else max_turns_override
        )
        return [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": format_initial_observation(
                    task,
                    probe_budget=budget,
                    max_turns=max_turns,
                ),
            },
        ]

    def init_state(
        self,
        task: TaskSpec | dict[str, Any] | None = None,
        episode_id: int = 0,
        probe_budget_override: int | None = None,
        max_turns_override: int | None = None,
    ) -> dict[str, Any]:
        """Create and initialize a rollout state dict for `env_response`."""
        if task is None:
            resolved_task = generate_task(self.split, self.tier, episode_id)
        elif isinstance(task, dict):
            resolved_task = TaskSpec.from_dict(task)
        else:
            resolved_task = task

        budget = (
            self.probe_budget_override
            if probe_budget_override is None
            else probe_budget_override
        )
        max_turns = (
            self.max_turns_override
            if max_turns_override is None
            else max_turns_override
        )
        env = BytecodeArchEnv()
        obs, info = env.reset(
            task=resolved_task,
            probe_budget_override=budget,
            max_turns_override=max_turns,
            use_z3=self.use_z3,
            partial_credit=self.partial_credit,
        )
        return {
            "task": resolved_task,
            "env": env,
            "initial_obs": obs,
            "info": info,
            "done": False,
            "terminated": False,
            "truncated": False,
            "turn": 0,
            "reward": 0.0,
            "reward_breakdown": None,
            "trajectory": None,
        }

    def is_completed(
        self,
        messages: list[dict[str, str]],
        state: dict[str, Any],
        **_: Any,
    ) -> bool:
        """Return True once the episode has terminated or truncated."""
        if "done" in state:
            return bool(state["done"])
        env = state.get("env")
        if isinstance(env, BytecodeArchEnv):
            return bool(env.done)
        return False

    def _ensure_env(self, state: dict[str, Any]) -> BytecodeArchEnv:
        env = state.get("env")
        if isinstance(env, BytecodeArchEnv) and env.task is not None:
            return env

        raw_task = state.get("task") or state.get("task_dict")
        if isinstance(raw_task, dict):
            task = TaskSpec.from_dict(raw_task)
        elif isinstance(raw_task, TaskSpec):
            task = raw_task
        else:
            info = state.get("info")
            if isinstance(info, dict) and "task" in info:
                raw_info_task = info["task"]
                task = (
                    TaskSpec.from_dict(raw_info_task)
                    if isinstance(raw_info_task, dict)
                    else raw_info_task
                )
            else:
                raise ValueError("Verifiers state must contain 'env' or 'task'")

        env = BytecodeArchEnv()
        env.reset(
            task=task,
            probe_budget_override=self.probe_budget_override,
            max_turns_override=self.max_turns_override,
            use_z3=self.use_z3,
            partial_credit=self.partial_credit,
        )
        state["env"] = env
        state["task"] = task
        return env

    def env_response(
        self,
        messages: list[dict[str, str]],
        state: dict[str, Any],
        **_: Any,
    ) -> tuple[dict[str, str], dict[str, Any]]:
        """Step the environment with the latest assistant message and return (msg, state)."""
        env = self._ensure_env(state)

        assistant_msg: str | None = None
        for msg in reversed(messages):
            if msg.get("role") == "assistant":
                assistant_msg = msg.get("content", "")
                break
        if assistant_msg is None:
            raise ValueError("No assistant message found in `messages`")

        obs, reward, terminated, truncated, info = env.step(assistant_msg)
        state["done"] = terminated or truncated
        state["terminated"] = terminated
        state["truncated"] = truncated
        state["reward"] = reward
        state["turn"] = env.turns
        state["max_turns"] = env.max_turns
        state["probes_used"] = env.probes_used
        state["probe_budget"] = env.probe_budget
        state["info"] = info
        if "reward_breakdown" in info:
            state["reward_breakdown"] = info["reward_breakdown"]
        if "trajectory" in info:
            state["trajectory"] = info["trajectory"]

        return {"role": "user", "content": obs}, state


def load_environment(
    split: str = "train",
    tier: str = "easy",
    probe_budget_override: int | None = None,
    max_turns_override: int | None = None,
    use_z3: bool = False,
    partial_credit: bool = False,
    **kwargs: Any,
) -> BytecodeArchVerifiersEnv:
    """Factory returning a configured BytecodeArchVerifiersEnv instance."""
    return BytecodeArchVerifiersEnv(
        split=split,
        tier=tier,
        probe_budget_override=probe_budget_override,
        max_turns_override=max_turns_override,
        use_z3=use_z3,
        partial_credit=partial_credit,
        **kwargs,
    )
