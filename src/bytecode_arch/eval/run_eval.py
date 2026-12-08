"""Evaluation runner, baseline agents, OpenAI-compatible client, and metrics."""

from __future__ import annotations

import argparse
from collections import defaultdict
from collections.abc import Sequence
import json
import os
from pathlib import Path
from typing import Any, Protocol
import urllib.error
import urllib.request

import numpy as np

from bytecode_arch.env.gym_env import BytecodeArchEnv
from bytecode_arch.env.protocol import SYSTEM_PROMPT
from bytecode_arch.eval.build_datasets import load_tasks_jsonl
from bytecode_arch.gen.ast_nodes import to_python_source
from bytecode_arch.gen.curriculum import TaskSpec
from bytecode_arch.vm.isa import NUM_REGS


def _format_turn(think: str, tool: str, args: dict[str, Any]) -> str:
    return (
        f"<think>\n{think}\n</think>\n"
        f"<tool_call>{json.dumps({'tool': tool, 'args': args}, separators=(',', ':'))}</tool_call>"
    )


class EvalAgent(Protocol):
    """Protocol implemented by evaluation agents."""

    def reset(
        self,
        task: TaskSpec,
        probe_budget: int,
        max_turns: int | None = None,
    ) -> None:
        """Reset agent state at the start of an episode."""
        ...

    def act(self, obs: str, info: dict[str, Any] | None = None) -> str:
        """Produce a formatted <think>...</think><tool_call>...</tool_call> turn."""
        ...


class OracleAgent:
    """Reference agent using ground-truth `clean_program` or `witness`."""

    def __init__(
        self,
        probe_before_submit: bool = False,
        inspect_long_disasm: bool = True,
    ) -> None:
        self.probe_before_submit = bool(probe_before_submit)
        self.inspect_long_disasm = bool(inspect_long_disasm)
        self._task: TaskSpec | None = None
        self._probe_budget: int = 0
        self._max_turns: int = 0
        self._inspected_long: bool = False
        self._probes_sent: int = 0
        self._turns_sent: int = 0

    def reset(
        self,
        task: TaskSpec,
        probe_budget: int,
        max_turns: int | None = None,
    ) -> None:
        self._task = task
        self._probe_budget = int(probe_budget)
        self._max_turns = task.max_turns if max_turns is None else int(max_turns)
        self._inspected_long = False
        self._probes_sent = 0
        self._turns_sent = 0

    def act(self, obs: str, info: dict[str, Any] | None = None) -> str:
        del obs, info
        if self._task is None:
            raise RuntimeError("OracleAgent.reset() must be called before act()")

        task = self._task
        turn_idx = self._turns_sent
        self._turns_sent += 1

        n_insns = len(task.program.instructions)
        can_take_extra_turn = turn_idx < self._max_turns - 1

        if (
            self.inspect_long_disasm
            and not self._inspected_long
            and n_insns > 48
            and task.max_disasm > 0
            and can_take_extra_turn
        ):
            self._inspected_long = True
            return _format_turn(
                f"Program has {n_insns} instructions; inspecting remaining slice 40..{n_insns}.",
                "inspect_disasm",
                {"start_pc": 40, "end_pc": n_insns},
            )

        if self.probe_before_submit and self._probe_budget > 0 and can_take_extra_turn:
            if self._probes_sent == 0:
                self._probes_sent += 1
                return _format_turn(
                    "Running baseline zero probe [0, ...] before submitting.",
                    "run_vm",
                    {"inputs": [0] * task.arity},
                )
            if self._probes_sent == 1 and self._probe_budget >= 2:
                self._probes_sent += 1
                diff_inputs = [1] + [0] * (task.arity - 1)
                return _format_turn(
                    "Running differential unit-step probe [1, 0, ...] on coordinate x0.",
                    "run_vm",
                    {"inputs": diff_inputs},
                )

        if task.mode == "spec_recovery":
            code = to_python_source(task.clean_program)
            return _format_turn(
                "Submitting exact recovered specification for ArchVM program.",
                "submit_solution",
                {"code": code},
            )

        if task.mode == "trigger_synthesis":
            witness = list(task.witness) if task.witness is not None else [0] * task.arity
            return _format_turn(
                "Submitting trigger witness that reaches HALT 1.",
                "submit_solution",
                {"inputs": witness},
            )

        raise ValueError(f"Unsupported task mode: {task.mode!r}")


class RandomAgent:
    """Baseline agent exercising random VM/watchpoint probes and dummy submissions."""

    def __init__(self, seed: int = 0) -> None:
        self._rng = np.random.Generator(np.random.PCG64(int(seed)))
        self._task: TaskSpec | None = None
        self._probe_budget: int = 0
        self._max_turns: int = 0
        self._probes_sent: int = 0
        self._turns_sent: int = 0

    def reset(
        self,
        task: TaskSpec,
        probe_budget: int,
        max_turns: int | None = None,
    ) -> None:
        self._task = task
        self._probe_budget = int(probe_budget)
        self._max_turns = task.max_turns if max_turns is None else int(max_turns)
        self._probes_sent = 0
        self._turns_sent = 0

    def _random_inputs(self, arity: int) -> list[int]:
        vals = self._rng.integers(0, 1 << 32, size=arity, dtype=np.uint64)
        return [int(v) for v in vals]

    def act(self, obs: str, info: dict[str, Any] | None = None) -> str:
        del obs, info
        if self._task is None:
            raise RuntimeError("RandomAgent.reset() must be called before act()")

        task = self._task
        turn_idx = self._turns_sent
        self._turns_sent += 1

        probes_left = max(0, self._probe_budget - self._probes_sent)
        can_probe = probes_left > 0 and turn_idx < self._max_turns - 1

        if can_probe and float(self._rng.random()) < 0.75:
            self._probes_sent += 1
            inputs = self._random_inputs(task.arity)
            if float(self._rng.random()) < 0.5:
                return _format_turn(
                    "Randomly probing ArchVM on sampled uint32 inputs.",
                    "run_vm",
                    {"inputs": inputs},
                )
            pc = int(self._rng.integers(0, len(task.program.instructions)))
            n_regs = int(self._rng.integers(1, min(3, NUM_REGS) + 1))
            reg_indices = sorted(
                int(r) for r in self._rng.choice(NUM_REGS, size=n_regs, replace=False)
            )
            regs = [f"R{r}" for r in reg_indices]
            return _format_turn(
                f"Setting random watchpoint at pc={pc} on registers {regs}.",
                "set_watchpoint",
                {"pc": pc, "inputs": inputs, "regs": regs},
            )

        if task.mode == "spec_recovery":
            params = ", ".join(f"x{i}" for i in range(task.arity))
            offset = int(self._rng.integers(0, 256))
            code = f"def solve({params}):\n    return (x0 + {offset}) & 0xFFFFFFFF"
            return _format_turn(
                "Submitting random linear baseline candidate.",
                "submit_solution",
                {"code": code},
            )

        if task.mode == "trigger_synthesis":
            return _format_turn(
                "Submitting random uint32 trigger guess.",
                "submit_solution",
                {"inputs": self._random_inputs(task.arity)},
            )

        raise ValueError(f"Unsupported task mode: {task.mode!r}")


class OpenAIAgent:
    """Multi-turn LLM agent talking to an OpenAI-compatible /v1/chat/completions API."""

    def __init__(
        self,
        model: str = "Qwen/Qwen3-4B",
        base_url: str = "http://localhost:8000/v1",
        api_key: str | None = None,
        temperature: float = 0.0,
        max_tokens: int = 1024,
        timeout: float = 120.0,
    ) -> None:
        self.model = model
        self.base_url = base_url.rstrip("/")
        resolved_key = api_key if api_key is not None else os.environ.get("OPENAI_API_KEY")
        self.api_key = resolved_key if resolved_key else "EMPTY"
        self.temperature = float(temperature)
        self.max_tokens = int(max_tokens)
        self.timeout = float(timeout)
        self.messages: list[dict[str, str]] = []

    def reset(
        self,
        task: TaskSpec,
        probe_budget: int,
        max_turns: int | None = None,
    ) -> None:
        del task, probe_budget, max_turns
        self.messages = [{"role": "system", "content": SYSTEM_PROMPT}]

    def _endpoint_url(self) -> str:
        if self.base_url.endswith("/chat/completions"):
            return self.base_url
        return f"{self.base_url}/chat/completions"

    def act(self, obs: str, info: dict[str, Any] | None = None) -> str:
        del info
        if not self.messages:
            self.messages = [{"role": "system", "content": SYSTEM_PROMPT}]
        self.messages.append({"role": "user", "content": obs})

        payload = {
            "model": self.model,
            "messages": self.messages,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
        }
        body = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            self._endpoint_url(),
            data=body,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                raw = resp.read().decode("utf-8")
        except urllib.error.HTTPError as exc:
            err_body = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(
                f"Chat completions HTTP {exc.code} from {self._endpoint_url()}: {err_body}"
            ) from exc
        except urllib.error.URLError as exc:
            raise RuntimeError(
                f"Failed to reach chat completions endpoint {self._endpoint_url()}: {exc.reason}"
            ) from exc

        data = json.loads(raw)
        content = data["choices"][0]["message"]["content"]
        if content is None:
            content = ""
        assistant_msg = str(content)
        self.messages.append({"role": "assistant", "content": assistant_msg})
        return assistant_msg


def _make_agent(
    agent_type: str,
    model: str,
    base_url: str,
    api_key: str | None,
    max_tokens: int = 1024,
    seed: int = 0,
) -> EvalAgent:
    if agent_type == "oracle":
        return OracleAgent()
    if agent_type == "random":
        return RandomAgent(seed=seed)
    if agent_type == "openai":
        return OpenAIAgent(
            model=model,
            base_url=base_url,
            api_key=api_key,
            max_tokens=max_tokens,
        )
    raise ValueError(
        f"Unknown agent_type {agent_type!r}; expected one of ('oracle', 'random', 'openai')"
    )


_VALID_TOOLS: frozenset[str] = frozenset(
    {"inspect_disasm", "run_vm", "set_watchpoint", "submit_solution"}
)


def _is_valid_tool_call_entry(entry: dict[str, Any]) -> bool:
    if entry.get("tool") not in _VALID_TOOLS:
        return False
    if "parse_error" in entry:
        return False
    if "args" in entry and entry["args"] is None:
        return False
    return True


def _compute_group_metrics(trajectories: Sequence[dict[str, Any]]) -> dict[str, Any]:
    total = len(trajectories)
    if total == 0:
        return {
            "total_tasks": 0,
            "pass_at_1": 0.0,
            "mode_a_pass": 0.0,
            "mode_b_pass": 0.0,
            "z3_verified_rate": 0.0,
            "mean_probes_solved": 0.0,
            "ast_conciseness_ratio": None,
            "valid_format_rate": 0.0,
            "total_assistant_turns": 0,
            "valid_tool_call_turns": 0,
            "turn_valid_tool_call_rate": 0.0,
            "mean_reward": 0.0,
        }

    verified_trajs = [t for t in trajectories if t.get("verified")]
    mode_a = [t for t in trajectories if t.get("mode") == "spec_recovery"]
    mode_b = [t for t in trajectories if t.get("mode") == "trigger_synthesis"]

    pass_at_1 = len(verified_trajs) / total
    mode_a_pass = (
        sum(1 for t in mode_a if t.get("verified")) / len(mode_a) if mode_a else 0.0
    )
    mode_b_pass = (
        sum(1 for t in mode_b if t.get("verified")) / len(mode_b) if mode_b else 0.0
    )
    z3_verified_rate = (
        sum(1 for t in mode_a if t.get("verified") and t.get("z3_status") == "unsat")
        / len(mode_a)
        if mode_a
        else 0.0
    )
    mean_probes_solved = (
        sum(int(t.get("probes_used", 0)) for t in verified_trajs) / len(verified_trajs)
        if verified_trajs
        else 0.0
    )

    conciseness_ratios: list[float] = []
    for t in mode_a:
        if not t.get("verified"):
            continue
        cand_nodes = t.get("cand_ast_nodes")
        clean_nodes = t.get("clean_ast_nodes")
        if (
            isinstance(cand_nodes, int)
            and isinstance(clean_nodes, int)
            and clean_nodes > 0
        ):
            conciseness_ratios.append(cand_nodes / clean_nodes)

    ast_conciseness_ratio = (
        sum(conciseness_ratios) / len(conciseness_ratios)
        if conciseness_ratios
        else None
    )
    valid_format_rate = sum(1 for t in trajectories if t.get("format_ok")) / total
    total_assistant_turns = sum(
        int(t["turns"])
        if t.get("turns") is not None
        else len(t.get("tool_calls") or ())
        for t in trajectories
    )
    valid_tool_call_turns = sum(
        1
        for t in trajectories
        for entry in (t.get("tool_calls") or ())
        if isinstance(entry, dict) and _is_valid_tool_call_entry(entry)
    )
    turn_valid_tool_call_rate = (
        valid_tool_call_turns / total_assistant_turns
        if total_assistant_turns > 0
        else 0.0
    )
    mean_reward = sum(float(t.get("r_total", 0.0)) for t in trajectories) / total

    return {
        "total_tasks": total,
        "pass_at_1": pass_at_1,
        "mode_a_pass": mode_a_pass,
        "mode_b_pass": mode_b_pass,
        "z3_verified_rate": z3_verified_rate,
        "mean_probes_solved": mean_probes_solved,
        "ast_conciseness_ratio": ast_conciseness_ratio,
        "valid_format_rate": valid_format_rate,
        "total_assistant_turns": total_assistant_turns,
        "valid_tool_call_turns": valid_tool_call_turns,
        "turn_valid_tool_call_rate": turn_valid_tool_call_rate,
        "mean_reward": mean_reward,
    }


def summarize_trajectories(trajectories: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Compute aggregate evaluation metrics and per-tier breakdown."""
    summary = _compute_group_metrics(trajectories)
    by_tier_groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for traj in trajectories:
        by_tier_groups[str(traj.get("tier", "unknown"))].append(traj)

    summary["by_tier"] = {
        tier: _compute_group_metrics(group)
        for tier, group in sorted(by_tier_groups.items())
    }
    return summary


def _stratify_tasks(tasks: Sequence[TaskSpec]) -> list[TaskSpec]:
    """Group tasks by (tier, mode) in sorted order and interleave round-robin."""
    grouped: dict[tuple[str, str], list[TaskSpec]] = defaultdict(list)
    for task in tasks:
        grouped[(task.tier, task.mode)].append(task)

    keys = sorted(grouped.keys())
    ordered: list[TaskSpec] = []
    max_len = max((len(grouped[key]) for key in keys), default=0)
    for idx in range(max_len):
        for key in keys:
            bucket = grouped[key]
            if idx < len(bucket):
                ordered.append(bucket[idx])
    return ordered


def evaluate_dataset(
    tasks: list[TaskSpec] | Sequence[TaskSpec],
    agent_type: str = "oracle",
    probe_budget_override: int | None = None,
    use_z3: bool = False,
    limit: int | None = None,
    model: str = "Qwen/Qwen3-4B",
    base_url: str = "http://localhost:8000/v1",
    api_key: str | None = None,
    seed: int = 0,
    stratified: bool = False,
    max_turns_override: int | None = None,
    max_tokens: int = 1024,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Run multi-turn evaluation across `tasks` and return (trajectories, summary)."""
    ordered = _stratify_tasks(tasks) if stratified else list(tasks)
    selected = ordered[:limit] if limit is not None else ordered
    env = BytecodeArchEnv()
    trajectories: list[dict[str, Any]] = []

    for idx, task in enumerate(selected):
        agent = _make_agent(
            agent_type=agent_type,
            model=model,
            base_url=base_url,
            api_key=api_key,
            max_tokens=max_tokens,
            seed=seed + idx,
        )
        obs, info = env.reset(
            task=task,
            probe_budget_override=probe_budget_override,
            max_turns_override=max_turns_override,
            use_z3=use_z3,
        )
        if max_turns_override is not None:
            agent.reset(task, env.probe_budget, max_turns=max_turns_override)
        else:
            agent.reset(task, env.probe_budget)

        terminated = False
        truncated = False
        while not (terminated or truncated):
            action = agent.act(obs, info)
            obs, _reward, terminated, truncated, info = env.step(action)

        traj = env.get_trajectory()
        res = env.last_verify_result
        traj["clean_ast_nodes"] = task.clean_ast_nodes
        traj["cand_ast_nodes"] = res.ast_nodes if res is not None else None
        traj["live_pcs"] = sorted(task.program.live_pcs)
        traj["dead_pcs"] = sorted(task.program.dead_pcs)
        trajectories.append(traj)

    summary = summarize_trajectories(trajectories)
    return trajectories, summary


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for running an evaluation agent on a JSONL task dataset."""
    parser = argparse.ArgumentParser(
        description="Evaluate an agent over a JSONL TaskSpec dataset."
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        required=True,
        help="Path to input JSONL dataset file.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional output path for JSONL episode trajectories.",
    )
    parser.add_argument(
        "--summary-output",
        type=Path,
        default=None,
        help="Optional output path for JSON summary metrics.",
    )
    parser.add_argument(
        "--agent",
        choices=("oracle", "random", "openai"),
        default="oracle",
        help="Agent type to evaluate (default: oracle).",
    )
    parser.add_argument(
        "--probe-budget",
        type=int,
        default=None,
        help="Optional probe budget override applied to every episode.",
    )
    parser.add_argument(
        "--use-z3",
        action="store_true",
        help="Enable Z3 equivalence verification for spec_recovery tasks.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Evaluate only the first N tasks in the dataset.",
    )
    parser.add_argument(
        "--stratified",
        action="store_true",
        help="Interleave tasks round-robin across (tier, mode) strata before applying --limit.",
    )
    parser.add_argument(
        "--max-turns",
        type=int,
        default=None,
        help="Optional max_turns override applied to every episode.",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=1024,
        help="Maximum completion tokens per turn for --agent openai (default: 1024).",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="Qwen/Qwen3-4B",
        help="Model name for --agent openai (default: Qwen/Qwen3-4B).",
    )
    parser.add_argument(
        "--base-url",
        type=str,
        default="http://localhost:8000/v1",
        help="Base URL for OpenAI-compatible endpoint (default: http://localhost:8000/v1).",
    )
    parser.add_argument(
        "--api-key",
        type=str,
        default=None,
        help="API key for --agent openai (falls back to OPENAI_API_KEY or 'EMPTY').",
    )
    args = parser.parse_args(argv)

    tasks = load_tasks_jsonl(args.dataset)
    trajectories, summary = evaluate_dataset(
        tasks=tasks,
        agent_type=args.agent,
        probe_budget_override=args.probe_budget,
        use_z3=args.use_z3,
        limit=args.limit,
        model=args.model,
        base_url=args.base_url,
        api_key=args.api_key,
        stratified=args.stratified,
        max_turns_override=args.max_turns,
        max_tokens=args.max_tokens,
    )

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("w", encoding="utf-8") as fh:
            for traj in trajectories:
                fh.write(json.dumps(traj, separators=(",", ":")) + "\n")

    if args.summary_output is not None:
        args.summary_output.parent.mkdir(parents=True, exist_ok=True)
        args.summary_output.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
