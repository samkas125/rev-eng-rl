"""Standalone Gymnasium-style multi-turn environment for Bytecode Archaeology."""

from __future__ import annotations

from typing import Any

from bytecode_arch.env.protocol import (
    format_initial_observation,
    format_tool_response,
    parse_action,
)
from bytecode_arch.gen.curriculum import TaskSpec, generate_task
from bytecode_arch.verify.verifier import (
    RewardBreakdown,
    VerifyResult,
    compute_reward,
    verify_solution,
)
from bytecode_arch.vm.engine import ArchVM
from bytecode_arch.vm.isa import MASK32, NUM_REGS, disassemble

_VALID_REGS: frozenset[str] = frozenset(f"R{i}" for i in range(NUM_REGS))


def _validate_inputs_list(inputs: Any, arity: int) -> tuple[list[int] | None, str | None]:
    """Validate an inputs list of `arity` uint32 integers (excluding bools)."""
    if not isinstance(inputs, list):
        return None, f"'inputs' must be a list of {arity} uint32 integers, got {type(inputs).__name__}"
    if len(inputs) != arity:
        return None, f"Expected {arity} inputs, got {len(inputs)}"
    validated: list[int] = []
    for idx, val in enumerate(inputs):
        if not isinstance(val, int) or isinstance(val, bool):
            return None, f"inputs[{idx}] must be an integer (not bool), got {type(val).__name__}"
        if val < 0 or val > MASK32:
            return None, f"inputs[{idx}]={val} out of uint32 range [0, {MASK32}]"
        validated.append(val)
    return validated, None


def _is_submit_format_ok(res: VerifyResult) -> bool:
    """Return False if submit_solution failed due to missing/invalid args or Python syntax error."""
    if res.verified:
        return True
    if res.stage_failed in ("args", "input_validation"):
        return False
    if res.stage_failed == "ast_guard" and res.error is not None:
        if res.error.startswith("Syntax error:") or res.error == "Candidate code must be a string":
            return False
    return True


class BytecodeArchEnv:
    """Multi-turn tool-use environment for reverse-engineering ArchVM bytecode."""

    def __init__(self) -> None:
        self.task: TaskSpec | None = None
        self.probe_budget: int = 0
        self.max_turns: int = 0
        self.use_z3: bool = False
        self.partial_credit: bool = False
        self.probes_used: int = 0
        self.disasm_calls: int = 0
        self.turns: int = 0
        self.done: bool = False
        self.terminated: bool = False
        self.truncated: bool = False
        self.tool_calls: list[dict[str, Any]] = []
        self.think_history: list[str] = []
        self.probed_inputs: list[list[int]] = []
        self.watchpoint_pcs: list[int] = []
        self.last_verify_result: VerifyResult | None = None
        self.last_reward_breakdown: RewardBreakdown | None = None
        self._last_format_ok: bool = False

    def reset(
        self,
        task: TaskSpec | None = None,
        split: str = "train",
        tier: str = "easy",
        episode_id: int = 0,
        probe_budget_override: int | None = None,
        max_turns_override: int | None = None,
        use_z3: bool = False,
        partial_credit: bool = False,
    ) -> tuple[str, dict[str, Any]]:
        """Reset environment to a task (or generate one) and return (initial_obs, info)."""
        if task is None:
            task = generate_task(split, tier, episode_id)

        budget = task.probe_budget if probe_budget_override is None else int(probe_budget_override)
        if budget < 0:
            raise ValueError(f"probe_budget must be non-negative, got {budget}")

        max_turns = task.max_turns if max_turns_override is None else int(max_turns_override)
        if max_turns < 1:
            raise ValueError(f"max_turns must be >= 1, got {max_turns}")

        self.task = task
        self.probe_budget = budget
        self.max_turns = max_turns
        self.use_z3 = bool(use_z3)
        self.partial_credit = bool(partial_credit)
        self.probes_used = 0
        self.disasm_calls = 0
        self.turns = 0
        self.done = False
        self.terminated = False
        self.truncated = False
        self.tool_calls = []
        self.think_history = []
        self.probed_inputs = []
        self.watchpoint_pcs = []
        self.last_verify_result = None
        self.last_reward_breakdown = None
        self._last_format_ok = False

        obs = format_initial_observation(task, probe_budget=budget, max_turns=max_turns)
        info: dict[str, Any] = {
            "task_id": task.task_id,
            "mode": task.mode,
            "arity": task.arity,
            "tier": task.tier,
            "passes": list(task.passes),
            "probe_budget": budget,
            "max_turns": max_turns,
            "max_disasm": task.max_disasm,
        }
        return obs, info

    def _base_info(self) -> dict[str, Any]:
        assert self.task is not None
        return {
            "task_id": self.task.task_id,
            "mode": self.task.mode,
            "tier": self.task.tier,
            "turn": self.turns,
            "max_turns": self.max_turns,
            "probes_used": self.probes_used,
            "probes_left": max(0, self.probe_budget - self.probes_used),
            "disasm_calls": self.disasm_calls,
            "disasm_left": max(0, self.task.max_disasm - self.disasm_calls),
        }

    def get_trajectory(self) -> dict[str, Any]:
        """Build a JSON-serializable summary of the current or finished episode."""
        if self.task is None:
            raise RuntimeError("Environment has not been reset")
        res = self.last_verify_result
        rb = self.last_reward_breakdown
        return {
            "task_id": self.task.task_id,
            "split": self.task.split,
            "tier": self.task.tier,
            "episode_id": self.task.episode_id,
            "mode": self.task.mode,
            "arity": self.task.arity,
            "passes": list(self.task.passes),
            "turns": self.turns,
            "max_turns": self.max_turns,
            "probes_used": self.probes_used,
            "probe_budget": self.probe_budget,
            "disasm_calls": self.disasm_calls,
            "max_disasm": self.task.max_disasm,
            "terminated": self.terminated,
            "truncated": self.truncated,
            "verified": res.verified if res is not None else False,
            "format_ok": self._last_format_ok,
            "pass_frac": res.pass_frac if res is not None else 0.0,
            "stage_failed": res.stage_failed if res is not None else None,
            "verify_error": res.error if res is not None else None,
            "z3_status": res.z3_status if res is not None else None,
            "r_correct": rb.r_correct if rb is not None else 0.0,
            "r_format": rb.r_format if rb is not None else 0.0,
            "r_eff": rb.r_eff if rb is not None else 0.0,
            "r_total": rb.r_total if rb is not None else 0.0,
            "reward_breakdown": (
                {
                    "r_correct": rb.r_correct,
                    "r_format": rb.r_format,
                    "r_eff": rb.r_eff,
                    "r_total": rb.r_total,
                }
                if rb is not None
                else None
            ),
            "tool_calls": list(self.tool_calls),
            "think_history": list(self.think_history),
            "probed_inputs": [list(inp) for inp in self.probed_inputs],
            "watchpoint_pcs": list(self.watchpoint_pcs),
        }

    def _finalize_truncated(self, info: dict[str, Any]) -> tuple[float, dict[str, Any]]:
        assert self.task is not None
        rb = compute_reward(
            verified=False,
            format_ok=False,
            probes_used=self.probes_used,
            probe_budget=self.probe_budget,
            pass_frac=0.0,
            partial_credit=self.partial_credit,
        )
        self.done = True
        self.terminated = False
        self.truncated = True
        self._last_format_ok = False
        self.last_reward_breakdown = rb
        info["reward_breakdown"] = {
            "r_correct": rb.r_correct,
            "r_format": rb.r_format,
            "r_eff": rb.r_eff,
            "r_total": rb.r_total,
        }
        info["trajectory"] = self.get_trajectory()
        return rb.r_total, info

    def _handle_inspect_disasm(self, args: dict[str, Any]) -> dict[str, Any]:
        assert self.task is not None
        disasm_left = self.task.max_disasm - self.disasm_calls
        if disasm_left <= 0:
            return {
                "error": f"Disassembly call budget exhausted (max_disasm={self.task.max_disasm})",
                "disasm_left": 0,
            }

        start_pc = args.get("start_pc")
        end_pc = args.get("end_pc")
        if not isinstance(start_pc, int) or isinstance(start_pc, bool):
            return {"error": "'start_pc' must be an integer", "disasm_left": disasm_left}
        if not isinstance(end_pc, int) or isinstance(end_pc, bool):
            return {"error": "'end_pc' must be an integer", "disasm_left": disasm_left}

        n_insns = len(self.task.program.instructions)
        if start_pc < 0 or start_pc >= n_insns:
            return {
                "error": f"'start_pc'={start_pc} out of range [0, {n_insns - 1}]",
                "disasm_left": disasm_left,
            }
        if end_pc <= start_pc:
            return {
                "error": f"'end_pc'={end_pc} must be greater than 'start_pc'={start_pc}",
                "disasm_left": disasm_left,
            }

        actual_end = min(end_pc, n_insns)
        self.disasm_calls += 1
        return {
            "start_pc": start_pc,
            "end_pc": actual_end,
            "disasm": disassemble(self.task.program, start_pc, actual_end),
            "disasm_left": self.task.max_disasm - self.disasm_calls,
        }

    def _handle_run_vm(self, args: dict[str, Any]) -> dict[str, Any]:
        assert self.task is not None
        if self.probes_used >= self.probe_budget:
            return {
                "error": "Dynamic probing disabled or budget exhausted (probes_left=0)",
                "probes_left": 0,
            }

        validated, err = _validate_inputs_list(args.get("inputs"), self.task.arity)
        if err is not None or validated is None:
            return {
                "error": err or "Invalid inputs",
                "probes_left": self.probe_budget - self.probes_used,
            }

        self.probes_used += 1
        self.probed_inputs.append(list(validated))
        res = ArchVM.run(self.task.program, validated, max_steps=self.task.max_steps)
        return {
            "halted": res.halted,
            "exit_code": res.exit_code,
            "return_val": res.return_val,
            "steps": res.steps,
            "final_pc": res.final_pc,
            "unique_pcs": res.unique_pcs,
            "last_branch_pc": res.last_branch_pc,
            "probes_left": self.probe_budget - self.probes_used,
        }

    def _handle_set_watchpoint(self, args: dict[str, Any]) -> dict[str, Any]:
        assert self.task is not None
        if self.probes_used >= self.probe_budget:
            return {
                "error": "Dynamic probing disabled or budget exhausted (probes_left=0)",
                "probes_left": 0,
            }

        probes_left = self.probe_budget - self.probes_used
        pc = args.get("pc")
        n_insns = len(self.task.program.instructions)
        if not isinstance(pc, int) or isinstance(pc, bool):
            return {"error": "'pc' must be an integer", "probes_left": probes_left}
        if pc < 0 or pc >= n_insns:
            return {
                "error": f"'pc'={pc} out of range [0, {n_insns - 1}]",
                "probes_left": probes_left,
            }

        validated, err = _validate_inputs_list(args.get("inputs"), self.task.arity)
        if err is not None or validated is None:
            return {"error": err or "Invalid inputs", "probes_left": probes_left}

        regs = args.get("regs")
        if not isinstance(regs, list) or not regs:
            return {
                "error": "'regs' must be a non-empty list of register names (R0..R7)",
                "probes_left": probes_left,
            }
        for reg in regs:
            if not isinstance(reg, str) or reg not in _VALID_REGS:
                return {
                    "error": f"Invalid register {reg!r}; expected one of R0..R7",
                    "probes_left": probes_left,
                }

        self.probes_used += 1
        self.probed_inputs.append(list(validated))
        self.watchpoint_pcs.append(pc)
        res = ArchVM.run_watchpoint(
            self.task.program,
            validated,
            watch_pc=pc,
            regs=regs,
            max_hits=8,
            max_steps=self.task.max_steps,
        )
        return {
            "halted": res.halted,
            "exit_code": res.exit_code,
            "return_val": res.return_val,
            "steps": res.steps,
            "hits": res.hits,
            "truncated": res.truncated,
            "probes_left": self.probe_budget - self.probes_used,
        }

    def step(self, action_str: str) -> tuple[str, float, bool, bool, dict[str, Any]]:
        """Execute one assistant turn and return (obs, reward, terminated, truncated, info)."""
        if self.task is None:
            raise RuntimeError("Environment must be reset() before calling step()")
        if self.done:
            raise RuntimeError("Episode is already complete; call reset() before step()")

        self.turns += 1
        parsed = parse_action(action_str)
        self.think_history.append(parsed.think)

        if parsed.error is not None or parsed.tool is None or parsed.args is None:
            err_msg = parsed.error or "Failed to parse action"
            self.tool_calls.append(
                {
                    "turn": self.turns,
                    "tool": parsed.tool,
                    "args": parsed.args,
                    "error": err_msg,
                }
            )
            resp = format_tool_response({"error": err_msg})
            info = self._base_info()
            info["parse_error"] = err_msg
            if self.turns >= self.max_turns:
                reward, info = self._finalize_truncated(info)
                return resp, reward, False, True, info
            return resp, 0.0, False, False, info

        tool = parsed.tool
        args = parsed.args

        if tool == "submit_solution":
            res = verify_solution(
                self.task,
                args,
                use_z3=self.use_z3,
                compute_pass_frac=self.partial_credit,
            )
            format_ok = _is_submit_format_ok(res)
            rb = compute_reward(
                verified=res.verified,
                format_ok=format_ok,
                probes_used=self.probes_used,
                probe_budget=self.probe_budget,
                pass_frac=res.pass_frac,
                partial_credit=self.partial_credit,
            )
            self.done = True
            self.terminated = True
            self.truncated = False
            self._last_format_ok = format_ok
            self.last_verify_result = res
            self.last_reward_breakdown = rb
            self.tool_calls.append(
                {
                    "turn": self.turns,
                    "tool": tool,
                    "args": dict(args),
                    "verified": res.verified,
                    "stage_failed": res.stage_failed,
                }
            )
            payload: dict[str, Any] = {
                "verified": res.verified,
                "pass_frac": res.pass_frac,
                "stage_failed": res.stage_failed,
                "error": res.error,
                "z3_status": res.z3_status,
                "reward": rb.r_total,
            }
            resp = format_tool_response(payload)
            info = self._base_info()
            info["verified"] = res.verified
            info["format_ok"] = format_ok
            info["reward_breakdown"] = {
                "r_correct": rb.r_correct,
                "r_format": rb.r_format,
                "r_eff": rb.r_eff,
                "r_total": rb.r_total,
            }
            info["trajectory"] = self.get_trajectory()
            return resp, rb.r_total, True, False, info

        if tool == "inspect_disasm":
            payload = self._handle_inspect_disasm(args)
        elif tool == "run_vm":
            payload = self._handle_run_vm(args)
        elif tool == "set_watchpoint":
            payload = self._handle_set_watchpoint(args)
        else:
            payload = {"error": f"Unknown tool: {tool!r}"}

        self.tool_calls.append(
            {
                "turn": self.turns,
                "tool": tool,
                "args": dict(args),
                "error": payload.get("error"),
            }
        )
        resp = format_tool_response(payload)
        info = self._base_info()

        if self.turns >= self.max_turns:
            reward, info = self._finalize_truncated(info)
            return resp, reward, False, True, info

        return resp, 0.0, False, False, info
