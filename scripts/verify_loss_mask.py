#!/usr/bin/env python3
"""Pre-training rollout & observation loss-mask verification gate for `verl`.

Exercises real multi-turn rollouts (Mode A `spec_recovery` and Mode B `trigger_synthesis`)
and single-turn static-only enforcement (`probe_budget_override=0, max_turns_override=1`)
through `BytecodeArchVerlInteraction` and `build_observation_loss_mask`.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable
import json
import re
import sys
from typing import Any
import zlib

from bytecode_arch.env.verl_adapter import (
    BytecodeArchVerlInteraction,
    build_observation_loss_mask,
    task_to_verl_record,
)
from bytecode_arch.gen.ast_nodes import to_python_source
from bytecode_arch.gen.curriculum import TaskSpec, generate_task

_TOKEN_RE = re.compile(r"<[^>]+>|[A-Za-z_][A-Za-z0-9_]*|[0-9]+|[^\s\w]|\s+")
_TOOL_RESP_RE = re.compile(r"^<tool_response>(.*)</tool_response>$", re.DOTALL)


def _regex_tokenize(text: str) -> list[int]:
    """Deterministic word/tag/punctuation tokenizer used when HF transformers is not requested."""
    return [zlib.crc32(tok.encode("utf-8")) for tok in _TOKEN_RE.findall(text)]


def _build_tokenizer(hf_name: str | None) -> tuple[Callable[[str], list[int]], str]:
    """Build a tokenize_fn from `--tokenizer` or fall back to deterministic regex tokenization."""
    if not hf_name:
        return _regex_tokenize, "regex"

    try:
        from transformers import AutoTokenizer  # type: ignore[import-not-found]
    except ImportError:
        print(
            f"[verify_loss_mask] Warning: 'transformers' not installed; "
            f"falling back to regex tokenizer instead of {hf_name!r}.",
            file=sys.stderr,
        )
        return _regex_tokenize, "regex_fallback"

    hf_tok = AutoTokenizer.from_pretrained(hf_name, trust_remote_code=False)

    def _hf_tokenize(text: str) -> list[int]:
        return [int(tid) for tid in hf_tok.encode(text, add_special_tokens=False)]

    return _hf_tokenize, f"hf:{hf_name}"


def _make_tool_call(think: str, tool: str, args: dict[str, Any]) -> str:
    payload = json.dumps({"tool": tool, "args": args}, separators=(",", ":"))
    return f"<think>\n{think}\n</think>\n<tool_call>{payload}</tool_call>"


def _parse_tool_response(obs: str) -> dict[str, Any]:
    match = _TOOL_RESP_RE.match(obs.strip())
    assert match is not None, f"Expected <tool_response> wrapper, got: {obs!r}"
    return dict(json.loads(match.group(1)))


def _assert_verl_record_schema(rec: dict[str, Any]) -> None:
    assert "prompt" in rec, "verl record missing 'prompt'"
    prompt = rec["prompt"]
    assert isinstance(prompt, list) and len(prompt) == 2, (
        f"Expected [system, user] prompt messages, got len={len(prompt) if isinstance(prompt, list) else type(prompt)}"
    )
    assert prompt[0].get("role") == "system" and prompt[0].get("content")
    assert prompt[1].get("role") == "user" and prompt[1].get("content")
    assert "extra_info" in rec and isinstance(rec["extra_info"], dict), "verl record missing 'extra_info'"
    assert "task" in rec["extra_info"], "verl record extra_info missing 'task'"
    assert "interaction_kwargs" in rec["extra_info"], "verl record extra_info missing 'interaction_kwargs'"


def _verify_multiturn_task(
    interaction: BytecodeArchVerlInteraction,
    task: TaskSpec,
    tokenize_fn: Callable[[str], list[int]],
) -> dict[str, Any]:
    """Run a real run_vm -> <tool_response> -> submit_solution rollout and check loss masks."""
    rec = task_to_verl_record(task, probe_budget_override=None, max_turns_override=None, use_z3=False)
    _assert_verl_record_schema(rec)

    iid = f"verify-{task.mode}-{task.episode_id}"
    obs0 = interaction.start_interaction(
        iid,
        rec["extra_info"]["task"],
        probe_budget_override=None,
        max_turns_override=None,
        use_z3=False,
    )
    assert isinstance(obs0, str) and f"mode={task.mode}" in obs0

    messages: list[dict[str, str]] = [
        {"role": str(m["role"]), "content": str(m["content"])} for m in rec["prompt"]
    ]

    # Turn 1: dynamic VM probe
    probe_inputs = [0] * task.arity
    act1 = _make_tool_call("Probe VM on zero inputs.", "run_vm", {"inputs": probe_inputs})
    messages.append({"role": "assistant", "content": act1})

    term1, resp1, reward1, _ = interaction.generate_response(iid, messages)
    assert term1 is False, f"Expected episode to continue after run_vm, got should_terminate={term1}"
    assert reward1 == 0.0, f"Expected intermediate reward 0.0, got {reward1}"
    assert "<tool_response>" in resp1, f"Expected <tool_response> in turn-1 response, got {resp1!r}"
    p1 = _parse_tool_response(resp1)
    assert "error" not in p1, f"Unexpected run_vm error: {p1}"
    assert p1.get("probes_left") == task.probe_budget - 1
    messages.append({"role": "user", "content": resp1})

    # Turn 2: oracle solution submission
    if task.mode == "spec_recovery":
        sub_args: dict[str, Any] = {"code": to_python_source(task.clean_program)}
    else:
        assert task.witness is not None, "Mode B task missing witness"
        sub_args = {"inputs": list(task.witness)}

    act2 = _make_tool_call("Submit verified solution.", "submit_solution", sub_args)
    messages.append({"role": "assistant", "content": act2})

    term2, resp2, reward2, _ = interaction.generate_response(iid, messages)
    assert term2 is True, "Expected episode termination on submit_solution"
    assert reward2 >= 1.0, f"Expected verified reward >= 1.0, got {reward2}"
    assert "<tool_response>" in resp2
    p2 = _parse_tool_response(resp2)
    assert p2.get("verified") is True, f"Expected verified=True, got {p2}"
    messages.append({"role": "user", "content": resp2})

    traj = interaction.finalize_interaction(iid)
    assert traj["verified"] is True
    assert traj["probes_used"] == 1

    # Tokenize and verify assistant-only observation loss masking
    input_ids, loss_mask = build_observation_loss_mask(messages, tokenize_fn)
    assert len(input_ids) == len(loss_mask), "input_ids and loss_mask length mismatch"
    assert len(input_ids) > 0, "Expected non-empty tokenized trajectory"

    offset = 0
    assistant_tokens = 0
    non_assistant_tokens = 0
    tool_response_turns = 0
    tool_response_tokens = 0

    for msg in messages:
        role = msg["role"]
        content = msg["content"]
        n_tok = len(tokenize_fn(content))
        assert n_tok > 0, f"Message with role={role!r} produced 0 tokens"
        seg_mask = loss_mask[offset : offset + n_tok]
        assert len(seg_mask) == n_tok

        if role == "assistant":
            assert all(m == 1 for m in seg_mask), f"Assistant turn contains loss_mask != 1: {seg_mask}"
            assistant_tokens += n_tok
        else:
            assert all(m == 0 for m in seg_mask), f"Non-assistant turn ({role}) contains loss_mask != 0"
            non_assistant_tokens += n_tok
            if "<tool_response>" in content:
                tool_response_turns += 1
                tool_response_tokens += n_tok
        offset += n_tok

    assert offset == len(input_ids), "Segment token sum did not equal total input_ids length"
    assert assistant_tokens > 0, "Expected assistant_tokens > 0"
    assert non_assistant_tokens > 0, "Expected non_assistant_tokens > 0"
    assert tool_response_turns >= 2 and tool_response_tokens > 0, (
        "Expected <tool_response> turns with loss_mask == 0"
    )

    return {
        "task_id": task.task_id,
        "mode": task.mode,
        "total_tokens": len(input_ids),
        "assistant_tokens": assistant_tokens,
        "non_assistant_tokens": non_assistant_tokens,
        "tool_response_turns": tool_response_turns,
        "tool_response_tokens": tool_response_tokens,
        "reward": float(reward2),
    }


def _verify_static_rejection(
    interaction: BytecodeArchVerlInteraction,
    task: TaskSpec,
) -> dict[str, Any]:
    """Verify static-only mode (B=0, max_turns=1) rejects run_vm and terminates on Turn 1."""
    rec = task_to_verl_record(task, probe_budget_override=0, max_turns_override=1, use_z3=False)
    _assert_verl_record_schema(rec)

    iid = f"verify-static-{task.episode_id}"
    obs0 = interaction.start_interaction(
        iid,
        rec["extra_info"]["task"],
        probe_budget_override=0,
        max_turns_override=1,
        use_z3=False,
    )
    assert "probe_budget=0" in obs0 and "max_turns=1" in obs0, (
        f"Expected probe_budget=0 and max_turns=1 in initial obs, got: {obs0!r}"
    )

    messages: list[dict[str, str]] = [
        {"role": str(m["role"]), "content": str(m["content"])} for m in rec["prompt"]
    ]
    act1 = _make_tool_call("Attempt forbidden VM probe.", "run_vm", {"inputs": [0] * task.arity})
    messages.append({"role": "assistant", "content": act1})

    should_terminate, resp, reward, _ = interaction.generate_response(iid, messages)
    assert should_terminate is True, "Expected Turn-1 termination in static-only mode (max_turns=1)"
    payload = _parse_tool_response(resp)
    assert "error" in payload, f"Expected run_vm rejection error in static-only mode, got: {payload}"
    assert payload.get("probes_left") == 0

    traj = interaction.finalize_interaction(iid)
    assert traj["probes_used"] == 0
    assert traj["max_turns"] == 1
    assert traj["truncated"] is True

    return {
        "task_id": task.task_id,
        "run_vm_rejected": True,
        "should_terminate_turn1": should_terminate,
        "reward": float(reward),
        "error": payload["error"],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Verify verl multi-turn rollout & assistant-only observation loss masking."
    )
    parser.add_argument(
        "--tokenizer",
        type=str,
        default=None,
        help="Optional HuggingFace tokenizer name/path; defaults to deterministic regex tokenizer.",
    )
    args = parser.parse_args(argv)

    tokenize_fn, tokenizer_kind = _build_tokenizer(args.tokenizer)
    interaction = BytecodeArchVerlInteraction()

    task_a = generate_task("verify_gate", "easy", 0, mode="spec_recovery")
    task_b = generate_task("verify_gate", "easy", 1, mode="trigger_synthesis")

    res_a = _verify_multiturn_task(interaction, task_a, tokenize_fn)
    res_b = _verify_multiturn_task(interaction, task_b, tokenize_fn)
    res_static = _verify_static_rejection(interaction, task_a)

    summary = {
        "status": "ok",
        "tokenizer": tokenizer_kind,
        "multiturn_rollouts": [res_a, res_b],
        "static_only_check": res_static,
    }
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
