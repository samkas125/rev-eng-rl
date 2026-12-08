"""Tests for Milestone 5: Multi-Turn Environment, Protocol, and RL Adapters."""

from __future__ import annotations

import json
import re
from typing import Any

import pytest

from bytecode_arch.env import (
    SYSTEM_PROMPT,
    BytecodeArchEnv,
    BytecodeArchVerifiersEnv,
    BytecodeArchVerlInteraction,
    build_observation_loss_mask,
    correctness_reward,
    efficiency_reward,
    format_initial_observation,
    format_reward,
    format_tool_response,
    load_environment,
    parse_action,
    task_to_verl_record,
    total_reward,
)
from bytecode_arch.gen.ast_nodes import to_python_source
from bytecode_arch.gen.curriculum import TIER_CONFIGS, generate_task
from bytecode_arch.vm.isa import MASK32

_TOOL_RESP_RE = re.compile(r"^<tool_response>(.*)</tool_response>$", re.DOTALL)


def _parse_tool_resp(obs: str) -> dict[str, Any]:
    match = _TOOL_RESP_RE.match(obs.strip())
    assert match is not None, f"Expected <tool_response> wrapper, got: {obs!r}"
    return json.loads(match.group(1))


def _make_action(think: str, tool: str, args: dict[str, Any]) -> str:
    return (
        f"<think>\n{think}\n</think>\n"
        f"<tool_call>{json.dumps({'tool': tool, 'args': args})}</tool_call>"
    )


def _find_long_task() -> Any:
    """Find a deterministic task whose program has > 48 instructions."""
    for tier in ("ood_combo", "ood_depth", "hard"):
        for ep in range(25):
            task = generate_task("test_env_long", tier, ep, mode="spec_recovery")
            if len(task.program.instructions) > 48:
                return task
    raise AssertionError("Failed to find a task with > 48 instructions")


def test_protocol_parse_and_format() -> None:
    """Protocol parses valid actions, rejects malformed ones, and formats observations."""
    assert "ArchVM" in SYSTEM_PROMPT
    for opcode in (
        "MOV",
        "LOADI",
        "LOAD",
        "STORE",
        "ADD",
        "SUB",
        "MUL",
        "MOD",
        "XOR",
        "AND",
        "OR",
        "SHL",
        "SHR",
        "JMP",
        "JZ",
        "JNZ",
        "JLT",
        "HALT",
    ):
        assert opcode in SYSTEM_PROMPT

    ok = parse_action(
        '<think>Inspecting slice</think>\n<tool_call>{"tool": "run_vm", "args": {"inputs": [1, 2]}}</tool_call>'
    )
    assert ok.error is None
    assert ok.think == "Inspecting slice"
    assert ok.tool == "run_vm"
    assert ok.args == {"inputs": [1, 2]}

    # Omitted args defaults to {}
    no_args = parse_action('<tool_call>{"tool": "ping"}</tool_call>')
    assert no_args.error is None
    assert no_args.args == {}

    # Mentioning <tool_call> inside <think> does not cause duplicate-tag failure
    think_example = parse_action(
        '<think>I will emit <tool_call>{"tool": "x"}</tool_call> next.</think>'
        '<tool_call>{"tool": "run_vm", "args": {"inputs": [0]}}</tool_call>'
    )
    assert think_example.error is None
    assert think_example.tool == "run_vm"

    # Malformed cases
    assert parse_action("no tags at all").error is not None
    assert parse_action("<tool_call>{bad json</tool_call>").error is not None
    assert parse_action('<tool_call>["not_a_dict"]</tool_call>').error is not None
    assert parse_action('<tool_call>{"args": {}}</tool_call>').error is not None
    assert parse_action('<tool_call>{"tool": "run_vm", "args": [1]}</tool_call>').error is not None
    assert (
        parse_action(
            '<tool_call>{"tool": "a"}</tool_call><tool_call>{"tool": "b"}</tool_call>'
        ).error
        is not None
    )

    # Initial observation truncation threshold (>48 vs <=48)
    long_task = _find_long_task()
    n_long = len(long_task.program.instructions)
    long_obs = format_initial_observation(long_task)
    assert f"[DISASM 0..40 of {n_long}]" in long_obs
    assert f"40..{n_long}" in long_obs

    resp = format_tool_response({"ok": True})
    assert resp == '<tool_response>{"ok":true}</tool_response>'


def test_system_prompt_one_shot_example_parses_cleanly() -> None:
    """SYSTEM_PROMPT stays concise and its embedded 1-shot example turns parse via parse_action."""
    assert len(SYSTEM_PROMPT) < 3500
    assert (
        "Do NOT wrap <tool_call> in markdown code fences (` ``` `). "
        "Emit raw <think>...</think> and <tool_call>...</tool_call> tags only."
    ) in SYSTEM_PROMPT

    _, example_section = SYSTEM_PROMPT.split("Example", 1)
    turns = re.findall(
        r"<think>.*?</think>\s*<tool_call>.*?</tool_call>",
        example_section,
        flags=re.DOTALL,
    )
    assert len(turns) == 2

    parsed_probe = parse_action(turns[0])
    assert parsed_probe.error is None
    assert parsed_probe.think
    assert parsed_probe.tool == "run_vm"
    assert parsed_probe.args == {"inputs": [0, 1]}

    parsed_submit = parse_action(turns[1])
    assert parsed_submit.error is None
    assert parsed_submit.think
    assert parsed_submit.tool == "submit_solution"
    assert parsed_submit.args == {
        "code": "def solve(x0, x1):\n    return (x0 + x1) & 0xFFFFFFFF"
    }


@pytest.mark.parametrize("tier", ["easy", "medium", "hard", "ood_depth", "ood_combo"])
@pytest.mark.parametrize("mode", ["spec_recovery", "trigger_synthesis"])
def test_oracle_rollout_all_tools_modes_and_tiers(tier: str, mode: str) -> None:
    """Oracle agent exercises inspect_disasm, run_vm, set_watchpoint, and submit_solution."""
    task = generate_task("test_oracle", tier, 0, mode=mode)
    env = BytecodeArchEnv()
    obs, info = env.reset(task=task, use_z3=(mode == "spec_recovery"))

    assert f"mode={mode}" in obs
    assert info["task_id"] == task.task_id
    assert info["probe_budget"] == TIER_CONFIGS[tier].probe_budget

    n_insns = len(task.program.instructions)
    start_pc = 40 if n_insns > 48 else 0
    end_pc = n_insns

    # Turn 1: inspect_disasm (0 dynamic probes)
    obs1, r1, term1, trunc1, info1 = env.step(
        _make_action(
            "Inspect disassembly slice.",
            "inspect_disasm",
            {"start_pc": start_pc, "end_pc": end_pc},
        )
    )
    assert (r1, term1, trunc1) == (0.0, False, False)
    p1 = _parse_tool_resp(obs1)
    assert p1["start_pc"] == start_pc
    assert p1["end_pc"] == end_pc
    assert p1["disasm_left"] == task.max_disasm - 1
    assert info1["probes_used"] == 0

    # Turn 2: run_vm (1 dynamic probe)
    probe_in = [i + 1 for i in range(task.arity)]
    obs2, r2, term2, trunc2, info2 = env.step(
        _make_action("Run concrete probe.", "run_vm", {"inputs": probe_in})
    )
    assert (r2, term2, trunc2) == (0.0, False, False)
    p2 = _parse_tool_resp(obs2)
    assert p2["halted"] is True
    assert p2["probes_left"] == task.probe_budget - 1
    assert info2["probes_used"] == 1

    # Turn 3: set_watchpoint at PC 0 (1 dynamic probe)
    watch_regs = [f"R{i}" for i in range(task.arity)]
    obs3, r3, term3, trunc3, info3 = env.step(
        _make_action(
            "Verify initial registers at PC 0 via watchpoint.",
            "set_watchpoint",
            {"pc": 0, "inputs": probe_in, "regs": watch_regs},
        )
    )
    assert (r3, term3, trunc3) == (0.0, False, False)
    p3 = _parse_tool_resp(obs3)
    assert p3["halted"] is True
    assert p3["probes_left"] == task.probe_budget - 2
    assert len(p3["hits"]) >= 1
    assert p3["hits"][0]["step"] == 0
    for idx in range(task.arity):
        assert p3["hits"][0]["regs"][f"R{idx}"] == probe_in[idx]
    assert info3["probes_used"] == 2

    # Turn 4: submit_solution
    if mode == "spec_recovery":
        sub_args: dict[str, Any] = {"code": to_python_source(task.clean_program)}
    else:
        assert task.witness is not None
        sub_args = {"inputs": list(task.witness)}

    obs4, r4, term4, trunc4, info4 = env.step(
        _make_action("Submit verified solution.", "submit_solution", sub_args)
    )
    assert term4 is True
    assert trunc4 is False
    p4 = _parse_tool_resp(obs4)
    assert p4["verified"] is True
    assert r4 > 1.0
    assert info4["verified"] is True
    assert info4["trajectory"]["probes_used"] == 2
    assert info4["trajectory"]["disasm_calls"] == 1
    assert info4["trajectory"]["watchpoint_pcs"] == [0]


def test_long_program_inspect_disasm_oracle() -> None:
    """Tasks with > 48 instructions truncate Turn-0 disasm and allow inspecting the tail."""
    task = _find_long_task()
    env = BytecodeArchEnv()
    obs, _ = env.reset(task=task)
    n_insns = len(task.program.instructions)
    assert f"[DISASM 0..40 of {n_insns}]" in obs

    obs1, r1, term1, trunc1, _ = env.step(
        _make_action(
            "Inspect remaining instructions.",
            "inspect_disasm",
            {"start_pc": 40, "end_pc": n_insns + 20},
        )
    )
    assert (r1, term1, trunc1) == (0.0, False, False)
    p1 = _parse_tool_resp(obs1)
    assert p1["start_pc"] == 40
    assert p1["end_pc"] == n_insns
    assert f"{n_insns - 1:02d}:" in p1["disasm"]

    obs2, r2, term2, trunc2, info2 = env.step(
        _make_action(
            "Submit solution.",
            "submit_solution",
            {"code": to_python_source(task.clean_program)},
        )
    )
    assert term2 is True and trunc2 is False
    assert _parse_tool_resp(obs2)["verified"] is True
    assert r2 == pytest.approx(1.2)
    assert info2["trajectory"]["probes_used"] == 0


def test_static_only_probe_budget_zero() -> None:
    """probe_budget=0 rejects run_vm and set_watchpoint while allowing disasm and submit."""
    task = generate_task("test_static", "easy", 1, mode="spec_recovery")
    env = BytecodeArchEnv()
    obs, info = env.reset(task=task, probe_budget_override=0)
    assert "probe_budget=0" in obs
    assert info["probe_budget"] == 0

    # run_vm rejected cleanly without consuming probes
    obs1, r1, term1, trunc1, info1 = env.step(
        _make_action("Try probe.", "run_vm", {"inputs": [0] * task.arity})
    )
    assert (r1, term1, trunc1) == (0.0, False, False)
    p1 = _parse_tool_resp(obs1)
    assert "error" in p1
    assert p1["probes_left"] == 0
    assert info1["probes_used"] == 0

    # set_watchpoint rejected cleanly without consuming probes
    obs2, r2, term2, trunc2, info2 = env.step(
        _make_action(
            "Try watchpoint.",
            "set_watchpoint",
            {"pc": 0, "inputs": [0] * task.arity, "regs": ["R0"]},
        )
    )
    assert (r2, term2, trunc2) == (0.0, False, False)
    p2 = _parse_tool_resp(obs2)
    assert "error" in p2
    assert p2["probes_left"] == 0
    assert info2["probes_used"] == 0

    # inspect_disasm still works
    obs3, r3, term3, trunc3, _ = env.step(
        _make_action("Inspect disasm.", "inspect_disasm", {"start_pc": 0, "end_pc": 4})
    )
    assert (r3, term3, trunc3) == (0.0, False, False)
    assert "disasm" in _parse_tool_resp(obs3)

    # submit_solution succeeds with r_eff = 0.0
    obs4, r4, term4, trunc4, info4 = env.step(
        _make_action(
            "Submit.",
            "submit_solution",
            {"code": to_python_source(task.clean_program)},
        )
    )
    assert term4 is True and trunc4 is False
    assert _parse_tool_resp(obs4)["verified"] is True
    assert info4["reward_breakdown"]["r_eff"] == 0.0
    assert r4 == pytest.approx(1.0)


def test_probe_and_disasm_budget_exhaustion() -> None:
    """Exhausting probe_budget or max_disasm returns errors without exceeding caps."""
    task = generate_task("test_exhaust", "easy", 2, mode="spec_recovery")
    env = BytecodeArchEnv()
    env.reset(task=task, probe_budget_override=2)

    # Consume 2 probes (1 run_vm + 1 set_watchpoint)
    env.step(_make_action("p1", "run_vm", {"inputs": [1] * task.arity}))
    env.step(
        _make_action("p2", "set_watchpoint", {"pc": 0, "inputs": [2] * task.arity, "regs": ["R0"]})
    )

    # 3rd probe fails with probes_left=0
    obs_over, _, term, trunc, info = env.step(
        _make_action("p3", "run_vm", {"inputs": [3] * task.arity})
    )
    assert not term and not trunc
    p_over = _parse_tool_resp(obs_over)
    assert "error" in p_over
    assert p_over["probes_left"] == 0
    assert info["probes_used"] == 2

    # Exhaust max_disasm (easy has max_disasm=4)
    for i in range(task.max_disasm):
        obs_d, _, _, _, info_d = env.step(
            _make_action(f"d{i}", "inspect_disasm", {"start_pc": 0, "end_pc": 2})
        )
        assert _parse_tool_resp(obs_d)["disasm_left"] == task.max_disasm - 1 - i
        assert info_d["disasm_calls"] == i + 1

    obs_d_over, _, _, _, info_d_over = env.step(
        _make_action("d_over", "inspect_disasm", {"start_pc": 0, "end_pc": 2})
    )
    p_d_over = _parse_tool_resp(obs_d_over)
    assert "error" in p_d_over
    assert p_d_over["disasm_left"] == 0
    assert info_d_over["disasm_calls"] == task.max_disasm


def test_max_turns_truncation_and_malformed_handling() -> None:
    """Hitting max_turns without submit_solution truncates with reward=-0.1."""
    task = generate_task("test_trunc", "easy", 3, mode="spec_recovery")
    env = BytecodeArchEnv()
    env.reset(task=task)

    for turn in range(1, task.max_turns):
        if turn == 1:
            action = "not valid <tool_call> format"
        elif turn == 2:
            action = _make_action("bad tool", "nonexistent_tool", {})
        elif turn == 3:
            action = _make_action("bad inputs", "run_vm", {"inputs": [MASK32 + 1] * task.arity})
        else:
            action = _make_action("idle", "run_vm", {"inputs": [0] * task.arity})
        obs, reward, term, trunc, _ = env.step(action)
        assert reward == 0.0
        assert term is False
        assert trunc is False
        if turn <= 3:
            assert "error" in _parse_tool_resp(obs)

    # Final turn without submit_solution truncates with -0.1
    obs_last, reward_last, term_last, trunc_last, info_last = env.step(
        _make_action("last idle", "inspect_disasm", {"start_pc": 0, "end_pc": 1})
    )
    assert term_last is False
    assert trunc_last is True
    assert reward_last == pytest.approx(-0.1)
    assert info_last["reward_breakdown"]["r_format"] == pytest.approx(-0.1)
    assert info_last["trajectory"]["truncated"] is True
    assert info_last["trajectory"]["terminated"] is False
    assert "disasm" in _parse_tool_resp(obs_last)


def test_turn1_garbage_submission_gets_no_efficiency_bonus() -> None:
    """Turn-1 wrong or malformed submission yields verified=False and r_eff=0.0."""
    task_a = generate_task("test_garbage", "easy", 4, mode="spec_recovery")
    params = ", ".join(f"x{i}" for i in range(task_a.arity))
    env = BytecodeArchEnv()
    env.reset(task=task_a)

    # Valid Python syntax but wrong semantics -> r_correct=0.0, r_format=0.0, r_eff=0.0
    obs, reward, term, trunc, info = env.step(
        _make_action(
            "Guess constant 999999.",
            "submit_solution",
            {"code": f"def solve({params}):\n    return 999999\n"},
        )
    )
    assert term is True and trunc is False
    assert _parse_tool_resp(obs)["verified"] is False
    assert info["reward_breakdown"]["r_eff"] == 0.0
    assert info["reward_breakdown"]["r_format"] == 0.0
    assert reward == 0.0

    # Syntax error in submit_solution -> r_format=-0.1, r_total=-0.1
    env.reset(task=task_a)
    obs_syn, reward_syn, term_syn, trunc_syn, info_syn = env.step(
        _make_action("Broken python.", "submit_solution", {"code": "def solve(:"})
    )
    assert term_syn is True and trunc_syn is False
    assert _parse_tool_resp(obs_syn)["verified"] is False
    assert info_syn["reward_breakdown"]["r_format"] == pytest.approx(-0.1)
    assert reward_syn == pytest.approx(-0.1)

    # Mode B wrong witness on Turn 1 -> r_eff=0.0, reward=0.0
    task_b = generate_task("test_garbage_b", "easy", 5, mode="trigger_synthesis")
    assert task_b.witness is not None
    wrong_w = list(task_b.witness)
    wrong_w[0] ^= 1
    env.reset(task=task_b)
    obs_b, reward_b, term_b, trunc_b, info_b = env.step(
        _make_action("Guess witness.", "submit_solution", {"inputs": wrong_w})
    )
    assert term_b is True and trunc_b is False
    assert _parse_tool_resp(obs_b)["verified"] is False
    assert info_b["reward_breakdown"]["r_eff"] == 0.0
    assert reward_b == 0.0


def test_verifiers_adapter_smoke() -> None:
    """BytecodeArchVerifiersEnv executes a full multi-turn rollout and computes rubric scores."""
    vf_env = load_environment(split="test_vf", tier="easy", use_z3=True)
    assert isinstance(vf_env, BytecodeArchVerifiersEnv)

    task = generate_task("test_vf", "easy", 0, mode="spec_recovery")
    messages = vf_env.get_initial_messages(task)
    assert len(messages) == 2
    assert messages[0]["role"] == "system"
    assert messages[1]["role"] == "user"
    assert f"mode={task.mode}" in messages[1]["content"]

    state = vf_env.init_state(task=task)
    assert vf_env.is_completed(messages, state) is False

    # Turn 1: run_vm
    messages.append(
        {
            "role": "assistant",
            "content": _make_action("Probe.", "run_vm", {"inputs": [0] * task.arity}),
        }
    )
    resp1, state = vf_env.env_response(messages, state)
    assert resp1["role"] == "user"
    assert _parse_tool_resp(resp1["content"])["probes_left"] == task.probe_budget - 1
    assert vf_env.is_completed(messages, state) is False
    messages.append(resp1)

    # Turn 2: submit_solution
    messages.append(
        {
            "role": "assistant",
            "content": _make_action(
                "Submit.",
                "submit_solution",
                {"code": to_python_source(task.clean_program)},
            ),
        }
    )
    resp2, state = vf_env.env_response(messages, state)
    messages.append(resp2)
    assert vf_env.is_completed(messages, state) is True
    assert correctness_reward(state) == pytest.approx(1.0)
    assert format_reward(state) == pytest.approx(0.0)
    expected_eff = 0.2 * (1.0 - 1.0 / task.probe_budget)
    assert efficiency_reward(state) == pytest.approx(expected_eff)
    assert total_reward(state) == pytest.approx(1.0 + expected_eff)


def test_verl_adapter_and_loss_mask_smoke() -> None:
    """BytecodeArchVerlInteraction manages lifecycle and build_observation_loss_mask masks obs."""
    task = generate_task("test_verl", "medium", 1, mode="trigger_synthesis")
    assert task.witness is not None

    interaction = BytecodeArchVerlInteraction()
    iid = "ep-001"
    init_obs = interaction.start_interaction(iid, task.to_dict())
    assert f"mode={task.mode}" in init_obs

    messages: list[dict[str, str]] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": init_obs},
    ]

    # Turn 1: set_watchpoint
    a1 = _make_action(
        "Watch PC 0.",
        "set_watchpoint",
        {"pc": 0, "inputs": [0] * task.arity, "regs": ["R0"]},
    )
    messages.append({"role": "assistant", "content": a1})
    done1, resp1, r1, _ = interaction.generate_response(iid, messages)
    assert done1 is False
    assert r1 == 0.0
    assert "<tool_response>" in resp1
    messages.append({"role": "user", "content": resp1})

    # Turn 2: submit witness
    a2 = _make_action("Submit trigger.", "submit_solution", {"inputs": list(task.witness)})
    messages.append({"role": "assistant", "content": a2})
    done2, resp2, r2, _ = interaction.generate_response(iid, messages)
    assert done2 is True
    expected_total = 1.0 + 0.2 * (1.0 - 1.0 / task.probe_budget)
    assert r2 == pytest.approx(expected_total)
    assert interaction.calculate_score(iid) == pytest.approx(expected_total)
    messages.append({"role": "user", "content": resp2})

    traj = interaction.finalize_interaction(iid)
    assert traj["verified"] is True
    assert traj["probes_used"] == 1
    with pytest.raises(KeyError):
        interaction.calculate_score(iid)

    # Verify observation loss masking: 1 ONLY on assistant tokens, 0 on system/user/<tool_response>
    def char_tokenize(text: str) -> list[int]:
        return [ord(ch) for ch in text]

    input_ids, loss_mask = build_observation_loss_mask(messages, char_tokenize)
    assert len(input_ids) == len(loss_mask)

    offset = 0
    for msg in messages:
        n_tok = len(char_tokenize(msg["content"]))
        seg_mask = loss_mask[offset : offset + n_tok]
        if msg["role"] == "assistant":
            assert all(m == 1 for m in seg_mask)
        else:
            assert all(m == 0 for m in seg_mask)
            if "<tool_response>" in msg["content"]:
                assert sum(seg_mask) == 0
        offset += n_tok
    assert offset == len(input_ids)


def test_max_turns_1_static_only_enforcement_all_adapters() -> None:
    """max_turns_override=1 + probe_budget_override=0 enforces static single-turn across env and adapters."""
    task = generate_task("test_static_1t", "easy", 7, mode="spec_recovery")
    clean_code = to_python_source(task.clean_program)

    # 1. BytecodeArchEnv: invalid max_turns_override raises ValueError
    env = BytecodeArchEnv()
    with pytest.raises(ValueError, match="max_turns"):
        env.reset(task=task, max_turns_override=0)

    obs, info = env.reset(task=task, probe_budget_override=0, max_turns_override=1)
    assert "probe_budget=0" in obs
    assert "max_turns=1" in obs
    assert info["probe_budget"] == 0
    assert info["max_turns"] == 1

    # Non-submit tool (inspect_disasm) truncates immediately on turn 1
    obs_d, r_d, term_d, trunc_d, info_d = env.step(
        _make_action("Inspect", "inspect_disasm", {"start_pc": 0, "end_pc": 2})
    )
    assert "disasm" in _parse_tool_resp(obs_d)
    assert term_d is False
    assert trunc_d is True
    assert r_d == pytest.approx(-0.1)
    assert info_d["max_turns"] == 1
    assert info_d["trajectory"]["max_turns"] == 1
    assert info_d["trajectory"]["truncated"] is True

    # run_vm rejected and truncates on turn 1
    env.reset(task=task, probe_budget_override=0, max_turns_override=1)
    obs_vm, r_vm, term_vm, trunc_vm, info_vm = env.step(
        _make_action("Probe", "run_vm", {"inputs": [0] * task.arity})
    )
    p_vm = _parse_tool_resp(obs_vm)
    assert "error" in p_vm
    assert p_vm["probes_left"] == 0
    assert term_vm is False
    assert trunc_vm is True
    assert r_vm == pytest.approx(-0.1)
    assert info_vm["probes_used"] == 0

    # Single-turn submit_solution passes
    env.reset(task=task, probe_budget_override=0, max_turns_override=1)
    obs_ok, r_ok, term_ok, trunc_ok, info_ok = env.step(
        _make_action("Solve statically", "submit_solution", {"code": clean_code})
    )
    assert term_ok is True
    assert trunc_ok is False
    assert _parse_tool_resp(obs_ok)["verified"] is True
    assert r_ok == pytest.approx(1.0)
    assert info_ok["trajectory"]["max_turns"] == 1

    # 2. BytecodeArchVerlInteraction (explicit overrides + config fallback)
    interaction = BytecodeArchVerlInteraction(
        config={"probe_budget_override": 0, "max_turns_override": 1, "use_z3": True}
    )
    init_obs_trunc = interaction.start_interaction("v-trunc", task.to_dict())
    assert "probe_budget=0" in init_obs_trunc
    assert "max_turns=1" in init_obs_trunc
    done_vm, resp_vm, r_verl_vm, _ = interaction.generate_response(
        "v-trunc",
        [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": init_obs_trunc},
            {
                "role": "assistant",
                "content": _make_action("Probe", "run_vm", {"inputs": [0] * task.arity}),
            },
        ],
    )
    assert done_vm is True
    assert "error" in _parse_tool_resp(resp_vm)
    assert _parse_tool_resp(resp_vm)["probes_left"] == 0
    assert r_verl_vm == pytest.approx(-0.1)
    traj_verl_trunc = interaction.finalize_interaction("v-trunc")
    assert traj_verl_trunc["truncated"] is True
    assert traj_verl_trunc["max_turns"] == 1

    init_obs_pass = interaction.start_interaction("v-pass", task.to_dict())
    done_pass, resp_pass, r_verl_pass, _ = interaction.generate_response(
        "v-pass",
        [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": init_obs_pass},
            {
                "role": "assistant",
                "content": _make_action("Solve", "submit_solution", {"code": clean_code}),
            },
        ],
    )
    assert done_pass is True
    assert _parse_tool_resp(resp_pass)["verified"] is True
    assert r_verl_pass == pytest.approx(1.0)
    assert interaction.finalize_interaction("v-pass")["verified"] is True

    # 3. BytecodeArchVerifiersEnv
    vf_env = load_environment(
        split="test_static_1t",
        tier="easy",
        probe_budget_override=0,
        max_turns_override=1,
        use_z3=True,
    )
    msgs_trunc = vf_env.get_initial_messages(task)
    assert "probe_budget=0" in msgs_trunc[1]["content"]
    assert "max_turns=1" in msgs_trunc[1]["content"]

    state_trunc = vf_env.init_state(task=task)
    assert state_trunc["info"]["probe_budget"] == 0
    assert state_trunc["info"]["max_turns"] == 1
    msgs_trunc.append(
        {
            "role": "assistant",
            "content": _make_action("Probe", "run_vm", {"inputs": [0] * task.arity}),
        }
    )
    vf_resp_vm, state_trunc = vf_env.env_response(msgs_trunc, state_trunc)
    assert "error" in _parse_tool_resp(vf_resp_vm["content"])
    assert _parse_tool_resp(vf_resp_vm["content"])["probes_left"] == 0
    assert vf_env.is_completed(msgs_trunc, state_trunc) is True
    assert state_trunc["truncated"] is True
    assert total_reward(state_trunc) == pytest.approx(-0.1)

    msgs_pass = vf_env.get_initial_messages(task)
    state_pass = vf_env.init_state(task=task)
    msgs_pass.append(
        {
            "role": "assistant",
            "content": _make_action("Solve", "submit_solution", {"code": clean_code}),
        }
    )
    vf_resp_ok, state_pass = vf_env.env_response(msgs_pass, state_pass)
    assert _parse_tool_resp(vf_resp_ok["content"])["verified"] is True
    assert vf_env.is_completed(msgs_pass, state_pass) is True
    assert state_pass["terminated"] is True
    assert state_pass["truncated"] is False
    assert correctness_reward(state_pass) == pytest.approx(1.0)
    assert total_reward(state_pass) == pytest.approx(1.0)


def test_task_to_verl_record_and_start_interaction_from_record() -> None:
    """task_to_verl_record builds valid verl schema and start_interaction consumes full records."""
    task = generate_task("test_verl_rec", "easy", 9, mode="spec_recovery")
    clean_code = to_python_source(task.clean_program)

    record = task_to_verl_record(
        task,
        probe_budget_override=0,
        max_turns_override=1,
        use_z3=True,
    )
    assert record["data_source"] == "bytecode_arch"
    assert record["ability"] == task.mode
    assert record["reward_model"] == {
        "style": "rule",
        "ground_truth": {"task_id": task.task_id, "mode": task.mode},
    }
    assert len(record["prompt"]) == 2
    assert record["prompt"][0] == {"role": "system", "content": SYSTEM_PROMPT}
    assert record["prompt"][1]["role"] == "user"
    assert "probe_budget=0" in record["prompt"][1]["content"]
    assert "max_turns=1" in record["prompt"][1]["content"]

    extra = record["extra_info"]
    assert extra["task"] == task.to_dict()
    assert extra["task_id"] == task.task_id
    assert extra["tier"] == task.tier
    assert extra["mode"] == task.mode
    assert extra["probe_budget_override"] == 0
    assert extra["max_turns_override"] == 1
    assert extra["interaction_kwargs"] == {
        "name": "bytecode_arch",
        "task_dict": task.to_dict(),
        "probe_budget_override": 0,
        "max_turns_override": 1,
        "use_z3": True,
    }

    # Also verify dict input to task_to_verl_record produces identical result
    assert (
        task_to_verl_record(
            task.to_dict(),
            probe_budget_override=0,
            max_turns_override=1,
            use_z3=True,
        )
        == record
    )

    # BytecodeArchVerlInteraction.start_interaction consumes the full verl record directly
    interaction = BytecodeArchVerlInteraction()
    init_obs = interaction.start_interaction("verl-rec-1", record)
    assert init_obs == record["prompt"][1]["content"]

    # Overrides from extra_info are active (run_vm rejected & truncates on turn 1)
    done, resp, reward, info = interaction.generate_response(
        "verl-rec-1",
        [
            *record["prompt"],
            {
                "role": "assistant",
                "content": _make_action("Probe", "run_vm", {"inputs": [0] * task.arity}),
            },
        ],
    )
    assert done is True
    assert "error" in _parse_tool_resp(resp)
    assert reward == pytest.approx(-0.1)
    assert info["trajectory"]["max_turns"] == 1
    assert info["trajectory"]["probe_budget"] == 0
    interaction.finalize_interaction("verl-rec-1")

    # Single-turn solve on full record
    interaction.start_interaction("verl-rec-2", record)
    done_ok, resp_ok, reward_ok, _ = interaction.generate_response(
        "verl-rec-2",
        [
            *record["prompt"],
            {
                "role": "assistant",
                "content": _make_action("Solve", "submit_solution", {"code": clean_code}),
            },
        ],
    )
    assert done_ok is True
    assert _parse_tool_resp(resp_ok)["verified"] is True
    assert reward_ok == pytest.approx(1.0)
    interaction.finalize_interaction("verl-rec-2")
