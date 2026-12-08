"""Tests for Milestone 6: Datasets, Evaluation Runner & Emergent Behavior Analyzer."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest

from bytecode_arch.env.gym_env import BytecodeArchEnv
from bytecode_arch.eval import (
    OracleAgent,
    analyze_trajectories,
    build_all_datasets,
    evaluate_dataset,
    load_tasks_jsonl,
)
from bytecode_arch.eval.analyze import main as analyze_main
from bytecode_arch.eval.build_datasets import main as build_datasets_main
from bytecode_arch.eval.run_eval import main as run_eval_main
from bytecode_arch.gen.curriculum import generate_task


def test_build_all_datasets_counts_files_and_zero_seed_overlap(tmp_path: Path) -> None:
    """build_all_datasets creates exact files/counts with zero train/eval seed overlap."""
    summary = build_all_datasets(tmp_path, train_per_tier=4, eval_per_tier=4)

    expected_counts = {
        "train_easy": 4,
        "train_medium": 4,
        "train_hard": 4,
        "eval_id": 12,  # 4 * 3 tiers
        "eval_ood_depth": 2,  # 4 // 2
        "eval_ood_combo": 2,  # 4 // 2
        "eval_suite_400": 16,  # 12 + 2 + 2
        "train_total": 12,
        "eval_total": 16,
    }
    assert summary["counts"] == expected_counts
    assert summary["seed_overlap"] == 0
    assert summary["train_unique_seeds"] == 12
    assert summary["eval_unique_seeds"] == 16

    expected_filenames = {
        "train_easy": "train_easy.jsonl",
        "train_medium": "train_medium.jsonl",
        "train_hard": "train_hard.jsonl",
        "eval_id": "eval_id.jsonl",
        "eval_ood_depth": "eval_ood_depth.jsonl",
        "eval_ood_combo": "eval_ood_combo.jsonl",
        "eval_suite_400": "eval_suite_400.jsonl",
    }
    for key, fname in expected_filenames.items():
        path = tmp_path / fname
        assert path.exists()
        assert Path(summary["files"][key]) == path
        loaded = load_tasks_jsonl(path)
        assert len(loaded) == expected_counts[key]

    train_seeds: set[int] = set()
    for key in ("train_easy", "train_medium", "train_hard"):
        for task in load_tasks_jsonl(tmp_path / expected_filenames[key]):
            train_seeds.add(task.seed)

    eval_tasks = load_tasks_jsonl(tmp_path / "eval_suite_400.jsonl")
    eval_seeds = {task.seed for task in eval_tasks}
    assert train_seeds.isdisjoint(eval_seeds)

    # Check eval_id tiers and OOD tiers
    eval_id_tasks = load_tasks_jsonl(tmp_path / "eval_id.jsonl")
    assert [t.tier for t in eval_id_tasks] == (
        ["easy"] * 4 + ["medium"] * 4 + ["hard"] * 4
    )
    assert all(t.tier == "ood_depth" for t in load_tasks_jsonl(tmp_path / "eval_ood_depth.jsonl"))
    assert all(t.tier == "ood_combo" for t in load_tasks_jsonl(tmp_path / "eval_ood_combo.jsonl"))


def test_oracle_agent_evaluate_dataset_with_z3(tmp_path: Path) -> None:
    """OracleAgent achieves 100% pass@1, Z3 verification on Mode A, and valid format."""
    build_all_datasets(tmp_path, train_per_tier=2, eval_per_tier=4)
    eval_tasks = load_tasks_jsonl(tmp_path / "eval_suite_400.jsonl")

    # Ensure at least both Mode A and Mode B are represented by augmenting if needed.
    mode_a_extra = [
        generate_task("test_oracle_mode_a", "easy", i, mode="spec_recovery")
        for i in range(2)
    ] + [
        generate_task("test_oracle_mode_a", "hard", i, mode="spec_recovery")
        for i in range(2)
    ]
    mode_b_extra = [
        generate_task("test_oracle_mode_b", "medium", i, mode="trigger_synthesis")
        for i in range(2)
    ]
    tasks = eval_tasks + mode_a_extra + mode_b_extra

    trajectories, summary = evaluate_dataset(
        tasks=tasks,
        agent_type="oracle",
        use_z3=True,
    )

    assert len(trajectories) == len(tasks)
    assert summary["total_tasks"] == len(tasks)
    assert summary["pass_at_1"] == 1.0
    assert summary["mode_a_pass"] == 1.0
    assert summary["mode_b_pass"] == 1.0
    assert summary["z3_verified_rate"] == 1.0
    assert summary["valid_format_rate"] == 1.0
    assert summary["ast_conciseness_ratio"] == pytest.approx(1.0)
    assert summary["mean_reward"] >= 1.0

    for traj in trajectories:
        assert traj["verified"] is True
        assert traj["format_ok"] is True
        assert isinstance(traj["clean_ast_nodes"], int)
        assert isinstance(traj["live_pcs"], list)
        assert isinstance(traj["dead_pcs"], list)
        if traj["mode"] == "spec_recovery":
            assert traj["z3_status"] == "unsat"
            assert traj["cand_ast_nodes"] == traj["clean_ast_nodes"]


def test_oracle_agent_probe_budget_zero_and_differential_probe() -> None:
    """OracleAgent submits directly when probe_budget=0 and can run differential probes."""
    task = generate_task("test_oracle_opts", "medium", 0, mode="spec_recovery")

    # Direct submit when probe_budget == 0 even if probe_before_submit=True
    env = BytecodeArchEnv()
    obs, info = env.reset(task=task, probe_budget_override=0, use_z3=True)
    agent = OracleAgent(probe_before_submit=True, inspect_long_disasm=False)
    agent.reset(task, env.probe_budget)
    action = agent.act(obs, info)
    _, _, terminated, truncated, info = env.step(action)
    assert terminated is True
    assert truncated is False
    assert info["verified"] is True
    assert env.probes_used == 0

    # Differential probe pair when probe_before_submit=True and probe_budget >= 2
    obs, info = env.reset(task=task, probe_budget_override=4, use_z3=True)
    agent = OracleAgent(probe_before_submit=True, inspect_long_disasm=False)
    agent.reset(task, env.probe_budget)
    terminated = False
    truncated = False
    while not (terminated or truncated):
        obs, _, terminated, truncated, info = env.step(agent.act(obs, info))
    traj = info["trajectory"]
    assert traj["verified"] is True
    assert traj["probes_used"] == 2
    assert traj["probed_inputs"] == [
        [0] * task.arity,
        [1] + [0] * (task.arity - 1),
    ]


def test_random_agent_evaluate_dataset_runs_cleanly() -> None:
    """RandomAgent runs full rollouts without crashing and produces valid summary metrics."""
    tasks = [
        generate_task("test_rand", "easy", 0, mode="spec_recovery"),
        generate_task("test_rand", "easy", 1, mode="trigger_synthesis"),
        generate_task("test_rand", "medium", 0, mode="spec_recovery"),
        generate_task("test_rand", "hard", 0, mode="trigger_synthesis"),
    ]

    trajectories, summary = evaluate_dataset(
        tasks=tasks,
        agent_type="random",
        use_z3=False,
        seed=42,
    )

    assert len(trajectories) == len(tasks)
    assert summary["total_tasks"] == len(tasks)
    assert 0.0 <= summary["pass_at_1"] <= 1.0
    assert 0.0 <= summary["valid_format_rate"] <= 1.0
    assert summary["valid_format_rate"] == 1.0
    assert "by_tier" in summary
    assert set(summary["by_tier"].keys()) == {"easy", "medium", "hard"}
    assert any(t["probes_used"] > 0 for t in trajectories)


def test_openai_agent_mocked_multi_turn_rollout() -> None:
    """OpenAIAgent maintains conversation history and parses multi-turn tool responses."""
    task = generate_task("test_oai", "easy", 0, mode="trigger_synthesis")
    witness = list(task.witness) if task.witness is not None else [0] * task.arity

    responses = [
        json.dumps(
            {
                "choices": [
                    {
                        "message": {
                            "content": (
                                "<think>Let me probe zeros first.</think>"
                                f'<tool_call>{{"tool": "run_vm", "args": {{"inputs": {[0] * task.arity}}}}}</tool_call>'
                            )
                        }
                    }
                ]
            }
        ).encode("utf-8"),
        json.dumps(
            {
                "choices": [
                    {
                        "message": {
                            "content": (
                                "<think>Now submitting the witness.</think>"
                                f'<tool_call>{{"tool": "submit_solution", "args": {{"inputs": {witness}}}}}</tool_call>'
                            )
                        }
                    }
                ]
            }
        ).encode("utf-8"),
    ]
    recorded_payloads: list[dict[str, Any]] = []

    class _FakeResp:
        def __init__(self, data: bytes) -> None:
            self._data = data

        def read(self) -> bytes:
            return self._data

        def __enter__(self) -> _FakeResp:
            return self

        def __exit__(self, *args: object) -> None:
            return None

    def _fake_urlopen(req: Any, timeout: float = 0.0) -> _FakeResp:
        del timeout
        recorded_payloads.append(json.loads(req.data.decode("utf-8")))
        return _FakeResp(responses.pop(0))

    with patch("urllib.request.urlopen", side_effect=_fake_urlopen):
        trajectories, summary = evaluate_dataset(
            tasks=[task],
            agent_type="openai",
            model="test-model",
            base_url="http://localhost:8000/v1",
            api_key="test-key",
        )

    assert summary["pass_at_1"] == 1.0
    assert trajectories[0]["probes_used"] == 1
    assert len(recorded_payloads) == 2
    # Second request should include system, initial user, assistant turn 1, tool_response user turn 1
    assert len(recorded_payloads[1]["messages"]) == 4
    assert "<tool_response>" in recorded_payloads[1]["messages"][3]["content"]


def test_analyze_trajectories_exact_emergent_metrics() -> None:
    """analyze_trajectories computes exact numerical emergent behavior metrics."""
    synthetic_trajectories: list[dict[str, Any]] = [
        {
            "passes": [],
            "probes_used": 2,
            "probed_inputs": [[10, 20], [11, 20], [11, 28]],  # 2/2 diff pairs
            "live_pcs": [0, 1, 2],
            "dead_pcs": [3, 4],
            "watchpoint_pcs": [0, 2],  # 2/2 live
            "think_history": ["Direct arithmetic expression."],
        },
        {
            "passes": ["reg_rename", "opaque_pred"],
            "probes_used": 4,
            "probed_inputs": [[0, 0], [5, 9]],  # 0/1 diff pairs
            "live_pcs": [0, 1, 5],
            "dead_pcs": [2, 3],
            "watchpoint_pcs": [1, 2],  # 1/2 live; 1 in dead_pcs
            "think_history": ["This branch looks always true (opaque predicate)."],
        },
        {
            "passes": ["opaque_pred", "const_unfold", "cff"],
            "probes_used": 6,
            "probed_inputs": [[4, 0], [4, 7]],  # 0/1 diff pairs (7 has 3 bits set)
            "live_pcs": [0, 4],
            "dead_pcs": [6, 7],
            "watchpoint_pcs": [4],  # 1/1 live; 0 in dead_pcs -> collapsed!
            "think_history": ["Skipping dead-branch because guard is never taken."],
        },
        {
            "passes": ["opaque_pred", "dead_code", "cff", "reg_rename"],
            "probes_used": 8,
            "probed_inputs": [[1, 1], [0, 1]],  # 1/1 diff pair
            "live_pcs": [0, 1],
            "dead_pcs": [8, 9],
            "watchpoint_pcs": [],
            "think_history": ["Checking control flow dispatch."],
        },
    ]

    result = analyze_trajectories(synthetic_trajectories)

    assert result["total_episodes"] == 4
    assert result["differential_probe_pairs"] == 5
    assert result["differential_probe_matches"] == 3
    assert result["differential_probing_rate"] == pytest.approx(0.6)

    assert result["watchpoint_total"] == 5
    assert result["watchpoint_live"] == 4
    assert result["dead_code_immunity"] == pytest.approx(0.8)

    assert result["opaque_pred_episodes"] == 3
    assert result["opaque_pred_collapsed"] == 1
    assert result["opaque_predicate_collapse_rate"] == pytest.approx(1.0 / 3.0)

    adaptive = result["adaptive_probe_allocation"]
    assert adaptive["mean_probes_by_pass_count"] == {
        "0": pytest.approx(2.0),
        "2": pytest.approx(4.0),
        "3": pytest.approx(6.0),
        "4": pytest.approx(8.0),
    }
    assert adaptive["pass_count_probe_corr"] > 0.95

    # Zero-variance / empty edge case
    zero_var = analyze_trajectories(
        [{"passes": ["reg_rename"], "probes_used": 3, "probed_inputs": []}]
    )
    assert zero_var["differential_probing_rate"] == 0.0
    assert zero_var["dead_code_immunity"] is None
    assert zero_var["opaque_predicate_collapse_rate"] is None
    assert zero_var["adaptive_probe_allocation"]["pass_count_probe_corr"] == 0.0


def test_cli_entrypoints_end_to_end(tmp_path: Path) -> None:
    """CLI mains for build_datasets, run_eval, and analyze run end-to-end."""
    data_dir = tmp_path / "data"
    traj_path = tmp_path / "trajs.jsonl"
    summary_path = tmp_path / "summary.json"
    analysis_path = tmp_path / "analysis.json"

    rc1 = build_datasets_main(
        ["--output-dir", str(data_dir), "--train-per-tier", "2", "--eval-per-tier", "2"]
    )
    assert rc1 == 0

    rc2 = run_eval_main(
        [
            "--dataset",
            str(data_dir / "eval_suite_400.jsonl"),
            "--output",
            str(traj_path),
            "--summary-output",
            str(summary_path),
            "--agent",
            "oracle",
            "--use-z3",
            "--limit",
            "4",
        ]
    )
    assert rc2 == 0
    assert traj_path.exists()
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert summary["total_tasks"] == 4
    assert summary["pass_at_1"] == 1.0

    rc3 = analyze_main([str(traj_path), "--output", str(analysis_path)])
    assert rc3 == 0
    analysis = json.loads(analysis_path.read_text(encoding="utf-8"))
    assert analysis["total_episodes"] == 4
