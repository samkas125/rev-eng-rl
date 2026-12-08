"""Deterministic JSONL dataset builder for train, ID eval, and OOD eval splits."""

from __future__ import annotations

import argparse
from collections import defaultdict
from collections.abc import Sequence
import json
from pathlib import Path
from typing import Any

from bytecode_arch.env.verl_adapter import task_to_verl_record
from bytecode_arch.gen.curriculum import TaskSpec, generate_task


def _write_jsonl(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, separators=(",", ":")) + "\n")


def load_tasks_jsonl(path: Path | str) -> list[TaskSpec]:
    """Load a raw TaskSpec or verl-formatted JSONL dataset file into TaskSpec instances."""
    src = Path(path)
    tasks: list[TaskSpec] = []
    with src.open("r", encoding="utf-8") as fh:
        for line_no, raw_line in enumerate(fh, start=1):
            line = raw_line.strip()
            if not line:
                continue
            try:
                payload = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at {src}:{line_no}: {exc}") from exc
            if (
                isinstance(payload, dict)
                and "extra_info" in payload
                and isinstance(payload["extra_info"], dict)
                and "task" in payload["extra_info"]
            ):
                payload = payload["extra_info"]["task"]
            tasks.append(TaskSpec.from_dict(payload))
    return tasks


def build_stratified_sample(
    rows: Sequence[dict[str, Any]],
    max_per_stratum: int = 10,
) -> list[dict[str, Any]]:
    """Take up to `max_per_stratum` rows per (tier, mode) stratum and interleave round-robin."""
    if max_per_stratum < 0:
        raise ValueError(f"max_per_stratum must be non-negative, got {max_per_stratum}")

    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        key = (str(row["tier"]), str(row["mode"]))
        if len(grouped[key]) < max_per_stratum:
            grouped[key].append(row)

    keys = sorted(grouped.keys())
    sampled: list[dict[str, Any]] = []
    max_len = max((len(grouped[key]) for key in keys), default=0)
    for idx in range(max_len):
        for key in keys:
            bucket = grouped[key]
            if idx < len(bucket):
                sampled.append(bucket[idx])
    return sampled


def export_verl_jsonl(
    rows: Sequence[TaskSpec | dict[str, Any]],
    output_path: Path,
    probe_budget_override: int | None = None,
    max_turns_override: int | None = None,
) -> list[dict[str, Any]]:
    """Convert raw TaskSpec/dict rows into `verl` records and write JSONL."""
    out_path = Path(output_path)
    verl_rows = [
        task_to_verl_record(
            row,
            probe_budget_override=probe_budget_override,
            max_turns_override=max_turns_override,
        )
        for row in rows
    ]
    _write_jsonl(out_path, verl_rows)
    return verl_rows


def build_split(
    split: str,
    tier: str,
    count: int,
    output_path: Path,
    start_episode_id: int = 0,
) -> list[dict[str, Any]]:
    """Generate `count` deterministic TaskSpecs for (split, tier) and write JSONL."""
    if count < 0:
        raise ValueError(f"count must be non-negative, got {count}")

    out_path = Path(output_path)
    rows: list[dict[str, Any]] = []
    for episode_id in range(start_episode_id, start_episode_id + count):
        task = generate_task(split, tier, episode_id)
        rows.append(task.to_dict())

    _write_jsonl(out_path, rows)
    return rows


def build_all_datasets(
    output_dir: Path,
    train_per_tier: int = 1000,
    eval_per_tier: int = 100,
    include_verl: bool = True,
) -> dict[str, Any]:
    """Build all train, ID eval, and OOD eval JSONL datasets and verify zero seed overlap."""
    if train_per_tier < 0 or eval_per_tier < 0:
        raise ValueError(
            f"train_per_tier ({train_per_tier}) and eval_per_tier ({eval_per_tier}) must be >= 0"
        )

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    train_easy_path = out_dir / "train_easy.jsonl"
    train_medium_path = out_dir / "train_medium.jsonl"
    train_hard_path = out_dir / "train_hard.jsonl"
    eval_id_path = out_dir / "eval_id.jsonl"
    eval_ood_depth_path = out_dir / "eval_ood_depth.jsonl"
    eval_ood_combo_path = out_dir / "eval_ood_combo.jsonl"
    eval_suite_path = out_dir / "eval_suite_400.jsonl"
    eval_select_path = out_dir / "eval_select_60.jsonl"

    train_easy = build_split("train", "easy", train_per_tier, train_easy_path)
    train_medium = build_split("train", "medium", train_per_tier, train_medium_path)
    train_hard = build_split("train", "hard", train_per_tier, train_hard_path)

    eval_id: list[dict[str, Any]] = []
    for tier in ("easy", "medium", "hard"):
        for episode_id in range(eval_per_tier):
            eval_id.append(generate_task("eval_id", tier, episode_id).to_dict())
    _write_jsonl(eval_id_path, eval_id)

    ood_count = eval_per_tier // 2
    eval_ood_depth = build_split("eval_ood", "ood_depth", ood_count, eval_ood_depth_path)
    eval_ood_combo = build_split("eval_ood", "ood_combo", ood_count, eval_ood_combo_path)

    eval_suite = eval_id + eval_ood_depth + eval_ood_combo
    _write_jsonl(eval_suite_path, eval_suite)

    eval_select_60 = build_stratified_sample(
        eval_id,
        max_per_stratum=max(1, min(10, eval_per_tier // 2)),
    )
    _write_jsonl(eval_select_path, eval_select_60)

    train_all = train_easy + train_medium + train_hard
    train_seeds = {int(row["seed"]) for row in train_all}
    eval_seeds = {int(row["seed"]) for row in eval_suite}
    overlap = train_seeds & eval_seeds
    if overlap:
        raise AssertionError(
            f"Detected {len(overlap)} overlapping seeds between train and eval splits"
        )

    verl_files: dict[str, str] = {}
    verl_counts: dict[str, int] = {}
    verl_static_files: dict[str, str] = {}
    verl_static_counts: dict[str, int] = {}
    if include_verl:
        verl_splits: tuple[tuple[str, str, list[dict[str, Any]]], ...] = (
            ("train_easy", "train_easy.jsonl", train_easy),
            ("train_medium", "train_medium.jsonl", train_medium),
            ("train_hard", "train_hard.jsonl", train_hard),
            ("eval_suite_400", "eval_suite_400.jsonl", eval_suite),
        )
        for key, filename, rows in verl_splits:
            verl_path = out_dir / "verl" / filename
            verl_rows = export_verl_jsonl(rows, verl_path)
            verl_files[key] = str(verl_path)
            verl_counts[key] = len(verl_rows)

            static_path = out_dir / "verl_static" / filename
            static_rows = export_verl_jsonl(
                rows,
                static_path,
                probe_budget_override=0,
                max_turns_override=1,
            )
            verl_static_files[key] = str(static_path)
            verl_static_counts[key] = len(static_rows)

    return {
        "output_dir": str(out_dir),
        "files": {
            "train_easy": str(train_easy_path),
            "train_medium": str(train_medium_path),
            "train_hard": str(train_hard_path),
            "eval_id": str(eval_id_path),
            "eval_ood_depth": str(eval_ood_depth_path),
            "eval_ood_combo": str(eval_ood_combo_path),
            "eval_suite_400": str(eval_suite_path),
            "eval_select_60": str(eval_select_path),
        },
        "counts": {
            "train_easy": len(train_easy),
            "train_medium": len(train_medium),
            "train_hard": len(train_hard),
            "eval_id": len(eval_id),
            "eval_ood_depth": len(eval_ood_depth),
            "eval_ood_combo": len(eval_ood_combo),
            "eval_suite_400": len(eval_suite),
            "train_total": len(train_all),
            "eval_total": len(eval_suite),
        },
        "eval_select_60": {
            "path": str(eval_select_path),
            "count": len(eval_select_60),
        },
        "verl": {
            "files": verl_files,
            "counts": verl_counts,
        },
        "verl_static": {
            "files": verl_static_files,
            "counts": verl_static_counts,
        },
        "train_unique_seeds": len(train_seeds),
        "eval_unique_seeds": len(eval_seeds),
        "seed_overlap": len(overlap),
    }


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for building train and evaluation JSONL datasets."""
    parser = argparse.ArgumentParser(
        description="Generate deterministic train/ID-eval/OOD-eval JSONL datasets."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data"),
        help="Directory where JSONL datasets will be written (default: data).",
    )
    parser.add_argument(
        "--train-per-tier",
        type=int,
        default=1000,
        help="Number of training tasks per tier (default: 1000).",
    )
    parser.add_argument(
        "--eval-per-tier",
        type=int,
        default=100,
        help="Number of ID eval tasks per tier; OOD splits use eval_per_tier // 2 (default: 100).",
    )
    parser.add_argument(
        "--no-verl",
        dest="include_verl",
        action="store_false",
        help="Skip exporting verl/ and verl_static/ JSONL datasets.",
    )
    args = parser.parse_args(argv)
    summary = build_all_datasets(
        output_dir=args.output_dir,
        train_per_tier=args.train_per_tier,
        eval_per_tier=args.eval_per_tier,
        include_verl=args.include_verl,
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
