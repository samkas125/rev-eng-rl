"""Emergent behavior trajectory analyzer for Bytecode Archaeology rollouts."""

from __future__ import annotations

import argparse
from collections import defaultdict
from collections.abc import Sequence
import json
import math
from pathlib import Path
import re
from typing import Any

_OPAQUE_MENTION_RE = re.compile(
    r"(?:opaque|always[-_\s]?true|always[-_\s]?false|never[-_\s]?taken|dead[-_\s]?branch)",
    re.IGNORECASE,
)


def _is_differential_pair(prev_inp: Sequence[int], cur_inp: Sequence[int]) -> bool:
    """Return True iff inputs differ in exactly 1 coordinate by +-1 or a single bit flip."""
    if len(prev_inp) != len(cur_inp):
        return False
    diff_coords = [
        idx for idx, (a, b) in enumerate(zip(prev_inp, cur_inp)) if int(a) != int(b)
    ]
    if len(diff_coords) != 1:
        return False
    coord = diff_coords[0]
    a = int(prev_inp[coord])
    b = int(cur_inp[coord])
    return abs(a - b) == 1 or (a ^ b).bit_count() == 1


def _pearson_corr(xs: Sequence[float], ys: Sequence[float]) -> float:
    """Compute Pearson correlation coefficient, returning 0.0 on zero variance."""
    n = len(xs)
    if n < 2 or n != len(ys):
        return 0.0
    mean_x = sum(xs) / n
    mean_y = sum(ys) / n
    num = sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys))
    den_x = sum((x - mean_x) ** 2 for x in xs)
    den_y = sum((y - mean_y) ** 2 for y in ys)
    denom = math.sqrt(den_x * den_y)
    if denom == 0.0:
        return 0.0
    return num / denom


def load_trajectories_jsonl(paths: Sequence[Path | str]) -> list[dict[str, Any]]:
    """Load trajectory dicts from one or more JSONL files."""
    trajectories: list[dict[str, Any]] = []
    for raw_path in paths:
        path = Path(raw_path)
        with path.open("r", encoding="utf-8") as fh:
            for line_no, raw_line in enumerate(fh, start=1):
                line = raw_line.strip()
                if not line:
                    continue
                try:
                    item = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"Invalid JSON at {path}:{line_no}: {exc}") from exc
                if not isinstance(item, dict):
                    raise ValueError(
                        f"Expected JSON object at {path}:{line_no}, got {type(item).__name__}"
                    )
                trajectories.append(item)
    return trajectories


def analyze_trajectories(trajectories: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Quantify emergent reverse-engineering behaviors across a sequence of trajectories."""
    diff_total_pairs = 0
    diff_matches = 0

    watchpoint_total = 0
    watchpoint_live = 0

    opaque_total = 0
    opaque_collapsed = 0

    probes_by_pass_count: dict[int, list[int]] = defaultdict(list)
    pass_counts: list[float] = []
    probe_counts: list[float] = []

    for traj in trajectories:
        # 1. Differential Probing Rate
        probed_inputs = traj.get("probed_inputs") or ()
        for i in range(len(probed_inputs) - 1):
            diff_total_pairs += 1
            if _is_differential_pair(probed_inputs[i], probed_inputs[i + 1]):
                diff_matches += 1

        # 2. Dead-Code Immunity
        has_live = traj.get("live_pcs") is not None
        has_dead = traj.get("dead_pcs") is not None
        watchpoints = traj.get("watchpoint_pcs") or ()
        if has_live and has_dead:
            live_set = {int(pc) for pc in traj["live_pcs"]}
            dead_set = {int(pc) for pc in traj["dead_pcs"]}
            for pc in watchpoints:
                pc_int = int(pc)
                watchpoint_total += 1
                if pc_int in live_set and pc_int not in dead_set:
                    watchpoint_live += 1

        # 3. Opaque Predicate Collapse Rate
        passes = traj.get("passes") or ()
        if "opaque_pred" in passes:
            opaque_total += 1
            think_history = traj.get("think_history") or ()
            mentions_opaque = any(
                isinstance(text, str) and bool(_OPAQUE_MENTION_RE.search(text))
                for text in think_history
            )
            dead_set = {int(pc) for pc in (traj.get("dead_pcs") or ())}
            no_dead_wp = not any(int(pc) in dead_set for pc in watchpoints)
            if mentions_opaque and no_dead_wp:
                opaque_collapsed += 1

        # 4. Adaptive Probe Allocation
        n_passes = len(passes)
        probes_used = int(traj.get("probes_used", 0))
        probes_by_pass_count[n_passes].append(probes_used)
        pass_counts.append(float(n_passes))
        probe_counts.append(float(probes_used))

    differential_probing_rate = (
        diff_matches / diff_total_pairs if diff_total_pairs > 0 else 0.0
    )
    dead_code_immunity = (
        watchpoint_live / watchpoint_total if watchpoint_total > 0 else None
    )
    opaque_predicate_collapse_rate = (
        opaque_collapsed / opaque_total if opaque_total > 0 else None
    )
    mean_probes_by_pass_count = {
        str(k): sum(vals) / len(vals)
        for k, vals in sorted(probes_by_pass_count.items())
    }
    pass_count_probe_corr = _pearson_corr(pass_counts, probe_counts)

    return {
        "total_episodes": len(trajectories),
        "differential_probing_rate": differential_probing_rate,
        "differential_probe_pairs": diff_total_pairs,
        "differential_probe_matches": diff_matches,
        "dead_code_immunity": dead_code_immunity,
        "watchpoint_total": watchpoint_total,
        "watchpoint_live": watchpoint_live,
        "opaque_predicate_collapse_rate": opaque_predicate_collapse_rate,
        "opaque_pred_episodes": opaque_total,
        "opaque_pred_collapsed": opaque_collapsed,
        "adaptive_probe_allocation": {
            "mean_probes_by_pass_count": mean_probes_by_pass_count,
            "pass_count_probe_corr": pass_count_probe_corr,
        },
    }


def format_analysis_table(analysis: dict[str, Any]) -> str:
    """Render a concise human-readable summary table from `analyze_trajectories` output."""
    dci = analysis["dead_code_immunity"]
    dci_str = f"{dci:.4f}" if dci is not None else "N/A (0 watchpoints)"
    opc = analysis["opaque_predicate_collapse_rate"]
    opc_str = f"{opc:.4f}" if opc is not None else "N/A (0 opaque_pred episodes)"
    adaptive = analysis["adaptive_probe_allocation"]

    lines = [
        "=== Emergent Behavior Analysis ===",
        f"Total Episodes               : {analysis['total_episodes']}",
        (
            f"Differential Probing Rate    : {analysis['differential_probing_rate']:.4f} "
            f"({analysis['differential_probe_matches']}/{analysis['differential_probe_pairs']} pairs)"
        ),
        (
            f"Dead-Code Immunity           : {dci_str} "
            f"({analysis['watchpoint_live']}/{analysis['watchpoint_total']} live watchpoints)"
        ),
        (
            f"Opaque Predicate Collapse    : {opc_str} "
            f"({analysis['opaque_pred_collapsed']}/{analysis['opaque_pred_episodes']} episodes)"
        ),
        f"Pass-Count / Probe Corr (r)  : {adaptive['pass_count_probe_corr']:.4f}",
        "Mean Probes by Pass Count    :",
    ]
    for pass_count, mean_probes in adaptive["mean_probes_by_pass_count"].items():
        lines.append(f"  passes={pass_count:<2} -> {mean_probes:.4f}")
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for analyzing JSONL trajectory files."""
    parser = argparse.ArgumentParser(
        description="Analyze emergent reverse-engineering behaviors from JSONL trajectories."
    )
    parser.add_argument(
        "inputs",
        nargs="+",
        type=Path,
        help="One or more input JSONL trajectory files.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional output JSON path for structured analysis results.",
    )
    args = parser.parse_args(argv)

    trajectories = load_trajectories_jsonl(args.inputs)
    analysis = analyze_trajectories(trajectories)

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(analysis, indent=2) + "\n", encoding="utf-8")

    print(format_analysis_table(analysis))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
