"""Dataset generation, evaluation runner, and emergent behavior analyzer."""

from bytecode_arch.eval.analyze import (
    analyze_trajectories,
    format_analysis_table,
    load_trajectories_jsonl,
)
from bytecode_arch.eval.build_datasets import (
    build_all_datasets,
    build_split,
    build_stratified_sample,
    export_verl_jsonl,
    load_tasks_jsonl,
)
from bytecode_arch.eval.run_eval import (
    OpenAIAgent,
    OracleAgent,
    RandomAgent,
    evaluate_dataset,
    summarize_trajectories,
)

__all__ = [
    "OpenAIAgent",
    "OracleAgent",
    "RandomAgent",
    "analyze_trajectories",
    "build_all_datasets",
    "build_split",
    "build_stratified_sample",
    "evaluate_dataset",
    "export_verl_jsonl",
    "format_analysis_table",
    "load_tasks_jsonl",
    "load_trajectories_jsonl",
    "summarize_trajectories",
]
