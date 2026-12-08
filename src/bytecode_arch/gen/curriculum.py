"""Deterministic seeding, difficulty curriculum tiers, and TaskSpec factory."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Any

import numpy as np

from bytecode_arch.gen.ast_nodes import (
    VALID_MODES,
    CleanProgram,
    clean_ast_stats,
    eval_clean_program,
)
from bytecode_arch.gen.compiler import compile_to_ir, lower_ir_to_program
from bytecode_arch.gen.obfuscate import apply_obfuscation_pipeline
from bytecode_arch.gen.synth import (
    synthesize_spec_recovery,
    synthesize_trigger_synthesis,
)
from bytecode_arch.vm.engine import ArchVM
from bytecode_arch.vm.isa import MASK32, Program


def derive_episode_seed(split: str, tier: str, episode_id: int) -> int:
    """Derive a deterministic 64-bit seed from (split, tier, episode_id)."""
    payload = f"{split}:{tier}:{episode_id}".encode("utf-8")
    return int.from_bytes(hashlib.blake2b(payload, digest_size=8).digest(), "little")


@dataclass(frozen=True, slots=True)
class TierConfig:
    """Difficulty and resource budget configuration for a curriculum tier."""

    name: str
    arity_range: tuple[int, int]
    depth_range: tuple[int, int]
    probe_budget: int
    max_disasm: int
    max_turns: int
    max_steps: int
    allow_loop: bool
    witness_bits: int
    pass_pool: tuple[str, ...]
    allow_branch: bool = True


TIER_CONFIGS: dict[str, TierConfig] = {
    "easy": TierConfig(
        name="easy",
        arity_range=(1, 2),
        depth_range=(1, 2),
        probe_budget=6,
        max_disasm=4,
        max_turns=10,
        max_steps=512,
        allow_loop=False,
        allow_branch=False,
        witness_bits=10,
        pass_pool=("reg_rename", "dead_code"),
    ),
    "medium": TierConfig(
        name="medium",
        arity_range=(2, 3),
        depth_range=(3, 4),
        probe_budget=8,
        max_disasm=6,
        max_turns=12,
        max_steps=512,
        allow_loop=False,
        witness_bits=16,
        pass_pool=("reg_rename", "dead_code", "const_unfold", "opaque_pred"),
    ),
    "hard": TierConfig(
        name="hard",
        arity_range=(2, 3),
        depth_range=(4, 5),
        probe_budget=10,
        max_disasm=8,
        max_turns=14,
        max_steps=512,
        allow_loop=True,
        witness_bits=20,
        pass_pool=("reg_rename", "dead_code", "const_unfold", "opaque_pred", "cff"),
    ),
    "ood_depth": TierConfig(
        name="ood_depth",
        arity_range=(2, 3),
        depth_range=(4, 5),
        probe_budget=10,
        max_disasm=8,
        max_turns=14,
        max_steps=1024,
        allow_loop=True,
        witness_bits=20,
        pass_pool=("reg_rename", "dead_code", "const_unfold", "opaque_pred", "cff"),
    ),
    "ood_combo": TierConfig(
        name="ood_combo",
        arity_range=(2, 4),
        depth_range=(4, 6),
        probe_budget=10,
        max_disasm=8,
        max_turns=14,
        max_steps=1024,
        allow_loop=True,
        witness_bits=20,
        pass_pool=("cff", "opaque_pred", "const_unfold", "reg_rename", "dead_code"),
    ),
}


def _sample_passes_for_tier(tier: str, rng: np.random.Generator) -> tuple[str, ...]:
    if tier == "easy":
        choices: tuple[tuple[str, ...], ...] = ((), ("reg_rename",), ("dead_code",))
        return choices[int(rng.integers(0, len(choices)))]

    if tier == "medium":
        pool = ["reg_rename", "dead_code", "const_unfold", "opaque_pred"]
        chosen = rng.choice(pool, size=2, replace=False).tolist()
        return tuple(str(p) for p in chosen)

    if tier == "hard":
        others = ["reg_rename", "dead_code", "const_unfold", "opaque_pred"]
        other = others[int(rng.integers(0, len(others)))]
        pair = ["cff", other]
        rng.shuffle(pair)
        return tuple(pair)

    if tier == "ood_depth":
        all_passes = ["reg_rename", "dead_code", "const_unfold", "opaque_pred", "cff"]
        count = int(rng.integers(3, 5))  # 3 or 4 stacked passes
        chosen = rng.choice(all_passes, size=count, replace=False).tolist()
        return tuple(str(p) for p in chosen)

    if tier == "ood_combo":
        combo = ["cff", "opaque_pred", "const_unfold"]
        if float(rng.random()) < 0.5:
            extra = ("reg_rename", "dead_code")[int(rng.integers(0, 2))]
            combo.append(extra)
        rng.shuffle(combo)
        return tuple(combo)

    raise ValueError(f"Unknown curriculum tier: {tier!r}")


@dataclass
class TaskSpec:
    """Complete self-contained specification for one RL episode."""

    task_id: str
    split: str
    tier: str
    episode_id: int
    seed: int
    mode: str
    arity: int
    passes: tuple[str, ...]
    probe_budget: int
    max_disasm: int
    max_turns: int
    max_steps: int
    clean_program: CleanProgram
    program: Program
    clean_ast_nodes: int
    clean_if_count: int
    branch_constants: tuple[int, ...]
    witness: tuple[int, ...] | None = None

    def __post_init__(self) -> None:
        self.passes = tuple(str(p) for p in self.passes)
        self.branch_constants = tuple(int(c) & MASK32 for c in self.branch_constants)
        if self.witness is not None:
            self.witness = tuple(int(v) & MASK32 for v in self.witness)

    def to_dict(self) -> dict[str, Any]:
        """Serialize TaskSpec to a JSON-compatible dictionary."""
        return {
            "task_id": self.task_id,
            "split": self.split,
            "tier": self.tier,
            "episode_id": self.episode_id,
            "seed": self.seed,
            "mode": self.mode,
            "arity": self.arity,
            "passes": list(self.passes),
            "probe_budget": self.probe_budget,
            "max_disasm": self.max_disasm,
            "max_turns": self.max_turns,
            "max_steps": self.max_steps,
            "clean_program": self.clean_program.to_dict(),
            "program": self.program.to_dict(),
            "clean_ast_nodes": self.clean_ast_nodes,
            "clean_if_count": self.clean_if_count,
            "branch_constants": list(self.branch_constants),
            "witness": list(self.witness) if self.witness is not None else None,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> TaskSpec:
        """Deserialize TaskSpec from a dictionary."""
        raw_witness = data.get("witness")
        witness = tuple(int(v) for v in raw_witness) if raw_witness is not None else None
        return cls(
            task_id=str(data["task_id"]),
            split=str(data["split"]),
            tier=str(data["tier"]),
            episode_id=int(data["episode_id"]),
            seed=int(data["seed"]),
            mode=str(data["mode"]),
            arity=int(data["arity"]),
            passes=tuple(str(p) for p in data["passes"]),
            probe_budget=int(data["probe_budget"]),
            max_disasm=int(data["max_disasm"]),
            max_turns=int(data["max_turns"]),
            max_steps=int(data["max_steps"]),
            clean_program=CleanProgram.from_dict(data["clean_program"]),
            program=Program.from_dict(data["program"]),
            clean_ast_nodes=int(data["clean_ast_nodes"]),
            clean_if_count=int(data["clean_if_count"]),
            branch_constants=tuple(int(c) for c in data.get("branch_constants", ())),
            witness=witness,
        )


def _sanity_check_program(
    clean_prog: CleanProgram,
    vm_prog: Program,
    rng: np.random.Generator,
    max_steps: int,
) -> bool:
    """Verify sample inputs (and witness for Mode B) halt within max_steps and match clean AST."""
    arity = clean_prog.arity
    edge_vals = (0, 1, 2, 0x7FFFFFFF, 0x80000000, MASK32)
    samples: list[list[int]] = []
    for idx in range(4):
        samples.append([edge_vals[(idx + j) % len(edge_vals)] for j in range(arity)])
    for _ in range(4):
        row = rng.integers(0, 1 << 32, size=arity, dtype=np.uint64)
        samples.append([int(v) for v in row])

    if clean_prog.witness is not None:
        w = list(clean_prog.witness)
        halted, exit_code, _ = ArchVM.run_fast(vm_prog, w, max_steps=max_steps)
        if not halted or exit_code != 1:
            return False

    for inp in samples:
        exp_exit, exp_val = eval_clean_program(clean_prog, inp)
        halted, exit_code, ret_val = ArchVM.run_fast(vm_prog, inp, max_steps=max_steps)
        if not halted or exit_code != exp_exit:
            return False
        if exp_exit == 0 and ret_val != exp_val:
            return False

    return True


def generate_task(
    split: str,
    tier: str,
    episode_id: int,
    mode: str | None = None,
) -> TaskSpec:
    """Deterministically generate a verified TaskSpec for (split, tier, episode_id)."""
    if tier not in TIER_CONFIGS:
        raise ValueError(f"Unknown tier {tier!r}; expected one of {sorted(TIER_CONFIGS)}")
    if mode is not None and mode not in VALID_MODES:
        raise ValueError(f"Invalid mode {mode!r}; expected one of {sorted(VALID_MODES)}")

    cfg = TIER_CONFIGS[tier]
    seed = derive_episode_seed(split, tier, episode_id)
    rng = np.random.Generator(np.random.PCG64(seed))

    chosen_mode = (
        mode
        if mode is not None
        else ("spec_recovery" if float(rng.random()) < 0.5 else "trigger_synthesis")
    )

    for attempt in range(32):
        sub_seed = int(rng.integers(0, 1 << 64, dtype=np.uint64))
        sub_rng = np.random.Generator(np.random.PCG64(sub_seed))

        arity = int(sub_rng.integers(cfg.arity_range[0], cfg.arity_range[1] + 1))
        depth = int(sub_rng.integers(cfg.depth_range[0], cfg.depth_range[1] + 1))
        passes = _sample_passes_for_tier(tier, sub_rng)

        if chosen_mode == "spec_recovery":
            clean_prog = synthesize_spec_recovery(
                sub_rng,
                arity=arity,
                depth=depth,
                allow_loop=cfg.allow_loop,
                allow_branch=cfg.allow_branch,
            )
        else:
            clean_prog = synthesize_trigger_synthesis(
                sub_rng,
                arity=arity,
                depth=depth,
                witness_bits=cfg.witness_bits,
            )

        ir = compile_to_ir(clean_prog)
        obf_ir = apply_obfuscation_pipeline(ir, passes, sub_rng, mode=chosen_mode)
        vm_prog = lower_ir_to_program(obf_ir)

        if _sanity_check_program(clean_prog, vm_prog, sub_rng, cfg.max_steps):
            ast_nodes, if_count = clean_ast_stats(clean_prog)
            return TaskSpec(
                task_id=f"{split}:{tier}:{episode_id}",
                split=split,
                tier=tier,
                episode_id=episode_id,
                seed=seed,
                mode=chosen_mode,
                arity=arity,
                passes=passes,
                probe_budget=cfg.probe_budget,
                max_disasm=cfg.max_disasm,
                max_turns=cfg.max_turns,
                max_steps=cfg.max_steps,
                clean_program=clean_prog,
                program=vm_prog,
                clean_ast_nodes=ast_nodes,
                clean_if_count=if_count,
                branch_constants=clean_prog.branch_constants,
                witness=clean_prog.witness,
            )

    raise RuntimeError(
        f"Failed to generate a task halting within max_steps={cfg.max_steps} "
        f"for ({split!r}, {tier!r}, {episode_id}, mode={chosen_mode!r}) after 32 attempts"
    )
