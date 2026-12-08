# Black-Box Bytecode Archaeology (`bytecode-archaeology-rl`)

A deterministic, procedurally generated **multi-turn RLVR environment** where an LLM agent reverse-engineers obfuscated 32-bit virtual machine bytecode (`ArchVM`) under a strict dynamic probing budget.

Instead of single-turn code generation or noisy container-based x86 setups, **Bytecode Archaeology** isolates the core algorithmic challenges of reverse engineering and active information gathering—opaque predicates, Mixed Boolean-Arithmetic (MBA), dead-code injection, control-flow flattening, differential probing, and watchpoint placement—with **sub-5ms deterministic verification** and **Z3 `BitVec(32)` formal equivalence proofs**.

---

## Why Bytecode Archaeology?

- **Active Hypothesis Testing Under Budget:** Static reading alone struggles on flattened control flow and unfolded constants, while blind fuzzing wastes a tight dynamic probe budget (`6–10` probes). Optimal policies combine static disassembly inspection with targeted differential probes (`run_vm`) and register watchpoints (`set_watchpoint`) on live basic blocks.
- **Zero-Noise, Sub-5ms Verification:** Pure-Python `ArchVM.run_fast` executes at **14.43 M insns/sec**; Stage 1+2 verification (AST guard + 64 edge/boundary/random vectors) averages **1.080 ms**, and full Stage 1+2+3 verification with Z3 `BitVec(32)` formal equivalence averages **2.433 ms** (`90/90` UNSAT proofs in benchmark).
- **Anti-Reward-Hacking by Construction:** Strictly gated efficiency bonuses, AST node/branch caps, banned containers (`dict`/`list`/subscripts), sandboxed execution (`__builtins__ = {}`), disjoint verifier test seeds, and assistant-only observation loss masking (`loss_mask = 0` on all `<tool_response>` tokens).
- **Clean Compositional OOD Axis:** Train on 0–2 obfuscation passes (`easy`, `medium`, `hard`) and evaluate out-of-distribution generalization on 3–4 stacked passes (`ood_depth`) and unseen pass combinations (`ood_combo`).

---

## Task Modes & Multi-Turn Protocol

Every episode starts with Turn-0 task metadata (`mode`, `arity`, `insns`, `probe_budget`, `max_turns`, `max_disasm`) and the initial disassembly. On each turn, the agent emits `<think>...</think>` followed by one `<tool_call>{...}</tool_call>` JSON payload:

1. `inspect_disasm(start_pc, end_pc)` — View a static disassembly slice `[start_pc, end_pc)` (0 dynamic probes, capped by `max_disasm`).
2. `run_vm(inputs)` — Execute `ArchVM` on concrete `uint32` inputs; returns `halted`, `exit_code`, `return_val`, `steps`, `final_pc`, `unique_pcs`, `last_branch_pc` (1 dynamic probe).
3. `set_watchpoint(pc, inputs, regs)` — Execute `ArchVM` and log selected registers (`R0`–`R7`) upon arriving at `pc`, up to 8 hits (1 dynamic probe).
4. `submit_solution(...)` — Terminates the episode and runs the verifier:
   - **`spec_recovery` (Mode A):** Submit `{"code": "def solve(x0, ...): ..."}` mathematically equivalent to `ArchVM`'s `R0` return value on `HALT 0` across `uint32` inputs.
   - **`trigger_synthesis` (Mode B):** Submit `{"inputs": [x0, ...]}` that reaches `HALT 1` within `max_steps`, avoiding decoy `HALT 1` branches guarded by unreachable opaque predicates.

### Reward Function

$$R_{\text{total}} = R_{\text{correct}} + R_{\text{format}} + R_{\text{eff}}$$

- $R_{\text{correct}} \in \{0.0, 1.0\}$: Binary verification outcome (or `pass_frac` only when `partial_credit=True`).
- $R_{\text{format}} \in \{-0.1, 0.0\}$: `-0.1` if the episode terminates without a syntactically valid `submit_solution` call.
- $R_{\text{eff}} = \mathbb{I}[R_{\text{correct}} = 1.0] \cdot 0.2 \cdot \left(1 - \frac{\text{probes\_used}}{B}\right)$: Strictly gated on full correctness to prevent Turn-1 surrender hacks.

---

## `ArchVM` 18-Opcode ISA

`ArchVM` is a deterministic 32-bit unsigned wrapping register machine with 8 registers (`R0`–`R7`), 64 scratchpad words (`MEM[0..63]`, indexed mod 64), and bounded execution (`DEFAULT_MAX_STEPS = 512`):

| # | Opcode | Operands | Exact `uint32` Semantics |
|---|---|---|---|
| 0 | `MOV` | `dst, src` | `R[dst] = R[src]` |
| 1 | `LOADI` | `dst, imm32` | `R[dst] = imm32 & 0xFFFFFFFF` |
| 2 | `LOAD` | `dst, base, off` | `R[dst] = MEM[(R[base] + off) & 63]` |
| 3 | `STORE` | `base, off, src` | `MEM[(R[base] + off) & 63] = R[src]` |
| 4 | `ADD` | `dst, a, b` | `R[dst] = (R[a] + R[b]) & 0xFFFFFFFF` |
| 5 | `SUB` | `dst, a, b` | `R[dst] = (R[a] - R[b]) & 0xFFFFFFFF` |
| 6 | `MUL` | `dst, a, b` | `R[dst] = (R[a] * R[b]) & 0xFFFFFFFF` |
| 7 | `MOD` | `dst, a, b` | `R[dst] = (R[a] % R[b]) if R[b] != 0 else 0` |
| 8 | `XOR` | `dst, a, b` | `R[dst] = R[a] ^ R[b]` |
| 9 | `AND` | `dst, a, b` | `R[dst] = R[a] & R[b]` |
| 10 | `OR` | `dst, a, b` | `R[dst] = R[a] \| R[b]` |
| 11 | `SHL` | `dst, a, b` | `R[dst] = (R[a] << (R[b] & 31)) & 0xFFFFFFFF` |
| 12 | `SHR` | `dst, a, b` | `R[dst] = R[a] >> (R[b] & 31)` (logical) |
| 13 | `JMP` | `target_pc` | `PC = target_pc` |
| 14 | `JZ` | `reg, target_pc` | `if R[reg] == 0: PC = target_pc` |
| 15 | `JNZ` | `reg, target_pc` | `if R[reg] != 0: PC = target_pc` |
| 16 | `JLT` | `a, b, target_pc` | `if R[a] < R[b]: PC = target_pc` (unsigned) |
| 17 | `HALT` | `code` | Stop execution; `halted = True`, `exit_code = code` |

---

## Five Composable Obfuscation Passes

All obfuscation passes transform an intermediate basic-block CFG (`IRProgram`) before lowering to flat `ArchVM` bytecode, with backward liveness analysis ensuring strict semantic preservation:

| Pass | Transformation |
|---|---|
| `reg_rename` | Permutes temporary register assignments across blocks and inserts harmless `MOV` copy chains. |
| `const_unfold` | Unfolds `LOADI` constants into multi-instruction XOR/affine identities and rewrites `ADD`/`XOR` using Mixed Boolean-Arithmetic (MBA). |
| `dead_code` | Injects non-interfering operations into dead registers / unused `MEM` slots and inserts unreachable decoy blocks (including decoy `HALT 1` in Mode B). |
| `opaque_pred` | Inserts always-true/always-false `uint32` invariant branches (e.g., `(x * (x + 1)) & 1 == 0`) routing the untaken edge to bogus blocks. |
| `cff` | Control-flow flattening: assigns encoded block state IDs in a dedicated state register and routes all transitions through a `JZ`/`JLT` dispatcher loop. |

---

## Anti-Reward-Hacking Verifier & Z3 Equivalence

1. **Stage 1 — Static AST Guard (`ast_guard.py`):**
   - Enforces a single `def solve(x0, ...):` function with exact arity `k`.
   - Whitelists pure arithmetic, bitwise, comparison, boolean ops, `if`/`else`, `min`/`max`/`abs`, and bounded `for ... in range(<=8)` loops.
   - Bans `import`, `dict`/`list`/`set`/`tuple`, subscripting, attributes, `while`, and arbitrary calls.
   - Enforces anti-transpilation and anti-memorization caps (`ast_nodes <= max(2.5 * clean_nodes + 20, 45)` and `if_count <= clean_if_count + 3`).
2. **Stage 2 — 64 Deterministic Unprobed Test Vectors (`verifier.py`):**
   - Evaluates the sandboxed candidate (`{"__builtins__": {}}`) on 16 edge cases (`0`, `1`, `0xFFFFFFFF`, `0x7FFFFFFF`, `0x80000000`, `0x55555555`, `0xAAAAAAAA`, etc.), 16 branch-boundary vectors (`c - 1, c, c + 1`), and 32 fresh `uint32` vectors seeded from `(episode_seed, "verifier_tests")`.
3. **Stage 3 — Z3 `BitVec(32)` Equivalence Proof (`z3_equiv.py`):**
   - Translates both ground-truth and candidate Python ASTs into Z3 `BitVec(32)` expressions and checks `spec_bv(X) != cand_bv(X)` (`UNSAT` proves equivalence over all $2^{32k}$ inputs; `SAT` surfaces a concrete counterexample).

---

## Installation (`uv` + Python 3.12)

```bash
uv venv --python 3.12 .venv
source .venv/bin/activate
uv pip install -e ".[dev,rl]"
```

For GPU training on 1× A100 80GB, also install your chosen RL backend (`verl` + `vllm`, or `prime-rl` + `verifiers`).

---

## Quickstart

### 1. Run the Unit & Fuzz Test Suite

```bash
.venv/bin/pytest
```

Observed output:
```text
67 passed in 10.52s
```

### 2. Benchmark VM Throughput & Verifier Latency

```bash
.venv/bin/python scripts/bench_vm_verifier.py
```

Observed output (pure Python on Apple Silicon):
```text
Generating 90 Mode A tasks (30 easy, 30 medium, 30 hard)...
ArchVM.run_fast throughput: 14,433,266 insns/sec (14.43 M insns/sec)
Stage 1+2 (AST Guard + 64 Test Vectors, n=90): mean=1.080 ms, p95=2.425 ms
Stage 1+2+3 (with Z3, n=90): mean=2.433 ms, p95=3.428 ms, z3_statuses={'unsat': 90}
PASS: Stage 1+2 mean latency < 5.0 ms
```

### 3. Build Datasets, Evaluate with Z3, & Analyze Trajectories

*(Uses the CLI entry points declared in `pyproject.toml`: `bytecode-build-datasets`, `bytecode-eval`, `bytecode-analyze`.)*

```bash
# Generate raw JSONL splits (including eval_suite_400.jsonl & eval_select_60.jsonl),
# plus verl chat-formatted splits in data/verl/ and static B=0 splits in data/verl_static/
bytecode-build-datasets --output-dir data

# Run oracle evaluation with Z3 formal equivalence verification
bytecode-eval --agent oracle --use-z3 --dataset data/eval_suite_400.jsonl --output results/oracle_trajectories.jsonl

# Stratified 50-task quick eval (reports turn_valid_tool_call_rate vs valid_format_rate)
bytecode-eval --agent oracle --use-z3 --dataset data/eval_suite_400.jsonl --stratified --limit 50 --output results/oracle_strat50.jsonl

# Or evaluate the fixed 60-task stratified selection (12 per tier, 6 Mode A / 6 Mode B)
bytecode-eval --agent oracle --use-z3 --dataset data/eval_select_60.jsonl --output results/oracle_select60.jsonl

# Compute emergent strategy metrics (differential probing, live watchpoints, probe allocation)
bytecode-analyze results/oracle_trajectories.jsonl
```

In evaluation summaries, `turn_valid_tool_call_rate` measures per-turn `<tool_call>` schema validity across all turns, whereas `valid_format_rate` measures whether the episode concluded with a syntactically valid `submit_solution`.

### 4. Verify Loss Masking & Launch GRPO Training (1× A100 80GB)

Both training configs use **Dr. GRPO** (`norm_adv_by_std = false`, asymmetric clipping `eps_low = 0.2, eps_high = 0.28`, `kl_coef = 0.0`), **observation-token loss masking**, group size `G = 8`, `32` prompts/step, max context `8192` (`2048` prompt + `6144` response, `1024` per-turn max tokens), and a 3-stage 150-step curriculum (`0–40`: 60% Tier 0 / 40% Tier 1; `40–100`: 20% Tier 0 / 50% Tier 1 / 30% Tier 2; `100–150`: 10% Tier 0 / 40% Tier 1 / 50% Tier 2).

```bash
# Pre-training rollout & observation loss-mask verification gate (runs automatically before training)
.venv/bin/python scripts/verify_loss_mask.py

# Dry-run check on CPU / macOS (verifies config and prints resolved launch command)
./scripts/train_grpo.sh --backend verl --dry-run
./scripts/train_grpo.sh --backend prime --dry-run

# 20-step 64-task Tier-0 overfit sanity check
./scripts/train_grpo.sh --backend verl --sanity-overfit

# Single-turn static baseline (B=0, max_turns=1; uses configs/grpo_qwen3_4b_verl_static.yaml & data/verl_static/)
./scripts/train_grpo.sh --backend verl --static-only
./scripts/train_grpo.sh --backend verl --probe-budget 0 --max-turns 1

# Full 150-step multi-turn GRPO run on 1x A100 80GB
./scripts/train_grpo.sh --backend verl     # Qwen/Qwen3-4B (configs/grpo_qwen3_4b_verl.yaml)
./scripts/train_grpo.sh --backend prime    # Qwen/Qwen2.5-Coder-3B-Instruct + LoRA r=32 (configs/grpo_qwen25_3b_prime.toml)
```

---

## Repository Layout

```text
bytecode-archaeology-rl/
├── PLAN.md                             # Design spec, curriculum, and RL training plan
├── README.md
├── pyproject.toml                      # Dependencies and CLI entry points
├── configs/
│   ├── grpo_qwen3_4b_verl.yaml         # verl multi-turn GRPO config (Qwen/Qwen3-4B, 1x A100)
│   ├── grpo_qwen3_4b_verl_static.yaml  # verl static baseline config (B=0, max_turns=1)
│   └── grpo_qwen25_3b_prime.toml       # prime-rl / verifiers config (Qwen2.5-Coder-3B-Instruct, 1x A100)
├── scripts/
│   ├── bench_vm_verifier.py            # ArchVM throughput & <5ms verifier latency benchmark
│   ├── verify_loss_mask.py             # Pre-training rollout & observation loss-mask gate
│   └── train_grpo.sh                   # Multi-backend GRPO launcher (--backend, --static-only, --dry-run)
├── src/
│   └── bytecode_arch/
│       ├── __init__.py
│       ├── vm/
│       │   ├── __init__.py
│       │   ├── isa.py                  # 18-opcode ISA, Instruction, Program, disassembler
│       │   ├── engine.py               # Pure-Python ArchVM.run() / run_fast() + watchpoints
│       │   └── fast_engine.pyx         # Optional Cython VM acceleration
│       ├── gen/
│       │   ├── __init__.py
│       │   ├── ast_nodes.py            # Clean AST nodes, evaluator, Python & Z3 emitters
│       │   ├── synth.py                # Mode A & witness-first Mode B program synthesis
│       │   ├── compiler.py             # Clean AST -> IRProgram CFG -> flat ArchVM bytecode
│       │   ├── obfuscate.py            # 5 composable CFG obfuscation passes + liveness
│       │   └── curriculum.py           # Deterministic blake2b seeding & Tier 0/1/2/OOD factory
│       ├── verify/
│       │   ├── __init__.py
│       │   ├── ast_guard.py            # Static AST whitelist, complexity caps, sandboxed exec
│       │   ├── z3_equiv.py             # Python AST -> Z3 BitVec(32) equivalence prover
│       │   └── verifier.py             # Unified Mode A/B 3-stage verifier & reward computation
│       ├── env/
│       │   ├── __init__.py
│       │   ├── protocol.py             # System prompt, observation formatting, <tool_call> parser
│       │   ├── gym_env.py              # Standalone multi-turn BytecodeArchEnv
│       │   ├── verifiers_adapter.py    # Prime Intellect `verifiers` MultiTurnEnv adapter
│       │   └── verl_adapter.py         # `verl` BaseInteraction + observation loss masking
│       └── eval/
│           ├── __init__.py
│           ├── build_datasets.py       # Deterministic JSONL generator for train/ID-eval/OOD-eval
│           ├── run_eval.py             # Oracle/random/OpenAI evaluator logging trajectories & metrics
│           └── analyze.py              # Emergent behavior metrics (differential probing, watchpoints)
└── tests/
    ├── test_vm.py                      # ISA semantics, uint32 wrap, watchpoints, MAX_STEPS
    ├── test_gen_compiler.py            # Mode A/B synthesis & compiler equivalence tests
    ├── test_obfuscation.py             # Differential fuzz tests across single & stacked passes
    ├── test_verifier.py                # AST guard anti-cheat, Z3 equivalence, <5ms speed test
    └── test_env_rollout.py             # Multi-turn rollout, verl & verifiers adapter smoke tests
```
