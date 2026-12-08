# Black-Box Bytecode Archaeology: Multi-Turn RLVR Environment for Reverse-Engineering Obfuscated VM Bytecode

> **Target:** 1–2 week build, 2–6 hour RL training on 1× A100 80GB.  
> **Audience:** AI neolabs (Reflection AI, Thinking Machines, Prime Intellect, Nous Research, Ineffable Intelligence) — showcasing systems/PL rigor, anti-reward-hacking verifier engineering, and multi-turn RLVR.

---

## 1. Project Overview & Neolab Signal

### What This Project Is
**Black-Box Bytecode Archaeology** is a deterministic, procedurally generated, multi-turn reinforcement learning environment where an LLM agent must reverse-engineer obfuscated virtual machine bytecode under a strict dynamic probing budget. Given the disassembly of an obfuscated program for a custom 18-opcode register VM (`ArchVM`), the agent combines **static reasoning** (reading disassembly, spotting dead code, collapsing opaque predicates) with **active dynamic experimentation** (querying inputs, placing register watchpoints at key PCs) to either:
1. **Specification Recovery (`spec_recovery`):** Reconstruct a clean, deobfuscated Python function mathematically equivalent to the bytecode.
2. **Trigger / Flag Synthesis (`trigger_synthesis`):** Synthesize a concrete input tuple that triggers a hidden `HALT 1` target branch guarded by obfuscated constraints.

### Why It Sends Strong Signal to AI Neolabs
Most open-source RLVR projects recycle math (GSM8K/MATH) or single-turn code generation (HumanEval/MBPP). Neolabs care deeply about the *next* frontier of RLVR: **multi-turn active information gathering, tool-use credit assignment, and verifiable domains that cannot be solved by single-pass pattern matching.**

- **Microcosm of Cyber / Vulnerability Research RL:** Mirrors real-world binary reverse engineering and fuzzing (IDA/Ghidra + GDB/Frida) without the brittle container overhead, flaky binaries, or slow execution of real x86/ELF targets.
- **Active Hypothesis Testing under Budget:** Unlike static math problems, the optimal policy must decide *what experiment to run next* (e.g., differential probing `f(x)` vs `f(x ^ 1)` or setting a watchpoint after a control-flow dispatcher) to maximize information gain per probe.
- **Zero-Noise, Sub-5ms Verification:** Deterministic VM execution + property-based fuzzing + optional Z3 `BitVec(32)` formal equivalence checking eliminates LLM-as-a-judge noise and supports high-throughput GRPO rollouts.
- **Clean Compositional OOD Axis:** Because obfuscation passes are composable AST/bytecode transforms, we can train on 0–2 passes and evaluate true out-of-distribution generalization on 3–4 stacked passes and unseen pass combinations.
- **High-Signal Interview Anchor:** Bridges CMU-style systems/compilers/formal methods (ISAs, SSA/obfuscation passes, Z3 SMT solving) with modern RL post-training (GRPO, observation-token loss masking, anti-reward-hacking).

---

## 2. Environment Design & Formal Specification

### 2.1 Custom Virtual Machine: `ArchVM`
`ArchVM` is a deterministic, 32-bit unsigned wrapping register machine designed so that every instruction has exact, portable semantics across Python, Cython, and Z3 `BitVec(32)`.

**Machine State:**
- **Registers:** 8 general-purpose 32-bit unsigned registers `R0`–`R7` (`uint32`, all arithmetic masked with `MASK32 = 0xFFFFFFFF`).
  - **Calling convention:** Inputs `(x0, ..., x_{k-1})` (for `1 <= k <= 4`) are loaded into `R0..R(k-1)`; remaining registers initialize to `0`. Return value is read from `R0` upon `HALT 0`.
- **Scratch Memory:** `MEM[0..63]` (64 words of `uint32`, zero-initialized). Memory addresses are indexed modulo 64 (`addr & 63`) to eliminate out-of-bounds traps.
- **Program Counter:** `PC` starts at `0`; increments by `1` after non-branching instructions.
- **Execution Cap:** `MAX_STEPS = 512` (configurable per tier). Exceeding `MAX_STEPS` terminates execution with `halted = False, exit_code = -1` (timeout), guaranteeing total termination.

**Instruction Set Architecture (18 Opcodes):**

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
| 12 | `SHR` | `dst, a, b` | `R[dst] = (R[a] >> (R[b] & 31))` (logical) |
| 13 | `JMP` | `target_pc` | `PC = target_pc` |
| 14 | `JZ` | `reg, target_pc` | `if R[reg] == 0: PC = target_pc` |
| 15 | `JNZ` | `reg, target_pc` | `if R[reg] != 0: PC = target_pc` |
| 16 | `JLT` | `a, b, target_pc` | `if R[a] < R[b]: PC = target_pc` (unsigned) |
| 17 | `HALT` | `code` | Stop execution; `halted = True`, `exit_code = code` (`0` = normal return in `R0`, `1` = secret trigger/flag reached) |

> **Why 32-bit unsigned wrapping?** It matches Z3 `BitVec(32)` one-to-one, prevents Python arbitrary-precision integer blowup during obfuscated multiplications, and makes bitwise/MBA identities clean and exact.

---

### 2.2 Task Modes

1. **Mode A — Specification Recovery (`spec_recovery`):**
   - **Goal:** Submit a clean Python function `def solve(x0, ..., x_{k-1}) -> int:` whose return value (masked with `& 0xFFFFFFFF`) matches the VM's `R0` on `HALT 0` for all `uint32` inputs (or bounded input domain specified in the task header, default full `uint32`).
   - **Constraint:** Must be concise (anti-transpilation cap on AST node count) and use only whitelisted pure operations.
2. **Mode B — Trigger / Flag Synthesis (`trigger_synthesis`):**
   - **Goal:** Submit a concrete tuple of `uint32` inputs `[x0, ..., x_{k-1}]` such that executing the VM reaches `HALT 1` within `MAX_STEPS`.
   - **Design Note:** Programs may contain *decoy* `HALT 1` instructions behind unreachable opaque predicates, forcing the agent to distinguish true trigger paths from decoys.

---

### 2.3 Observation Format & Structured Tool/Action Schema

**Initial Observation (Turn 0):**
Provides the task mode, input arity `k`, input domain, total program length `N`, dynamic probe budget `B`, max turns `T_max`, and either the full disassembly (when `N <= 48`) or a summary + first 40 instructions (when `N > 48`, encouraging targeted `inspect_disasm` calls).

**Tool / Action Schema:**
The agent emits a single `<think>...</think>` block followed by one `<tool_call>{...}</tool_call>` JSON object per turn:

```json
// 1. Static disassembly slice (does NOT consume dynamic probe budget; capped at 6 calls)
{"tool": "inspect_disasm", "args": {"start_pc": 40, "end_pc": 80}}

// 2. Concrete dynamic execution (consumes 1 dynamic probe)
{"tool": "run_vm", "args": {"inputs": [12, 5]}}
// Returns: {"halted": true, "exit_code": 0, "return_val": 103, "steps": 29, "final_pc": 42, "unique_pcs": 18, "last_branch_pc": 31}

// 3. Breakpoint / register watchpoint (consumes 1 dynamic probe)
{"tool": "set_watchpoint", "args": {"pc": 24, "inputs": [12, 5], "regs": ["R0", "R2", "R5"]}}
// Returns: {"halted": true, "exit_code": 0, "return_val": 103, "hits": [{"step": 14, "regs": {"R0": 12, "R2": 88, "R5": 15}}], "truncated": false}
// (Logs up to K=8 hits at target pc to bound observation token length.)

// 4. Final submission (terminates episode)
// Mode A:
{"tool": "submit_solution", "args": {"code": "def solve(x0, x1):\n    return ((x0 ^ 90) + (x1 * 3)) & 0xFFFFFFFF"}}
// Mode B:
{"tool": "submit_solution", "args": {"inputs": [419, 1024]}}
```

**Budgets by Tier:**

| Tier | Dynamic Probe Budget `B` | Max `inspect_disasm` | Max Turns `T_max` |
|---|---|---|---|
| Easy | 6 | 4 | 10 |
| Medium | 8 | 6 | 12 |
| Hard / OOD | 10 | 8 | 14 |

---

### 2.4 Concrete Example Trajectory (`spec_recovery`, Medium)

**Hidden Ground-Truth Spec:** `solve(x0, x1) = ((x0 ^ 0x5A) + (x1 * 3)) & 0xFFFFFFFF`  
**Applied Passes:** `const_unfold` + `opaque_pred` + `dead_code`

**Turn 0 (Environment → Agent):**
```text
[TASK] mode=spec_recovery | arity=2 (R0=x0, R1=x1) | domain=uint32 | insns=22 | probe_budget=8 | max_turns=12
[DISASM 0..22]
00: LOADI R4, 0x33
01: LOADI R5, 0x69
02: XOR   R4, R4, R5       ; unfolded constant 0x5A
03: XOR   R2, R0, R4       ; R2 = x0 ^ 0x5A
04: LOADI R6, 1
05: ADD   R7, R0, R6       ; R7 = x0 + 1
06: MUL   R7, R0, R7       ; R7 = x0 * (x0 + 1)
07: AND   R7, R7, R6       ; R7 = (x0*(x0+1)) & 1  (always 0!)
08: JNZ   R7, 15           ; opaque predicate -> dead block at 15
09: LOADI R5, 3
10: MUL   R3, R1, R5       ; R3 = x1 * 3
11: ADD   R0, R2, R3       ; R0 = (x0 ^ 0x5A) + (x1 * 3)
12: LOADI R6, 0xDEADBEEF   ; dead code
13: XOR   R6, R6, R1       ; dead code
14: HALT  0
15: MUL   R0, R0, R1       ; unreachable decoy block
16: SUB   R0, R0, R2
17: HALT  0
```

**Turn 1 (Agent → Environment):**
```text
<think>
Lines 00-02 compute R4 = 0x33 ^ 0x69 = 0x5A, then R2 = x0 ^ 0x5A.
Lines 04-08 compute (x0 * (x0 + 1)) & 1. Since consecutive integers have opposite parity, the product is always even, so R7 is always 0 and JNZ at 08 is never taken (lines 15-17 are dead).
Lines 09-11 compute R3 = x1 * 3 and R0 = R2 + R3. Lines 12-13 only write to R6, which is unused before HALT 0.
Let me verify with two differential probes: (0, 0) should give 0x5A=90, and (0, 1) should give 93.
</think>
<tool_call>{"tool": "run_vm", "args": {"inputs": [0, 0]}}</tool_call>
```
**Env Response:** `{"halted": true, "exit_code": 0, "return_val": 90, "steps": 15, "final_pc": 14, "unique_pcs": 15, "last_branch_pc": 8, "probes_left": 7}`

**Turn 2 (Agent → Environment):**
```text
<think>
f(0, 0) = 90 = 0x5A, and final_pc=14 confirms the branch at PC 8 was not taken. Let's test (1, 10) to check both x0 XOR and x1*3: (1 ^ 90) + 30 = 91 + 30 = 121.
</think>
<tool_call>{"tool": "run_vm", "args": {"inputs": [1, 10]}}</tool_call>
```
**Env Response:** `{"halted": true, "exit_code": 0, "return_val": 121, "steps": 15, "final_pc": 14, "unique_pcs": 15, "last_branch_pc": 8, "probes_left": 6}`

**Turn 3 (Agent → Environment):**
```text
<think>
Matches 121 exactly. Ready to submit the clean deobfuscated Python specification.
</think>
<tool_call>{"tool": "submit_solution", "args": {"code": "def solve(x0, x1):\n    return ((x0 ^ 0x5A) + (x1 * 3)) & 0xFFFFFFFF"}}</tool_call>
```
**Verifier Output:** `verified=True (64/64 tests + Z3 UNSAT equivalence proof in 2.8ms) | R_correct=1.0, R_format=0.0, R_eff=0.2*(1 - 2/8)=0.15 | R_total=1.15`

---

## 3. Procedural Generation & Difficulty Curriculum

### 3.1 Clean Program Synthesis (AST → `ArchVM`)
**Mode A (`spec_recovery`) AST Grammar:**
- Leaves: input variables `x0..x_{k-1}`, `uint32` constants (small constants `0..255` + occasional 16/32-bit masks).
- Expressions: `ADD`, `SUB`, `MUL` (by constant or var), `XOR`, `AND`, `OR`, `SHL`/`SHR` (by `1..7`), `MOD` (by small nonzero constant `3..31`).
- Statements: sequential lets, `If(Compare(expr, const), then_expr, else_expr)`, and (Hard/OOD) bounded small loops (`for i in range(N)` with `N ∈ {2, 3, 4}`).
- **Non-Degeneracy Filter:** Reject generated ASTs whose output is constant across 32 random inputs or independent of any declared input variable `x_i`.

**Mode B (`trigger_synthesis`) Witness-First Synthesis:**
To guarantee 100% solvability without needing an expensive solver during generation:
1. Sample a secret witness `w = (w0, ..., w_{k-1})` in a controlled domain (e.g., `0..65535` for Easy/Medium, `0..2^20` for Hard so brute-force guessing is impossible, while algebraic/watchpoint recovery is clean).
2. Generate `m ∈ {2, 3, 4}` invertible/structured constraint expressions `g_j(x)` (e.g., linear/affine mod `2^32`, XOR masks, bitfield slices, simple Feistel-like mix).
3. Compute target constants `t_j = g_j(w)` and compile nested guards: `if g_1(x) == t_1 and g_2(x) == t_2 ...: HALT 1 else: HALT 0`.
4. Optionally inject 1–2 **decoy `HALT 1` branches** guarded by always-false opaque predicates.

### 3.2 Five Composable Semantics-Preserving Obfuscation Passes
All passes operate on an intermediate basic-block CFG (`IRProgram`) before lowering to flat `ArchVM` bytecode, and every pass is unit-tested via differential fuzzing (10,000 random programs × 64 inputs = 0 mismatches):

1. **`reg_rename` (Register Renaming & Copy Insertion):** Randomly permutes temporary register assignments across blocks and inserts harmless `MOV` chains.
2. **`const_unfold` (Constant Unfolding & MBA Substitution):**
   - Replaces `LOADI r, C` with 2–3 instruction identities: `C = (A ^ B)`, `C = (A + B) & MASK32`, or `C = (A * K + B) & MASK32`.
   - With probability `p`, replaces `ADD dst, a, b` with Mixed Boolean-Arithmetic (MBA) equivalent `(a ^ b) + ((a & b) << 1)`, or `XOR` with `(a | b) - (a & b)`.
3. **`dead_code` (Dead Code & Bogus Block Injection):**
   - Inserts non-interfering instructions writing to dead registers (computed via backward liveness analysis) and unused `MEM` slots.
   - Inserts unreachable decoy blocks (including decoy `HALT 1` in Mode B).
4. **`opaque_pred` (Opaque Predicates):**
   - Injects always-true or always-false branches using `uint32` invariants:
     - `(x * (x + 1)) & 1 == 0` (always true)
     - `(x | (x ^ 0xFFFFFFFF)) == 0xFFFFFFFF` (always true)
     - `((x ^ y) ^ y) == x` (always true)
     - `((x & 1) + (x & 1)) == 1` (always false)
   - Routes the untaken edge to a plausible-looking bogus computation block.
5. **`cff` (Control-Flow Flattening):**
   - Assigns each basic block a unique encoded state ID `s_i` in a dedicated state register `R_state`.
   - Wraps all blocks in a central dispatcher loop (`JZ`/`JLT` ladder checking `R_state`), updating `R_state` at the end of each block and jumping back to `dispatch_pc`.

### 3.3 Difficulty Curriculum & OOD Generalization Splits

| Split / Tier | Mode Mix | Arity `k` | AST Depth | Obfuscation Passes | Approx. Insns |
|---|---|---|---|---|---|
| **Train — Tier 0 (Easy)** | 50% A / 50% B | 1–2 | 2–3 | 0–1 pass from `{reg_rename, dead_code}` | 10–25 |
| **Train — Tier 1 (Medium)** | 50% A / 50% B | 2–3 | 3–4 | 2 passes from `{reg_rename, dead_code, const_unfold, opaque_pred}` | 25–60 |
| **Train — Tier 2 (Hard)** | 50% A / 50% B | 2–3 | 4–5 | 2 passes including `cff` (e.g., `cff + dead_code`, `cff + reg_rename`) | 55–110 |
| **Eval — ID (Held-out seeds)** | 50% A / 50% B | 1–3 | 2–5 | Same pass distributions as Tiers 0–2 | 10–110 |
| **Eval — OOD-Depth** | 50% A / 50% B | 2–3 | 4–5 | **3–4 stacked passes** (never seen in train) | 90–180 |
| **Eval — OOD-Combo** | 50% A / 50% B | 2–4 | 4–6 | Unseen combos: `cff + opaque_pred + const_unfold` | 100–200 |

**Deterministic Seeding:** Every episode is uniquely identified by `(split, tier, episode_id)`. Seed is derived via `int.from_bytes(hashlib.blake2b(f"{split}:{tier}:{episode_id}".encode(), digest_size=8).digest(), "little")` into `np.random.Generator(np.random.PCG64(seed))`, guaranteeing zero train/eval leakage and bit-for-bit reproducibility.

---

## 4. Verifier & Reward Design (Anti-Reward-Hacking)

### 4.1 Fast (<5ms) Deterministic Verification Pipeline

**Mode A (`spec_recovery`) — 3-Stage Verifier:**
1. **Static AST Safety & Anti-Cheat Gate (`<0.3ms`):**
   - Parse submitted Python string with `ast.parse`.
   - Enforce single top-level `def solve(x0, ..., x_{k-1}):` with exact arity `k`.
   - **AST Node Whitelist:** Allow only `Module`, `FunctionDef`, `arguments`, `arg`, `Return`, `Assign`, `AugAssign`, `If`, `IfExp`, `BinOp`, `UnaryOp`, `BoolOp`, `Compare`, `Name`, `Constant`, `Load`, `Store`, plus arithmetic/bitwise/comparison ops. **Ban** `Import`, `ImportFrom`, `Call` (except optional `min`/`max`/`abs`), `Attribute`, `Subscript`, `Dict`, `List`, `Tuple`, `Set`, `While`, `For` (unless bounded constant range `<= 8`), `Lambda`, `Global`.
   - **Anti-Transpilation & Anti-Lookup-Table Caps:**
     - `ast_node_count <= max(2.5 * clean_ast_nodes + 20, 45)` — prevents memorizing probed I/O pairs in massive `if/elif` chains *and* prevents mechanically translating dead code / flattened VM loops instead of deobfuscating.
     - Max `If`/`IfExp` count `<= clean_if_count + 3`.
2. **Tiered Differential Execution (`<1.5ms`):**
   - Compile AST and `exec` in an isolated namespace (`{"__builtins__": {}}`).
   - Run on **64 deterministic, unprobed test vectors** (never shown to the agent):
     - **16 Edge Cases:** `0`, `1`, `2`, `0xFFFFFFFF`, `0x7FFFFFFF`, `0x80000000`, `0x55555555`, `0xAAAAAAAA`, powers of 2.
     - **16 Boundary Vectors:** `c - 1, c, c + 1` for every branch threshold constant `c` extracted from the ground-truth clean AST.
     - **32 Fresh Random `uint32` Vectors:** Seeded from `(episode_seed, "verifier_tests")` so they are strictly disjoint from any inputs the agent probed.
   - Compare `(candidate(*x) & 0xFFFFFFFF) == vm_run(program, x).return_val` on all 64 vectors; short-circuit on first mismatch.
3. **Optional Z3 Formal Equivalence Proof (`~1–15ms`, Eval + High-Tier Audit):**
   - Translate both the ground-truth clean AST and the candidate Python AST into Z3 `BitVec(32)` expressions.
   - Query `s.add(spec_bv(X) != cand_bv(X))` with `timeout=100ms`: `UNSAT` certifies mathematical equivalence over all `2^(32k)` inputs; `SAT` yields a concrete counterexample.
   - *Practical split:* Use Stage 1 + Stage 2 (`<2ms`) during online RL training rollouts; run Stage 1 + Stage 2 + Stage 3 (Z3) on all validation/OOD benchmarks and on a 10% audit sample of training episodes to confirm 0% false-positive rate.

**Mode B (`trigger_synthesis`) Verifier (`<0.2ms`):**
- Validate submitted `inputs` is a list of `k` integers in `[0, 0xFFFFFFFF]`.
- Execute `ArchVM.run(program, inputs)` and return `True` iff `halted == True and exit_code == 1`.

### 4.2 Reward Function & Anti-Reward-Hacking Safeguards

$$R_{\text{total}} = R_{\text{correct}} + R_{\text{format}} + R_{\text{eff}}$$

- $R_{\text{correct}} \in \{0.0, 1.0\}$: Binary ground-truth verification (strictly binary in main runs to avoid partial-credit reward hacking; continuous `pass_frac` tested only as an ablation).
- $R_{\text{format}} \in \{-0.1, 0.0\}$: `-0.1` if the episode ends without a valid `submit_solution` call (timeout/budget exhaustion or malformed JSON/AST syntax error), `0.0` otherwise.
- $R_{\text{eff}} = \mathbb{I}[R_{\text{correct}} = 1.0] \cdot 0.2 \cdot \left(1 - \frac{\text{probes\_used}}{B}\right)$: **Strictly gated on `R_correct == 1.0`** so the policy cannot farm efficiency bonuses by submitting garbage on Turn 1.

| Potential Reward Hack | Mitigation |
|---|---|
| **Lookup-table memorization** of probed `(x, y)` pairs | AST bans `Dict`/`List`/`Subscript`, caps `If` count & total AST nodes, and verifies on 64 fresh unprobed vectors + Z3. |
| **Efficiency-bonus farming** (submit immediately with 0 probes) | $R_{\text{eff}}$ is multiplied by $\mathbb{I}[R_{\text{correct}} = 1.0]$. |
| **Verbatim VM transpilation** (no real deobfuscation) | AST node budget `<= 2.5 * clean_nodes + 20` rejects bloated translations of flattened/dead-code programs. |
| **Sandbox escape / DoS** in submitted Python | Strict AST whitelist + empty `__builtins__` + banned `While`/unbounded loops + per-call timeout. |
| **Observation imitation** during RL | Assistant-only loss masking (`loss_mask = 0` on all tool response tokens). |

---

## 5. Software Architecture & Repo Structure

```text
bytecode-archaeology-rl/
├── PLAN.md
├── pyproject.toml                  # uv / pip deps: numpy, z3-solver, pytest, datasets, verifiers
├── src/
│   └── bytecode_arch/
│       ├── __init__.py
│       ├── vm/
│       │   ├── isa.py              # 18-opcode enum, Instruction dataclass, disassembler
│       │   ├── engine.py           # Fast pure-Python ArchVM.run() + watchpoint tracer
│       │   └── fast_engine.pyx     # Optional Cython drop-in (~10x speedup if needed)
│       ├── gen/
│       │   ├── ast_nodes.py        # Clean expression/stmt AST + Python pretty-printer + Z3 emitter
│       │   ├── synth.py            # Procedural generators for Mode A & witness-first Mode B
│       │   ├── compiler.py         # Clean AST -> IRProgram (CFG) -> flat ArchVM bytecode
│       │   ├── obfuscate.py        # 5 composable passes: reg_rename, const_unfold, dead_code, opaque_pred, cff
│       │   └── curriculum.py       # Deterministic seeding + Tier 0/1/2/OOD task factory
│       ├── verify/
│       │   ├── ast_guard.py        # Static AST whitelist, complexity cap, sandboxed exec
│       │   ├── z3_equiv.py         # Python AST -> Z3 BitVec(32) equivalence prover
│       │   └── verifier.py         # Unified Mode A & Mode B verifier + reward calculator
│       ├── env/
│       │   ├── protocol.py         # Prompt templates, <tool_call> JSON parser, observation formatter
│       │   ├── gym_env.py          # Standalone Gymnasium-style MultiTurnEnv
│       │   ├── verifiers_adapter.py# Adapter for Prime Intellect `verifiers` (MultiTurnEnv)
│       │   └── verl_adapter.py     # Adapter for `verl` MultiTurnAgentLoop / BaseInteraction
│       └── eval/
│           ├── build_datasets.py   # Deterministic JSONL generator for train/ID-eval/OOD-eval
│           ├── run_eval.py         # vLLM / API evaluator logging trajectories & metrics
│           └── analyze.py          # Emergent behavior classifier (differential probing, etc.)
├── configs/
│   ├── grpo_qwen3_4b_verl.yaml     # verl multi-turn GRPO config (1x A100 80GB)
│   └── grpo_qwen25_3b_prime.toml   # prime-rl / verifiers config (1x A100 80GB)
├── scripts/
│   ├── bench_vm_verifier.py        # Throughput & <5ms latency benchmark
│   └── train_grpo.sh               # Launch script for 1x A100 training
└── tests/
    ├── test_vm.py                  # Opcode semantics, wrapping, MAX_STEPS termination
    ├── test_obfuscation.py         # 10,000-program differential equivalence fuzz test
    ├── test_verifier.py            # Anti-cheat AST guard, Z3 prover, <5ms speed test
    └── test_env_rollout.py         # Full multi-turn trajectory & adapter smoke tests
```

**Performance Target:**
- In pure Python, using flat tuple instructions `(op, a, b, c)` and local variable bindings inside `ArchVM.run()`, a 100-step VM execution takes **~0.04ms** (~2.5M instructions/sec).
- Running 64 verification test vectors takes **~2.5ms** total in pure Python — already well under the 5ms target without even requiring Cython (though `fast_engine.pyx` is a clean 100-line drop-in if batch sizes scale up).

---

## 6. RL Training & Compute Plan (1× A100 80GB)

### 6.1 Base Model Choices
- **Primary Model:** `Qwen/Qwen3-4B` (or `Qwen/Qwen2.5-Coder-3B-Instruct`). Both have strong code + tool-calling priors, fit comfortably with colocated vLLM + actor on a single A100 80GB, and show rapid RLVR gains within 100–150 steps.
- **Fast Debug / Ablation Model:** `Qwen/Qwen2.5-Coder-1.5B-Instruct` (or `Qwen/Qwen3-1.7B`) for 30-minute ablation sweeps.

### 6.2 Multi-Turn RLVR Setup (GRPO + Observation Masking)
- **Framework:** `verl` (async multi-turn `AgentLoop`) or `prime-rl` + `verifiers` (`MultiTurnEnv`). Both natively support multi-turn tool execution and token-level loss masking.
- **Observation-Token Loss Masking (Critical):** Maintain a binary token mask `M_t` over the full multi-turn trajectory: `M_t = 1` for assistant `<think>` + `<tool_call>` tokens, `M_t = 0` for system prompt, initial disassembly, and all `<tool_response>` tokens.
- **Algorithmic Refinements:**
  - **Dr. GRPO / DAPO tweaks:** Disable per-group reward std-dev normalization (use `A_i = r_i - mean(r)` to avoid overweighting low-variance groups), use asymmetric clipping (`eps_low = 0.2, eps_high = 0.28` to preserve exploration entropy), and `kl_coef = 0.0` (or `1e-3` if format drifts).
  - **Curriculum Schedule:** Steps `0–40`: 60% Tier 0 / 40% Tier 1; Steps `40–100`: 20% Tier 0 / 50% Tier 1 / 30% Tier 2; Steps `100–150`: 10% Tier 0 / 40% Tier 1 / 50% Tier 2.
  - **Zero-RL vs. Cold-Start SFT:** Run a 50-episode zero-shot format check first. If base model valid tool-call rate `>= 85%`, run **pure RLVR (zero-RL)** — cleaner and higher neolab signal. Only if `< 85%`, run a 15-minute LoRA SFT warmup on 300 rejection-sampled trajectories from Tier 0.

### 6.3 Hyperparameters & 1× A100 80GB Resource Budget

| Parameter | Value (Qwen3-4B / Qwen2.5-Coder-3B) |
|---|---|
| Training Mode | Full-param bf16 w/ grad checkpointing (or LoRA `r=32, alpha=64` for 1.6× speed) |
| Group Size `G` | 8 rollouts per prompt |
| Prompts per Step | 32 prompts (`256` multi-turn trajectories / step) |
| Max Context / Turn Cap | 4,096 tokens / `T_max = 10–12` turns |
| Optimizer / LR | AdamW (8-bit or paged), `lr = 1e-6` (full) / `5e-6` (LoRA), 10-step linear warmup |
| Rollout Sampling | `temperature = 1.0`, `top_p = 0.95` (vLLM colocated, `gpu_memory_utilization = 0.45`) |
| VRAM Footprint | ~36 GB (vLLM KV + weights) + ~28 GB (actor + grads + optimizer) ≈ **64 GB / 80 GB** |
| Throughput | ~1.5–2.5 min/step → **120–150 steps in 3.5–5.5 hours** on 1× A100 80GB |

---

## 7. Experiments, Baselines & Ablations

### 7.1 Experimental Matrix (Fixed 400-Task Eval Suite: 100 Easy, 100 Medium, 100 Hard, 100 OOD)
1. **Zero-Shot Base (Static-Only, `B = 0`):** Disables `run_vm` and `set_watchpoint`; measures pure static deobfuscation ceiling of the base model.
2. **Zero-Shot Base (Static + Dynamic, `B = 8`):** Base model with full tool access.
3. **Single-Turn RLVR (`B = 0`):** Trained with GRPO on static disassembly only — isolates the value of multi-turn active probing.
4. **SFT-Only Baseline:** Supervised fine-tuning on 500 rejection-sampled successful trajectories — contrasts imitation vs. RL exploration.
5. **Multi-Turn RLVR (Full System, `B = 8`):** Multi-turn GRPO with curriculum and efficiency-gated reward.
6. **Ablation — Reward Shaping:** Binary $R_{\text{correct}}$ vs. partial-credit `pass_frac` (expected finding: partial credit induces overfitting to common inputs / weaker OOD).
7. **Frontier Reference (Optional, 100-task subset):** Claude / Gemini / GPT-4o zero-shot with tools to contextualize the 3B/4B RLVR model's performance.

### 7.2 Core Metrics
- **Mode A:** Functional Equivalence `Pass@1` (Z3-verified), Mean AST Conciseness Ratio (`cand_nodes / clean_nodes`).
- **Mode B:** Flag-Trigger Rate (`Pass@1`).
- **Probe Efficiency:** Mean probes used on solved tasks; **Accuracy vs. Probe Budget Curve** (`B ∈ {0, 1, 2, 4, 8}`).
- **OOD Generalization:** `Pass@1` gap between ID (0–2 passes) and OOD-Depth (3–4 passes) / OOD-Combo (`cff + opaque_pred + const_unfold`).

### 7.3 Emergent Behaviors to Quantify & Inspect
Write a lightweight trajectory analyzer (`eval/analyze.py`) to track behavioral shifts from Step 0 → Step 150:
- **Differential Probing Rate:** Fraction of consecutive `run_vm` calls that differ in only 1 input coordinate or by a single bit/delta (`x` vs `x + 1` or `x ^ (1 << k)`).
- **Dead-Code Immunity:** Fraction of `set_watchpoint` PCs placed on *live* basic blocks vs. unreachable/dead blocks.
- **Opaque Predicate Collapse:** Frequency of the agent identifying always-true/false guards in `<think>` without spending a probe on the dead branch.
- **Adaptive Probe Allocation:** Correlation between episode obfuscation depth and number of probes used (smart models spend ~1–2 probes on Easy and ~6–8 on Hard).

---

## 8. Step-by-Step Implementation Roadmap (10-Day Plan)

| Day | Milestone | Concrete Deliverables | Unit Tests & Sanity Checks |
|---|---|---|---|
| **Day 1** | **VM & ISA** | `isa.py`, `engine.py` (18 opcodes, watchpoints, disassembler, `MAX_STEPS`). | `pytest tests/test_vm.py`: test `uint32` wraparound, `MOD` by 0, shift masking `& 31`, watchpoint hit truncation, infinite loop termination. |
| **Day 2** | **AST & Compiler** | `ast_nodes.py`, `synth.py` (Mode A + witness-first Mode B), `compiler.py`. | Compile 1,000 random Mode A & B programs; verify compiled VM matches Python AST evaluator 100% and Mode B witness hits `HALT 1` 100%. |
| **Day 3** | **Obfuscation Passes** | `obfuscate.py` (`reg_rename`, `const_unfold`, `dead_code`, `opaque_pred`, `cff`) + `curriculum.py`. | `pytest tests/test_obfuscation.py`: **10,000-program differential fuzz test** across all single & stacked passes (must achieve 0/10,000 mismatches). |
| **Day 4** | **Verifier & Z3** | `ast_guard.py`, `z3_equiv.py`, `verifier.py`, `bench_vm_verifier.py`. | `pytest tests/test_verifier.py`: test adversarial cheats (lookup tables, `import os`, `while True`, verbatim bloated code) are rejected; confirm `<5ms` mean verification latency. |
| **Day 5** | **Multi-Turn Env & Adapters** | `protocol.py`, `gym_env.py`, `verifiers_adapter.py`, `verl_adapter.py`, `build_datasets.py`. | `pytest tests/test_env_rollout.py`: run scripted oracle agent through all 4 tools; verify deterministic dataset splits (zero seed overlap between train & OOD). |
| **Day 6** | **Zero-Shot Baselines** | `run_eval.py`; run Base Model (`B=0` & `B=8`) on 400-task eval suite. | Inspect 20 raw failure trajectories manually; tune system prompt / disasm formatting if format-error rate > 15%. |
| **Day 7** | **RL Pipeline Sanity Check** | Configure `verl` / `prime-rl` GRPO config; verify observation loss masking. | **Overfit sanity check:** run 20 GRPO steps on 64 Tier-0 tasks; verify reward climbs monotonically, KL stays sane, and `loss_mask == 0` on all `<tool_response>` tokens. |
| **Day 8** | **Main Multi-Turn RLVR Run** | Launch full 150-step curriculum GRPO run on 1× A100 (~4–5 hrs). | Monitor W&B: reward curve, valid format rate, mean probes used, response length, entropy. Save checkpoints every 25 steps. |
| **Day 9** | **Ablations & OOD Eval** | Run Single-Turn RLVR (`B=0`) and SFT baselines (~2–3 hrs total); evaluate all checkpoints on ID + OOD-Depth + OOD-Combo + Z3 audit. | Run `analyze.py` to compute differential probing, dead-code immunity, and probe-budget curves. |
| **Day 10** | **Plots, Blog & Repo Polish** | Generate publication-grade plots, clean `README.md`, release open-source repo + eval dataset. | End-to-end fresh-clone reproduction check of `pytest` and eval script. |

---

## 9. Portfolio Packaging

### 9.1 Resume Bullet Templates
- **Systems + RL Framing:** *Built **Bytecode Archaeology**, an open-source multi-turn RLVR environment for reverse-engineering obfuscated 32-bit VM bytecode (18-opcode ISA, 5 composable obfuscation passes including control-flow flattening & MBA, <3ms fuzz + Z3 `BitVec` equivalence verifier); trained Qwen3-4B via multi-turn GRPO on 1× A100, improving OOD 3–4 pass deobfuscation Pass@1 from X% to Y% (+Z pts) over static-only RLVR.*
- **Anti-Reward-Hacking Framing:** *Engineered a sandboxed AST-guard + Z3 formal equivalence verifier and probe-budgeted dynamic instrumentation API (`run_vm`, `set_watchpoint`), eliminating lookup-table memorization and efficiency-bonus hacking while inducing emergent differential probing (+W% increase in single-bit/delta queries).*

### 9.2 Key Plots for Technical Blog Post & README
1. **Learning Curves (Reward & Pass@1 vs. RL Step):** Multi-turn RLVR vs. Single-Turn Static RLVR vs. SFT baseline across Easy / Medium / Hard.
2. **OOD Compositional Generalization Bar Chart:** Trained on 0–2 obfuscation passes, tested on 3–4 stacked passes (`OOD-Depth`) and unseen `cff + opaque_pred + const_unfold` (`OOD-Combo`).
3. **Accuracy vs. Dynamic Probe Budget (`B ∈ {0, 1, 2, 4, 8}`):** Demonstrates monotonic test-time scaling via active dynamic experimentation.
4. **Emergent Strategy Evolution:** Dual-axis plot showing Differential Probing Rate and Live-Block Watchpoint Precision rising over GRPO training steps.
5. **Annotated Trajectory Showcase:** Side-by-side comparison of Base Model (wastes probes on dead code / fails flattened CFG) vs. RLVR Model (spots opaque predicate, drops watchpoint at post-dispatcher PC, recovers clean spec in 2 probes).

### 9.3 Interview Talking Points (Neolab Deep-Dives)
- **Why custom VM instead of x86/Docker?** *"Real x86 + GDB gives ~2–5 episodes/sec and noisy crashes; `ArchVM` preserves the core algorithmic bottlenecks—control-flow flattening, opaque predicates, MBA arithmetic, and budgeted dynamic probing—at >500 verifications/sec with formal Z3 ground truth, letting me iterate on multi-turn RLVR credit assignment on a single A100."*
- **How did you prevent reward hacking?** Walk through the three failure modes you caught or designed against: (1) lookup-table `if/elif` chains memorizing probed pairs, (2) verbatim VM transpilation failing to actually deobfuscate, and (3) ungated efficiency bonuses causing Turn-1 surrender.
- **Why observation-token loss masking & Dr. GRPO?** Explain how unmasked tool responses corrupt gradients on environment tokens, and how removing std-dev normalization prevents degenerate short/long trajectory collapse in multi-turn rollouts.
- **How does this scale to real-world cyber/code agents?** Discuss lifting the exact same multi-turn observation-action loop (`inspect_disasm`, `run`, `watchpoint`, `submit`) to WASM / LLVM IR / stripped ELF binaries using QEMU/Unicorn + angr/Triton.
