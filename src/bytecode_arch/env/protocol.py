"""Prompt templates, observation formatting, and <tool_call> parser for Bytecode Archaeology."""

from __future__ import annotations

from dataclasses import dataclass
import json
import re
from typing import Any

from bytecode_arch.gen.curriculum import TaskSpec
from bytecode_arch.vm.isa import disassemble

SYSTEM_PROMPT: str = """You are an expert reverse engineer analyzing obfuscated ArchVM bytecode.

ArchVM Architecture:
- Registers: 8 unsigned 32-bit registers R0..R7 (all values wrap mod 2^32 via & 0xFFFFFFFF).
- Memory: 64 unsigned 32-bit words MEM[0..63] (addresses wrap via & 63), initialized to 0.
- Calling convention: Inputs x0..x_{k-1} are loaded into R0..R(k-1); remaining registers start at 0.
  - Mode `spec_recovery`: HALT 0 returns R0. Recover an equivalent clean Python function `def solve(x0, ...): ...`.
  - Mode `trigger_synthesis`: HALT 1 signals a hidden trigger reached. Find concrete uint32 inputs `[x0, ...]` that cause HALT 1.
- Opcodes (all arithmetic/comparison is unsigned 32-bit):
  - MOV Rd, Rs          : Rd = Rs
  - LOADI Rd, imm       : Rd = imm & 0xFFFFFFFF
  - LOAD Rd, [Rb + off] : Rd = MEM[(Rb + off) & 63]
  - STORE Ra, off, Rc   : MEM[(Ra + off) & 63] = Rc
  - ADD Rd, Rb, Rc      : Rd = (Rb + Rc) & 0xFFFFFFFF
  - SUB Rd, Rb, Rc      : Rd = (Rb - Rc) & 0xFFFFFFFF
  - MUL Rd, Rb, Rc      : Rd = (Rb * Rc) & 0xFFFFFFFF
  - MOD Rd, Rb, Rc      : Rd = (Rb % Rc) if Rc != 0 else 0
  - XOR Rd, Rb, Rc      : Rd = Rb ^ Rc
  - AND Rd, Rb, Rc      : Rd = Rb & Rc
  - OR Rd, Rb, Rc       : Rd = Rb | Rc
  - SHL Rd, Rb, Rc      : Rd = (Rb << (Rc & 31)) & 0xFFFFFFFF
  - SHR Rd, Rb, Rc      : Rd = Rb >> (Rc & 31)
  - JMP pc              : jump to pc
  - JZ Ra, pc           : if Ra == 0, jump to pc
  - JNZ Ra, pc          : if Ra != 0, jump to pc
  - JLT Ra, Rb, pc      : if Ra < Rb (unsigned), jump to pc
  - HALT code           : terminate execution with exit_code = code

Turn Format:
On every turn, emit your reasoning inside <think>...</think> followed by exactly one <tool_call>{...}</tool_call> JSON object:
1. {"tool": "inspect_disasm", "args": {"start_pc": int, "end_pc": int}}
   - View a static disassembly slice [start_pc, end_pc). Consumes 0 dynamic probes (subject to max_disasm).
2. {"tool": "run_vm", "args": {"inputs": [int, ...]}}
   - Execute ArchVM on concrete uint32 inputs. Consumes 1 dynamic probe.
3. {"tool": "set_watchpoint", "args": {"pc": int, "inputs": [int, ...], "regs": ["R0", ...]}}
   - Execute ArchVM and record watched registers upon arriving at `pc` before executing `pc` (max 8 hits). Consumes 1 dynamic probe.
4. {"tool": "submit_solution", "args": {"code": "def solve(...): ..."}}  (for spec_recovery)
   {"tool": "submit_solution", "args": {"inputs": [int, ...]}}             (for trigger_synthesis)
   - Submit final solution and end the episode. For spec_recovery, `solve` may use pure integer arithmetic, bitwise ops, `min`/`max`/`abs`, `if`/`else`, and bounded `for ... in range(<=8)` (no imports, dicts, lists, or subscripts).
Do NOT wrap <tool_call> in markdown code fences (` ``` `). Emit raw <think>...</think> and <tool_call>...</tool_call> tags only.

Example (2-turn spec_recovery):
Turn 1:
<think>Disassembly computes (x0 + x1) & 0xFFFFFFFF; probe [0, 1] to confirm.</think>
<tool_call>{"tool": "run_vm", "args": {"inputs": [0, 1]}}</tool_call>
Turn 2:
<think>Probe returned r0=1, matching (x0 + x1) & 0xFFFFFFFF. Submitting solve.</think>
<tool_call>{"tool": "submit_solution", "args": {"code": "def solve(x0, x1):\\n    return (x0 + x1) & 0xFFFFFFFF"}}</tool_call>"""

_THINK_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL)
_TOOL_CALL_RE = re.compile(r"<tool_call>(.*?)</tool_call>", re.DOTALL)


@dataclass(frozen=True, slots=True)
class ParsedAction:
    """Structured representation of a single assistant turn."""

    think: str
    tool: str | None
    args: dict[str, Any] | None
    error: str | None


def format_initial_observation(
    task: TaskSpec,
    probe_budget: int | None = None,
    max_turns: int | None = None,
) -> str:
    """Format the Turn-0 task header and initial disassembly slice."""
    n = len(task.program.instructions)
    budget = task.probe_budget if probe_budget is None else int(probe_budget)
    turns = task.max_turns if max_turns is None else int(max_turns)
    reg_map = ", ".join(f"R{i}=x{i}" for i in range(task.arity))
    header = (
        f"[TASK] mode={task.mode} | arity={task.arity} ({reg_map}) | "
        f"domain=uint32 | insns={n} | probe_budget={budget} | "
        f"max_turns={turns} | max_disasm={task.max_disasm}"
    )
    if n <= 48:
        disasm = disassemble(task.program, 0, n)
        return f"{header}\n[DISASM 0..{n}]\n{disasm}"

    disasm = disassemble(task.program, 0, 40)
    return (
        f"{header}\n[DISASM 0..40 of {n}]\n{disasm}\n"
        f"(Use inspect_disasm to view remaining instructions 40..{n}.)"
    )


def parse_action(text: str) -> ParsedAction:
    """Parse optional <think>...</think> and required <tool_call>{...}</tool_call> JSON."""
    if not isinstance(text, str):
        return ParsedAction(
            think="",
            tool=None,
            args=None,
            error=f"Expected string action, got {type(text).__name__}",
        )

    think_matches = _THINK_RE.findall(text)
    think = "\n".join(m.strip() for m in think_matches).strip() if think_matches else ""

    # Strip <think> blocks before extracting <tool_call> so examples inside thinking do not collide.
    stripped = _THINK_RE.sub("", text)
    tool_matches = _TOOL_CALL_RE.findall(stripped)

    if not tool_matches:
        return ParsedAction(
            think=think,
            tool=None,
            args=None,
            error="Missing <tool_call>...</tool_call> block",
        )
    if len(tool_matches) > 1:
        return ParsedAction(
            think=think,
            tool=None,
            args=None,
            error="Multiple <tool_call> blocks found; emit exactly one per turn",
        )

    raw_json = tool_matches[0].strip()
    try:
        payload = json.loads(raw_json)
    except json.JSONDecodeError as exc:
        return ParsedAction(
            think=think,
            tool=None,
            args=None,
            error=f"Malformed JSON inside <tool_call>: {exc}",
        )

    if not isinstance(payload, dict):
        return ParsedAction(
            think=think,
            tool=None,
            args=None,
            error=f"<tool_call> JSON must be an object, got {type(payload).__name__}",
        )

    tool = payload.get("tool")
    if not isinstance(tool, str) or not tool:
        return ParsedAction(
            think=think,
            tool=None,
            args=None,
            error="Missing or non-string 'tool' field in <tool_call> JSON",
        )

    if "args" not in payload:
        args: dict[str, Any] = {}
    else:
        raw_args = payload["args"]
        if not isinstance(raw_args, dict):
            return ParsedAction(
                think=think,
                tool=tool,
                args=None,
                error=f"'args' field must be an object, got {type(raw_args).__name__}",
            )
        args = raw_args

    return ParsedAction(think=think, tool=tool, args=args, error=None)


def format_tool_response(payload: dict[str, Any]) -> str:
    """Serialize a tool response payload inside <tool_response>...</tool_response> tags."""
    return f"<tool_response>{json.dumps(payload, separators=(',', ':'))}</tool_response>"
