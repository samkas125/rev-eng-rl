# cython: language_level=3
# cython: boundscheck=False
# cython: wraparound=False
# cython: cdivision=True
"""Optional Cython drop-in for ultra-fast ArchVM verification."""

from libc.stdint cimport int64_t, uint32_t


def run_fast_cy(program, inputs, int max_steps=512):
    """Cython fast verifier path returning (halted, exit_code, return_val)."""
    cdef int arity = program.arity
    if arity < 0 or arity > 8:
        raise ValueError(f"Invalid program arity {arity}; expected 0..8")
    if len(inputs) != arity:
        raise ValueError(f"Expected {arity} inputs, got {len(inputs)}")

    cdef uint32_t regs[8]
    cdef uint32_t mem[64]
    cdef int i

    for i in range(8):
        regs[i] = 0
    for i in range(arity):
        regs[i] = <uint32_t>(<int64_t>inputs[i] & 0xFFFFFFFF)
    for i in range(64):
        mem[i] = 0

    insns = program.fast_insns
    cdef int n_insns = len(insns)
    cdef int pc = 0
    cdef int steps = 0
    cdef int op, a, b, c
    cdef uint32_t rc
    cdef int64_t addr

    while True:
        if pc < 0 or pc >= n_insns:
            return (False, -2, <int>regs[0])
        if steps >= max_steps:
            return (False, -1, <int>regs[0])

        steps += 1
        insn = insns[pc]
        op = <int>insn[0]
        a = <int>insn[1]
        b = <int>insn[2]
        c = <int>insn[3]

        if op == 0:  # MOV
            regs[a] = regs[b]
            pc += 1
        elif op == 1:  # LOADI
            regs[a] = <uint32_t>(<int64_t>b & 0xFFFFFFFF)
            pc += 1
        elif op == 2:  # LOAD
            addr = (<int64_t>regs[b] + <int64_t>c) & 63
            regs[a] = mem[addr]
            pc += 1
        elif op == 3:  # STORE
            addr = (<int64_t>regs[a] + <int64_t>b) & 63
            mem[addr] = regs[c]
            pc += 1
        elif op == 4:  # ADD
            regs[a] = regs[b] + regs[c]
            pc += 1
        elif op == 5:  # SUB
            regs[a] = regs[b] - regs[c]
            pc += 1
        elif op == 6:  # MUL
            regs[a] = regs[b] * regs[c]
            pc += 1
        elif op == 7:  # MOD
            rc = regs[c]
            regs[a] = (regs[b] % rc) if rc != 0 else 0
            pc += 1
        elif op == 8:  # XOR
            regs[a] = regs[b] ^ regs[c]
            pc += 1
        elif op == 9:  # AND
            regs[a] = regs[b] & regs[c]
            pc += 1
        elif op == 10:  # OR
            regs[a] = regs[b] | regs[c]
            pc += 1
        elif op == 11:  # SHL
            regs[a] = regs[b] << (regs[c] & 31)
            pc += 1
        elif op == 12:  # SHR
            regs[a] = regs[b] >> (regs[c] & 31)
            pc += 1
        elif op == 13:  # JMP
            pc = a
        elif op == 14:  # JZ
            pc = b if regs[a] == 0 else pc + 1
        elif op == 15:  # JNZ
            pc = b if regs[a] != 0 else pc + 1
        elif op == 16:  # JLT
            pc = c if regs[a] < regs[b] else pc + 1
        elif op == 17:  # HALT
            return (True, a, <int>regs[0])
        else:
            raise ValueError(f"Invalid opcode: {op}")
