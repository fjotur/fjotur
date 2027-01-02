"""Kernel text that the kernels of more than one maker begin with."""

# What a kernel reads of a row for run r of a super-block of six-bit weights (``reference/runs.six_bits``: 128 bytes
# of two nibbles, then 64 of four pairs of bits; ``m`` the super-block's 48 words) at word q of the run's eight: the
# four weights as signed bytes, as ``card_several.SIXES`` makes them (six bits with the top bit set, less 32, the
# top bit turned over: -32..31).
SIX_BITS_AS_BYTES = r"""
#define SIX_BITS_AS_BYTES(m, r, q) ((int)(((((((unsigned)(m)[16 * ((r) / 4) + 8 * ((r) & 1) + (q)] >> (4 * ((r) >> 1 & 1))) & 0x0f0f0f0fu) \
    | ((((unsigned)(m)[32 + 8 * ((r) / 4) + (q)] >> (2 * ((r) & 3))) & 0x03030303u) << 4)) | 0x80808080u) - 0x20202020u) ^ 0x80808080u))
"""

THREE_BITS_AS_BYTES = r"""
#define THREE_BITS_AS_BYTES(m, r, q) ((int)(((((((unsigned)(m)[8 + 8 * ((r) / 4) + (q)] >> (2 * ((r) & 3))) & 0x03030303u) \
    | ((((unsigned)(m)[(q)] >> (r)) & 0x01010101u) << 2)) | 0x80808080u) - 0x04040404u) ^ 0x80808080u))
"""
