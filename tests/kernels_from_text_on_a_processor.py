"""A card maker for the tests that makes the kernels of runs of small steps (``card_fused.KERNELS``) from the same
text a card's compiler is given, compiled for this processor: so a core that goes by those kernels
(``card_fused.Fused``) is set against the spec on a machine without a card, each form of a model's steps before a
card ever computes it. The kernels written by hand come from ``kernels_on_a_processor``.

A kernel's text is one function over one number of each tensor; here it is called once for every place of the
tensors brought to one shape, as a card calls it. What a card does that this does not: run the places side by
side, and compile the text with its own compiler (which may read a word differently: a model is still set
against the spec on the card itself before it is served there)."""

import ctypes
import functools
import pathlib
import re
import subprocess
import tempfile

import kernels_on_a_processor

from fjotur.engines import makers
from fjotur.engines.whole import forward

# What a card's compiler has and this one has not: the product of four pairs of bytes, added to a sum.
BEFORE = """#include <cmath>
static inline int __dp4a(int a, int b, int sum) {
    const signed char* x = (const signed char*)&a; const signed char* y = (const signed char*)&b;
    return sum + x[0] * y[0] + x[1] * y[1] + x[2] * y[2] + x[3] * y[3]; }
"""
SAID = re.compile(r"template <typename T> T (\w+)\(([^)]*)\)")
TYPES = {"torch.int64": ("long long", ctypes.c_longlong), "torch.float32": ("float", ctypes.c_float)}


@functools.cache
def _built(code: str, kind: str):
    """The kernel of ``code`` for numbers of ``kind``, compiled: called with how many places there are, where each
    tensor lies, the numbers given by name, and where the result goes."""
    name, taken = SAID.search(code).groups()
    count = len(taken.split(","))
    each = ", ".join(f"in[{n}][i]" for n in range(count))
    text = BEFORE + code + f"""
extern "C" void each_place(long long places, const {kind}* const* in, {kind}* out) {{
    for (long long i = 0; i < places; i++) out[i] = {name}<{kind}>({each}); }}
"""
    folder = pathlib.Path(tempfile.mkdtemp(prefix="kernel_from_text_"))
    compiler, _, system, suffix = forward.compiling()
    (folder / "kernel.cpp").write_text(text)
    subprocess.run([*compiler[:-1], "c++", "-std=c++17", "-O1", "-shared", "-o", str(folder / f"kernel{suffix}"), str(folder / "kernel.cpp"), *system], check=True)
    return ctypes.CDLL(str(folder / f"kernel{suffix}")).each_place, count


class FromTextOnAProcessor(makers.Maker):
    name = "a processor, from the kernels' text"
    fuses = True

    def kernel_from_text(self, code: str, results: int, named: dict):
        if results != 1:
            raise NotImplementedError("a kernel that gives several tensors is not made here")
        t = self.t

        def kernel(*tensors, **given):
            if len({tensor.dtype for tensor in tensors}) != 1:
                raise TypeError(f"a kernel takes tensors of one kind of number, not {[str(tensor.dtype) for tensor in tensors]}")
            kind, as_c = TYPES[str(tensors[0].dtype)]
            each_place, count = _built(code, kind)
            said = {**named, **given}
            assert set(said) == set(named) and len(tensors) + len(named) == count, (sorted(given), len(tensors), count)
            shape = t.broadcast_shapes(*(tensor.shape for tensor in tensors))
            # a number given by name is the same at every place: a tensor of one, read at every place
            spread = [tensor.expand(shape).contiguous() for tensor in tensors] + [t.full(shape, said[key], dtype=tensors[0].dtype) for key in named]
            assert all(tensor.device.type == "cpu" for tensor in spread)
            out = t.empty(shape, dtype=tensors[0].dtype)
            where = (ctypes.c_void_p * count)(*(tensor.data_ptr() for tensor in spread))
            each_place(ctypes.c_longlong(out.numel()), where, ctypes.c_void_p(out.data_ptr()))
            del spread
            return out

        return kernel

    def kernels_from_text(self) -> tuple[bool, str]:
        return True, ""

    def own_kernels(self, device):
        return kernels_on_a_processor.here(self.t)
