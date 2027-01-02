"""A card PyTorch reaches by ``torch.cuda``, whoever made it: what NVIDIA's cards and AMD's are asked alike."""

from __future__ import annotations

import os

from .base import Maker


class ThroughCuda(Maker):
    """A card reached by ``torch.cuda``: NVIDIA's, and AMD's where PyTorch was built for ROCm, which gives its cards
    that module too, with the same names in it. What is asked of the module alike for both is here, so that neither
    maker's class has it from the other's and one can be changed without the other. What is a maker's own (its
    kernels, its library's product of bytes, what its cards were timed with) is in its class; so is ``ROUNDED_BY``,
    the word in the environment that sets its library to round products to fewer bits, which ``exact`` reads: each
    library has one of its own, and there is none to give here."""

    records = True
    fuses = True

    def exact(self) -> None:
        if self.t.backends.cuda.matmul.allow_tf32:
            raise ValueError("products on this card are set to round to fewer bits than 32-bit floating point holds (allow_tf32): the sums would not be exact")
        if os.environ.get(self.ROUNDED_BY, "0") not in ("", "0"):
            raise ValueError(f"products on this card are set to round to fewer bits than 32-bit floating point holds ({self.ROUNDED_BY}): "
                             "the sums would not be exact")

    def memory(self, device):
        return self.t.cuda.mem_get_info(device)

    def held(self, device=None) -> int:
        return self.t.cuda.memory_reserved(device)

    def used(self, device=None) -> int:
        return self.t.cuda.memory_allocated(device)

    def give_back(self) -> None:
        self.t.cuda.empty_cache()

    def wait(self) -> None:
        self.t.cuda.synchronize()

    def new_recording(self):
        return self.t.cuda.CUDAGraph()

    def recording_into(self, recording):
        return self.t.cuda.graph(recording)

    def kernel_from_text(self, code: str, results: int, named: dict):
        from torch.cuda.jiterator import _create_jit_fn, _create_multi_output_jit_fn

        if self.kernel_prelude():  # (the text is one function and nothing may stand before it: said where its body begins)
            head, body = code.split("{", 1)
            code = head + "{\n" + self.kernel_prelude() + body
        return _create_jit_fn(code, **named) if results == 1 else _create_multi_output_jit_fn(code, results, **named)

    def kernels_from_text(self) -> tuple[bool, str]:
        try:
            from torch.cuda import jiterator
        except ImportError as error:
            return False, f"this PyTorch has no jiterator ({error})"
        if not hasattr(jiterator, "_create_jit_fn"):
            return False, "this PyTorch's jiterator has no way to make a kernel from text"
        return True, ""

    def compile_kernel(self, source: str, name: str):
        return self.t.cuda._compile_kernel(self.kernel_prelude() + source, name)

    def own_kernels(self, device):
        from ..whole.card_own import OwnKernels
        from ..whole.card_several import SeveralAtOnce

        # (the kernel that reads a row's weights once for several positions before the others: its text is compiled by itself, and where it cannot be made the others are as they were)
        return SeveralAtOnce.here(OwnKernels.here(self.t, device, self), self.t, device, self)

    def available(self) -> bool:
        return self.t.cuda.is_available()

    def count(self) -> int:
        return self.t.cuda.device_count()

    def device_name(self, number: int) -> str:
        return self.t.cuda.get_device_name(number)

    def capability(self, number: int) -> list[int]:
        return list(self.t.cuda.get_device_capability(number))

    def integrated(self, number: int) -> bool:
        return bool(getattr(self.t.cuda.get_device_properties(number), "is_integrated", False))
