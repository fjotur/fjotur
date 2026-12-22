"""Whose runtime a core computes on, and what is asked of it.

A card is reached through PyTorch by a module of its maker's (``torch.cuda`` for NVIDIA's), which tells how much
of the card's memory is free and held, waits for it, hands memory back, may record a pass to play it again, and
may compile a kernel from text. Each maker also has settings that round sums of products to fewer bits than
32-bit floating point holds, and each has its own; the whole-number core's sums are exact only where none of
them is on. So the core asks its maker for all of this and never the module itself: another maker is one more
class here and one more line in ``for_device``, and the core is not changed.

``Nvidia``: NVIDIA's cards, by ``torch.cuda``. ``Amd``: AMD's, by the same module of a PyTorch built for
ROCm, which names its cards ``cuda`` too. ``Intel``: Intel's, by ``torch.xpu``. ``Plain``: PyTorch's device as it is, with no card memory to tell
and nothing recorded or compiled (the processor standing in for a card: the tests, and
``device_hashes.py --card-device cpu``, go by it, through the same code a card goes by).

A maker's cards that have not yet been checked on a real one, on a system, to give what the processor's core
gives, to the bit, are not in ``TRIED`` for that system: ``for_device`` refuses them unless told to take them
all the same (``untried``), so that nobody computes on them before they have been checked. (A maker's runtime
is another program on each system: AMD's on Windows is not what it is on Linux.)
"""

from __future__ import annotations

import os


class Maker:
    """What a core asks of the runtime it computes on. Each method that is not a card's has an answer here
    that means "nothing of that kind": a maker overrides what its cards have."""

    name = "plain"
    records = False  # a pass can be recorded and played back (``new_recording``, ``recording_into``)
    fuses = False  # runs of small steps can be made one kernel each from text (``kernel_from_text``)

    def __init__(self, t) -> None:
        self.t = t  # PyTorch

    def exact(self) -> None:
        """Raise ValueError where a setting of this runtime would round sums of products to fewer bits than
        32-bit floating point holds: the core's sums would then not be exact."""

    def memory(self, device):
        """(bytes free, bytes in all) of the device's own memory, by its driver; None where there is none to tell."""
        return None

    def held(self, device=None) -> int:
        """Bytes PyTorch holds of the device's memory, used or kept to use again."""
        return 0

    def used(self, device=None) -> int:
        """Bytes PyTorch's tensors take of the device's memory."""
        return 0

    def give_back(self) -> None:
        """Hand what PyTorch holds unused back to the device."""

    def wait(self) -> None:
        """Wait until the device has done what it was given."""

    def new_recording(self):
        raise NotImplementedError(f"{self.name}: a pass cannot be recorded here")

    def recording_into(self, recording):
        """A context in which what is computed goes into ``recording`` instead of being done."""
        raise NotImplementedError(f"{self.name}: a pass cannot be recorded here")

    def kernel_from_text(self, code: str, results: int, named: dict):
        """A kernel made from ``code`` (one step over a tensor's numbers, ``results`` tensors out)."""
        raise NotImplementedError(f"{self.name}: no kernel is made from text here")

    def kernels_from_text(self) -> tuple[bool, str]:
        """Whether ``kernel_from_text`` can be done with this PyTorch, and why not."""
        return False, f"{self.name}: no kernel is made from text here"

    def compile_kernel(self, source: str, name: str):
        """The kernel ``name`` of ``source``, written by hand, compiled for this device."""
        raise NotImplementedError(f"{self.name}: no kernel written by hand is compiled here")

    def kernel_prelude(self) -> str:
        """What this maker's compiler must be told before it reads a kernel's text, which is written in the words
        of NVIDIA's: lines for the preprocessor, so that they can stand before a text or where a function's body
        begins. Nothing, for a maker whose compiler has those words."""
        return ""

    def byte_products(self):
        """What gives sums of products of bytes for several positions (``card_bytes.ByteProducts``), or None."""
        return None

    def own_kernels(self, device):
        """The kernels written by hand for one position's sums (``card_own.OwnKernels``), or None."""
        return None

    # What this PyTorch offers of the maker's cards (``here.cards``).
    def built_for(self):
        """The version of the maker's runtime this PyTorch was built for, or None: built without it."""
        return None

    def available(self) -> bool:
        return False

    def count(self) -> int:
        return 0

    def device_name(self, number: int) -> str:
        raise NotImplementedError

    def capability(self, number: int) -> list[int]:
        raise NotImplementedError

    def integrated(self, number: int) -> bool:
        """Whether the card is the processor's own graphics, sharing the machine's memory: not one of the cards
        lent (its memory is the processor's, which the processor's units are already lent)."""
        return False


Plain = Maker


class Nvidia(Maker):
    """NVIDIA's cards, by ``torch.cuda``: recorded as CUDA graphs, kernels made by the jiterator and NVRTC,
    products of bytes by cublasLt."""

    name = "nvidia"
    records = True
    fuses = True

    def exact(self) -> None:
        if self.t.backends.cuda.matmul.allow_tf32:
            raise ValueError("products on this card are set to round to fewer bits than 32-bit floating point holds (allow_tf32): the sums would not be exact")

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

    def byte_products(self):
        from .whole.card_bytes import ByteProducts

        return ByteProducts.here(self.t)

    def own_kernels(self, device):
        from .whole.card_own import OwnKernels
        from .whole.card_several import SeveralAtOnce

        # (the kernel that reads a row's weights once for several positions before the others: its text is compiled by itself, and where it cannot be made the others are as they were)
        return SeveralAtOnce.here(OwnKernels.here(self.t, device, self), self.t, device, self)

    def built_for(self):
        return getattr(self.t.version, "cuda", None)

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


class Amd(Nvidia):
    """AMD's cards, by ``torch.cuda`` of a PyTorch built for ROCm: recorded as HIP graphs, kernels made by the
    jiterator and compiled by hiprtc (as that PyTorch does it). No product of bytes yet: the sums over several
    positions go by floating point, the same sums."""

    name = "amd"

    def exact(self) -> None:
        super().exact()
        if os.environ.get("HIPBLASLT_ALLOW_TF32", "0") not in ("", "0"):  # the library's own switch, on the cards that have it
            raise ValueError("products on this card are set to round to fewer bits than 32-bit floating point holds (HIPBLASLT_ALLOW_TF32): "
                             "the sums would not be exact")

    def new_recording(self):
        # A model keeps several recorded passes on one stream, and PyTorch's notes for ROCm say a workspace kept
        # between products must not be used then: each pass would write over the scratch of the others.
        if os.environ.get("TORCH_CUBLAS_WORKSPACE_CACHE", "0") not in ("", "0"):
            raise ValueError("passes are not recorded on this card while its products keep one workspace between them "
                             "(TORCH_CUBLAS_WORKSPACE_CACHE): the passes recorded on one stream would share it")
        return super().new_recording()

    def recording_into(self, recording):
        # PyTorch's notes for ROCm: the library of products is to be asked for on a thread before that thread
        # records, since making it takes memory of the card's, which a stream that is recording refuses.
        self.t.cuda.current_blas_handle()
        return super().recording_into(recording)

    def byte_products(self):
        return None

    def kernel_prelude(self) -> str:
        # As far as AMD's headers say (HIP's, of ROCm 10.2), and compiled by no card of AMD's yet: its compiler has no
        # word for the product of four pairs of bytes, so the four are written out (the bytes signed, as the kernels
        # mean them; what is handed to it is read four times, and the kernels hand it nothing that changes by being
        # read); and where threads of a group hand each other numbers it takes the mask that says "every thread" in
        # 64 bits only, and does not compile with one of 32.
        return ("#define TOGETHER 0xffffffffull\n"
                "#define BYTE_OF(word, at) ((int)(signed char)((int)(word) >> (at)))\n"
                "#define __dp4a(a, b, sum) ((int)(sum) + BYTE_OF(a, 0) * BYTE_OF(b, 0) + BYTE_OF(a, 8) * BYTE_OF(b, 8)"
                " + BYTE_OF(a, 16) * BYTE_OF(b, 16) + BYTE_OF(a, 24) * BYTE_OF(b, 24))\n")

    def built_for(self):
        return getattr(self.t.version, "hip", None)


class Intel(Maker):
    """Intel's cards, by ``torch.xpu``: recorded as XPU graphs. No kernel from text, none written by hand and no
    product of bytes: the steps go one by one, the same steps. Its products go through oneDNN, which rounds
    them to fewer bits where PyTorch's precision of 32-bit products is set below the highest, or oneDNN's own."""

    name = "intel"
    records = True

    def exact(self) -> None:
        t = self.t
        set_to = (t.get_float32_matmul_precision(), t.backends.mkldnn.matmul.fp32_precision, t.backends.mkldnn.allow_tf32)
        if set_to[0] != "highest" or set_to[1] not in ("none", "ieee") or set_to[2]:
            raise ValueError(f"products on this card are set to round to fewer bits than 32-bit floating point holds "
                             f"(float32 matmul precision {set_to[0]}, oneDNN's {set_to[1]}, allow_tf32 {set_to[2]}): the sums would not be exact")

    def memory(self, device):
        return self.t.xpu.mem_get_info(device)

    def held(self, device=None) -> int:
        return self.t.xpu.memory_reserved(device)

    def used(self, device=None) -> int:
        return self.t.xpu.memory_allocated(device)

    def give_back(self) -> None:
        self.t.xpu.empty_cache()

    def wait(self) -> None:
        self.t.xpu.synchronize()

    def new_recording(self):
        return self.t.xpu.XPUGraph()

    def recording_into(self, recording):
        return self.t.xpu.graph(recording)

    def built_for(self):
        return getattr(self.t.version, "xpu", None)

    def available(self) -> bool:
        return self.t.xpu.is_available()

    def count(self) -> int:
        return self.t.xpu.device_count()

    def device_name(self, number: int) -> str:
        return self.t.xpu.get_device_name(number)

    def capability(self, number: int) -> list[int]:
        return []  # (``torch.xpu`` tells a card's features by name, not as a version)

    def integrated(self, number: int) -> bool:
        return bool(getattr(self.t.xpu.get_device_properties(number), "is_integrated_gpu", False))


# Makers whose cards have given, on a real one, what the processor's core gives: on the systems named (None: on
# any, as the core went before there was more than one maker). AMD's are not here yet: one kind of them has given it on
# Linux, but a maker's name lets every kind through, and memory given back there goes on being counted as used, so
# that a card which has recorded many passes says it is full.
TRIED: dict = {"nvidia": None, "plain": None}


def this_system(system=None, release=None) -> str:
    """The system a card is reached on, as ``TRIED`` names it: ``platform.system()``'s name, but ``WSL2`` for Linux
    under Windows, whose cards are reached through Windows' driver and are checked apart."""
    import platform

    system = system or platform.system()
    if system == "Linux" and "microsoft" in (release if release is not None else platform.release()).lower():
        return "WSL2"
    return system


def for_device(device, t, untried: bool = False, system: str | None = None) -> Maker:
    """The maker whose runtime a PyTorch device of this type is reached by: ``cuda`` is AMD's where this PyTorch
    was built for ROCm, NVIDIA's otherwise; ``xpu`` is Intel's. ``system``: the one this runs on (``this_system()`` if not said). One not in
    ``TRIED`` for it is refused unless ``untried``."""
    kind = getattr(device, "type", None) or str(device).split(":")[0]
    if kind == "cuda":
        maker = Amd(t) if getattr(t.version, "hip", None) else Nvidia(t)
    else:
        maker = Intel(t) if kind == "xpu" else Plain(t)
    system = system or this_system()
    if not untried and (maker.name not in TRIED or (TRIED[maker.name] is not None and system not in TRIED[maker.name])):
        raise NotImplementedError(f"the card's core has not yet been checked on {maker.name}'s cards on {system} to compute "
                                  "what the processor's does: it does not compute on them there yet")
    return maker
