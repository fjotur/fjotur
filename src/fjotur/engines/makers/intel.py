"""Intel's cards: their runtime as ``torch.xpu`` gives it."""

from __future__ import annotations

from .base import Maker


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
