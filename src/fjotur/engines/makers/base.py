"""What a core asks of the runtime it computes on, whoever made the card: what every maker's class is one of."""

from __future__ import annotations

import typing


class ByMatrices(typing.NamedTuple):
    """A maker's kernel for sums against one kind of run by its cards' matrix instruction for bytes. ``text``: the
    kernel, named and called as ``card_several.BY_MATRICES`` says of the kind. ``rows``, ``positions``: what one group
    of 32 threads takes of each. ``from_rows``, ``from_positions``: the least of each a product has for its sums to
    go this way (smaller ones were no faster, or slower, where it was timed)."""

    text: str
    rows: int
    positions: int
    from_rows: int
    from_positions: int


class Maker:
    """What a core asks of the runtime it computes on. Each method that is not a card's has an answer here
    that means "nothing of that kind": a maker overrides what its cards have."""

    name = "plain"
    records = False  # a pass can be recorded and played back (``new_recording``, ``recording_into``)
    room_by_length = False  # on its cards, room kept for the passes one read of a text makes was found to be room enough (``card.Card.room_bytes``)
    fuses = False  # runs of small steps can be made one kernel each from text (``kernel_from_text``)
    positions_at_once: dict = {}  # kind of run -> positions its kernel sums at once, where this maker's cards are fastest at another number than ``card_several`` says
    kinds_of_their_own: frozenset = frozenset()  # the kinds of run whose sums for several positions go by a kernel of their own (``card_several.OF_THEIR_OWN``): none before it is timed on this maker's cards
    # Sums over many positions by the card's instruction for a product of two small matrices of bytes
    # (``card_several.SeveralAtOnce``), by kind of run: the kernel's text and what a group of 32 threads takes
    # (``ByMatrices``). A kind is not here where the maker's cards have no such instruction, or no kernel is written
    # for it.
    by_matrices: dict = {}
    kinds_by_matrices: frozenset = frozenset()  # the kinds whose sums go by it where nothing else is said: none before a pass is timed with it on this maker's cards
    # The same where each position is summed against the rows of one matrix among several of a shape (a layer's
    # experts; ``card_several.EACH_BY_MATRICES``), by kind of run: the kernel's text, the rows a group of 32 threads
    # takes, and for ``positions`` how many positions that chose one matrix it takes them against.
    each_by_matrices: dict = {}
    kinds_each_by_matrices: frozenset = frozenset()  # as ``kinds_by_matrices``
    # The layers' kept matrices that go by the kernel that holds a thread's numbers of one through a pass
    # (``card_own.KEPT_HELD``), as (heads, a value's width, a key's width): the shapes this maker's cards were timed
    # with. Any other goes by the kernel that reads a matrix where it lies.
    kept_held: frozenset = frozenset()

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
        of NVIDIA's: lines for the preprocessor and names given to types, which can stand before a text or where a
        function's body begins. Nothing, for a maker whose compiler has those words."""
        return ""

    def byte_products(self, device, checked: bool = True):
        """What gives sums of products of bytes for several positions (``card_bytes.ByteProducts``), or None; and,
        where there is none, why in a few words. ``checked``: held to a few known sums first, which uses the card."""
        return None, f"nothing here calls a product of bytes on {self.name}'s devices"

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
