"""The card maker's product of bytes: what is common to every maker's library, on a stand-in for one; and the library of
the card in this machine, at the edges of what it is asked."""

import contextlib
import ctypes
import gc
import threading
import types
import warnings

import pytest

np = pytest.importorskip("numpy")
torch = pytest.importorskip("torch")

from fjotur.engines import makers  # noqa: E402
from fjotur.engines.whole import card_bytes  # noqa: E402

on_a_card = pytest.mark.skipif(not torch.cuda.is_available(), reason="the card maker's own library multiplies on a card")


class OnAProcessor:
    """PyTorch as ``card_bytes`` asks for it, with the processor in the card's place."""

    cuda = types.SimpleNamespace(current_stream=lambda device=None: types.SimpleNamespace(cuda_stream=None), device=lambda device: contextlib.nullcontext(),
                                 current_device=lambda: 0)

    def __getattr__(self, name):
        return getattr(torch, name)


class StandIn(card_bytes.Library):
    """A maker's library in Python: it multiplies what it is told of, or gives the answer it is made to give."""

    name, begins = "a stand-in", ""
    BYTES, WHOLE_32, SUMS_IN_32, AS_IT_IS, TURNED, OF_FIRST, OF_SECOND = 1, 2, 3, 4, 5, 6, 7
    DOES_NOT_TAKE = frozenset({15})
    ROWS, ROOM = 16, 64

    def __init__(self, path="") -> None:
        self.told, self.asked, self.answers = [], [], {}  # answers: (rows, positions) -> what it says of them
        self.handle, self.one_at_a_time, self.starts = ctypes.c_void_p(), threading.Lock(), 0
        self.product_is = lambda product, which, how, size: 0
        self.wrong, self.gone, self.not_at = 0, [], 1  # not_at: it takes only addresses that are a whole number of this
        self.product_gone = self.layout_gone = lambda one: self.gone.append(one.value) or 0

    def create(self, handle) -> int:
        self.starts += 1
        return 0

    def _keep(self, into, what) -> int:
        self.told.append(what)
        into._obj.value = len(self.told)
        return 0

    def product(self, into, compute, scale):
        return self._keep(into, "product")

    def layout(self, into, kind, rows, cols, leading):
        return self._keep(into, (cols, rows))

    def multiply(self, handle, product, one, w, a, x, b, nothing, c, sums, d, sums_again, algorithm, room, room_bytes, stream):
        (rows, cols), (positions, _) = self.told[a.value - 1], self.told[b.value - 1]
        self.asked.append((rows, positions, room_bytes))
        answer = self.answers.get((rows, positions), 0)
        if isinstance(answer, list):  # one after another
            answer = answer.pop(0) if answer else 0
        if answer or w % self.not_at or x % self.not_at:
            return answer or 15
        read = lambda at, shape, kind: np.ctypeslib.as_array(ctypes.cast(at, ctypes.POINTER(kind)), shape)  # noqa: E731
        read(c, (positions, rows), ctypes.c_int32)[:] = read(x, (positions, cols), ctypes.c_int8).astype(np.int32) @ read(
            w, (rows, cols), ctypes.c_int8).astype(np.int32).T + self.wrong
        return 0

    @classmethod
    def found(cls, torch, device) -> str:
        return ""


class ByOneRow(StandIn):
    ROWS, ROOM = 1, 0


def some(runs, many, cols, seed=0):
    return torch.randint(-128, 128, (runs, many, cols), dtype=torch.int8, generator=torch.Generator().manual_seed(seed))


@pytest.mark.parametrize("library, asked", [(StandIn, [(32, 3, 64)] * 2 + [(16, 3, 64)] * 2), (ByOneRow, [(33, 3, 0)] * 2)])
def test_rows_past_the_librarys_whole_number_are_taken_in_a_second_product_only_where_it_has_one(library, asked):
    products = card_bytes.ByteProducts(OnAProcessor(), library())
    weights, values = some(2, 33, 40), some(2, 3, 40, 1)
    assert torch.equal(products.of(weights, values), values.long() @ weights.long().transpose(1, 2))
    assert products.library.asked == asked and products.refused == []


def test_what_the_library_has_no_way_to_do_is_said_once_and_goes_the_other_way():
    products = card_bytes.ByteProducts(OnAProcessor(), StandIn())
    products.library.answers[32, 5] = 15
    weights = some(1, 32, 8)
    with pytest.warns(UserWarning, match="does not take a product of bytes of 32 rows by 8 columns for 5 positions"):
        assert products.of(weights, some(1, 5, 8)) is None
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert products.of(weights, some(1, 5, 8)) is None and products.of(weights, some(1, 6, 8)) is not None
    assert [key[:3] for key in products.refused] == [(32, 8, 5)] and len(products.library.asked) == 2


@pytest.mark.parametrize("answer, done_before", [(7, False), (7, True), (15, True)])
def test_a_failure_is_raised_and_not_taken_for_a_refusal(answer, done_before):
    """Any answer that does not mean "no way to do this"; and that one too, of a product it has done before."""
    products = card_bytes.ByteProducts(OnAProcessor(), StandIn())
    weights, values = some(1, 32, 8), some(1, 5, 8)
    if done_before:
        assert products.of(weights, values) is not None
    products.library.answers[32, 5] = answer
    with pytest.raises(RuntimeError, match=f"failed on a product of bytes of 32 rows by 8 columns for 5 positions, .*it answered {answer}"):
        products.of(weights, values)
    assert products.refused == []


def test_a_product_of_which_the_library_takes_only_one_half_goes_the_other_way_whole():
    products = card_bytes.ByteProducts(OnAProcessor(), StandIn())
    for half in (32, 16):
        products.library.answers = {(half, 3): 15}
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            assert products.of(some(1, 33, 8 * half), some(1, 3, 8 * half)) is None
        assert (half, 8 * half, 3) in [key[:3] for key in products.refused]


def test_what_amds_library_answers_to_any_failure_is_taken_for_one():
    """It says "something failed inside" (6) of what it has no product of, too: a card without one is found out as it is opened."""
    assert (card_bytes.HipblasLt.DOES_NOT_TAKE, card_bytes.CublasLt.DOES_NOT_TAKE) == ({7}, {15})

    class AsAmds(ByOneRow):
        DOES_NOT_TAKE = card_bytes.HipblasLt.DOES_NOT_TAKE

    products = card_bytes.ByteProducts(OnAProcessor(), AsAmds())
    products.library.answers[4, 5] = 6
    with pytest.raises(RuntimeError, match="it answered 6"):
        products.of(some(1, 4, 8), some(1, 5, 8))
    assert products.refused == []

    class HasNone(AsAmds):
        def __init__(self, path) -> None:
            super().__init__(path)
            self.answers = {(rows, positions): 6 for rows, positions in card_bytes.TRIED_ON}

    none, why = card_bytes.ByteProducts.tried(OnAProcessor(), HasNone, "cpu", kept={})
    assert none is None and "it answered 6" in why


def test_a_shape_taken_at_one_address_may_be_refused_at_another_and_is_not_a_failure():
    products = card_bytes.ByteProducts(OnAProcessor(), StandIn())
    products.library.not_at = 4
    whole, few = some(1, 1, 32 * 8 + 128)[0, 0], some(1, 1, 5 * 8 + 128, 1)[0, 0]
    at = lambda one, many, off: one[-one.data_ptr() % 64 + off:][:many * 8].view(1, many, 8)  # noqa: E731
    assert products.of(at(whole, 32, 0), at(few, 5, 0)) is not None
    with pytest.warns(UserWarning, match="whole number of 1 and 64:"):
        assert products.of(at(whole, 32, 1), at(few, 5, 0)) is None
    assert products.of(at(whole, 32, 0), at(few, 5, 0)) is not None and products.refused == [(32, 8, 5, 1, 64)]
    with pytest.warns(UserWarning, match="whole number of 64 and 1:"):  # (the other's address is told apart)
        assert products.of(at(whole, 32, 0), at(few, 5, 1)) is None
    assert [card_bytes.begins_at(each) for each in (128, 8, 3, 0, 72)] == [64, 8, 1, 64, 8]


def test_runs_that_begin_at_addresses_of_another_kind_are_refused_each_for_itself():
    """Of two runs of 5 x 8 bytes the second begins 40 bytes on: a library that wants 16 takes the first and not the
    second, which is no failure of what it had done."""
    products = card_bytes.ByteProducts(OnAProcessor(), StandIn())
    products.library.not_at = 16
    begin = lambda one, many: one[-one.data_ptr() % 64:][:2 * many * 8].view(2, many, 8)  # noqa: E731
    weights, values = begin(some(1, 1, 2 * 32 * 8 + 64)[0, 0], 32), begin(some(1, 1, 2 * 5 * 8 + 64, 1)[0, 0], 5)
    with pytest.warns(UserWarning, match="whole number of 64 and 8:"):
        assert products.of(weights, values) is None
    asked = len(products.library.asked)
    assert products.of(weights, values) is None and len(products.library.asked) == asked == 2
    assert products.of(weights[:1], values[:1]) is not None


def test_what_a_refused_product_was_told_by_is_given_back_once():
    products = card_bytes.ByteProducts(OnAProcessor(), StandIn())
    library = products.library
    library.answers[32, 5] = 15
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        assert products.of(some(1, 32, 8), some(1, 5, 8)) is None and products.of(some(1, 32, 8), some(1, 5, 8)) is None
    assert len(library.told) == 4
    del products
    gc.collect()
    assert sorted(library.gone) == [1, 2, 3, 4]


def test_what_goes_wrong_on_the_card_while_the_library_is_tried_is_not_taken_for_the_librarys():
    class NoMemory(StandIn):
        def multiply(self, *asked):
            raise RuntimeError("out of memory")

    with pytest.raises(RuntimeError, match="out of memory"):
        card_bytes.ByteProducts.tried(OnAProcessor(), NoMemory, "cpu", kept={})


def test_what_was_made_to_tell_the_library_of_products_is_given_back():
    products, why = card_bytes.ByteProducts.tried(OnAProcessor(), StandIn, "cpu", kept={})
    library = products.library
    assert library.told and sorted(library.gone) == list(range(1, len(library.told) + 1))  # after the products tried first
    assert products.of(some(1, 32, 8), some(1, 5, 8)) is not None
    assert len(library.gone) == len(library.told) - 4
    del products
    gc.collect()
    assert sorted(library.gone) == list(range(1, len(library.told) + 1))
    products = card_bytes.ByteProducts(OnAProcessor(), library)
    library.product_is = lambda product, which, how, size: 3
    with pytest.raises(RuntimeError, match="it answered 3"):
        products.of(some(1, 32, 8), some(1, 5, 8))
    assert len(library.gone) == len(library.told)  # and what was told only in part


def test_a_product_that_could_not_be_told_to_the_library_is_not_kept_half_told():
    products = card_bytes.ByteProducts(OnAProcessor(), StandIn())
    products.library.product_is = lambda product, which, how, size: 3
    for _ in range(2):
        with pytest.raises(RuntimeError, match="it answered 3"):
            products.of(some(1, 32, 8), some(1, 5, 8))
        assert products.described == {}
    assert products.library.asked == []


def test_bytes_that_do_not_lie_row_after_row_are_refused_and_not_multiplied():
    products = card_bytes.ByteProducts(OnAProcessor(), StandIn())
    for weights, values in ((some(1, 32, 16)[..., ::2], some(1, 5, 8)), (some(1, 32, 8), some(1, 8, 5).transpose(1, 2))):
        with pytest.raises(ValueError, match="lie row after row"):
            products.of(weights, values)
    for weights, values in ((some(1, 32, 8), some(1, 5, 8).int()), (some(1, 32, 8), some(1, 5, 9)), (some(2, 32, 8), some(1, 5, 8)), (some(1, 32, 8), some(1, 40, 2).view(1, 5, 8, 2))):
        with pytest.raises(ValueError, match="as many runs and columns"):
            products.of(weights, values)
    assert products.library.asked == []


def test_a_library_is_held_to_known_sums_before_it_is_used():
    class Wrong(StandIn):
        def __init__(self, path) -> None:
            super().__init__(path)
            self.wrong = 1

    class InAnothersPlace(ByOneRow):  # the sums of the rows between the first and the last, turned about
        def multiply(self, *asked):
            answer = super().multiply(*asked)
            (rows, _), (positions, _) = (self.told[asked[at].value - 1] for at in (4, 6))
            sums = np.ctypeslib.as_array(ctypes.cast(asked[8], ctypes.POINTER(ctypes.c_int32)), (positions, rows))
            sums[:, 1:-1] = sums[:, -2:0:-1].copy()
            return answer

    class TakesNone(StandIn):
        def __init__(self, path) -> None:
            super().__init__(path)
            self.answers = {(rows, positions): 15 for rows in (16, 32, 48) for positions in (2, 5, 17)}

    class NotHere(StandIn):
        @classmethod
        def found(cls, torch, device) -> str:
            raise LookupError("not here")

    tried = lambda library, **how: card_bytes.ByteProducts.tried(OnAProcessor(), library, "cpu", **{"kept": {}, **how})  # noqa: E731
    products, why = tried(StandIn)
    assert why == "" and products.library.asked and not products.described and not products.taken
    assert tried(StandIn, checked=False)[0].library.asked == []
    for wrong in (Wrong, InAnothersPlace):
        assert tried(wrong) == (None, "the card maker's library (a stand-in) gives wrong sums for the products it is tried on first")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        assert tried(TakesNone) == (None, "the card maker's library (a stand-in) does not take the products it is tried on first")
    assert tried(NotHere) == (None, "not here")


def test_a_library_is_started_once_for_a_card_however_often_the_card_is_opened():
    """Each start takes some of the card's memory, and nothing gives it back: what was refused is told apart all the same."""
    kept = {}
    first, second = (card_bytes.ByteProducts.tried(OnAProcessor(), StandIn, "cpu", kept=kept)[0] for _ in range(2))
    assert first is not second and first.library is second.library and first.library.starts == 1 and len(kept) == 1
    assert first.described is not second.described


def test_threads_that_open_a_card_at_once_start_its_library_once():
    kept, together, found = {}, threading.Barrier(8), []

    def opens():
        together.wait()
        found.append(card_bytes.started(OnAProcessor(), StandIn, "cpu", kept))

    threads = [threading.Thread(target=opens) for _ in range(8)]
    [one.start() for one in threads]
    [one.join() for one in threads]
    assert len({id(one) for one in found}) == 1 and found[0].starts == 1


def test_amds_library_is_used_on_the_kinds_of_card_it_was_checked_on_and_is_the_copy_pytorch_loaded(tmp_path, monkeypatch):
    on = lambda kind: types.SimpleNamespace(cuda=types.SimpleNamespace(get_device_properties=lambda device: types.SimpleNamespace(gcnArchName=kind)))  # noqa: E731
    with pytest.raises(LookupError, match="not yet been checked on this kind of card .gfx1101"):
        card_bytes.HipblasLt.found(on("gfx1101"), "cuda")
    monkeypatch.setattr(card_bytes, "loaded_from", lambda name: None)
    with pytest.raises(LookupError, match="not among those this PyTorch has loaded"):
        card_bytes.HipblasLt.found(on("gfx1200"), "cuda")
    monkeypatch.undo()
    maps = tmp_path / "maps"
    maps.write_text("7f00-7f01 r-xp 00000000 08:02 12   /opt/a folder/lib/libhipblaslt.so.1\n7f02-7f03 rw-p 00000000 00:00 0 \n7f04-7f05 r--p 0 08:02 13 /opt/lib/libhipblas.so.3\n")
    assert card_bytes.loaded_from("libhipblaslt.so", str(maps)) == "/opt/a folder/lib/libhipblaslt.so.1"
    assert card_bytes.loaded_from("libcublasLt.so", str(maps)) is None and card_bytes.loaded_from("x", str(tmp_path / "none")) is None


@on_a_card
def test_the_cards_library_gives_every_sum_at_the_edges_of_what_it_is_asked():
    """The largest bytes of either sign, every count of positions to 300, of rows to 129 and of columns to 69, and bytes
    that begin at any address: 1720 products, each the exact sum (in floats of 53 bits, which hold every one of them) or
    not taken. hipBLASLt takes them all. cublasLt may refuse fewer rows than its 16, and what NVIDIA's page on it says it
    does not sum in 32-bit whole numbers: rows of columns, or addresses, that are not a whole number of 4."""
    products, why = makers.for_device("cuda", torch, untried=True).byte_products("cuda")
    assert products is not None, why
    made = torch.Generator(device="cuda").manual_seed(5)
    bytes_of = lambda *shape: torch.randint(-128, 128, shape, dtype=torch.int8, device="cuda", generator=made)  # noqa: E731
    asked, left, wrong = 0, 0, []

    def held(weights, values):
        nonlocal asked, left
        asked += 1
        got = products.of(weights[None], values[None])
        if got is None:
            left += 1
        elif not torch.equal(got[0], (values.double() @ weights.double().T).long()):
            wrong.append((tuple(weights.shape), values.shape[0]))

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # (what is not taken is counted here)
        for cols in (64, 1024, 8192, 65536):
            for low, high in ((-128, -128), (-128, 127), (127, 127)):
                held(torch.full((33, cols), low, dtype=torch.int8, device="cuda"), torch.full((5, cols), high, dtype=torch.int8, device="cuda"))
        for rows in (1, 7, 16, 100, 1001):
            weights = bytes_of(rows, 1024)
            for positions in range(1, 301):
                held(weights, bytes_of(positions, 1024))
        for rows in range(1, 130):
            held(bytes_of(rows, 512), bytes_of(6, 512))
        for cols in (*range(1, 70), 96, 100, 250, 2560):
            held(bytes_of(48, cols), bytes_of(9, cols))
        for off in (1, 2, 4, 8, 16, 33):
            weights, values = bytes_of(200 * 1024 + 64), bytes_of(12 * 1024 + 64)
            held(weights[off:off + 200 * 1024].view(200, 1024), values[off:off + 12 * 1024].view(12, 1024))
    assert asked == 1720 and wrong == []
    nvidias = isinstance(products.library, card_bytes.CublasLt)
    unlooked_for = [key for key in products.refused if not (nvidias and (key[0] < 16 or key[1] % 4 or min(key[3:]) < 4))]
    assert unlooked_for == []
    assert (left == 0) == (products.refused == [])
