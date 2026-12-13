"""``experiments/device_hashes.py``: which part of a cut model is whose, that a line of parts hands the stream on in
order, and that what it says of some numbers goes by their values, not by how wide a core keeps them."""
import pathlib
import sys

import pytest

np = pytest.importorskip("numpy")
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / "experiments"))
import device_hashes as hashes  # noqa: E402


def test_the_parts_lie_between_the_cuts_and_a_cards_are_the_ones_inside_its_layers():
    assert hashes.parts_of(40, [], None) == [(0, 40, False)]
    assert hashes.parts_of(40, [2, 11, 20, 29], (11, 20)) == [(0, 2, False), (2, 11, False), (11, 20, True), (20, 29, False), (29, 40, False)]
    assert hashes.parts_of(48, [12, 24, 36], (0, 24)) == [(0, 12, True), (12, 24, True), (24, 36, False), (36, 48, False)]
    assert hashes.parts_of(40, [29], (29, 40)) == [(0, 29, False), (29, 40, True)]
    for cuts, card in (([11, 2], None), ([0], None), ([40], None), ([2, 2], None), ([2, 11], (5, 11)), ([2, 11], (2, 12))):
        with pytest.raises(ValueError):
            hashes.parts_of(40, cuts, card)


def test_what_is_said_of_numbers_goes_by_their_values_and_their_order():
    numbers = np.array([[3, -4], [70000, 0]])
    assert hashes.said(numbers.astype(np.int32)) == hashes.said(numbers.astype(np.int64)) == hashes.said(numbers.tolist())
    assert hashes.said(numbers) != hashes.said(numbers.T) and hashes.said(numbers) != hashes.said(numbers + 1)
    assert hashes.said(numbers[0], numbers[1]) == hashes.said(numbers)  # several, one after another


class _Part:
    """A core's model that adds its job's number to what it is handed, and remembers what it was handed."""

    layers = 6

    def job(self, room, first, last):
        return {"first": first, "last": last, "seen": []}

    def part(self, job, tokens=None, hidden=None, wanted=1, scores=False, chance=None):
        came = np.asarray(tokens if tokens is not None else hidden)
        job["seen"].append((tokens is not None, len(came)))
        out = came + job["last"]
        if job["last"] < self.layers:
            return out
        return [int(n) for n in out[-wanted:]], np.stack([out[-wanted:], out[-wanted:] * (2 if chance else 1)])


def test_a_line_hands_each_parts_stream_to_the_next_and_asks_only_the_last_for_tokens():
    model = _Part()
    line = hashes.Line({False: model, True: model}, hashes.parts_of(6, [2, 4], (2, 4)), room=64)
    chosen, scores, streams = line.read([10, 20, 30], wanted=2)
    assert chosen == [32, 42] and [stream.tolist() for stream in streams] == [[12, 22, 32], [16, 26, 36]]
    assert [job["seen"] for _, job, _, _ in line.jobs] == [[(True, 3)], [(False, 3)], [(False, 3)]]
    tokens, rows = line.written(chosen[-1], 3)
    assert tokens == [42, 54, 66] and len(rows) == 2
    _, drawn, _ = line.read([1], how=(700, 5))
    assert drawn[1].tolist() == [26]  # how to choose reaches the last part


def test_a_run_is_held_to_the_lines_kept_before_by_their_names():
    kept = {"the file holds": "aa", "the 48 tokens written": "bb", "the stream before layer 2": "cc"}
    assert hashes.against(kept, dict(kept)) == (list(kept), [], [])
    found = {"the file holds": "aa", "the 48 tokens written": "bx", "the stream before layer 11": "dd"}
    assert hashes.against(kept, found) == (["the file holds"], ["the 48 tokens written"], ["the stream before layer 2", "the stream before layer 11"])
