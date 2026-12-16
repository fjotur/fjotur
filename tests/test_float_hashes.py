"""The floating-point control of the device hashes: what it keeps of a run, and what it says of two.

A core is stood in for by one whose scores are a function of the tokens a job has read, with a small number added
that a test chooses: the same request on two of them is then two runs whose bits differ by a known amount.
"""
import pathlib
import re
import sys

import pytest

np = pytest.importorskip("numpy")

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "experiments"))
import float_hashes  # noqa: E402
from fjotur.contract import Array, Output  # noqa: E402

TOKENS = 50


class Core:
    """Scores from what a job has read: token ``t`` scores the sine of ``t`` times the sum read, plus ``off`` on
    the positions past ``off_from`` and ``in_pieces`` where a pass did not begin the job."""

    def __init__(self, off=0.0, off_from=0, in_pieces=0.0):
        self.off, self.off_from, self.in_pieces, self.read, self.dropped = off, off_from, in_pieces, {}, []

    def run(self, ref, job, *, tokens, last=1, with_scores=False):
        before = self.read.setdefault(job, [])
        rows = []
        for token in tokens:
            before.append(int(token))
            row = np.sin(np.arange(TOKENS) * (sum(before) % 97 + 1)).astype(np.float32)
            rows.append(row + np.float32((self.off if len(before) > self.off_from else 0.0) + (self.in_pieces if len(before) != len(tokens) else 0.0)))
        kept = np.stack(rows[-last:])
        return Output(tokens=tuple(int(row.argmax()) for row in kept), scores=Array(kept.shape, "float32", kept.tobytes()) if with_scores else None, read=len(before))

    def drop(self, ref, job):
        self.dropped.append(job)
        del self.read[job]

    def generate(self, ref, job, tokens, max_tokens, stop=()):
        token = self.run(ref, job, tokens=list(tokens)).tokens[0]
        yield token
        for _ in range(max_tokens - 1):
            if token in stop:
                return
            token = self.run(ref, job, tokens=[token]).tokens[0]
            yield token


TEXTS = {"short": [3, 1, 4, 1, 5], "long": [(7 * at) % TOKENS for at in range(70)]}
PROMPTS = {"one": [2, 7, 1], "two": [8, 2, 8, 1]}


def kept_by(core, **how):
    return float_hashes.found(core, "the model", TEXTS, PROMPTS, **{"write": 6, "pieces": 32, "answer": 12, "stop": frozenset(), **how})


def test_a_run_keeps_the_scores_the_written_tokens_the_long_text_both_ways_and_every_answer():
    core = Core()
    kept = kept_by(core)
    assert list(kept) == ["the scores after reading", "the scores after reading, asked again", "the tokens written", "the written tokens' scores",
                          "the long text read at once", "the long text read in pieces", "answer: one", "answer: two"]
    assert kept["the scores after reading"].shape == (1, TOKENS) and np.array_equal(kept["the scores after reading"], kept["the scores after reading, asked again"])
    assert kept["the tokens written"].shape == (6,) and kept["the written tokens' scores"].shape == (6, TOKENS)
    # the first token written is the best of the scores after reading, and each one after it of the scores its line has
    assert kept["the tokens written"][0] == kept["the scores after reading"][0].argmax()
    assert np.array_equal(kept["the tokens written"][1:], kept["the written tokens' scores"][:-1].argmax(-1))
    assert kept["the long text read at once"].shape == (float_hashes.LAST, TOKENS) and np.array_equal(kept["the long text read at once"], kept["the long text read in pieces"])
    assert len(kept["answer: one"]) == 12 and not core.read and core.dropped == ["read", "read", "write", "long", "long", "answer", "answer"]
    # an answer ends at a token it is to stop at, which is kept
    ends = int(kept["answer: one"][3])
    assert kept_by(Core(), stop=frozenset({ends}))["answer: one"].tolist() == kept["answer: one"][:list(kept["answer: one"]).index(ends) + 1].tolist()
    # a long text whose last piece would be shorter than the positions kept: the piece before it runs to the end
    short_end = float_hashes.found(Core(), "the model", {"short": [1], "long": TEXTS["long"][:68]}, {}, write=1, pieces=32, answer=1, stop=frozenset())
    assert short_end["the long text read in pieces"].shape == (float_hashes.LAST, TOKENS)


def test_two_runs_are_set_side_by_side_by_their_numbers_not_by_their_hashes():
    same, near, far = kept_by(Core()), kept_by(Core(off=1e-6)), kept_by(Core(off=40.0, off_from=7, in_pieces=0.25))
    assert float_hashes.beside(same["the scores after reading"], same["the scores after reading"]) == "the same bits"
    said = float_hashes.beside(same["the long text read at once"], near["the long text read at once"])
    assert 5e-7 < float(re.fullmatch(r"bits differ; at most (\S+) apart \(mean \S+\); the best token differs at 0 of 16 positions", said)[1]) < 2e-6
    assert float_hashes.beside(np.array([1, 2, 3]), np.array([1, 2, 3])) == "the same 3 tokens"
    assert float_hashes.beside(np.array([1, 2, 3]), np.array([1, 5, 3])) == "differs from token 2 of 3 and 3"
    assert float_hashes.beside(np.array([1, 2, 3]), np.array([1, 2])) == "the same for 2 tokens, then one is longer (3 and 2)"
    assert float_hashes.beside(np.zeros((2, 3), np.float32), np.zeros((2, 4), np.float32)) == "shapes (2, 3) and (2, 4)"
    lines = float_hashes.compared({"a": ("made one way", same), "b": ("made another", near), "c": ("a third", far)})
    assert lines[0] == "a: made one way" and lines[1] == "  within the run, the scores after reading, asked again beside the scores after reading: the same bits"
    assert "  within the run, the long text read in pieces beside the long text read at once: the same bits" in lines[:3]
    at = lines.index("b beside a:")
    assert lines[at + 1].startswith("  the scores after reading: bits differ; at most 1") and lines[at + 9] == "  answers that differ: 0 of 2"
    assert [line for line in lines[at + 1:at + 9] if "tokens" in line and "differs from" in line] == []
    # a run whose pieces give other numbers than its reading at once says so of itself
    assert any(line.startswith("  within the run, the long text read in pieces beside the long text read at once: bits differ; at most 0.25 apart") for line in lines)
    assert lines[-1].startswith("  answers that differ: ") and lines[lines.index("c beside a:") + 1].startswith("  the scores after reading: the same bits")
