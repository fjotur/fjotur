"""What is said of two models' chances where an answer begins: on scores made for the test."""

import math
import pathlib
import sys

import pytest

np = pytest.importorskip("numpy")  # the chances are read with it

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "reference"))

import integer_quality_first_token as first  # noqa: E402

PIECES = ["A", "B", "C", "D", "**", "#", "The", " To", "Looking", " A", "(", "Based"] + [f"w{n}" for n in range(60)]


def kept_of(floating, whole):
    """What a run keeps, of rows of scores made here: each model's likeliest and the chance it gives the other's."""
    kept = {name: [] for name in ("whole_top", "whole_logs", "float_top", "float_logs", "float_at_whole_top", "whole_at_float_top", "float_letters", "whole_letters")}
    for f, w in zip(floating, whole):
        f, w = first.chances(f), first.chances(w)
        f_top, w_top = first.likeliest(f, 20), first.likeliest(w, 20)
        for name, value in (("whole_top", w_top), ("whole_logs", w[w_top]), ("float_top", f_top), ("float_logs", f[f_top]),
                            ("float_at_whole_top", f[w_top]), ("whole_at_float_top", w[f_top]), ("float_letters", f[:4]), ("whole_letters", w[:4])):
            kept[name].append(value)
    return kept


def test_chances_and_the_likeliest_and_what_a_token_begins():
    logs = first.chances([3.0, 1.0, 3.0, -50.0, 2.0])
    assert math.isclose(np.exp(logs).sum(), 1.0) and math.isclose(logs[0] - logs[1], 2.0) and logs[0] == logs[2]
    assert first.likeliest(logs, 3).tolist() == [0, 2, 4]  # of equals the lower number first
    assert [first.kind_of(piece) for piece in ("A", " D", "B\n", "**", "#", "(", " **", "The", "AB", "a", "", " ", "E", "A.", None)] == \
        ["letter", "letter", "letter", "mark", "mark", "mark", "mark", "words", "words", "words", "words", "words", "words", "words", "words"]
    assert math.isclose(first.lean([0, 6], [math.log(0.6), math.log(0.2)], PIECES), math.log(3.0))
    assert math.isclose(first.lean([0, 1, 4, 6], [math.log(0.3), math.log(0.3), math.log(0.1), math.log(0.2)], PIECES), math.log(0.6 / 0.3))
    assert first.lean([4, 6], [-1.0, -2.0], PIECES) == -math.inf and first.lean([0], [-1.0], PIECES) == math.inf
    assert first.the_letters(PIECES) == [0, 1, 2, 3]
    assert first.two_sided(3, 10) == pytest.approx(0.0923, abs=1e-4) and first.two_sided(5, 5) == 1.0 and first.two_sided(0, 0) == 1.0


def test_two_models_alike_lean_alike_and_one_that_raises_the_letters_is_found_to():
    made = np.random.default_rng(3)
    floating = made.normal(0, 3, (200, len(PIECES)))
    floating[:, :12] += 4  # the tokens an answer may begin with stand out, as they do
    floating[::3, 6] += 3  # a third of the questions: floating point would rather begin with words
    same = first.read(kept_of(floating, floating), PIECES)
    said = same["the whole numbers' lean to a letter less floating point's"]
    assert said["questions"] == 200 and said["mean"] == 0 and said["above_0"] == said["below_0"] == 0 and said["a_split_so_uneven_by_chance"] == 1.0
    assert same["how much likelier the whole numbers make letters than words (logs, within a question)"]["mean"] == 0
    assert sum(same["the likeliest first token, floating point's kind then the whole numbers'"].values()) == 200
    # the whole numbers give every letter three tenths more, and scatter all scores a little: the lean is found, and its size
    leaning = floating + made.normal(0, 0.05, floating.shape)
    leaning[:, [0, 1, 2, 3, 9]] += 0.3  # (the four letters, and the letter after a blank)
    found = first.read(kept_of(floating, leaning), PIECES)
    said = found["the whole numbers' lean to a letter less floating point's"]
    assert said["above_0"] > 190 and 0.25 < said["mean"] < 0.35 and said["a_split_so_uneven_by_chance"] < 1e-20 and said["its_standard_error"] < 0.02
    letters = found["how much likelier the whole numbers make letters than words (logs, within a question)"]
    marks = found["how much likelier the whole numbers make marks than words (logs, within a question)"]
    assert letters["mean"] == pytest.approx(0.3, abs=0.03) and letters["above_0"] > 190 and abs(marks["mean"]) < 0.03
    unsure = found["the same where floating point is unsure (its own lean within 1 either way)"]
    assert 0 < unsure["questions"] < 200 and 0.2 < unsure["mean"] < 0.4
    # scatter alone, as much as that, leans neither way
    scattered = first.read(kept_of(floating, floating + made.normal(0, 0.3, floating.shape)), PIECES)["the whole numbers' lean to a letter less floating point's"]
    assert abs(scattered["mean"]) < 3 * scattered["its_standard_error"] + 0.02 and scattered["a_split_so_uneven_by_chance"] > 0.01
    # the first tokens' kinds: where floating point begins with words and the whole numbers with a letter
    firsts = found["the likeliest first token, floating point's kind then the whole numbers'"]
    assert firsts.get("words then letter", 0) >= firsts.get("letter then words", 0)


def test_what_rests_on_no_comparison_of_tokens_known_by_different_rules():
    made = np.random.default_rng(5)
    floating = made.normal(0, 1, (240, len(PIECES)))
    floating[:, :12] += 9  # the twelve an answer may begin with are among the twenty likeliest on every question
    floating[::2, 4] += 2  # on half of them floating point would rather begin with a mark
    far = np.repeat([0.05, 0.3, 0.9], 80)[made.permutation(240)]  # how far apart the two models' scores are, by the question
    whole = floating + made.normal(0, 1, floating.shape) * far[:, None]
    whole[:, :4] += 0.4 * far[:, None]  # the four letters raised with it
    found = first.read(kept_of(floating, whole), PIECES)
    assert sorted(found["the tokens nearly always among the likeliest, the letters aside"]) == sorted(set(PIECES[4:12]) - {" A"})  # (a letter after a blank is a letter)
    chance = found["the chance that a letter begins the answer"]
    assert 0 < chance["floating point"] < chance["the whole numbers"] < 1 and chance["mean"] == pytest.approx(chance["the whole numbers"] - chance["floating point"])
    often = found["how much likelier the whole numbers make the four letters than those (logs, within a question)"]
    assert often["questions"] == 240 and often["mean"] == pytest.approx(0.4 * far.mean(), abs=3 * often["its_standard_error"]) and often["above_0"] > 150
    one_by_one = found["the same than each of those"]
    assert set(one_by_one) == set(PIECES[4:12]) - {" A"} and all(0.05 < each["mean"] < 0.3 and each["questions"] > 216 for each in one_by_one.values())
    by_floats = found["the same beside the other tokens among floating point's likeliest alone"]
    by_wholes = found["the same beside the other tokens among the whole numbers' likeliest alone"]
    assert by_floats["mean"] == pytest.approx(0.4 * far.mean(), abs=3 * by_floats["its_standard_error"]) and by_wholes["mean"] > 0.05
    thirds = found["by how far apart the two models' scores are on a question (over floating point's likeliest, those and the letters left out), in thirds"]
    assert list(thirds) == ["closest", "between", "furthest"]
    assert thirds["closest"]["how far apart on average"] < thirds["between"]["how far apart on average"] < thirds["furthest"]["how far apart on average"]
    raised = [thirds[name]["the letters less the tokens nearly always there"]["mean"] for name in thirds]
    assert raised[0] == pytest.approx(0.02, abs=0.03) and raised[0] < raised[1] < raised[2] and raised[2] == pytest.approx(0.36, abs=0.12)
    assert all(thirds[name]["the lean to a letter"]["questions"] == 80 for name in thirds)
    assert found["the likeliest of the four letters is the same in both"] > 150
    # a raise that is the same on every question does not seem to grow with the distance (which holds no letter)
    fixed = floating + made.normal(0, 1, floating.shape) * far[:, None]
    fixed[:, :4] += 0.3
    thirds = first.read(kept_of(floating, fixed), PIECES)["by how far apart the two models' scores are on a question (over floating point's likeliest, those and the letters left out), in thirds"]
    assert all(thirds[name]["the letters less the tokens nearly always there"]["mean"] == pytest.approx(0.3, abs=0.02 + 3 * thirds[name]["the letters less the tokens nearly always there"]["its_standard_error"]) for name in thirds)
    # scores as far apart, no matter on which token, do not lean so: the real lean stands outside the dealings
    again = first.dealt(kept_of(floating, whole), PIECES, 200, seed=1)
    for name in ("the lean to a letter", "the chance that a letter begins the answer"):
        assert again[name]["real"] > again[name]["dealt_2.5_to_97.5_in_100"][1] and again[name]["dealings_as_far_from_their_mean"] <= 2 and again[name]["dealings"] == 200
    # and where nothing was raised the real one stands among them
    plain = first.dealt(kept_of(floating, floating + made.normal(0, 1, floating.shape) * far[:, None]), PIECES, 200, seed=1)
    assert plain["the lean to a letter"]["dealings_as_far_from_their_mean"] > 2
    alike = first.read(kept_of(floating, floating), PIECES)
    assert alike["the chance that a letter begins the answer"]["mean"] == 0 and alike["the likeliest of the four letters is the same in both"] == 240
