"""``experiments/other-makers/ops_compared.py``: that it names the operation a device does differently, and only that
one, before a new maker's card is set against the processor with it."""
import json
import pathlib
import sys

import pytest

np = pytest.importorskip("numpy")
torch = pytest.importorskip("torch")
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / "experiments" / "other-makers"))
import ops_compared  # noqa: E402
from test_integer_forward import exported_in_runs  # noqa: E402, F401  (the model the script is given)


def shifted_towards_nothing(func, args, kwargs):
    """A device whose shift to the right of a negative number rounds towards nothing, as a division does, and not down."""
    if "rshift" in str(func):
        return torch.where(args[0] < 0, -((-args[0]) >> args[1]), args[0] >> args[1])
    return func(*args, **kwargs)


def steps():
    numbers = torch.tensor([-9, 7, -1, 40], dtype=torch.int64)
    halved = numbers >> 1
    halved.add_(3)  # (writes into what it is given)
    return (halved * numbers).clamp(-50, 50).sum()


def test_steps_done_again_on_the_processor_are_the_same_and_one_that_writes_into_what_it_is_given_is_done_again_from_what_it_was_given():
    with ops_compared.Compared("cpu") as compared:
        steps()
    assert compared.differ == [] and compared.allowed == []
    assert compared.compared["add_.Tensor"] == 1 and sum(compared.compared.values()) >= 5


def test_the_operation_a_device_does_differently_is_named_with_where_and_what_and_no_other_is():
    with ops_compared.Compared("cpu", again=shifted_towards_nothing) as compared:
        steps()
    assert [one["operation"] for one in compared.differ] == ["__rshift__.Scalar"] and dict(compared.differing) == {"__rshift__.Scalar": 1}
    (found,) = compared.differ[0]["differs"]
    assert found["numbers"] == 2 and found["of"] == 4 and found["first (place, card, processor)"][0] == ([0], -5, -4)
    assert compared.differ[0]["given"] == ["int64[4]"]


def test_what_pytorch_leaves_open_is_told_apart_from_what_differs():
    """A place written twice in one call keeps whichever write the device did last, and equal numbers may come in
    another order: neither is a wrong answer, and the core goes by neither."""
    def the_other_way(func, args, kwargs):
        if "index_copy_" in str(func):
            return func(args[0], args[1], args[2].flip(0), args[3].flip(0))
        if "topk" in str(func):
            values, places = func(*args, **kwargs)
            return values, places.flip(0) if (values == values[0]).all() else places
        return func(*args, **kwargs)

    with ops_compared.Compared("cpu", again=the_other_way) as compared:
        torch.zeros(3, dtype=torch.int64).index_copy_(0, torch.tensor([1, 1]), torch.tensor([5, 6]))
        torch.tensor([4, 4, 4]).topk(2)
    assert compared.differ == [] and [(one["operation"], one["why allowed"]) for one in compared.allowed] == [
        ("index_copy_.default", "a place was written more than once in one call"), ("topk.default", "equal numbers in another order")]

    def wrong(func, args, kwargs):
        if "index_copy_" in str(func):
            return func(args[0], args[1], args[2], args[3] + 1)
        if "topk" in str(func):
            values, places = func(*args, **kwargs)
            return values - 1, places
        return func(*args, **kwargs)

    with ops_compared.Compared("cpu", again=wrong) as compared:
        torch.zeros(3, dtype=torch.int64).index_copy_(0, torch.tensor([1, 2]), torch.tensor([5, 6]))  # (no place twice: a wrong number is wrong)
        torch.tensor([4, 4, 4]).topk(2)
    assert [one["operation"] for one in compared.differ] == ["index_copy_.default", "topk.default"] and compared.allowed == []


def test_numbers_of_floating_point_are_the_same_only_bit_for_bit_and_what_was_never_set_is_not_compared():
    def nearly(func, args, kwargs):
        out = func(*args, **kwargs)
        return torch.nextafter(out, out + 1) if "sqrt" in str(func) else out

    with ops_compared.Compared("cpu", again=nearly) as compared:
        torch.tensor([2.0, 3.0]).sqrt()
        torch.empty(4)
    assert [one["operation"] for one in compared.differ] == ["sqrt.default"] and compared.not_compared == {"empty.memory_format": 1}


@pytest.mark.parametrize("exported_in_runs", [False], indirect=True, ids=["scores against the token table"])
def test_the_script_runs_through_on_a_processor_and_ends_in_failure_where_an_operation_differs(exported_in_runs, tmp_path, capsys):
    np.savez(tmp_path / "model.npz", **exported_in_runs)
    asked = [str(tmp_path / "model.npz"), "--device", "cpu", "--layers", "1", "--tokens-below", "40", "--out", str(tmp_path / "report.json")]
    assert ops_compared.main(asked) == 0
    report = json.loads((tmp_path / "report.json").read_text(encoding="utf-8"))
    assert report["maker"] == "plain" and report["paths"]["the library's steps"]["streams"] == "equal" and report["paths"]["as it runs"]["streams"] == "equal"
    assert report["paths"]["the library's steps"]["differ"] == [] and sum(report["paths"]["the library's steps"]["operations"].values()) > 100
    assert report["paths"]["passes recorded"] == "this maker has none"
    capsys.readouterr()
    assert ops_compared.main(asked, again=shifted_towards_nothing) == 1
    report = json.loads((tmp_path / "report.json").read_text(encoding="utf-8"))
    assert {one["operation"].split(".")[0] for one in report["paths"]["the library's steps"]["differ"]} == {"__rshift__"}
    assert "DIFFERS: __rshift__" in capsys.readouterr().out
