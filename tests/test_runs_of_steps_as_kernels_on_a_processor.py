"""A card's core that goes by the kernels a card's compiler makes of text (``card_fused.Fused``), on this processor:
the same text compiled here (``kernels_from_text_on_a_processor``), so that such a core is set against the spec
on a machine without a card."""

import sys

import pytest

torch = pytest.importorskip("torch")
np = pytest.importorskip("numpy")

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1] / "reference"))
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
import integer_spec  # noqa: E402, I001
from test_integer_forward import (  # noqa: E402, F401
    FROM_TEXT, a_model_with_layers_of_two_kinds, cards_core, exported, exported_gated, exported_several_streams, exported_several_streams_in_runs, its_tokens,
    read_on_a_card_as_the_reference_reads, tokens)

from fjotur.engines.whole import card_fused  # noqa: E402

WAYS = [FROM_TEXT, FROM_TEXT + ", step by step"]


@pytest.mark.parametrize("how", WAYS)
def test_attention_with_a_gate_is_the_references_by_kernels_made_of_text(exported_gated, how):
    model = cards_core(how).open(exported_gated)
    assert type(model) is card_fused.Fused and not model.goes_without
    read_on_a_card_as_the_reference_reads(model, integer_spec.Reference(exported_gated), how)


@pytest.mark.parametrize("how", WAYS)
@pytest.mark.parametrize("name", ["runs of 16", "runs of 24", "runs of 16, mixed by 32"])
def test_the_first_kind_of_attention_is_the_references_by_kernels_made_of_text(exported, name, how):
    arrays = exported[name]
    arrays = arrays[0] if isinstance(arrays, tuple) else arrays
    model = cards_core(how).open(arrays)
    assert type(model) is card_fused.Fused and not model.goes_without
    read_on_a_card_as_the_reference_reads(model, integer_spec.Reference(arrays), how)


@pytest.mark.parametrize("how", WAYS)
@pytest.mark.parametrize("kept", ["laid out as rows", "in runs"])
def test_several_streams_to_a_position_are_the_references_by_kernels_made_of_text(exported_several_streams, exported_several_streams_in_runs, kept, how):
    """A model that keeps four streams to a position, by the core that goes by kernels: what a step reads of the
    streams and how they are joined after it are kernels of the card's own there (``streams_read``,
    ``joined_back``), and the scores are the reference's in calls of several sizes, jobs sharing passes, and a job
    read in two parts of the model."""
    arrays = exported_several_streams if kept == "laid out as rows" else exported_several_streams_in_runs
    model = cards_core(how).open(arrays)
    assert type(model) is card_fused.Fused and model.streams == 4 and {"_weighed", "_joined"} <= model.checked
    read_on_a_card_as_the_reference_reads(model, integer_spec.Reference(arrays), how, sizes=(1, 3, 56), split=3, tokens=its_tokens)


def test_what_the_streams_kernels_are_not_written_for_goes_as_the_separate_steps_do(exported_several_streams):
    """The two kernels of several streams read the rows that are there, in one piece, by one shift: what the
    separate steps take otherwise (one row of shares for every position, a table that does not lie in one piece)
    is given as those steps give it, what they refuse (a width the streams do not divide, no streams at all) is
    refused, not answered by a kernel, and a shift of 64 places or more (63 the other way) is left to the core's own shift."""
    from fjotur.engines.whole import card

    model = cards_core(FROM_TEXT).open(exported_several_streams)
    t, made_by = model.card.t, torch.Generator().manual_seed(5)
    table, streams, width = model.always["sigmoid"], model.streams, model.width
    drawn = lambda shape, most: t.randint(-most, most + 1, shape, generator=made_by).to(table.device)  # noqa: E731
    h, made, weighed, normed = drawn((3, streams * width), model.most), drawn((3, width), 2**30), drawn((3, streams * width), card.TOP), drawn((3, streams * width), card.TOP)
    back = table[drawn((3, streams), card.TOP) + card.TOP]
    assert model._joined_fits(h, 1, made, back) and model._weighed_fits(weighed, normed, 16)  # (the kernels are there, and take what a read gives them)

    # one row of shares, which the separate steps count for every position
    assert not model._joined_fits(h, 1, made, back[:1])
    assert t.equal(model._joined(h, 1, made, back[:1], 0, "mlp"), card.OnCard._joined(model, h, 1, made, back[:1], 0, "mlp"))
    # a table kept as every other number of a longer one
    apart = t.zeros(2 * len(table), dtype=table.dtype, device=table.device)[::2]
    apart.copy_(table)
    model.always["sigmoid"] = apart
    try:
        assert not model._weighed_fits(weighed, normed, 16)
        strided = model._weighed(weighed, normed, 16)
    finally:
        model.always["sigmoid"] = table
    assert t.equal(strided, model._weighed(weighed, normed, 16)) and model._weighed_fits(weighed, normed, 16)
    # a table without a place for the largest 16-bit number: the kernel would read past its end
    model.always["sigmoid"] = table[:-1].contiguous()
    try:
        assert not model._weighed_fits(weighed, normed, 16)
    finally:
        model.always["sigmoid"] = table
    assert model._weighed_fits(weighed, normed, 16)
    for by in (64, -63, 2**31 + 1):  # (the last is no number a kernel's 32-bit parameter holds)
        assert not model._weighed_fits(weighed, normed, by) and not model._joined_fits(h, by, made, back)
    # what the separate steps refuse
    refused = {"no streams": lambda: model._joined(h, 1, made, back[:, :0], 0, "mlp"), "a stream two numbers short": lambda: model._joined(h[:, :-2], 1, made, back, 0, "mlp"),
               "a width the streams do not divide": lambda: model._weighed(weighed[:, :6], normed[:, :6], 16)}
    for what, asked in refused.items():
        with pytest.raises((RuntimeError, OverflowError)):
            asked()
            pytest.fail(f"{what}: answered, where the separate steps refuse")


@pytest.fixture(scope="module")
def exported_experts_with_offsets(tmp_path_factory):
    """A mixture of experts whose file keeps every expert's gate and down 4 bits a weight and its up 5 bits, in the
    kinds of run that have an offset beside their scale. As whole numbers."""
    import json

    import integer_model
    import test_integer_forward
    from gguf_files import a_gguf_of_two_kinds

    gguf = test_integer_forward.gguf  # (the module that reads such a file, as those tests name it)
    directory = tmp_path_factory.mktemp("experts_with_offsets")
    a_model_with_layers_of_two_kinds(directory, experts=6, as_given_out=True, value_heads=4, value_wide=32, inner=(256, 64), width=256, feeds=256)
    said = json.loads((directory / "config.json").read_text(encoding="utf-8"))
    kinds = {"experts.down_proj.weight": "Q4_K", "experts.gate_proj.weight": "Q4_K", "experts.up_proj.weight": "Q5_K"}
    file = gguf.File(a_gguf_of_two_kinds(directory, directory / "model.gguf", kinds=kinds))
    torch.manual_seed(0)
    with torch.no_grad():
        return integer_spec.whole_numbers(integer_model.Model(gguf.AsItsOriginal(file, said)), [tokens(150, seed) for seed in range(10, 16)], run=32)[0]


@pytest.mark.parametrize("how", WAYS)
def test_experts_whose_runs_have_offsets_are_the_references_by_the_kernels_of_their_own(exported_experts_with_offsets, how):
    """Each position's narrowed values are handed to its experts' products as the card's kernel made them (values,
    steps, and each run's step times the sum of its values), and what the experts made is added up by one kernel:
    with experts whose runs have offsets, where a sum of values that is wrong for an expert shows in the scores,
    the scores are the reference's, and both steps went those ways in the reads, not only when the core was made."""
    arrays = exported_experts_with_offsets
    assert [arrays[f"0.e5.{short}.runs"].tolist() for short in ("down", "gate", "up")] == [[0], [0], [1]] and "0.e5.gate.run.less" in arrays
    model = cards_core(how).open(arrays)
    assert type(model) is card_fused.Fused and not model.goes_without and "_experts_added" in model.checked
    before = dict(model.by_own)
    assert before["_experts_added"] > 0 and before["_for_each_expert"] == 0  # (the first is held to the separate steps as the core is made)
    read_on_a_card_as_the_reference_reads(model, integer_spec.Reference(arrays), how)
    assert model.by_own["_experts_added"] > before["_experts_added"] and model.by_own["_for_each_expert"] > 0


def test_values_narrowed_by_a_kernel_go_to_each_expert_as_the_separate_steps_lay_them(exported_experts_with_offsets):
    """What ``_for_each_expert`` makes of values the card's kernel narrowed is, number for number, what a product
    kept in runs made of the two tensors of the separate steps: the values, each run's step, and each run's step
    times the sum of its values, a position's once for each expert it goes through, one after another; a row of
    nothing and rows at the limits among them. So too where the columns do not make whole runs (the last run is
    filled out with nothing, and what the kernel made of it is handed on as it is)."""
    from fjotur.engines.whole import card

    model = cards_core(FROM_TEXT).open(exported_experts_with_offsets)
    t, made_by = model.card.t, torch.Generator().manual_seed(7)
    assert model.chosen > 1 and model.width % model.run == 0 and (model.width + 6) % model.run
    for width in (model.width, model.width + 6):
        rows = t.randint(-card.STREAM, card.STREAM + 1, (7, width), generator=made_by)
        rows[2] = 0
        rows[4] = card.STREAM
        rows[5, ::3] = -card.STREAM
        narrowed = model._narrowed(rows)
        assert isinstance(narrowed, card_fused.Narrow) and narrowed.values.shape[1] == -(-width // model.run) * model.run
        before = model.by_own["_for_each_expert"]
        mine = model._for_each_expert(narrowed)
        assert isinstance(mine, card_fused.Narrow) and model.by_own["_for_each_expert"] == before + 1 and mine.run == narrowed.run
        narrow, step = card.OnCard._for_each_expert(model, tuple(narrowed))  # as a product kept in runs takes the two apart (``_product_of``)
        count = narrow.shape[1]
        steps = step.reshape(-1, count).T.contiguous()
        assert count == 7 * model.chosen and mine.values.dtype == t.int8
        assert t.equal(mine.values, narrow.to(t.int8).swapaxes(0, 1).reshape(count, -1))
        assert t.equal(mine.steps, steps) and t.equal(mine.offs, narrow.sum(dim=-1).long().T * steps)
        assert mine.offs.abs().max() > 0 and not mine.offs[2 * model.chosen:3 * model.chosen].any()  # (offsets there are, and none of the row of nothing)
    assert card.OnCard._for_each_expert(model, (narrow, step))[0].shape[1] == count * model.chosen  # (what is not the kernel's goes as it went)


def test_what_experts_made_is_cut_off_where_the_separate_steps_cut_it(exported_experts_with_offsets):
    """The kernel that adds up what a position's experts made cuts each number off at the limit itself: a number at
    the limit and one short of it stay, one past it is the limit, either way; and a limit below nothing, which the
    library's own cut-off answers in its own way, is left to the separate steps."""
    from fjotur.engines.whole import card

    model = cards_core(FROM_TEXT).open(exported_experts_with_offsets)
    t, chosen, width = model.card.t, model.chosen, model.width
    most = 1000
    made = t.zeros((6 * chosen, width), dtype=t.int64)
    for position, number in enumerate((most, most + 1, most - 1, -most, -most - 1, -most + 1)):
        made[position * chosen, 5] = number  # the position's first expert alone makes it
        made[position * chosen + chosen - 1, 9] = number  # and its last
    counts = t.ones((6, chosen), dtype=t.int64)
    counts[:, -1] = 3
    before = model.by_own["_experts_added"]
    total = model._experts_added(made, counts, most)
    assert model.by_own["_experts_added"] == before + 1 and t.equal(total, card.OnCard._experts_added(model, made, counts, most))
    assert total[:, 5].tolist() == [most, most, most - 1, -most, -most, -most + 1] and total[:, 9].tolist() == [3 * n for n in (most, most, most - 1, -most, -most, -most + 1)]
    assert not total[:, [n for n in range(width) if n not in (5, 9)]].any()
    # parts that do not lie where the card's tables do: left to the separate steps, which take or refuse them
    model._on_the_card = lambda *parts: False
    try:
        elsewhere = model._experts_added(made, counts, most)
    finally:
        del model._on_the_card
    assert model.by_own["_experts_added"] == before + 1 and t.equal(elsewhere, total)
    below = model._experts_added(made, counts, -5)
    assert model.by_own["_experts_added"] == before + 1 and t.equal(below, card.OnCard._experts_added(model, made, counts, -5))
