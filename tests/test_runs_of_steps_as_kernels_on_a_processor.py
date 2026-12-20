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
from test_integer_forward import FROM_TEXT, cards_core, exported, exported_gated, read_on_a_card_as_the_reference_reads  # noqa: E402, F401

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
