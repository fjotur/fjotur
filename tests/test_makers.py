"""Which maker's runtime a device is reached by, and what each says it has."""

import types

import pytest

from fjotur.engines import makers


def a_pytorch(cuda="13.2", hip=None, tf32=False):
    return types.SimpleNamespace(version=types.SimpleNamespace(cuda=cuda, hip=hip),
                                 backends=types.SimpleNamespace(cuda=types.SimpleNamespace(matmul=types.SimpleNamespace(allow_tf32=tf32))))


def test_a_card_named_cuda_is_nvidias_and_anything_else_is_pytorchs_device_as_it_is():
    t = a_pytorch()
    assert type(makers.for_device("cuda", t)) is makers.Nvidia
    assert type(makers.for_device("cuda:1", t)) is makers.Nvidia
    for device in ("cpu", "mps"):
        assert type(makers.for_device(device, t)) is makers.Plain


def test_amds_pytorch_names_its_cards_cuda_too_and_is_not_taken_for_nvidias():
    with pytest.raises(NotImplementedError, match="AMD"):
        makers.for_device("cuda", a_pytorch(cuda=None, hip="7.2"))


def test_a_card_set_to_round_its_products_is_refused():
    makers.Nvidia(a_pytorch()).exact()
    with pytest.raises(ValueError, match="allow_tf32"):
        makers.Nvidia(a_pytorch(tf32=True)).exact()


def test_pytorchs_device_as_it_is_has_no_card_memory_and_nothing_recorded_or_compiled():
    plain = makers.Plain(a_pytorch())
    plain.exact()
    plain.give_back()
    plain.wait()
    assert plain.memory("cpu") is None and not plain.records and not plain.fuses
    assert plain.byte_products() is None and plain.own_kernels("cpu") is None
    assert plain.kernels_from_text()[0] is False
