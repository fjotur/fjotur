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
    t = a_pytorch(cuda=None, hip="7.2")
    with pytest.raises(NotImplementedError, match="amd's cards"):  # not yet checked on a real one
        makers.for_device("cuda", t)
    amd = makers.for_device("cuda", t, untried=True)
    assert type(amd) is makers.Amd and amd.built_for() == "7.2" and amd.byte_products() is None
    assert amd.records and amd.fuses


def test_a_maker_checked_on_one_system_is_not_taken_on_another(monkeypatch):
    t = a_pytorch(cuda=None, hip="7.2")
    monkeypatch.setitem(makers.TRIED, "amd", {"Linux"})
    assert type(makers.for_device("cuda", t, system="Linux")) is makers.Amd
    with pytest.raises(NotImplementedError, match="on Windows"):
        makers.for_device("cuda", t, system="Windows")


def test_amds_library_set_to_round_its_products_is_refused(monkeypatch):
    amd = makers.Amd(a_pytorch(cuda=None, hip="7.2"))
    amd.exact()
    monkeypatch.setenv("HIPBLASLT_ALLOW_TF32", "1")
    with pytest.raises(ValueError, match="HIPBLASLT_ALLOW_TF32"):
        amd.exact()
    with pytest.raises(ValueError, match="allow_tf32"):
        makers.Amd(a_pytorch(cuda=None, hip="7.2", tf32=True)).exact()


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
