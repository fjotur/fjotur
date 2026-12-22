"""Which maker's runtime a device is reached by, and what each says it has."""

import types

import pytest

from fjotur.engines import makers


def a_pytorch(cuda="13.2", hip=None, tf32=False, highest="highest", onednn="none", onednn_tf32=False):
    return types.SimpleNamespace(version=types.SimpleNamespace(cuda=cuda, hip=hip, xpu="20250201"),
                                 get_float32_matmul_precision=lambda: highest,
                                 backends=types.SimpleNamespace(cuda=types.SimpleNamespace(matmul=types.SimpleNamespace(allow_tf32=tf32)),
                                                                mkldnn=types.SimpleNamespace(matmul=types.SimpleNamespace(fp32_precision=onednn),
                                                                                             allow_tf32=onednn_tf32)))


def test_a_card_named_cuda_is_nvidias_and_anything_else_is_pytorchs_device_as_it_is():
    t = a_pytorch()
    assert type(makers.for_device("cuda", t)) is makers.Nvidia
    assert type(makers.for_device("cuda:1", t)) is makers.Nvidia
    for device in ("cpu", "mps"):
        assert type(makers.for_device(device, t)) is makers.Plain


def test_amds_pytorch_names_its_cards_cuda_too_and_is_not_taken_for_nvidias():
    t = a_pytorch(cuda=None, hip="7.2")
    for system in ("Linux", "WSL2", "Windows"):
        with pytest.raises(NotImplementedError, match=f"not yet been checked on amd's cards on {system}"):
            makers.for_device("cuda", t, system=system)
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


def test_a_card_named_xpu_is_intels_and_is_not_computed_on_before_it_has_been_checked():
    t = a_pytorch()
    with pytest.raises(NotImplementedError, match="intel's cards"):
        makers.for_device("xpu", t)
    intel = makers.for_device("xpu:0", t, untried=True)
    assert type(intel) is makers.Intel and intel.records and not intel.fuses
    assert intel.byte_products() is None and intel.own_kernels("xpu") is None and intel.built_for() == "20250201"


@pytest.mark.parametrize("set_to", [{"highest": "high"}, {"onednn": "tf32"}, {"onednn": "bf16"}, {"onednn_tf32": True}])
def test_intels_products_set_to_round_are_refused(set_to):
    makers.Intel(a_pytorch()).exact()
    makers.Intel(a_pytorch(onednn="ieee")).exact()
    with pytest.raises(ValueError, match="round"):
        makers.Intel(a_pytorch(**set_to)).exact()


def test_linux_under_windows_is_a_system_of_its_own():
    assert makers.this_system("Linux", "6.8.0-generic") == "Linux"
    assert makers.this_system("Linux", "6.6.87.2-microsoft-standard-WSL2") == "WSL2"
    assert makers.this_system("Windows", "11") == "Windows"


def test_a_maker_checked_on_linux_is_not_taken_under_wsl2(monkeypatch):
    t = a_pytorch(cuda=None, hip="7.2")
    monkeypatch.setitem(makers.TRIED, "amd", {"Linux"})
    with pytest.raises(NotImplementedError, match="on WSL2"):
        makers.for_device("cuda", t, system="WSL2")
    monkeypatch.setattr(makers, "this_system", lambda: "Linux")  # (not said: the system it runs on)
    assert type(makers.for_device("cuda", t)) is makers.Amd


def test_the_processors_own_graphics_is_told_apart():
    t = a_pytorch()
    t.cuda = types.SimpleNamespace(get_device_properties=lambda n: types.SimpleNamespace(is_integrated=n == 1))
    nvidia = makers.Nvidia(t)
    assert not nvidia.integrated(0) and nvidia.integrated(1)
    assert not makers.Plain(t).integrated(0)


def test_amds_passes_are_not_recorded_while_its_products_keep_one_workspace(monkeypatch):
    t = a_pytorch(cuda=None, hip="7.2")
    t.cuda = types.SimpleNamespace(CUDAGraph=lambda: "a recording")
    amd = makers.Amd(t)
    assert amd.new_recording() == "a recording"
    monkeypatch.setenv("TORCH_CUBLAS_WORKSPACE_CACHE", "1")
    with pytest.raises(ValueError, match="TORCH_CUBLAS_WORKSPACE_CACHE"):
        amd.new_recording()
    assert makers.Nvidia(t).new_recording() == "a recording"


def test_intels_own_graphics_is_told_apart():
    t = a_pytorch()
    t.xpu = types.SimpleNamespace(get_device_properties=lambda n: types.SimpleNamespace(is_integrated_gpu=n == 0))
    intel = makers.Intel(t)
    assert intel.integrated(0) and not intel.integrated(1)


def test_amds_maker_says_before_a_kernels_text_what_its_compiler_has_no_word_for_and_nvidias_says_nothing():
    """The kernels are written in the words of NVIDIA's compiler. What AMD's needs told is said by its maker, before
    a kernel written by hand and where the body begins of one made from text (nothing may stand before that one)."""
    seen = []
    cuda = types.SimpleNamespace(_compile_kernel=lambda source, name: seen.append(source) or name)
    t = types.SimpleNamespace(cuda=cuda)
    nvidia, amd = makers.Nvidia(t), makers.Amd(t)
    assert nvidia.kernel_prelude() == "" and makers.Maker(t).kernel_prelude() == ""
    assert nvidia.compile_kernel("the text", "one") == "one" and amd.compile_kernel("the text", "one") == "one"
    assert seen == ["the text", amd.kernel_prelude() + "the text"]
    told = amd.kernel_prelude()
    assert "#define __dp4a(" in told and "#define TOGETHER 0xffffffffull" in told and all(line.startswith("#define ") for line in told.splitlines())


def test_amds_library_of_products_is_asked_for_before_a_pass_is_recorded_and_nvidias_is_not():
    """Made while a pass is recorded, AMD's would take memory the recording stream refuses (PyTorch's notes for ROCm)."""
    done = []
    cuda = types.SimpleNamespace(current_blas_handle=lambda: done.append("the library asked for"), graph=lambda recording: done.append(f"recording into {recording}"))
    t = types.SimpleNamespace(cuda=cuda)
    makers.Amd(t).recording_into("a pass")
    assert done == ["the library asked for", "recording into a pass"]
    del done[:]
    makers.Nvidia(t).recording_into("a pass")
    assert done == ["recording into a pass"]
