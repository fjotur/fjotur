"""What the whole-number engine says it can do on a machine: plain data, a reason with every no, nothing built unless asked."""

import json
import subprocess
import types

import pytest

pytest.importorskip("numpy")

from fjotur.engines.whole import forward, here  # noqa: E402


def never(*args, **kwargs):
    raise AssertionError("nothing was to be built")


def test_without_building_the_instructions_are_told_and_the_ways_are_said_to_be_unknown():
    told = here.processor(building=never)
    assert json.loads(json.dumps(told)) == told  # plain data
    assert told["compiler"]["found"] and set(told["features"]) == set(here.FEATURES) and all(isinstance(has, bool) for has in told["features"].values())
    assert told["built"] is False and told["matrix_unit_bits"] is None and "built" in told["matrix_unit_bits_why_not"]
    own, *others = told["ways"]
    assert own["name"] == "own" and own["usable"] is True
    assert [way["name"] for way in others] == [way.name for way in forward.WAYS]
    assert all(way["usable"] is None and "built" in way["why_not"] for way in others)


def test_built_every_way_is_a_yes_or_a_no_with_its_reason_and_they_are_the_librarys_own():
    told = here.processor(build=True)
    assert json.loads(json.dumps(told)) == told and told["built"] is True
    lib = forward.build()
    takes = {way.name for way, _ in forward.ways_here(lib, here.AS_USED) if not way.runs}
    takes |= {way.name for way, _ in forward.ways_here(lib, forward.by_runs.VALUES_RUN) if way.runs}  # (asked about the runs its weights go with)
    for way in told["ways"][1:]:
        assert way["usable"] is (way["name"] in takes) and (way["why_not"] is None) == way["usable"], way
        if not way["usable"]:
            assert "needs" in way["why_not"]
    bits = int(lib.matrix_unit_bits())
    assert told["matrix_unit_bits"] == (bits or None) and (told["matrix_unit_bits_why_not"] is None) == bool(bits)
    # the matrix unit's way is there exactly where the compiler names the unit and its vectors are the size the way is written for
    assert ("unit, 8-bit" in takes) == ("unit, in runs" in takes) == (told["features"]["sme"] and bits == 512)


def test_where_there_is_no_compiler_it_says_so_and_nothing_is_called_usable():
    def none_here():
        raise RuntimeError("the processor's whole-number engine is C and has to be compiled: no compiler was found")

    for build in (False, True):
        told = here.processor(build=build, compiling=none_here, building=never)
        assert json.loads(json.dumps(told)) == told
        assert told["compiler"] == {"found": False, "why_not": "the processor's whole-number engine is C and has to be compiled: no compiler was found"}
        assert told["features"] is None and "no C compiler" in told["features_why_not"]
        assert all(way["usable"] is not True and "no C compiler" in way["why_not"] for way in told["ways"])


def test_the_compiler_is_asked_with_a_real_file_of_nothing():
    """Not with the system's name for nothing: on Windows one compiler took that for a file in its folder, and said
    nothing of the processor."""
    import os

    asked = []

    def watched(command, **kwargs):
        asked.append((list(command), [os.path.isfile(word) for word in command]))
        return subprocess.run(command, **kwargs)

    told = here.processor(run=watched, building=never)
    assert told["features"] is not None
    question = next(command for command, _ in asked if "-dM" in command)
    exists = next(there for command, there in asked if "-dM" in command)
    sources = [word for word, there in zip(question, exists) if word.endswith(".c")]
    assert len(sources) == 1 and exists[question.index(sources[0])] and os.devnull not in question and "nul" not in [word.lower() for word in question]


def test_a_compiler_that_will_not_say_what_the_processor_has_still_builds():
    """What it has is then told by the build alone: the ways are the library's, and the own sums are there."""
    def silent(command, **kwargs):
        if "-dM" in command:
            return subprocess.CompletedProcess(command, 1, "", "nothing.c:1:1: error: it would not")
        return subprocess.run(command, **kwargs)

    told = here.processor(run=silent, building=never)
    assert told["compiler"]["found"] and isinstance(told["compiler"]["version"], str)
    assert told["features"] is None and "would not say what this processor has: nothing.c:1:1: error: it would not" in told["features_why_not"]
    assert told["ways"][0]["usable"] is True and all(way["usable"] is None for way in told["ways"][1:])
    told = here.processor(build=True, run=silent)
    assert told["built"] is True and told["features"] is None and told["ways"][0]["usable"] is True
    assert all(isinstance(way["usable"], bool) for way in told["ways"])


def test_a_compiler_that_cannot_be_run_or_that_fails_to_build_is_said():
    def gone(*args, **kwargs):
        raise FileNotFoundError("cc")

    told = here.processor(run=gone, building=never)
    assert told["compiler"]["found"] is False and "could not be run" in told["compiler"]["why_not"] and told["features"] is None

    def breaks(*args, **kwargs):
        raise subprocess.CalledProcessError(1, "cc")

    told = here.processor(build=True, building=breaks)
    assert told["built"] is False and told["features"] is not None
    assert all(way["usable"] is not True and "could not be built" in way["why_not"] for way in told["ways"])


def a_pytorch(cuda, cards=(), available=True, jiterator=True, integrated=()):
    """What ``here.cards`` asks of PyTorch, said by hand. ``integrated``: the numbers of the processor's own graphics."""
    asked = types.SimpleNamespace(
        is_available=lambda: available and bool(cards), device_count=lambda: len(cards),
        get_device_name=lambda number: cards[number][0], get_device_capability=lambda number: (8, 9),
        get_device_properties=lambda number: types.SimpleNamespace(is_integrated=number in integrated),
        mem_get_info=lambda number: (cards[number][2], cards[number][1]))
    return types.SimpleNamespace(__version__="2.15.0+test", version=types.SimpleNamespace(cuda=cuda), cuda=asked)


def test_a_machine_without_a_card_says_why():
    assert here.cards(a_pytorch(None)) == {"torch": "2.15.0+test", "cuda": None, "cards": [], "why_not": "this PyTorch is built for no card"}
    told = here.cards(a_pytorch("13.2"))
    assert told["cards"] == [] and told["why_not"] == "PyTorch finds no card it can use here"


def test_each_card_is_told_with_its_memory_and_whether_the_makers_product_of_bytes_can_be_called():
    torch = a_pytorch("13.2", cards=[("a card", 12 << 30, 11 << 30), ("another", 8 << 30, 1 << 30)])
    told = here.cards(torch, products=lambda device: (None, "the card maker's library is not among the files this PyTorch came with"),
                      kernels=lambda torch: (False, "this PyTorch has no jiterator"))
    assert json.loads(json.dumps(told)) == told and told["why_not"] is None
    first, second = told["cards"]
    assert (first["device"], first["name"], first["capability"], first["memory_bytes"], first["memory_free_bytes"]) == ("cuda:0", "a card", [8, 9], 12 << 30, 11 << 30)
    assert second["memory_free_bytes"] == 1 << 30
    assert first["byte_product"] == {"usable": False, "why_not": "the card maker's library is not among the files this PyTorch came with"}
    assert first["one_step_kernels"] == {"usable": False, "why_not": "this PyTorch has no jiterator"}
    told = here.cards(torch, memory=False, products=lambda device: (object(), ""), kernels=lambda torch: (True, ""))
    assert told["cards"][0]["memory_bytes"] is None and told["cards"][0]["byte_product"] == {"usable": True, "why_not": None}
    assert told["cards"][0]["one_step_kernels"] == {"usable": True, "why_not": None}


def test_the_processors_own_graphics_is_left_out_and_said_and_the_cards_keep_pytorchs_numbers():
    torch = a_pytorch("13.2", cards=[("the processor's", 2 << 30, 1 << 30), ("a card", 16 << 30, 15 << 30)], integrated=(0,))
    told = here.cards(torch, products=lambda device: (None, ""), kernels=lambda torch: (True, ""))
    assert [(card["device"], card["name"]) for card in told["cards"]] == [("cuda:1", "a card")]
    assert told["left_out"] == [{"device": "cuda:0", "name": "the processor's", "why": "the processor's own graphics, sharing the machine's memory"}]


def test_a_folder_that_may_hold_no_programs_is_said_with_what_to_do(monkeypatch):
    import types

    monkeypatch.setattr(here.os, "ST_NOEXEC", 8, raising=False)
    said = here._no_programs_from("/kept/built", lambda folder: types.SimpleNamespace(f_flag=8 | 2), elsewhere="set XDG_CACHE_HOME to a folder of this user's own")
    assert "--tmpfs /kept/built:exec,mode=0700,uid=" in said and "set XDG_CACHE_HOME to a folder of this user's own that does" in said
    assert "TMPDIR" not in said  # (the C side is not kept among temporary files: that folder is not this user's alone everywhere)
    assert "or set" not in here._no_programs_from("/kept/built", lambda folder: types.SimpleNamespace(f_flag=8))  # (no such setting on this system: none is named)
    assert here._no_programs_from("/kept/built", lambda folder: types.SimpleNamespace(f_flag=2)) == ""
