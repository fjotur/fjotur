"""A file whose arrays are not of the sizes it says its model has is refused as it is opened, by both cores, and by the
processor's core once more where a layer is brought into memory and where a pass would compute it."""

import ctypes

import pytest

np = pytest.importorskip("numpy")

from fjotur.engines.whole import card, forward, sizes  # noqa: E402
from test_integer_forward import (exported, exported_choosing, exported_gated, exported_in_runs, exported_mixture, exported_several_streams, exported_two_kinds,  # noqa: E402, F401
                                  exported_two_kinds_mixture, exported_with_a_table, lib, loaded, pool, tokens)

MIXTURES = ("a mixture, runs of 16",)


def rows(arrays, name, count):
    """The file with ``count`` rows in that matrix, and in all that goes by its rows."""
    had = len(arrays[name + ".w"])
    return {key: np.concatenate([a] * -(-count // had))[:count] if key.startswith(name + ".") and np.ndim(a) and len(a) == had else a for key, a in arrays.items()}


def said(arrays, experts, chosen):
    return {**arrays, "moe": np.concatenate([np.array([experts, chosen], dtype=arrays["moe"].dtype), arrays["moe"][2:]])}


def cases(arrays):
    experts, chosen = int(arrays["moe"][0]), int(arrays["moe"][1])
    yield "fewer experts said", said(arrays, experts - 2, min(chosen, experts - 2))
    yield "one expert said", said(arrays, 1, 1)
    yield "more experts said", said(arrays, experts + 2, chosen)
    for count in (experts - 2, experts + 2, 64, 1024, 65536):
        yield f"{count} rows", rows(arrays, "1.route", count)  # (not only the first layer is looked at)
    yield "one expert said, many rows", rows(said(arrays, 1, 1), "0.route", 1024)
    yield "fewer grids than rows", {**arrays, "0.route.f": arrays["0.route.f"][:-1]}
    yield "fewer columns", {**arrays, "0.route.w": arrays["0.route.w"][:, :-16]}


@pytest.mark.parametrize("name", MIXTURES)
def test_a_router_that_is_not_of_the_experts_the_file_says_is_refused_by_both_cores(exported_mixture, lib, pool, name):
    arrays = dict(exported_mixture[name])
    openers = {"processor": lambda a: loaded(a, lib, pool), "card": lambda a: card.Card("cpu", kept=None).open(a)}
    for core, opened in openers.items():
        opened(arrays)
        for case, given in cases(arrays):
            with pytest.raises(ValueError, match="the file is not a model's"):
                opened(given)
                pytest.fail(f"{core}: {case} was opened")


def test_the_row_a_shared_expert_is_counted_by_is_one(exported_mixture, lib, pool):
    shared = [arrays for arrays in exported_mixture.values() if len(arrays["moe"]) > 3 and int(arrays["moe"][3])]
    assert shared
    for arrays in shared:
        name = next(n for n in ("0.share",) if n + ".w" in arrays)
        for opened in (lambda a: loaded(a, lib, pool), lambda a: card.Card("cpu", kept=None).open(a)):
            opened(dict(arrays))
            with pytest.raises(ValueError, match=r"0.share.w: the router .* is not of 1 rows"):
                opened(rows(dict(arrays), name, 2))


@pytest.mark.parametrize("field, by", [("outs", 1000), ("outs", -1), ("cols", 16), ("cols", -16)])
@pytest.mark.parametrize("of", ["route", "q", "k", "v", "o", "gate", "up", "down", "scores"])
def test_the_processors_core_computes_no_pass_with_a_matrix_of_another_size_however_it_came_there(exported, exported_mixture, lib, pool, of, field, by):
    model = loaded(dict(exported_mixture[MIXTURES[0]] if of == "route" else exported["runs of 16"]), lib, pool)
    text = tokens(12, 3)
    before = model.part(model.job(64), tokens=text, wanted=1, scores=True)
    layer = model.kept_layers[1]
    product = forward.Mixture.from_address(layer.mixture).route if of == "route" else model.model.scores if of == "scores" else getattr(layer, of)
    had = getattr(product, field)
    setattr(product, field, had + by)  # (as the opening's own look, passed by, would leave it)
    assert of == "scores" or not lib.layer_goes_together(ctypes.addressof(model.model), 1)
    with pytest.raises(Exception) as refused:
        model.part(model.job(64), tokens=text, wanted=1, scores=True)
    assert not isinstance(refused.value, (AssertionError, ctypes.ArgumentError))
    setattr(product, field, had)
    after = model.part(model.job(64), tokens=text, wanted=1, scores=True)
    assert str(before) == str(after)


def test_a_layer_is_not_brought_into_memory_with_an_expert_of_another_size(exported_mixture, lib, pool, monkeypatch):
    """Every expert is looked at once, as its layer is laid out: they are too many for every pass."""
    monkeypatch.setattr(forward, "refuse_unless_sized", lambda *given: None)
    arrays = dict(exported_mixture[MIXTURES[0]])
    loaded(arrays, lib, pool)
    last = int(arrays["moe"][0]) - 1
    for name in ("gate", "up", "down"):
        with pytest.raises(ValueError, match="layer 1: its matrices are not of the sizes"):
            loaded(rows(arrays, f"1.e{last}.{name}", 2 * len(arrays[f"1.e{last}.{name}.w"])), lib, pool)


def every_kind(request, tmp_path_factory):
    """A small file of every kind of model, by name."""
    from test_gemma4_experts_on_the_processor import a_small_one
    from test_guessing_core import with_a_guessing_layer, in_whole_numbers
    import integer_model
    import torch

    def first(made):
        made = made[1] if isinstance(made, tuple) else made
        return made if "shape" in made else next(iter(made.values()))

    for name in ("exported", "exported_mixture", "exported_several_streams", "exported_choosing", "exported_gated", "exported_two_kinds_mixture", "exported_with_a_table"):
        yield name, first(request.getfixturevalue(name))
    yield "gemma4 with experts", a_small_one(tmp_path_factory.mktemp("gemma4 with experts"))
    directory, _ = with_a_guessing_layer(tmp_path_factory.mktemp("weights"))
    with torch.no_grad():
        trunk, _, _, layer = in_whole_numbers(integer_model.Files(directory), run=16, every=2)
    yield "a model with a guessing layer", trunk
    yield "a guessing layer", layer


def test_every_array_of_every_kind_of_file_has_its_size_said_and_is_refused_with_another(request, tmp_path_factory):
    looked = set()
    for kind, arrays in every_kind(request, tmp_path_factory):
        shapes = forward.shapes_with_runs(forward.written_as_a_models(arrays), {name: int(arrays[name + ".runs"][0]) for name in forward.by_runs.names(arrays)})
        mix = int(arrays["values.mix"][0]) if "values.mix" in arrays else 0
        sizes.refuse_unless_sized(arrays, shapes, mix)
        said = sizes.sizes(arrays, shapes)
        assert not sizes.beyond(shapes, said), kind
        for name in (name for name in said if name in shapes):
            looked.add(name.split(".", 1)[1] if name[0].isdigit() else name)
            for axis in range(len(shapes[name])):
                for by in (-1, 1, shapes[name][axis]):
                    other = list(shapes[name])
                    other[axis] += by
                    if name in ("embed.w", "cos", "sin") and axis == 0 and by < 0:
                        continue  # (fewer tokens, or positions: told by what goes with them, below)
                    with pytest.raises((ValueError, StopIteration), match="the file is not a model's"):
                        sizes.refuse_unless_sized(arrays, {**shapes, name: tuple(other)}, mix)
                        pytest.fail(f"{kind}: {name} of {other} was taken")
    assert {"q.w", "let.w", "z.w", "taps.w", "choose.q.w", "route.w", "share.w", "shared.up.w", "table.key.w", "table.taps.w", "hc0.back.w", "hc.G", "G_back_mlp", "enter.stream.w",
            "e0.down.w", "fade.A", "q.gain", "read.floor", "curve", "embed.f", "head.w"} <= looked


def test_heads_that_do_not_go_together_are_no_models(exported):
    arrays = dict(exported["runs of 16"])
    shapes = forward.shapes_of(arrays)
    layers, width, heads, kv_heads = (int(n) for n in arrays["shape"])
    for said in ((layers, width, heads, 0), (layers, width, heads, 3), (layers, width, 0, kv_heads), (layers + 1, width, heads, kv_heads)):
        with pytest.raises((ValueError, ZeroDivisionError, KeyError)):
            sizes.refuse_unless_sized({**arrays, "shape": np.array(said)}, shapes)


def test_a_table_read_by_tokens_whose_rows_are_not_all_there_is_refused_before_anything_is_computed(exported_with_a_table, lib, pool):
    arrays = dict(exported_with_a_table)
    at = int(arrays["table"][0])
    text = np.asarray(tokens(12, 3)) % len(arrays["embed.w"])
    wrong = {"sizes": arrays[f"{at}.table.sizes"] + len(arrays[f"{at}.table.rows"]), "starts": arrays[f"{at}.table.starts"] - 10**6, "rows": arrays[f"{at}.table.rows"][:, :-1]}
    openers = (lambda a: loaded(a, lib, pool), lambda a: held(card.Card("cpu", kept=None).open(a)))
    for opened in openers:
        model = opened(arrays)
        model.part(model.job(64), tokens=text, wanted=1, scores=True)
        for name, value in wrong.items():
            model = opened({**arrays, f"{at}.table.{name}": value})
            with pytest.raises(ValueError, match="these do not go together, and the file is not a model's"):
                model.part(model.job(64), tokens=text, wanted=1, scores=True)


def held(model):
    for piece in [*range(model.layers), "table", "scores"]:
        model.hold(piece)
    return model


@pytest.mark.parametrize("core", ["processor", "card"])
def test_a_place_past_a_jobs_end_or_a_token_that_is_none_is_refused_before_a_pass_begins(exported_choosing, lib, pool, core):
    """What is written and looked back at goes by what a job has read and the pass's positions; the lists of chosen
    positions by those too. Asked for more than there is, nothing reaches a kernel or the C side."""
    model = loaded(dict(exported_choosing), lib, pool) if core == "processor" else held(card.Card("cpu", kept=None).open(dict(exported_choosing)))
    text = np.asarray(tokens(40, 3)) % model.vocab
    job = model.job(32)
    for given in (text, np.array([model.vocab]), np.array([-1])):
        with pytest.raises(ValueError):
            model.part(job, tokens=given, wanted=1, scores=True)
        assert job.read == 0
    model.part(job, tokens=text[:30], wanted=1, scores=True)
    with pytest.raises(ValueError):
        model.part(job, tokens=text[30:], wanted=1, scores=True)
    assert job.read == 30


def as_a_file(path, arrays, short=None):
    """``arrays`` written as ``numpy.savez`` does; of the one named ``short`` the last bytes left out, its header as it was."""
    import io
    import zipfile

    with zipfile.ZipFile(path, "w") as file:
        for name, value in arrays.items():
            held = io.BytesIO()
            np.save(held, value)
            file.writestr(name + ".npy", held.getvalue()[:-8] if name == short else held.getvalue())
    return path


def test_an_array_taken_where_it_lies_is_of_its_kind_of_number_and_all_in_its_member(exported_in_runs, exported_with_a_table, lib, pool, tmp_path):
    """Taken as it lies, nothing brings an array to the kind a core reads, and what is read past its member's end is another array."""
    from fjotur.engines.whole import stored, table
    from fjotur.npz_map import NotMappable, mapped

    arrays = dict(exported_in_runs)
    parts = [next(name for name in arrays if name.endswith("." + part)) for part in ("small", "run.scale", "run.less", "block.scale", "block.less", "taps.w", "q.w", "embed.w") if
             any(name.endswith("." + part) for name in arrays)]
    assert len(parts) >= 5
    for name in parts:
        for other in (np.int8, np.uint8, np.int16, np.int32, np.int64):
            if other == arrays[name].dtype:
                continue
            for opened in (lambda a: loaded(a, lib, pool), lambda a: card.Card("cpu", kept=None).open(a)):
                with pytest.raises(ValueError, match=f"{name}: written as numbers of the kind .* the file is not a model's"):
                    opened({**arrays, name: arrays[name].astype(other)})
    short = as_a_file(tmp_path / "short.npz", arrays, short=parts[0])
    whole = as_a_file(tmp_path / "whole.npz", arrays)
    assert stored.where_they_lie(whole).get(parts[0]) is not None and stored.where_they_lie(short).get(parts[0]) is None
    assert np.array_equal(mapped(whole, parts[0]), arrays[parts[0]])
    with pytest.raises(NotMappable, match="the file is not a model's"):
        mapped(short, parts[0])
    # the table read by tokens, as a file keeps it: small numbers of 8 bits and multipliers of 16
    at, given = int(exported_with_a_table["table"][0]), dict(exported_with_a_table)
    rows = given.pop(f"{at}.table.rows")
    runs = -(-rows.shape[1] // table.RUN)
    given.update({f"{at}.table.even": np.zeros((len(rows), runs, 16), dtype=np.uint8), f"{at}.table.m": np.ones((len(rows), runs), dtype=np.int16)})
    assert table.said(given) is not None
    for name, other in (("even", np.int8), ("even", np.int64), ("m", np.int8), ("m", np.int32)):
        with pytest.raises(ValueError, match="numbers of the kind .* the file is not a model's"):
            table.said({**given, f"{at}.table.{name}": given[f"{at}.table.{name}"].astype(other)})


def test_a_table_scores_are_bent_by_has_something_in_it(exported):
    shapes = forward.shapes_of(dict(exported["runs of 16"]))
    sizes.refuse_unless_sized(exported["runs of 16"], {**shapes, "cap": (5,)})
    for size in ((0,), (), (3, 2)):
        with pytest.raises(ValueError, match="cap: .* the file is not a model's"):
            sizes.refuse_unless_sized(exported["runs of 16"], {**shapes, "cap": size})


@pytest.mark.parametrize("place", [0, 1, -1])
@pytest.mark.parametrize("of", ["down", "up", "back"])
def test_the_processors_core_mixes_no_streams_by_a_matrix_of_another_size(exported_several_streams, lib, pool, place, of):
    model = loaded(dict(exported_several_streams), lib, pool)
    text = np.asarray(tokens(12, 3)) % model.vocab
    before = model.part(model.job(64), tokens=text, wanted=1, scores=True)
    product = getattr(model.mixed[place % len(model.mixed)], of)
    if not product.outs:
        return  # (nothing goes back at the last place)
    for field in ("outs", "cols"):
        had = getattr(product, field)
        setattr(product, field, had + 16)
        with pytest.raises(ValueError):
            model.part(model.job(64), tokens=text, wanted=1, scores=True)
        setattr(product, field, had)
    assert str(before) == str(model.part(model.job(64), tokens=text, wanted=1, scores=True))


def test_a_grid_of_scores_the_table_of_exp_would_be_read_past_its_ends_by_is_refused(exported, exported_mixture, lib, pool):
    from fjotur.engines.whole import shifts

    plain, mixed = dict(exported["runs of 16"]), dict(exported_mixture[MIXTURES[0]])
    text = tokens(12, 3)
    for arrays, name, said in ((plain, "score.f", np.full(int(plain["shape"][0]), shifts.SCORE)), (mixed, "route.f", np.asarray(mixed["route.f"]).astype(np.int64))):
        for opened in (lambda a: loaded(a, lib, pool), lambda a: held(card.Card("cpu", kept=None).open(a))):
            for layer in (0, len(said) - 1):
                for fine in (shifts.COARSEST_SCORES, shifts.FINEST_SCORES):
                    other = said.copy()
                    other[layer] = fine
                    if fine == shifts.FINEST_SCORES:  # (the table could be read by it, but the sum that makes the score, a query's against a key or a
                        with pytest.raises(ValueError, match=rf"(layer {layer}: a query against a key|{layer}\.route: row \d+'s sum).* has no room to be shifted"):  # router's row's,
                            opened({**arrays, name: other})  # has no room to be shifted onto a grid that fine: the finest that opens is held where that room is, in
                    else:  # ``test_scores_on_a_grid_the_table_of_exp_is_not_read_by_are_refused_by_both_cores``)
                        model = opened({**arrays, name: other})
                        model.part(model.job(64), tokens=text, wanted=1, scores=True)
                    other[layer] += -1 if fine < 0 else 1
                    with pytest.raises(ValueError, match=f"layer {layer}: .*{name}.* the file is not a model's"):
                        opened({**arrays, name: other})


def said_longer(path, name, by):
    """The file at ``path`` with its array ``name`` (of one row, the file's last) said to be ``by`` numbers longer
    than it is: by the array's own header and by the file's list, which agree. Its numbers are where they were."""
    import re
    import struct
    import zipfile

    raw = bytearray(path.read_bytes())
    with zipfile.ZipFile(path) as inside:
        member = inside.getinfo(name + ".npy")
    called, more = struct.unpack_from("<HH", raw, member.header_offset + 26)
    data = member.header_offset + 30 + called + more
    long, = struct.unpack_from("<H", raw, data + 8)
    says = raw[data + 10:data + 10 + long].decode("latin1")
    count = int(re.search(r"'shape': \((\d+),\)", says).group(1))
    each = (member.file_size - 10 - long) // count
    shape, longer = f"({count},)", f"({count + by},)"
    assert says.count(shape) == 1 and says.endswith(" " * (len(longer) - len(shape)) + "\n")
    says = says.replace(shape, longer)[:-1 - (len(longer) - len(shape))] + "\n"  # (the header as long as it was: fewer of the spaces it ends with)
    raw[data + 10:data + 10 + long] = says.encode("latin1")
    listed = raw.rfind(b"PK\x01\x02")
    assert raw[listed + 46:listed + 46 + called] == (name + ".npy").encode()
    struct.pack_into("<II", raw, listed + 20, member.file_size + by * each, member.file_size + by * each)
    path.write_bytes(raw)
    return path


def test_an_array_is_taken_where_it_lies_only_as_the_reader_of_one_array_counts_it(tmp_path):
    """Where a file's arrays lie is read for all of them at once (``stored.where_they_lie``) and for one by itself
    (``npz_map.mapped``). The one counts an array's numbers in whole numbers without an end and holds them to the
    file's own length; the other is to count the same: an array whose header and whose place in the file's list
    say more numbers than the file has after where it starts is not among those given where they lie, one that
    ends with the file's last byte is, and so is not one of sizes whose product comes round, in 64 bits, to none."""
    import io
    import zipfile

    from fjotur.engines.whole import stored
    from fjotur.npz_map import NotMappable, mapped

    arrays = {"first": np.arange(24, dtype=np.int32).reshape(4, 6), "last": np.arange(40, dtype=np.uint8)}
    whole = as_a_file(tmp_path / "whole.npz", arrays)
    lying = stored.where_they_lie(whole)
    assert set(lying.at) == {"first", "last"} and np.array_equal(lying.get("last"), arrays["last"])
    after = whole.stat().st_size - (lying.at["last"][0] + 40)  # what the file has after the array's numbers: its list
    to_the_end = said_longer(as_a_file(tmp_path / "to the end.npz", arrays), "last", after)
    lying = stored.where_they_lie(to_the_end)
    assert set(lying.at) == {"first", "last"} and lying.at["last"][2] == (40 + after,) and lying.at["last"][0] + 40 + after == to_the_end.stat().st_size
    assert np.array_equal(lying.get("last")[:40], arrays["last"]) and len(mapped(to_the_end, "last")) == 40 + after
    past = said_longer(as_a_file(tmp_path / "past.npz", arrays), "last", after + 1)
    lying = stored.where_they_lie(past)
    assert set(lying.at) == {"first"} and lying.get("last") is None and np.array_equal(lying.get("first"), arrays["first"])
    with pytest.raises(NotMappable, match="the file is not a model's"):
        mapped(past, "last")

    round_ = tmp_path / "round.npz"
    with zipfile.ZipFile(round_, "w") as file:
        for name, shape in (("first", (4, 6)), ("none", (1 << 32, 1 << 32))):
            held = io.BytesIO()
            np.lib.format.write_array_header_1_0(held, {"descr": "|u1", "fortran_order": False, "shape": shape})
            file.writestr(name + ".npy", held.getvalue() + bytes(24 if name == "first" else 0))
    lying = stored.where_they_lie(round_)
    assert set(lying.at) == {"first"} and lying.get("none") is None
    with pytest.raises(NotMappable, match="the file is not a model's"):
        mapped(round_, "none")


def test_a_models_file_whose_list_says_more_of_an_array_than_the_file_has_is_not_opened(exported_in_runs, lib, pool, tmp_path):
    """A model's file one of whose arrays is said, by its header and by the file's list alike, to be longer than
    what the file has after where it starts: the array is not among those given where they lie, so each core reads
    it as the file's list has it, which cannot be done, and the file is refused by name as no model's. (On this
    system the library would not have mapped it either, and the same refusal followed: what this holds is that
    the refusal is what such a file ends in, and what it says.)"""
    from fjotur.engines.whole import stored

    arrays = dict(exported_in_runs)
    name = next(name for name, value in arrays.items() if value.ndim == 1 and value.size > 1)
    path = as_a_file(tmp_path / "model.npz", {**{key: value for key, value in arrays.items() if key != name}, name: arrays[name]})
    assert name in stored.where_they_lie(path).at
    with np.load(path) as opened:
        card.Card("cpu", kept=None).open(opened, beside=path).hold(0)  # (as it was written, it opens)
    after = path.stat().st_size - (stored.where_they_lie(path).at[name][0] + arrays[name].nbytes)
    said_longer(path, name, after // arrays[name].itemsize + 1)
    lying = stored.where_they_lie(path)
    assert name not in lying.at and len(lying.at) == len(arrays) - 1
    for opens in (lambda opened: card.Card("cpu", kept=None).open(opened, beside=path).hold(0), lambda opened: loaded(opened, lib, pool)):
        with np.load(path) as opened, pytest.raises(ValueError, match=f"{name}.npy: this member of the file cannot be read as the file's list has it .*: the file is not a model's"):
            opens(opened)
