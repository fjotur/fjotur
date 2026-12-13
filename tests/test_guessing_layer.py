"""The layer a model carries for guessing at tokens to come: read from a file under the original's names, and
computed (``reference/guessing_layer.py``). There are no numbers of the library's to set it against here: what is
held to is what follows from how it is said to be computed. And the layer in whole numbers
(``reference/guessing_layer_spec.py``), set against that."""

import json
import pathlib
import sys

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("safetensors")

sys.path.insert(0, str(pathlib.Path(__file__).parent.parent / "reference"))
sys.path.insert(0, str(pathlib.Path(__file__).parent))

import gguf  # noqa: E402
import guessing_layer  # noqa: E402
import guessing_layer_spec  # noqa: E402
import integer_model  # noqa: E402
import integer_spec  # noqa: E402
import runs  # noqa: E402
from gguf_files import a_gguf_of_several_streams, kept_as  # noqa: E402
from test_integer_forward import its_tokens, with_several_streams  # noqa: E402

F = integer_model.F


def with_a_guessing_layer(directory, **its):
    """The small model with several streams, and a layer for guessing at tokens to come added to its files: its
    last layer's tensors again, each changed a little; random matrices and gains for what enters it; a mixing of
    its own before the scores. ``its``: what the configuration says of that layer, otherwise."""
    from safetensors.torch import load_file, save_file

    with_several_streams(directory)
    held, made = load_file(directory / "model.safetensors"), torch.Generator().manual_seed(11)
    said = json.loads((directory / "config.json").read_text(encoding="utf-8"))
    last, width, streams = f"model.layers.{said['num_hidden_layers'] - 1}.", said["hidden_size"], said["hc_count"]

    def near(value):
        return value + 0.05 * float(value.abs().mean()) * torch.randn(value.shape, generator=made)

    more = {"mtp.layers.0." + key.removeprefix(last): near(value) for key, value in held.items() if key.startswith(last)}
    more |= {"mtp.hyper_connection_mixer." + part: near(held["model.hyper_connection_mixer." + part]) for part in integer_model.SeveralStreams.PARTS}
    more |= {"mtp.fc_embedding.weight": 0.2 * torch.randn(width, width, generator=made), "mtp.fc_hidden.weight": 0.2 * torch.randn(width, width, generator=made),
             "mtp.pre_fc_norm_embedding.weight": 0.3 * torch.randn(width, generator=made), "mtp.pre_fc_norm_hidden.weight": 0.3 * torch.randn(streams * width, generator=made)}
    save_file({**held, **more}, directory / "model.safetensors")
    (directory / "config.json").write_text(json.dumps({**said, "mtp": {"num_hidden_layers": 1, "layer_types": [said["layer_types"][-1]], "rope_theta": 5000.0, **its}}), encoding="utf-8")
    return directory, json.loads((directory / "config.json").read_text(encoding="utf-8"))


def a_text(count, seed=3):
    """So many tokens, and the stream a model would have left at the position before each (nothing before the first)."""
    made = torch.Generator().manual_seed(seed)
    streams = torch.randn(count, 256, generator=made, dtype=F)
    streams[0] = 0
    return torch.randint(8, 150, (count,), generator=made).tolist(), streams


def test_a_files_guessing_layer_is_given_under_the_originals_names(tmp_path):
    """A file of a model with several streams that holds, past the model's layers, the block for guessing at tokens
    to come: the model read from it is the model without that block, and the block's tensors are given as the
    original has them. Its layer is ``mtp.layers.0``; the one matrix its entering is summed by is the original's
    two (a token's columns, then a stream's); the gains kept with the one added are given without it. A tensor of
    that block under a name nobody knows is refused."""
    directory, said = with_a_guessing_layer(tmp_path)
    files = integer_model.Files(directory)
    source = gguf.AsItsOriginal(gguf.File(a_gguf_of_several_streams(directory, tmp_path / "model.gguf", kinds={"": "F32"})), said)
    layers = said["num_hidden_layers"]
    its = {name for name in files.shapes if name.startswith("mtp.")}
    assert len(its) > 30 and {name for name in source.shapes if name.startswith("mtp.")} == its
    assert all(tuple(source.shapes[name]) == tuple(files.shapes[name]) for name in its)
    assert len(source.beyond) > 20 and all(name.startswith(f"blk.{layers}.") for name in source.beyond) and f"blk.{layers}.nextn.eh_proj.weight" in source.beyond
    for name in sorted(its):
        assert float((source.read(name).to(F) - files.read(name)).abs().max()) < 1e-6, name
    model = integer_model.Model(source)
    assert model.left_out["mtp."] == len(its) and model.layers == layers
    plain, text = integer_model.How("as the library computes it"), [9, 20, 31, 7, 44]
    assert torch.equal(model.forward(text, plain), integer_model.Model(gguf.AsItsOriginal(gguf.File(a_gguf_of_several_streams(
        with_several_streams(tmp_path), tmp_path / "without.gguf", kinds={"": "F32"})), said)).forward(text, plain))
    with_a_guessing_layer(tmp_path)
    unknown = {"nextn.another.weight": kept_as("F32", torch.ones(4))}
    with pytest.raises(ValueError, match="nextn.another.weight is not a tensor of a model this knows"):
        gguf.AsItsOriginal(gguf.File(a_gguf_of_several_streams(directory, tmp_path / "unknown.gguf", kinds={"": "F32"}, guessing=unknown)), said)


def test_a_file_with_a_guessing_layer_is_written_as_the_same_whole_number_model(tmp_path):
    """The model's whole-number form is made of the model's own layers: a file that also holds the guessing block
    gives, number for number, what the file without it gives; kept in floating point, and kept in runs of small
    whole numbers as such a file is (where the last matrix of a layer that keeps one is given as its columns lie)."""
    import numpy as np

    for kept, (kinds, run) in {"plain": ({"": "F32"}, 16), "runs": (None, 32)}.items():
        made = []
        for guesses in (False, True):
            directory = tmp_path / f"{kept}, {'with' if guesses else 'without'}"
            directory.mkdir()
            _, said = with_a_guessing_layer(directory) if guesses else (with_several_streams(directory), json.loads((directory / "config.json").read_text(encoding="utf-8")))
            source = gguf.AsItsOriginal(gguf.File(a_gguf_of_several_streams(directory, directory / "model.gguf", kinds=kinds)), said)
            assert bool(source.beyond) == guesses and source.heads_out == (kept == "runs")
            torch.manual_seed(0)
            with torch.no_grad():
                made.append(integer_spec.whole_numbers(integer_model.Model(source), [its_tokens(40, seed) for seed in range(10, 14)], run=run)[0])
        assert made[0].keys() == made[1].keys() and len(made[0]) > 50 and any(key.endswith(".runs") for key in made[0]) == (kept == "runs")
        assert all(np.array_equal(made[0][name], made[1][name]) for name in made[0]), kept


def test_what_enters_the_guessing_layer_is_the_token_beside_each_stream(tmp_path):
    """A token's row over the root of its mean square, with its gain; the streams, as one row, over the root of
    theirs, with theirs; and every stream's entering is the token's summed by one matrix and that stream summed by
    the other. A position with no stream before it (a text's first) enters as its token alone."""
    directory, _ = with_a_guessing_layer(tmp_path)
    files = integer_model.Files(directory)
    layer = guessing_layer.GuessingLayer(files)
    tokens, streams = a_text(5)
    got = layer.entering(tokens, streams)

    def over_root(row):
        return row / torch.sqrt((row * row).mean() + 1e-6)

    for at in range(5):
        token = over_root(files.read("embed_tokens.weight")[tokens[at]]) * (1 + files.read("mtp.pre_fc_norm_embedding.weight"))
        beside = over_root(streams[at]) * (1 + files.read("mtp.pre_fc_norm_hidden.weight"))
        for stream in range(4):
            want = files.read("mtp.fc_embedding.weight") @ token + files.read("mtp.fc_hidden.weight") @ beside[stream * 64:(stream + 1) * 64]
            assert float((got[at, stream * 64:(stream + 1) * 64] - want).abs().max()) < 1e-9, (at, stream)
    assert float(got.abs().mean()) > 0.01 and torch.equal(got[0, :64], got[0, 64:128])


def test_the_guessing_layer_guesses_on_as_if_what_it_guessed_had_been_read(tmp_path):
    """Read from a file, the layer gives what it gives read from the original. A text's first positions are read
    alike whatever follows. A guess further on reads the token guessed and the layer's own stream of the position
    before, and looks at what was read up to where it started, at its own guesses before, and at itself: so it is
    what reading gives a text that goes on with those tokens and those streams, one guess after another, from
    several positions at once. Each of the layer's own parts counts, and so does the angle its positions are
    turned by, which is its own."""
    directory, said = with_a_guessing_layer(tmp_path)
    layer = guessing_layer.GuessingLayer(integer_model.Files(directory))
    from_a_file = guessing_layer.GuessingLayer(gguf.AsItsOriginal(gguf.File(a_gguf_of_several_streams(directory, tmp_path / "model.gguf", kinds={"": "F32"})), said))
    tokens, streams = a_text(12)
    read = layer.read(tokens, streams)
    assert read.after.shape == (12, 256) and float(read.after.std()) > 0.01
    assert float((from_a_file.read(tokens, streams).after - read.after).abs().max()) < 1e-5 * float(read.after.abs().max())
    assert float((layer.read(tokens[:7], streams[:7]).after - read.after[:7]).abs().max()) < 1e-10
    scores = layer.scores(read.after)
    assert scores.shape == (12, 150) and float(scores.std()) > 0.01

    # from positions 3 and 6: the text goes on with other tokens, and with the layer's own streams in place of the model's
    more, _ = a_text(3, seed=8)
    for at in (3, 6):
        went_on, their_streams, guessed, last = tokens[:at + 1], [*streams[:at + 1]], [], read.after[at:at + 1]
        short = layer.read(tokens[:at + 1], streams[:at + 1])
        for token in more:
            went_on, their_streams = [*went_on, token], [*their_streams, last[0]]
            one = layer.further(short, [at], [token], last, guessed)
            want = layer.read(went_on, torch.stack(their_streams)).after[-1]
            assert float((one.after[0] - want).abs().max()) < 1e-10 and float((one.after[0] - read.after[at]).abs().max()) > 1e-3
            guessed, last = [*guessed, one], one.after
    both = layer.further(read, [3, 6], [more[0], more[0]], read.after[[3, 6]])
    for row, at in enumerate((3, 6)):
        want = layer.read([*tokens[:at + 1], more[0]], torch.cat([streams[:at + 1], read.after[at:at + 1]])).after[-1]
        assert float((both.after[row] - want).abs().max()) < 1e-10

    for part in ("mtp.fc_embedding.weight", "mtp.fc_hidden.weight", "mtp.pre_fc_norm_embedding.weight", "mtp.pre_fc_norm_hidden.weight",
                 "mtp.layers.0.self_attn.o_proj.weight", "mtp.layers.0.mlp.gate.weight", "mtp.hyper_connection_mixer.input_mix_weight_up.weight"):
        files = integer_model.Files(directory)
        theirs = files.read
        files.read = lambda name, part=part, theirs=theirs: theirs(name) * (0.5 if name == part else 1.0) + (0.3 if name == part and "norm" in name else 0.0)
        other = guessing_layer.GuessingLayer(files)
        assert float((other.scores(other.read(tokens, streams).after) - scores).abs().max()) > 1e-4, part

    (tmp_path / "turned").mkdir()
    turned_otherwise = guessing_layer.GuessingLayer(integer_model.Files(with_a_guessing_layer(tmp_path / "turned", rope_theta=10000.0)[0]))
    assert float((turned_otherwise.read(tokens, streams).after - read.after).abs().max()) > 1e-4, "the layer's own angle of turning"



def guesses_as_the_text_gone_on(layer, tokens, streams, starts, more, reread, same, monkeypatch):
    """Guesses of the tokens ``more`` further on after each of the positions ``starts`` at once, each set against
    reading the text gone on (``reread(tokens, streams, guesses)``: the read whose last so-many positions enter as
    guesses do; ``same(guess, row, read)``). Gives, for each depth, which positions the guesses looked at
    (``guessing_layer.looked_at``: a row a start)."""
    looked, theirs = [], guessing_layer.looked_at
    monkeypatch.setattr(guessing_layer, "looked_at", lambda *given: looked.append(theirs(*given)) or looked[-1])
    read = layer.read(tokens, streams)
    guessed, last = [], read.after[starts]
    for depth, token in enumerate(more):
        one = layer.further(read, starts, [token] * len(starts), last, guessed)
        for row, at in enumerate(starts):
            before = torch.cat([streams[:at + 1], read.after[at:at + 1], *(guess.after[row:row + 1] for guess in guessed)])
            same(one, row, reread([*tokens[:at + 1], *more[:depth + 1]], before, depth + 1))
        guessed, last = [*guessed, one], one.after
    monkeypatch.setattr(guessing_layer, "looked_at", theirs)
    assert len(looked) == len(more)
    return looked


def each_way_of_looking_occurs(looked, starts, count, budget=16, group=4):
    """Of guesses after ``starts`` (``looked``: by depth, which positions each looked at): every way a guess can
    stand to the groups is among them, and each row holds as many positions as its position looks at."""
    seen_of = {(at, depth): rows[row] for depth, rows in enumerate(looked) for row, at in enumerate(starts)}
    rows, found = len(starts), set()
    for (at, depth), seen in seen_of.items():
        stands, row = at + 1 + depth, starts.index(at)
        filled = (stands + 1) // group
        own = bool(seen[count + depth * rows + row])
        before = [bool(seen[count + guess * rows + row]) for guess in range(depth)]
        assert not bool(seen[at + 1:count].any()) and int(seen[count:].sum()) == own + sum(before)  # nothing of the text past its start, nor another start's guesses
        if filled * group <= budget:
            assert int(seen.sum()) == stands + 1
            found.add("looks at all" if at + 1 > budget else "looks at all, from a start within the budget")
            continue
        assert int(seen.sum()) == budget + (stands + 1) % group, (at, depth)
        if at + 1 <= budget + group - 1:
            found.add("chooses, from a start that looked at all")
        fills = (stands + 1) % group == 0
        if fills:
            found.add("fills a group and looks at it" if own else "fills a group and does not look at itself")
        else:
            assert own
        for guess in range(depth):  # a guess before it: in a group full by now (chosen or not), or in the group not yet full
            position = at + 1 + guess
            if position // group < filled:
                found.add("looks at a guess in a full group" if before[guess] else "does not look at a guess in a full group")
                if (position // group) * group <= at:
                    found.add("a group of positions read and of guesses")
            else:
                assert before[guess]
    return found


EVERY_WAY = {"looks at all", "looks at all, from a start within the budget", "chooses, from a start that looked at all", "fills a group and looks at it",
             "fills a group and does not look at itself", "looks at a guess in a full group", "does not look at a guess in a full group", "a group of positions read and of guesses"}


def test_a_guess_past_where_all_is_looked_at_chooses_as_its_position_would(tmp_path, monkeypatch):
    """Where attention looks only at chosen positions, a guess further on is still what reading gives the text gone
    on with the guesses: it looks at the groups its own small queries score best (a group that guesses are among
    has the key of its positions' small keys, the guesses' with those read) and at the group not yet full; a guess
    that fills a group may not be among those it looks at. From starts within what is looked at whole, three
    guesses on cross out of it."""
    directory, said = with_a_guessing_layer(tmp_path)
    assert (said["indexer_budget"], said["indexer_compress_ratio"]) == (16, 4)
    layer = guessing_layer.GuessingLayer(integer_model.Files(directory))
    tokens, streams = a_text(48)
    starts = list(range(13, 45))

    def same(guess, row, read):
        for mine, theirs in ((guess.after[row], read.after[-1]), (guess.keys[:, row], read.keys[:, -1]), (guess.values[:, row], read.values[:, -1]), (guess.small[row], read.small[-1])):
            assert float((mine - theirs).abs().max()) < 1e-10 * max(1.0, float(theirs.abs().max()))

    looked = guesses_as_the_text_gone_on(layer, tokens, streams, starts, [9, 20, 31], lambda tokens, streams, guesses: layer.read(tokens, streams), same, monkeypatch)
    assert each_way_of_looking_occurs(looked, starts, 48) == EVERY_WAY
    assert layer.guesses_up_to is None
    # what was made of some positions only (the guesses after some of the starts) is theirs in every part
    read = layer.read(tokens, streams)
    some = read.of([1, 30])
    assert read.small.shape == (48, said["indexer_head_dim"]) and torch.equal(some.small, read.small[[1, 30]]) and torch.equal(some.after, read.after[[1, 30]])
    assert torch.equal(some.keys, read.keys[:, [1, 30]]) and torch.equal(some.values, read.values[:, [1, 30]])


def test_a_guessing_layer_of_another_kind_is_refused(tmp_path):
    """A model that says it has no such layer, more than one, tokens' rows of the layer's own, or a layer that reads
    another layer's stream than the last, is not computed as this one is: refused, each by what it says."""
    directory, said = with_a_guessing_layer(tmp_path)
    for change, refused in (({"mtp": None}, "does not name one layer"), ({"mtp": {**said["mtp"], "num_hidden_layers": 2}}, "does not name one layer"),
                            ({"mtp_use_dedicated_embeddings": True}, "mtp_use_dedicated_embeddings = True"),
                            ({"mtp": {**said["mtp"], "mtp_use_hidden_state_from_layer": 2}}, "another layer's stream")):
        (directory / "config.json").write_text(json.dumps({key: value for key, value in {**said, **change}.items() if value is not None}), encoding="utf-8")
        with pytest.raises(ValueError, match=refused):
            guessing_layer.GuessingLayer(integer_model.Files(directory))


# --- the layer in whole numbers ---------------------------------------------------------------------------------

SIZES = (19, 19, 30, 45, 60, 70, 25, 50)  # the calibration texts: some past what attention looks at whole (19 positions), so that there are grids to choose by


def in_whole_numbers(source, run, sizes=SIZES, every=1):
    """The small model in whole numbers and its guessing layer written for it, the floating-point layer beside
    them: the model's arrays, its reference, the layer, the layer's arrays. ``every``: the grids are chosen on
    guesses further on after every so-many-th position."""
    torch.manual_seed(0)
    texts = [its_tokens(size, seed) for seed, size in enumerate(sizes, 10)]
    trunk = integer_spec.whole_numbers(integer_model.Model(source), texts, run=run)[0]
    reference, layer = integer_spec.Reference(trunk), guessing_layer.GuessingLayer(source)
    arrays, reach, fine = guessing_layer_spec.whole_numbers(layer, trunk, [(text, guessing_layer_spec.the_models_streams(reference, text)) for text in texts], every=every)
    assert 0.5 < reach < 100 and fine == integer_spec.SCORE
    return trunk, reference, layer, arrays


def follows(whole, original, share=0.85):
    """Whole-number scores are the original's as a whole-number model's are its original's (the same measure)."""
    scores = whole.to(F) / 2.0**integer_spec.LOGIT
    gaps = (scores - original).abs() / float(original.std())
    assert float(original.std()) > 0.05 and float(gaps.median()) < 0.1 and float(gaps.max()) < 1.0, (float(gaps.median()), float(gaps.max()))
    assert float((scores.argmax(-1) == original.argmax(-1)).double().mean()) > share


def test_the_guessing_layer_in_whole_numbers_follows_the_original(tmp_path):
    """The layer written for a whole-number model: one layer's arrays and what enters it, no token table or scores'
    weights of its own, tables of turnings as long as the model's by its own angle, and the model's name. Given
    the streams that model leaves, its scores follow the floating-point layer's given the same: reading, and one
    and two guesses further on of the same tokens, for a text every position of which looks at all before it and
    for one past that, where positions are chosen. Every sum is exact and hardly a value is at its limit. A text's
    first positions are read alike whatever follows; guesses after several positions at once are each what it is
    alone; a guess looks at the guess before it; a position with no stream before it enters as its token alone;
    and the layer's own streams, which a guess further on reads, are read on their own grid."""
    import numpy as np

    directory, _ = with_a_guessing_layer(tmp_path)
    with torch.no_grad():
        trunk, reference, layer, arrays = in_whole_numbers(integer_model.Files(directory), run=16)
        assert not any(key.startswith(("embed.", "head.")) for key in arrays) and arrays["shape"].tolist()[:2] == [1, 64] and arrays["kinds"].tolist() == [1]
        assert bytes(arrays["of"]).decode() == integer_spec.digest_of(trunk) and arrays["values.run"].tolist() == [16] and "score.f" not in arrays  # (scores kept as finely as any: nothing said)
        assert arrays["cos"].shape == trunk["cos"].shape and not np.array_equal(arrays["cos"], trunk["cos"]), "the layer's own angle of turning"
        assert arrays["enter.in.f"].tolist() == [int(trunk["resid.f"][0]), int(trunk["resid.f"][-1]), int(arrays["resid.f"][2])] and arrays["enter.floor"].shape == (3, 2)
        assert arrays["enter.kind"].tolist() == [1]
        assert arrays["enter.token.G"].shape == (64,) and arrays["enter.stream.G"].shape == (256,) and arrays["enter.token.w"].shape == arrays["enter.stream.w"].shape == (64, 64)
        assert int(np.abs(arrays["enter.stream.G"]).max()) > 1023 and all(kind + ".f" in arrays for kind in integer_spec.GatedAttention.choosing)
        whole = guessing_layer_spec.Whole(arrays, trunk)
        whole.ref.checking, whole.ref.cut = True, {}
        assert whole.guesses_up_to == len(arrays["cos"]) - 1 == 2047  # (wherever it has a turning for)
        for size, seed in ((19, 3), (64, 6)):
            text = its_tokens(size, seed)
            streams = guessing_layer_spec.the_models_streams(reference, text)
            assert streams.shape == (size, 256) and not bool(streams[0].any()) and int(streams[1:].abs().max()) > 2**16
            read, scores, further = guessing_layer_spec.through(layer, text, streams.to(F) / 2.0 ** int(trunk["resid.f"][-1]))
            whole.ref.seen = []
            its_read, its_scores, its_further = guessing_layer_spec.through(whole, text, streams, guesses=[tokens for _, tokens, _ in further])
            seen, whole.ref.seen = whole.ref.seen, None
            follows(its_scores, scores)
            after = its_read.after.to(F) / 2.0 ** int(arrays["resid.f"][2])
            assert float((after - read.after).abs().max()) < 0.05 * float(read.after.abs().max())
            assert [len(at) for at, _, _ in its_further] == [size, size] and all(torch.equal(mine[0], theirs[0]) for mine, theirs in zip(its_further, further))
            for (_, _, mine), (_, _, theirs) in zip(its_further, further):
                follows(mine, theirs)
            assert float((further[0][2] - scores).abs().max()) > 0.5 * float(scores.std()), "a guess further on is not the position's own scores again"
            looked = [value for what, value in seen if what == "0 seen"]
            count = torch.arange(1, size + 1)  # (chosen once, reading: the budget and the group not yet full)
            assert (len(looked) == 1 and looked[0].sum(1).tolist() == torch.where(count <= 19, count, 16 + count % 4).tolist()) if size > 19 else not looked
            by_guesses = [value for what, value in seen if what == "0 seen by guesses"]  # (and by the guesses, each as the position it stands at)
            assert [value.sum(1).tolist() for value in by_guesses] == [torch.where(count + depth <= 19, count + depth, 16 + (count + depth) % 4).tolist() for depth in (1, 2)]
            assert torch.equal(whole.read(text[:7], streams[:7]).after, its_read.after[:7])
        assert whole.ref.checked > 100 and all(cut < 0.01 * of for cut, of in whole.ref.cut.values()), whole.ref.cut
        # guesses after some of the positions only, the scores taken a part at a time and only the best of each kept: the same guesses
        _, bests, some = guessing_layer_spec.through(whole, text, streams, at=[3, 9, 15], kept=lambda scores: scores.argmax(-1))
        assert torch.equal(torch.cat(bests), its_scores.argmax(-1)) and [at.tolist() for at, _, _ in some] == [[3, 9, 15]] * 2
        for (_, tokens, best), (_, their_tokens, their_scores) in zip(some, its_further_of_its_own := guessing_layer_spec.through(whole, text, streams)[2]):
            assert torch.equal(tokens, their_tokens[[3, 9, 15]]) and torch.equal(torch.cat(best), their_scores.argmax(-1)[[3, 9, 15]])
        assert len(its_further_of_its_own) == 2
        # the scores taken at those positions alone; and a guess chosen otherwise than as the best (here the second best), by the position it is chosen at
        _, alone, again = guessing_layer_spec.through(whole, text, streams, at=[3, 9, 15], only_at=True)
        assert torch.equal(alone, its_scores[[3, 9, 15]]) and all(torch.equal(mine[1], theirs[1]) and torch.equal(mine[2].argmax(-1), torch.cat(theirs[2])) for mine, theirs in zip(again, some, strict=True))
        places = []
        _, firsts, seconds = guessing_layer_spec.through(whole, text, streams, at=[3, 9, 15], only_at=True, choose=lambda scores, positions: places.append(positions.tolist()) or scores.topk(2).indices[:, 1])
        assert places == [[3, 9, 15], [4, 10, 16], [5, 11, 17]] and torch.equal(seconds[0][1], firsts.topk(2).indices[:, 1]) and torch.equal(seconds[1][1], seconds[0][2].topk(2).indices[:, 1])
        assert not torch.equal(seconds[0][2], again[0][2])

        # guesses after positions 3 and 6 at once, and after each alone; then one further on, that looks at the first
        short, short_streams = text[:12], streams[:12]
        read = whole.read(short, short_streams)
        both = whole.further(read, [3, 6], [20, 31], read.after[[3, 6]])
        for row, at in enumerate((3, 6)):
            alone = whole.further(read, [at], [(20, 31)[row]], read.after[[at]])
            assert torch.equal(alone.after[0], both.after[row]) and torch.equal(alone.keys[:, 0], both.keys[:, row])
        second = whole.further(read, [3, 6], [44, 44], both.after, [both])
        other = whole.further(read, [3, 6], [9, 31], read.after[[3, 6]])
        after_other = whole.further(read, [3, 6], [44, 44], both.after, [other])
        assert not torch.equal(second.after[0], after_other.after[0]) and torch.equal(second.after[1], after_other.after[1])
        assert not torch.equal(whole.further(read, [3, 6], [44, 44], both.after).after, second.after), "turned as the position it would stand at, and looking at the guess before"
        # ... and each is, number for number, what reading gives a text that goes on with the tokens guessed, where
        # the positions guessed at enter by this layer's own streams of the positions before them
        entering = whole.entering
        for row, at in enumerate((3, 6)):
            for guesses, (tokens, streams_before, want) in enumerate((([(20, 31)[row]], read.after[[at]], both), ([(20, 31)[row], 44], torch.cat([read.after[[at]], both.after[[row]]]), second)), 1):
                whole.entering = lambda its_tokens, its_streams, guesses=guesses: torch.cat([entering(its_tokens[:-guesses], its_streams[:-guesses]), entering(its_tokens[-guesses:], its_streams[-guesses:], own=True)])
                went_on = whole.read([*short[:at + 1], *tokens], torch.cat([short_streams[:at + 1], streams_before]))
                whole.entering = entering
                assert torch.equal(went_on.after[-1], want.after[row]) and torch.equal(went_on.keys[:, -1], want.keys[:, row]) and torch.equal(went_on.values[:, -1], want.values[:, row]), (at, guesses)

        entering = whole.entering(short, short_streams)
        assert torch.equal(entering[0, :64], entering[0, 64:128]) and not torch.equal(entering[1, :64], entering[1, 64:128]) and int(entering.abs().max()) < integer_spec.STREAM
        # A stream of the layer's own comes on another grid than the model's. A stream is brought to length one
        # whatever its grid, so that counts only beside the original's small number under the root: for streams
        # as small as that, read as the layer's own they enter as the original has them, and read as the model's not.
        assert arrays["enter.in.f"][1] != arrays["enter.in.f"][2] and torch.equal(whole.entering(short[1:3], read.after[:2], own=True), whole.entering(short[1:3], read.after[:2]))
        small = read.after[:2] >> 10
        want = layer.entering(short[1:3], small.to(F) / 2.0 ** int(arrays["enter.in.f"][2])) * 2.0 ** int(arrays["resid.f"][0])
        off = [float((whole.entering(short[1:3], small, own=own) - want).abs().max()) / float(want.abs().max()) for own in (True, False)]
        assert off[0] < 0.03 and off[1] > 0.1, off


def test_a_whole_number_guess_past_where_all_is_looked_at_is_the_position_it_stands_at(tmp_path, monkeypatch):
    """In whole numbers too, and number for number: a guess further on, past where every position looks at all
    before it, is what reading gives the text gone on with the guesses, the positions guessed at entering by the
    layer's own streams. So a guess may be computed as a position like any other. No guess stands past the last
    position the layer has a turning for."""
    directory, _ = with_a_guessing_layer(tmp_path)
    with torch.no_grad():
        trunk, reference, layer, arrays = in_whole_numbers(integer_model.Files(directory), run=16, every=2)
        whole = guessing_layer_spec.Whole(arrays, trunk)
        whole.ref.checking, whole.ref.cut = True, {}
        text = its_tokens(48, 4)
        streams = guessing_layer_spec.the_models_streams(reference, text)
        starts, entering = list(range(13, 45)), whole.entering

        def reread(tokens, streams, guesses):
            whole.entering = lambda its_tokens, its_streams: torch.cat([entering(its_tokens[:-guesses], its_streams[:-guesses]), entering(its_tokens[-guesses:], its_streams[-guesses:], own=True)])
            try:
                return whole.read(tokens, streams)
            finally:
                whole.entering = entering

        def same(guess, row, read):
            assert torch.equal(guess.after[row], read.after[-1]) and torch.equal(guess.keys[:, row], read.keys[:, -1])
            assert torch.equal(guess.values[:, row], read.values[:, -1]) and torch.equal(guess.small[row], read.small[-1])

        looked = guesses_as_the_text_gone_on(whole, text, streams, starts, [9, 20, 31], reread, same, monkeypatch)
        assert each_way_of_looking_occurs(looked, starts, 48) == EVERY_WAY
        assert whole.ref.checked > 100 and all(cut < 0.01 * of for cut, of in whole.ref.cut.values()), whole.ref.cut
        # the floating-point layer, given the same streams and the same guesses, is followed past there as within
        read, scores, further = guessing_layer_spec.through(layer, text, streams.to(F) / 2.0 ** int(trunk["resid.f"][-1]), deep=3)
        _, its_scores, its_further = guessing_layer_spec.through(whole, text, streams, deep=3, guesses=[tokens for _, tokens, _ in further])
        follows(its_scores, scores)
        for (_, _, mine), (_, _, theirs) in zip(its_further, further, strict=True):
            follows(mine, theirs)

        last = len(arrays["cos"]) - 1
        read = whole.read(text[:8], streams[:8])
        with pytest.raises(ValueError, match=f"a guess at position {last + 1}: this layer has turnings for positions up to {last}"):
            whole.further(read, [last], [9], read.after[[7]])


def test_a_guessing_layer_kept_in_runs_is_written_in_runs(tmp_path):
    """From a file that keeps its matrices in runs of small whole numbers, the layer's are written as those: the
    one matrix its entering is summed by as the two halves of its columns (whole runs of them, each as the file
    has it); and the whole-number layer follows the floating-point one read from the same file."""
    directory, said = with_a_guessing_layer(tmp_path)
    source = gguf.AsItsOriginal(gguf.File(a_gguf_of_several_streams(directory, tmp_path / "model.gguf")), said)
    for name in ("mtp.fc_embedding.weight", "mtp.fc_hidden.weight"):
        blocks = source.blocks(name)
        assert blocks.shape == (64, 64) and torch.equal(torch.from_numpy(blocks.plain()), source.read(name).to(F)), name
    assert not torch.equal(source.read("mtp.fc_embedding.weight"), source.read("mtp.fc_hidden.weight"))
    with pytest.raises(ValueError, match="not whole super-blocks"):
        source.file.blocks(source.names["mtp.fc_hidden.weight"]).columns(range(16, 48))
    with torch.no_grad():
        trunk, reference, layer, arrays = in_whole_numbers(source, run=32, every=3)
        assert {"enter.token.runs", "enter.stream.runs", "0.q.runs", "hc2.down.runs"} <= set(arrays) and "enter.token.w" not in arrays and arrays["values.run"].tolist() == [32]
        whole = guessing_layer_spec.Whole(arrays, trunk)
        whole.ref.checking = True
        text = its_tokens(40, 5)
        table = torch.from_numpy(runs.weights_of(trunk, "embed"))  # a token's row is read without the table multiplied out whole: the same numbers
        assert torch.equal(whole.ref.rows(torch.as_tensor(text), 20), integer_spec.shift(table[text], (whole.ref.a["embed.f"][text] - 20)[:, None]).clamp(-integer_spec.STREAM, integer_spec.STREAM))
        streams = guessing_layer_spec.the_models_streams(reference, text)
        read, scores, further = guessing_layer_spec.through(layer, text, streams.to(F) / 2.0 ** int(trunk["resid.f"][-1]))
        _, its_scores, its_further = guessing_layer_spec.through(whole, text, streams, guesses=[tokens for _, tokens, _ in further])
        follows(its_scores, scores)
        for (_, _, mine), (_, _, theirs) in zip(its_further, further):
            follows(mine, theirs)
        assert whole.ref.checked > 50


def test_a_whole_number_guessing_layer_beside_another_model_is_refused(tmp_path):
    """The layer's grids are chosen on one whole-number model's streams, and it reads that model's tables: beside
    a model that is any other (here, one grid of it another) it is refused. Written from texts too short for
    positions to be chosen, it reads no longer text, and guesses no further on than where every position still
    looks at all before it; and arrays that are not one layer of its kind, that enter it another way than the one
    known, or that say what enters comes on other grids than it is left on, are refused."""
    import numpy as np

    directory, _ = with_a_guessing_layer(tmp_path)
    with torch.no_grad():
        # (texts of 16 positions at most: two guesses on from the last still look at all before them. Longer ones
        # would give the layer grids to choose by from those guesses alone.)
        trunk, reference, layer, arrays = in_whole_numbers(integer_model.Files(directory), run=16, sizes=(16, 12, 16, 14))
        whole = guessing_layer_spec.Whole(arrays, trunk)
        other = {**trunk, "resid.f": trunk["resid.f"] + np.eye(1, len(trunk["resid.f"]), 2, dtype=trunk["resid.f"].dtype)[0]}
        with pytest.raises(ValueError, match="written for the whole-number model .* and this is another"):
            guessing_layer_spec.Whole(arrays, other)
        assert "choose.f" not in arrays
        long_text = its_tokens(24, 7)
        long_streams = guessing_layer_spec.the_models_streams(reference, its_tokens(19, 7))[[*range(19), *range(5)]]
        with pytest.raises(ValueError, match="no grids for choosing by"):
            whole.read(long_text, long_streams)
        read = whole.read(long_text[:19], long_streams[:19])
        assert whole.guesses_up_to == 18 and read.small is None
        whole.further(read, [17], [9], read.after[[17]])
        with pytest.raises(ValueError, match="a guess at position 19: past where every position looks at all before it, .* no grids for choosing by"):
            whole.further(read, [18], [9], read.after[[18]])
        with pytest.raises(ValueError, match="one layer of attention with a gate"):
            guessing_layer_spec.Whole({**arrays, "kinds": np.array([2])}, trunk)
        # a way of entering this does not know, or none said; and what enters said to come on another grid than it is left on
        for kind in ({"enter.kind": np.array([2])}, None):
            other = {**arrays, **kind} if kind else {key: value for key, value in arrays.items() if key != "enter.kind"}
            with pytest.raises(ValueError, match=r"entering is of kind .*, where \[1\] is known"):
                guessing_layer_spec.Whole(other, trunk)
        for which in range(3):
            with pytest.raises(ValueError, match="what enters it comes on the grids"):
                guessing_layer_spec.Whole({**arrays, "enter.in.f": arrays["enter.in.f"] + np.eye(1, 3, which, dtype=arrays["enter.in.f"].dtype)[0]}, trunk)
