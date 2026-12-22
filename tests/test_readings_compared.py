"""The sums of ``experiments/readings_compared.py`` and what ``experiments/library_reads.py`` keeps, on made-up scores."""

import pathlib
import sys

import pytest

np = pytest.importorskip("numpy")
torch = pytest.importorskip("torch")
EXPERIMENTS = pathlib.Path(__file__).resolve().parent.parent / "experiments"
sys.path.insert(0, str(EXPERIMENTS))

import library_reads  # noqa: E402
import readings_compared  # noqa: E402


def test_taking_the_rest_as_one_is_never_more_and_all_kept_is_the_distance_itself():
    made = torch.Generator().manual_seed(0)
    ours = torch.randn(300, 500, generator=made) * 3
    theirs = ours + torch.randn(300, 500, generator=made) * 0.3
    whole = readings_compared.apart_whole(ours, theirs)
    assert (whole > 0).all()
    some, most, nearly = (readings_compared.apart(*library_reads.kept(ours, best), theirs) for best in (16, 64, 499))
    assert (some <= whole + 1e-5).all() and (most <= whole + 1e-5).all() and (some <= most + 1e-5).all() and np.abs(nearly - whole).max() < 1e-5
    tokens, logp, rest = library_reads.kept(ours, 16)
    assert np.array_equal(tokens[:, 0], ours.argmax(-1).numpy()) and np.allclose(np.exp(logp).sum(-1) + np.exp(rest), 1, atol=1e-5)
    assert np.abs(readings_compared.apart(tokens, logp, rest, ours)).max() < 1e-5


def test_of_equal_scores_the_lowest_number_is_the_best_and_nats_are_over_the_positions_that_have_them():
    scores = torch.tensor([[1.0, 5, 5, 2, 5], [3, 1, 3, 0, 3], [0, 1, 2, 3, 4]])
    tokens, logp, rest = library_reads.kept(scores, 4)
    assert tokens[:, 0].tolist() == [1, 0, 4] and [sorted(row) for row in tokens.tolist()] == [[1, 2, 3, 4], [0, 1, 2, 4], [1, 2, 3, 4]]
    assert np.allclose(logp, torch.log_softmax(scores, -1).gather(-1, torch.from_numpy(tokens).long()))
    found = readings_compared.drawn_again([(100, 98, 10, 0.02), (100, 98, 0, 0.0), (100, 98, 10, 0.02)])  # one text with none known
    assert found["positions"] == 300 and found["nats"]["is"] == found["nats"]["low"] == found["nats"]["high"] == pytest.approx(0.002)
    assert readings_compared.drawn_again([(100, 98, 0, 0.0)])["nats"] is None


def test_the_bounds_are_of_whole_texts_and_the_verdict_follows_them():
    chance = np.random.default_rng(1)
    alone = [(200, 200 * (chance.random(200) < 0.975).mean(), 200, 200 * 0.002) for _ in range(250)]
    together = [(200, 200.0 if chance.random() < 0.975 else 0.0, 200, 200 * 0.002) for _ in range(250)]  # each text all alike
    narrow, wide = readings_compared.drawn_again(alone), readings_compared.drawn_again(together)
    assert narrow["texts"] == 250 and narrow["positions"] == 50000 and narrow["same"]["high"] - narrow["same"]["low"] < 0.005 < 0.02 < wide["same"]["high"] - wide["same"]["low"]
    assert readings_compared.judged(narrow) == "passed" and readings_compared.judged(wide) == "not enough to say"
    for same, nats, says in (((0.97, 0.98), (0.001, 0.005), "passed"), ((0.96, 0.9699), (0.001, 0.002), "not passed"), ((0.98, 0.99), (0.0051, 0.006), "not passed"),
                             ((0.98, 0.99), (0.004, 0.006), "not enough to say"), ((0.969, 0.971), (0.001, 0.002), "not enough to say")):
        found = {"same": dict(zip(("low", "high"), same)), "nats": dict(zip(("low", "high"), nats))}
        assert readings_compared.judged(found) == says


class _Told:
    """An engine whose scores say the whole text a job has read."""

    def __init__(self):
        self.jobs, self.read, self.most = {}, 0, 0

    def run(self, ref, job, tokens, last, with_scores):
        rows = []
        for token in tokens:
            self.jobs[job] = (*self.jobs.get(job, ()), token)
            rows.append([hash(self.jobs[job]) % 9973, len(self.jobs[job])])
        self.read, self.most = self.read + len(tokens), max(self.most, len(self.jobs))
        return type("Out", (), {"scores": type("Scores", (), {"data": np.array(rows, dtype=np.float32).tobytes()})})

    def fork(self, ref, job, as_job):
        self.jobs[as_job] = self.jobs[job]

    def drop(self, ref, job):
        del self.jobs[job]


def test_beginnings_read_once_give_every_text_the_rows_it_has_when_read_alone(monkeypatch):
    monkeypatch.setattr(readings_compared, "PIECE", 3)
    chance = np.random.default_rng(3)
    for _ in range(40):
        texts = [{"tokens": [int(t) for t in chance.integers(0, 2, chance.integers(1, 12))]} for _ in range(12)]  # alike often, the same at times
        engine, rows, before, now = _Told(), {}, None, None
        for number, first, scores in readings_compared.beginnings_once(engine, None, texts):
            if number != now:
                before, now, rows[number] = now, number, rows[now][:first] if first else scores[:0]
            assert len(rows[number]) == first and 0 < len(scores) <= 3
            rows[number] = torch.cat([rows[number], scores])
        assert not engine.jobs and sorted(rows) == list(range(12)) and engine.read < sum(len(text["tokens"]) for text in texts)
        for number, text in enumerate(texts):
            alone = _Told().run(None, "a", text["tokens"], 0, True)
            assert np.array_equal(rows[number].numpy(), np.frombuffer(alone.scores.data, dtype=np.float32).reshape(-1, 2))


def test_scores_given_a_piece_at_a_time_are_those_given_at_once(tmp_path):
    """To the last bit where everything is whole numbers; in floating point a product of fewer rows may round
    otherwise. No text's length is a multiple of the piece's. While recording it is refused."""
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / "reference"))
    import integer_model
    from test_integer_forward import random_weights, tokens

    random_weights(tmp_path)
    model, plain = integer_model.Model(tmp_path), integer_model.How("as the library computes it")
    whole = integer_model.How("whole numbers", weights=8, resid=24, norm_in=16, qk=16, v=16, o_in=16, mlp=16, down_in=16,
                              norm="whole", softmax="table", silu="table", rope="table")
    texts = [tokens(40, 3), tokens(17, 4), tokens(1, 5)]
    everywhere = [list(range(len(text))) for text in texts]
    with torch.no_grad():
        model.recording = True
        with pytest.raises(ValueError, match="while recording"):
            next(model.each_read(texts, plain, everywhere, piece=3))
        for seed in range(10, 16):
            model.forward(tokens(40, seed), plain)
        model.recording = False
        for how, most in ((whole, 0), (plain, 1e-10)):
            at_once, pieces = list(model.each_read(texts, how, everywhere)), [[] for _ in texts]
            for number, scores in model.each_read(texts, how, everywhere, piece=3):
                pieces[number].append(scores)
            for text, one, several in zip(texts, at_once, pieces, strict=True):
                assert [len(scores) for scores in several] == [3] * (len(text) // 3) + [len(text) % 3]
                assert float((torch.cat(several) - one).abs().max()) <= most


def test_a_small_model_read_by_its_original_and_by_its_whole_number_file_from_the_texts_to_the_verdict(tmp_path, monkeypatch, capsys):
    """The three programs one after another: the library's reading and the reference's of the same tokens, a second
    reading in 16 bits, and the whole-number file set against the first. Other tokens are refused."""
    import json

    transformers = pytest.importorskip("transformers", minversion="5.24")
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / "reference"))
    import integer_model
    import integer_spec
    from test_integer_forward import INNER, HEADS, KV_HEADS, LAYERS, VOCAB, WIDTH, random_weights, tokens

    folder = tmp_path / "small"
    folder.mkdir()
    random_weights(folder)
    said = json.loads((folder / "config.json").read_text())
    (folder / "config.json").write_text(json.dumps(said | {"architectures": ["Qwen2ForCausalLM"], "vocab_size": VOCAB, "intermediate_size": INNER}))
    assert transformers.AutoConfig.from_pretrained(folder).num_hidden_layers == LAYERS and (WIDTH % HEADS, HEADS % KV_HEADS) == (0, 0)
    torch.manual_seed(0)
    with torch.no_grad():
        np.savez(tmp_path / "whole.npz", **integer_spec.whole_numbers(integer_model.Model(folder), [tokens(40, seed) for seed in range(10, 16)], run=16)[0])
    texts = [{"name": f"{n}", "group": "a" if n % 2 else "b", "language": "other", "by": "itself" if n < 2 else "another", "tokens": tokens(6, 90 + n % 2) + tokens(2, n // 3) + tokens(22 + n, n), "answer": [10, 30 + n]} for n in range(8)]  # (beginnings shared, and shared further)
    (tmp_path / "texts.json").write_text(json.dumps(texts))
    (tmp_path / "others.json").write_text(json.dumps([{**text, "tokens": text["tokens"][::-1]} for text in texts]))

    def run(program, *argv):
        monkeypatch.setattr(sys, "argv", ["program", *map(str, argv)])
        program.main()
        return capsys.readouterr().out

    run(library_reads, folder, tmp_path / "texts.json", tmp_path / "library.npz", "--best", 32, "--whole", 50, "--piece", 16)
    run(library_reads, folder, tmp_path / "texts.json", tmp_path / "half.npz", "--best", 32, "--whole", 50, "--dtype", "bfloat16")
    run(library_reads, folder, tmp_path / "texts.json", tmp_path / "reference.npz", "--best", 32, "--whole", 50, "--by", "reference")
    ours, right = np.load(tmp_path / "library.npz"), np.load(tmp_path / "reference.npz")
    # in groups, and ended after the second of them: gone on with from there, and the same is kept
    grouped, read, asked_of = ("--best", 32, "--whole", 50, "--by", "reference", "--groups", 3), library_reads.read, []

    def ended(args, some, at):
        asked_of.append(len(some))
        if len(asked_of) == 3:
            raise KeyboardInterrupt
        return read(args, some, at)

    monkeypatch.setattr(library_reads, "read", ended)
    with pytest.raises(KeyboardInterrupt):
        run(library_reads, folder, tmp_path / "texts.json", tmp_path / "grouped.npz", *grouped)
    assert not (tmp_path / "grouped.npz").exists() and len(list(tmp_path.glob("grouped.group-*"))) == 2
    with pytest.raises(SystemExit, match="another reading"):
        run(library_reads, folder, tmp_path / "others.json", tmp_path / "grouped.npz", *grouped)
    run(library_reads, folder, tmp_path / "texts.json", tmp_path / "grouped.npz", *grouped)
    assert len(asked_of) == 4 and sum(asked_of[:3]) == len(texts) and asked_of[3] == asked_of[2] and not list(tmp_path.glob("grouped.group-*"))
    with np.load(tmp_path / "grouped.npz") as again:
        assert set(again.files) == set(right.files) and all(np.array_equal(again[name], right[name]) for name in right.files)
    assert len(ours["tokens"]) == sum(len(text["tokens"]) for text in texts) and len(ours["full"]) == 50
    assert np.abs(ours["logp"] - right["logp"]).max() < 1e-3 and (ours["tokens"][:, 0] == right["tokens"][:, 0]).mean() > 0.99
    for original in ("library", "reference"):
        said = run(readings_compared, tmp_path / "texts.json", tmp_path / f"{original}.npz", "--model", tmp_path / "whole.npz", "--threads", "1,1", "--judged-model", "itself", "--out", tmp_path / "found.json")
        found = json.loads((tmp_path / "found.json").read_text())
        assert (found["judged_on"]["texts"], found["its_own"]["texts"]) == (6, 2) and found["judged_on"]["positions"] == sum(20 + n for n in range(2, 8))
        assert found["judged_on"]["same"]["is"] > 0.8 and 0 < found["judged_on"]["nats"]["is"] < 0.05 and found["verdict"] in said
    in_parts = run(readings_compared, tmp_path / "texts.json", tmp_path / "reference.npz", "--model", tmp_path / "whole.npz", "--threads", "1,1", "--parts", "2", "--judged-model", "itself")
    assert in_parts.splitlines()[:4] == said.splitlines()[:4]
    assert "no verdict" in run(readings_compared, tmp_path / "texts.json", tmp_path / "library.npz", "--reading", tmp_path / "half.npz")
    with pytest.raises(SystemExit):  # whose writing is not judged on has to be said
        run(readings_compared, tmp_path / "texts.json", tmp_path / "library.npz", "--model", tmp_path / "whole.npz")
    with pytest.raises(SystemExit, match="other tokens"):
        run(readings_compared, tmp_path / "others.json", tmp_path / "library.npz", "--reading", tmp_path / "half.npz")
