"""What every engine must do on a real model, driven through the device agent.

Each test runs once per engine that is installed and whose model is already
on this machine: nothing is downloaded. Run with
``uv run --group mlx --group torch pytest tests/test_engine_contract.py``.

Where a cut is expected to change nothing, the comparison is with the same
computation done without the cut, fed in the same pieces, and the gap in
scores must be exactly zero.
"""

import importlib.util
from dataclasses import dataclass, replace

import pytest

np = pytest.importorskip("numpy")

from fjotur.agent import DeviceAgent  # noqa: E402
from memory_held import within_memory  # noqa: E402, F401 (a fixture)
from fjotur.contract import ChunkRef, Part, Sampling, Slot  # noqa: E402

CUT = 12
GIB = 2**30


@dataclass(frozen=True)
class Kind:
    """One engine on one copy of the 24-layer model, and the number type its arrays cross in."""

    label: str
    needs: str  # the module that must be installed
    repo: str
    dtype: str
    width: int  # bytes per number
    make: tuple  # (module, class name, arguments)

    def engine(self):
        module, cls, args = self.make
        return getattr(importlib.import_module(module), cls)(*(graphics() if a == "graphics" else a for a in args))

    @property
    def whole(self):
        return ChunkRef(self.repo)

    @property
    def front(self):
        return ChunkRef(self.repo, Part(0, CUT, reads_tokens=True, gives_scores=False))

    @property
    def back(self):
        return ChunkRef(self.repo, Part(CUT, None, reads_tokens=False, gives_scores=True))


def graphics():
    """The graphics device torch can compute on here, if any."""
    import torch

    if torch.backends.mps.is_available():
        return "mps"
    return "cuda" if torch.cuda.is_available() else None


PLAIN = "Qwen/Qwen2.5-0.5B-Instruct"
KINDS = [
    Kind("mlx, 4 bits", "mlx_lm", "mlx-community/Qwen2.5-0.5B-Instruct-4bit", "float16", 2,
         ("fjotur.engines.mlx", "MlxEngine", ())),
    Kind("mlx, as stored", "mlx_lm", PLAIN, "bfloat16", 2, ("fjotur.engines.mlx", "MlxEngine", ())),
    Kind("torch on the processor, 32 bits", "torch", PLAIN, "float32", 4,
         ("fjotur.engines.torch", "TorchEngine", ("cpu", "float32"))),
    Kind("torch on the graphics device, as stored", "torch", PLAIN, "bfloat16", 2,
         ("fjotur.engines.torch", "TorchEngine", ("graphics", "bfloat16"))),
    Kind("torch on the graphics device, 16 bits", "torch", PLAIN, "float16", 2,
         ("fjotur.engines.torch", "TorchEngine", ("graphics", "float16"))),
]


@pytest.fixture(scope="module", params=KINDS, ids=lambda kind: kind.label)
def kind(request):
    kind = request.param
    if importlib.util.find_spec(kind.needs) is None:
        pytest.skip(f"{kind.needs} is not installed")
    from huggingface_hub import try_to_load_from_cache

    if not isinstance(try_to_load_from_cache(kind.repo, "config.json"), str):
        pytest.skip(f"{kind.repo} is not on this machine")
    if "graphics" in kind.make[2] and graphics() is None:
        pytest.skip("torch finds no graphics device here")
    return kind


# "Explain in two sentences why the sky is blue." as this model's chat template and
# tokenizer give it, written out so that the tests need no tokenizer.
PROMPT = (
    151644, 8948, 198, 2610, 525, 1207, 16948, 11, 3465, 553, 54364, 14817, 13, 1446, 525, 264, 10950, 17847,
    13, 151645, 198, 151644, 872, 198, 840, 20772, 304, 1378, 22870, 3170, 279, 12884, 374, 6303, 13, 151645,
    198, 151644, 77091, 198
)


@pytest.fixture(scope="module")
def prompt(kind):
    return list(PROMPT)


@pytest.fixture(scope="module")
def device(kind, prompt):
    engine = kind.engine()
    agent = DeviceAgent("mini", engine, 4 * GIB)
    agent.kind = kind
    agent.assign([Slot("0", 8, None, frozenset({kind.whole, kind.front, kind.back}))])
    yield agent, engine
    agent.assign([])
    engine.close()


counter = iter(range(10**6))


def in_use(engine):
    """Bytes the engine's device holds right now; the test is skipped where that cannot be asked."""
    from fjotur.engine import EngineError

    try:
        return engine.active_memory()
    except EngineError as error:
        engine.close()
        pytest.skip(str(error))


def name():
    return f"w{next(counter)}"


def scores(out):
    assert out.scores.dtype == "float32"
    return np.frombuffer(out.scores.data, dtype="float32").reshape(out.scores.shape)


def gap(a, b):
    return float(np.abs(scores(a) - scores(b)).max())


def whole_pass(agent, job, tokens, **kw):
    return agent.run(name(), agent.kind.whole, job, tokens=tokens, with_scores=True, **kw)


def cut_pass(agent, job, tokens, **kw):
    hidden = agent.run(name(), agent.kind.front, job, tokens=tokens, rewind=kw.get("rewind", 0)).hidden
    return agent.run(name(), agent.kind.back, job, hidden=hidden, with_scores=True, **kw), hidden


def test_cutting_between_layers_changes_nothing(device, prompt):
    agent, _ = device
    kind = agent.kind
    feed = prompt
    for _ in range(6):
        whole = whole_pass(agent, "layers-whole", feed)
        cut, hidden = cut_pass(agent, "layers-cut", feed)
        assert gap(whole, cut) == 0.0 and whole.tokens == cut.tokens
        assert hidden.shape == (1, len(feed), 896) and hidden.dtype == kind.dtype
        feed = list(whole.tokens)


def test_chunks_of_one_model_share_what_they_have_in_common(kind, prompt):
    engine = kind.engine()
    front = engine.load(kind.front)
    assert 0 < front == engine.used_bytes()
    wider = ChunkRef(kind.repo, Part(0, CUT + 2, reads_tokens=True, gives_scores=False))
    two_layers = engine.load(wider)  # only layers CUT and CUT + 1 are new
    assert 0 < two_layers < front / 4
    assert engine.used_bytes() == front + two_layers
    engine.unload(kind.front)  # everything it held is still used by the wider chunk
    assert engine.used_bytes() == front + two_layers
    whole = engine.load(kind.whole)
    assert engine.used_bytes() == front + two_layers + whole
    engine.unload(kind.whole)
    engine.unload(wider)
    assert engine.used_bytes() == 0
    engine.close()


def test_a_narrower_chunk_gives_back_the_layers_it_no_longer_holds(kind, prompt):
    engine = kind.engine()
    engine.load(kind.whole)
    held, counted = in_use(engine), engine.used_bytes()
    engine.load(kind.front)
    engine.unload(kind.whole)  # kind.front keeps the first layers; the rest must leave memory
    should_free = counted - engine.used_bytes()
    assert should_free > 0
    # What MLX actually holds went down by about what the bookkeeping says it should.
    assert held - in_use(engine) > 0.8 * should_free
    out = engine.run(kind.front, "job", tokens=prompt)
    assert out.hidden.shape == (1, len(prompt), 896)
    engine.close()


def test_scores_do_not_depend_on_how_many_positions_are_asked_for(device, prompt):
    agent, _ = device
    kind = agent.kind
    one = whole_pass(agent, "last-1", prompt, last=1)
    three = whole_pass(agent, "last-3", prompt, last=3)
    assert float(np.abs(scores(one)[-1] - scores(three)[-1]).max()) == 0.0


def test_a_job_carries_on_from_state_handed_over_after_the_prompt(device, prompt):
    agent, _ = device
    kind = agent.kind
    first = whole_pass(agent, "prefill-here", prompt).tokens
    state = agent.export_state(kind.whole, "prefill-here")
    assert state.tokens_read == len(prompt)
    assert state.nbytes == len(prompt) * 24 * 2 * 2 * 64 * kind.width  # tokens x layers x keys and values x heads x width x bytes
    agent.import_state(kind.whole, "prefill-there", state)
    feed = list(first)
    for _ in range(5):
        here = whole_pass(agent, "prefill-here", feed)
        there = whole_pass(agent, "prefill-there", feed)
        assert gap(here, there) == 0.0
        feed = list(here.tokens)


def test_state_moves_layer_by_layer_onto_a_cut_model(device, prompt):
    """A job started on the whole model continues on the same model cut in
    two, each half taking the state of its own layers."""
    agent, _ = device
    kind = agent.kind
    first = whole_pass(agent, "move-whole", prompt).tokens
    state = agent.export_state(kind.whole, "move-whole")
    front = replace(state, layers={n: s for n, s in state.layers.items() if n < CUT})
    back = replace(state, layers={n: s for n, s in state.layers.items() if n >= CUT})
    agent.import_state(kind.front, "move-cut", front)
    agent.import_state(kind.back, "move-cut", back)
    feed = list(first)
    for _ in range(5):
        whole = whole_pass(agent, "move-whole", feed)
        cut, _ = cut_pass(agent, "move-cut", feed)
        assert gap(whole, cut) == 0.0
        feed = list(whole.tokens)


def test_rewinding_leaves_the_job_as_if_the_tokens_were_never_read(device, prompt):
    agent, _ = device
    kind = agent.kind
    whole_pass(agent, "rewound", prompt)
    whole_pass(agent, "rewound", [8])
    whole_pass(agent, "rewound", [9])
    after = whole_pass(agent, "rewound", [1], rewind=2)
    whole_pass(agent, "never", prompt)
    assert gap(after, whole_pass(agent, "never", [1])) == 0.0


def test_guess_and_check_with_rejected_guesses_is_the_same_through_the_cut(device, prompt):
    """Read the prompt, read three guesses and score four positions, take two
    of them back, read the right token. Every pass must score the same on the
    cut model as on the whole one, which means both halves rewound alike."""
    agent, _ = device
    kind = agent.kind
    passes = [(prompt, 0, 1), ([10, 11, 22, 33], 0, 4), ([44], 2, 1), ([55, 66, 67], 0, 3), ([77], 1, 1)]
    for tokens, rewind, last in passes:
        whole = whole_pass(agent, "gc-whole", tokens, rewind=rewind, last=last)
        hidden = agent.run(name(), kind.front, "gc-cut", tokens=tokens, rewind=rewind).hidden
        cut = agent.run(name(), kind.back, "gc-cut", hidden=hidden, rewind=rewind, last=last, with_scores=True)
        assert gap(whole, cut) == 0.0 and whole.tokens == cut.tokens


def test_state_from_another_model_chunk_is_refused(device, prompt):
    from fjotur.engine import EngineError

    agent, _ = device
    kind = agent.kind
    whole_pass(agent, "id-here", prompt)
    state = agent.export_state(kind.whole, "id-here")
    with pytest.raises(EngineError, match="different model chunk"):
        agent.import_state(kind.whole, "id-there", replace(state, quantization="something-else"))
    with pytest.raises(EngineError, match="tokens"):
        agent.import_state(kind.whole, "id-there", replace(state, tokens_read=state.tokens_read + 1))


def test_checking_several_guesses_in_one_pass_stays_close_to_one_at_a_time(device, prompt, record_property):
    agent, _ = device
    kind = agent.kind
    feed, written, slow = prompt, [], []
    for _ in range(4):
        out = whole_pass(agent, "check-slow", feed)
        slow.append(scores(out)[-1])
        written.append(out.tokens[0])
        feed = [out.tokens[0]]
    fast = whole_pass(agent, "check-fast", prompt + written[:3], last=4)
    apart = float(np.abs(scores(fast) - np.stack(slow)).max())
    record_property("score gap, several positions in one pass against one at a time", apart)
    assert apart < 1.0  # known to be small but not zero; the exact size is recorded, not required


def test_writing_on_past_where_what_is_remembered_had_to_be_enlarged(device, prompt, record_property):
    """An engine keeps what its layers remember in room it enlarges now and then, and may tie how it writes a
    token to that room. A job that writes its way past such a point (here, past 256 tokens, and brought in from
    another job just before) must go on as one that read the same text in a single pass would."""
    agent, _ = device
    kind = agent.kind
    long = (prompt * 40)[:250]
    whole_pass(agent, "room-a", long)
    agent.import_state(kind.whole, "room-b", agent.export_state(kind.whole, "room-a"))
    written, slow = [], []
    feed = [long[-1]]
    for job in ("room-a", "room-b"):  # the one that read the prompt, and the one handed its state: the same from here on
        agent.run(name(), kind.whole, job, tokens=[1], rewind=1)  # take back the last token and read another, so that a step exists before the room is enlarged
        agent.run(name(), kind.whole, job, tokens=feed, rewind=1)
    for _ in range(12):  # positions 250 to 261
        out, other = whole_pass(agent, "room-a", feed), whole_pass(agent, "room-b", feed)
        assert gap(out, other) == 0.0 and out.tokens == other.tokens
        slow.append(scores(out)[-1])
        written.append(out.tokens[0])
        feed = [out.tokens[0]]
    fast = whole_pass(agent, "room-fast", long + [long[-1]] + written[:11], last=12)  # the loop began by reading the last token once more
    apart = float(np.abs(scores(fast) - np.stack(slow)).max())
    record_property("score gap, a pass over 262 positions against writing the last 12 one at a time", apart)
    assert apart < 1.0 and list(fast.tokens) == written
    # and back: with tokens taken back to before that point, it goes on as a job that never held more does
    whole_pass(agent, "room-a", [long[3]], rewind=22)
    agent.import_state(kind.whole, "room-c", agent.export_state(kind.whole, "room-a"))
    for token in long[4:8]:
        assert gap(whole_pass(agent, "room-a", [token]), whole_pass(agent, "room-c", [token])) == 0.0


def test_generating_writes_what_single_passes_write_and_stops_when_cancelled(device, prompt):
    agent, _ = device
    kind = agent.kind
    stream = agent.generate("gen", kind.whole, "gen-job", prompt, max_tokens=40)
    taken = [next(stream), next(stream), next(stream)]
    agent.cancel("gen")
    assert list(stream) == []
    # Three tokens written means the prompt and two of them were read: nothing ran after the cancel.
    assert agent.export_state(kind.whole, "gen-job").tokens_read == len(prompt) + 2
    feed, by_hand = prompt, []
    for _ in range(3):
        feed = list(whole_pass(agent, "gen-by-hand", feed).tokens)
        by_hand += feed
    assert taken == by_hand
    # What the stopped writing left is a whole state at a known place: the job carries on from it.
    assert agent.tokens_read(kind.whole, "gen-job") == len(prompt) + 2
    carried = list(agent.generate("gen-more", kind.whole, "gen-job", taken[2:], max_tokens=2))
    for _ in range(2):
        feed = list(whole_pass(agent, "gen-by-hand", feed).tokens)
        by_hand += feed
    assert carried == by_hand[3:]


def test_sampling_depends_on_the_seed_and_position_only(device, prompt):
    agent, _ = device
    kind = agent.kind
    draw = Sampling(temperature=1.0, seed=11)
    one = list(agent.generate(name(), kind.whole, "sample-1", prompt, 12, draw))
    two = list(agent.generate(name(), kind.whole, "sample-2", prompt, 12, draw))
    other = list(agent.generate(name(), kind.whole, "sample-3", prompt, 12, Sampling(temperature=1.0, seed=12)))
    assert one == two and one != other
    # The same draw through the cut model: scores are identical, so the tokens are too.
    feed, through_cut = prompt, []
    for _ in range(12):
        out, _ = cut_pass(agent, "sample-cut", feed, sampling=draw)
        feed = list(out.tokens)
        through_cut += feed
    assert through_cut == one


def test_forgetting_a_job_gives_its_memory_back(device, prompt):
    agent, _ = device
    kind = agent.kind
    whole_pass(agent, "forget-me", prompt)
    assert agent.live()["job_memory_bytes"][kind.whole]["forget-me"] > 0
    agent.drop("forget-me")
    assert "forget-me" not in agent.live()["job_memory_bytes"][kind.whole]


def test_unloading_frees_the_memory(kind, prompt):
    engine = kind.engine()
    agent = DeviceAgent("mini", engine, 4 * GIB)
    agent.assign([Slot("0", 1, None, frozenset({kind.whole}))])
    taken = agent.live()["loaded"][kind.whole]
    before = in_use(engine)
    agent.assign([])
    assert before - in_use(engine) > 0.8 * taken
    engine.close()


def test_timing_a_device_reports_the_right_sizes_and_leaves_it_alone(kind, prompt):
    """Only the structure is checked. The times depend on what else the
    machine is doing, so nothing is asserted about them beyond being positive."""
    from fjotur.measure import time_layers

    engine = kind.engine()
    agent = DeviceAgent("mini", engine, 4 * GIB)
    mine = (Slot("0", 2, None, frozenset({kind.front})),)
    agent.assign(mine)
    timing = time_layers(agent, kind.repo, 24, machine_state=lambda: "not checked")
    # The scoring time is what is left after taking out the cost of a pass, held at zero;
    # on a busy machine the two can come out equal.
    assert timing.ms_per_layer > 0 and timing.ms_to_score >= 0
    assert timing.state_bytes == 2 * 2 * 64 * kind.width  # keys and values x heads x width x bytes, per layer per token
    assert timing.hidden_bytes == 896 * kind.width
    assert len(timing.samples["one_layer"]) == 8 and timing.conditions == ("not checked", "not checked")
    # (reading is timed over pieces of a prompt read on: four at least, eight where the jobs have room and it is quick)
    assert timing.read_ms_per_position is not None and 3 <= len(timing.samples["read_many"]) <= 7, timing.read_not_timed
    assert agent.table == mine and engine.used_bytes() == engine.bytes_together([kind.front])
    agent.assign([])
    engine.close()


def test_a_plan_made_from_what_the_device_reports_runs_on_real_devices(kind, prompt):
    """Sizes come from the engine, timings from a measurement (whatever they
    happen to be on a busy machine), memory is set too tight for either device
    to hold the model whole. The rows placement writes must be accepted, and
    the line must write what one device writes."""
    from fjotur.coordinate import generate
    from fjotur.measure import device_facts, model_facts, time_layers
    from fjotur.place import Link, plan_line

    engines = {name: kind.engine() for name in "abz"}
    whole_bytes = engines["z"].bytes_together([kind.whole])
    room = int(0.75 * whole_bytes)
    agents = {"a": DeviceAgent("a", engines["a"], room), "b": DeviceAgent("b", engines["b"], room),
              "z": DeviceAgent("z", engines["z"], 4 * GIB)}
    timing = time_layers(agents["z"], kind.repo, 24)
    model = model_facts(agents["z"], kind.repo, 24, timing)
    assert model.tied and model.layers * model.layer_bytes + model.table_bytes + model.head_bytes == pytest.approx(
        whole_bytes, rel=0.01
    )
    facts = [device_facts(name, room, timing) for name in "ab"]
    plan = plan_line(model, facts, {frozenset("ab"): Link(10.0, 0.2)}, coordinator="a", context_tokens=64)
    assert plan.single is None and len(plan.chosen.stages) == 2
    for name, rows in plan.table.items():
        agents[name].assign(rows)  # refused if placement's memory sum disagreed with the device's
    agents["z"].assign([Slot("0", 1, None, frozenset({kind.whole}))])
    line = [(agents[stage.device], next(iter(plan.table[stage.device][0].chunks))) for stage in plan.chosen.stages]
    assert list(generate(line, "planned", prompt, 12)) == list(generate([(agents["z"], kind.whole)], "alone", prompt, 12))
    for name, agent in agents.items():
        agent.assign([])
        engines[name].close()


def test_an_engine_says_what_it_computes_with_and_in_which_precision(device):
    agent, _ = device
    kind = agent.kind
    name, precision = agent.numerics(kind.whole)
    # The precision is the one its arrays actually cross in, whatever the chunk's name says.
    assert precision == kind.dtype and name.split("/")[0] in ("mlx", "torch") and "(" not in name


def test_a_version_the_files_do_not_hold_is_refused_not_read_from_them(device):
    from dataclasses import replace

    agent, _ = device
    trained = replace(agent.kind.whole, version="t-0000000000000000")
    with pytest.raises(Exception, match="is not held here"):
        agent.size_of([trained])
    before = agent.table
    with pytest.raises(Exception, match="is not held here"):
        agent.assign([*before, Slot("trained", 1, None, frozenset({trained}))])
    agent.assign(before)


def test_a_token_the_model_has_not_is_refused_and_the_job_stands_as_it_stood(device, prompt, within_memory):
    """What a device is asked by another machine comes this way. Whatever computes here, a token the model has
    not, or a count that is none, is refused before anything of the job is touched: the job reads on as one
    that was never asked."""
    from fjotur.engine import EngineError

    agent, engine = device
    kind = agent.kind
    has = 151936  # the rows of this model's token table, in every form of it above
    for job in ("bad-asked", "bad-never"):
        whole_pass(agent, job, prompt)
    agent.run(name(), kind.front, "bad-front", tokens=prompt)
    for token in (has, has + 1, 10**6, 2**31, 2**40, -1, -has, -has - 1, True, 1.0, "3", None):
        with pytest.raises(EngineError, match="not a token of this model"):
            whole_pass(agent, "bad-asked", [token])
        with pytest.raises(EngineError, match="not a token of this model"):
            whole_pass(agent, "bad-asked", [8, token, 9], last=3)
        with pytest.raises(EngineError, match="not a token of this model"):
            whole_pass(agent, "bad-asked", [token], rewind=2)  # (nothing is taken back for a pass that is refused)
        with pytest.raises(EngineError, match="not a token of this model"):
            agent.run(name(), kind.front, "bad-front", tokens=[token])
        with pytest.raises(EngineError, match="not a token of this model"):
            list(agent.generate(name(), kind.whole, "bad-writes", [8, token], 2))
    for count in (-1, -len(prompt), -(2**40), True, 1.0):  # (what is no number at all is told "not well formed" on the way in)
        with pytest.raises(EngineError, match="that is not a number of tokens"):
            whole_pass(agent, "bad-asked", [8], rewind=count)
        with pytest.raises(EngineError, match="that is not a number of tokens"):
            agent.rewind(kind.whole, "bad-asked", count)
    state = agent.export_state(kind.whole, "bad-asked")
    for read in (-1, True, 1.0):
        with pytest.raises(EngineError, match="that is not a number of tokens"):
            agent.import_state(kind.whole, "bad-came", replace(state, tokens_read=read))
    assert agent.tokens_read(kind.whole, "bad-asked") == agent.tokens_read(kind.front, "bad-front") == len(prompt)
    assert gap(whole_pass(agent, "bad-asked", [1]), whole_pass(agent, "bad-never", [1])) == 0.0
