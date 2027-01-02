"""Device agents reached over a connection, on an engine that needs no model.

Everything here listens on the loopback address only and is closed when the
test ends.
"""

import dataclasses
import json
import socket
import ssl
import struct
import threading
import time

import pytest
from fake_engine import After, FakeEngine, Stepped

from fjotur import wire
from fjotur.agent import AgentError, DeviceAgent
from fjotur.contract import Array, ChunkRef, JobState, LayerState, MatrixState, Output, Part, Sampling, Slot
from fjotur.coordinate import generate, guess_and_check, hedged, helper_job, move_cut, one_pass, take_over
from fjotur.engine import CannotTakeBack, EngineError
from fjotur.transport import DEVICE_OPS, TAKES_DRAFT, AgentServer, RemoteAgent, TransportError

if not hasattr(ssl.SSLContext, "set_psk_server_callback"):
    pytest.skip("this Python cannot do pre-shared-key TLS", allow_module_level=True)

SECRET = b"a secret only these tests know"
WHOLE = ChunkRef("m")
FRONT = ChunkRef("m", Part(0, 2, True, False))
BACK = ChunkRef("m", Part(2, None, False, True))
FRONT3 = ChunkRef("m", Part(0, 3, True, False))
BACK3 = ChunkRef("m", Part(3, None, False, True))
SMALL = ChunkRef("small")
PROMPT = [5, 6, 7]


class Network:
    """Devices behind servers on loopback, and handles to them. Devices are
    started in the order given; each knows the ones started before it as peers."""

    def __init__(self):
        self.agents, self.servers, self.remotes, self._closers = {}, {}, {}, []

    def device(self, name, *refs, seats=4, engine=None, **server_options):
        agent = DeviceAgent(name, engine or FakeEngine(), 1000)
        agent.assign([Slot("0", seats, None, frozenset(refs))])
        peers = {other: self.handle(other, caller=name) for other in self.servers}
        options = {"allowed_weights": {"m", "small"}, "peers": peers, **server_options}
        server = AgentServer(agent, SECRET, **options)
        self.agents[name], self.servers[name] = agent, server
        self.remotes[name] = self.handle(name)
        return self.remotes[name]

    def handle(self, name, secret=SECRET, caller="coordinator", **options):
        host, port = self.servers[name].address
        remote = RemoteAgent(name, host, port, secret, caller=caller, **options)
        self._closers.append(remote.close)
        return remote

    def close(self):
        for close in self._closers:
            close()
        for server in self.servers.values():
            server.close()


@pytest.fixture
def net():
    network = Network()
    yield network
    network.close()


@pytest.fixture
def devices(net):
    x = net.device("x", BACK, BACK3, SMALL)
    y = net.device("y", FRONT, FRONT3)
    z = net.device("z", WHOLE)
    return y, x, z


def alone(z, job="alone", n=12):
    return list(generate([(z, WHOLE)], job, PROMPT, n))


# -- what crosses the wire


def test_every_kind_of_value_comes_back_as_it_was_sent():
    hidden = Array((1, 2, 3), "float16", bytes(range(12)))
    matrix = MatrixState(Array((2, 3, 4), "int32", bytes(96)), Array((2,), "int64", bytes(16)), Array((2,), "int64", bytes(range(16))),
                         Array((3, 5), "int16", bytes(30)), "heads, values, keys")  # a layer that keeps a matrix: the same size however much was read
    state = JobState(7, {3: LayerState(hidden, Array((0,), "int64", b"")), 4: LayerState(Array((1, 3), "bfloat16", bytes(6)), hidden),
                         5: matrix}, "m", "q4", "float16", "v2")
    message = {
        "ref": BACK3,
        "sampling": Sampling(0.7, 11),
        "output": Output(hidden, (4, 5), Array((2,), "float32", bytes(8)), 9),
        "state": state,
        "slot": Slot("a", 3, 123, frozenset({WHOLE, FRONT})),
        "batching": Slot("b", 4, None, frozenset({WHOLE}), batch=True),
        "roomy": Slot("c", 2, None, frozenset({WHOLE}), room=8192),
        "by_chunk": {WHOLE: 10, FRONT: {"job": 24}},
        "plain": [1, "two", None, True, 2.5],
    }
    back = wire.decode(wire.encode(message))
    assert back == message and back["state"].nbytes == state.nbytes


def test_malformed_messages_are_refused_before_memory_is_set_aside():
    frame = wire.encode({"a": Array((2,), "float32", bytes(8))})
    with pytest.raises(wire.WireError, match="over the limit"):
        wire.decode(frame, max_payload=4)
    with pytest.raises(wire.WireError, match="cut short"):
        wire.decode(frame[:-3])

    def raw(description, payload=bytes(8)):
        text = json.dumps(description).encode()
        return struct.pack(">IQ", len(text), len(payload)) + text + payload

    with pytest.raises(wire.WireError, match="does not match its shape"):
        wire.decode(raw({"a": {"$": "array", "shape": [3], "dtype": "float32", "at": 0, "n": 8}}))
    with pytest.raises(wire.WireError, match="not accepted"):
        wire.decode(raw({"a": {"$": "array", "shape": [1], "dtype": "object", "at": 0, "n": 8}}))
    with pytest.raises(wire.WireError, match="outside the message"):
        wire.decode(raw({"a": {"$": "array", "shape": [2], "dtype": "float32", "at": 4, "n": 8}}))
    for shaped_wrong in (
        {"$": "array", "dtype": "float32", "at": 0, "n": 8},  # no shape
        {"$": "array", "shape": [2], "dtype": "float32", "at": "0", "n": 8},  # text where a number goes
        {"$": "array", "shape": [2], "dtype": "float32", "at": True, "n": 8},
        {"$": "array", "shape": [2], "dtype": ["float32"], "at": 0, "n": 8},
        {"$": "part", "v": [0, 1, True, True, 9]},  # too many fields
        {"$": "ref", "weights": "m", "part": None},
        {"$": "slot", "v": ["0", 1, None]},  # no chunks
        {"$": "map", "items": [[[1, 2], 3]]},  # a key that cannot be a key
        {"$": "state", "read": 0, "layers": [["x", None]], "v": ["m", None, None, 0]},
        {"$": "who knows"},
    ):
        with pytest.raises(wire.WireError):
            wire.decode(raw({"a": shaped_wrong}))
    deep = b"[" * 200_000
    with pytest.raises(wire.WireError):
        wire.decode(struct.pack(">IQ", len(deep), 0) + deep)
    huge = struct.pack(">IQ", 5, 2**50) + b"{}   "
    with pytest.raises(wire.WireError, match="over the limit"):
        wire.decode(huge, max_payload=2**30)


# -- the coordinator cannot tell remote devices from local ones


def test_a_line_over_two_remote_devices_writes_what_one_device_writes(devices):
    y, x, z = devices
    assert list(generate([(y, FRONT), (x, BACK)], "job", PROMPT, 12)) == alone(z)


def test_guess_and_check_and_moving_the_cut_work_over_connections(devices, net):
    y, x, z = devices
    expected = alone(z)
    got = list(guess_and_check([(y, FRONT), (x, BACK)], (x, SMALL), "gc", PROMPT, 12, guesses_per_round=3))
    assert [token for token, _ in got] == expected and not all(kept for _, kept in got)

    old, new = [(y, FRONT), (x, BACK)], [(y, FRONT3), (x, BACK3)]
    stream = generate(old, "moving", PROMPT, 6)
    before = [next(stream) for _ in range(6)]
    move_cut("moving", old, new)
    assert before + list(generate(new, "moving", [before[-1]], 6)) == expected
    # A second handle on the same device is the same device: nothing the new layout uses was dropped.
    assert (FRONT3, "moving") in net.agents["y"]._engine.history


def settled(agent, engine, job):
    """Wait for a device to finish stopping, then say whether the job is gone from it."""
    deadline = time.time() + 5
    gone = lambda: not agent.live()["running"] and not any(j == job for _, j in engine.history)  # noqa: E731
    while not gone() and time.time() < deadline:  # the engine forgets the job just after the work has ended
        time.sleep(0.01)
    return not agent.live()["running"] and not any(j == job for _, j in engine.history) and bool(engine.loaded)


def test_taking_over_and_two_copies_work_over_connections(devices, net):
    y, x, z = devices
    expected = alone(z)
    engine = FakeEngine()
    h = net.device("h", WHOLE, engine=engine)
    got = list(take_over([(h, WHOLE)], [(y, FRONT), (x, BACK)], "t", PROMPT, 12, After(5)))
    assert [token for token, _ in got] == expected and [mine for _, mine in got] == [True] * 5 + [False] * 7
    assert settled(net.agents["h"], engine, helper_job("t"))

    slow = Stepped()
    s = net.device("s", WHOLE, engine=slow)
    slow.let(3)
    main_free = threading.Event()
    hedge = hedged([(y, FRONT), (x, BACK)], [(s, WHOLE)], "two", PROMPT, 12, main_free)
    while slow.steps < 3:
        slow.waiting.wait(5)
    main_free.set()
    assert list(hedge) == [(token, False) for token in expected]
    slow.let(20)
    assert hedge.wait(5) and settled(net.agents["s"], slow, helper_job("two")) and slow.steps <= 5

    # A main line over two remote devices loses while its first pass is inside the first of them.
    front, back = Stepped(), Stepped()
    b = net.device("b", BACK, engine=back)  # started first, so the front device knows it as a peer
    f = net.device("f", FRONT, engine=front)
    hedge = hedged([(f, FRONT), (b, BACK)], [(h, WHOLE)], "lost", PROMPT, 12)
    assert front.waiting.wait(5)
    assert [token for token, _ in hedge] == expected
    front.let(20), back.let(20)
    assert hedge.wait(5) and settled(net.agents["f"], front, "lost") and settled(net.agents["b"], back, "lost")
    assert back.steps == 0

    # And the other way round: the remote helper has the whole answer before the main line is free.
    hedge = hedged([(y, FRONT), (x, BACK)], [(h, WHOLE)], "held", PROMPT, 12, threading.Event())
    assert list(hedge) == [(token, True) for token in expected] and hedge.wait(5)
    assert not any(j == "held" for _, j in net.agents["y"]._engine.history)


def test_the_hidden_state_goes_device_to_device_not_through_whoever_asked(devices, net):
    y, x, _ = devices
    long_prompt = list(range(100, 700))  # a hidden state of 4,800 bytes in the fake engine
    out = one_pass([(y, FRONT), (x, BACK)], "job", long_prompt)
    assert out.hidden is None and len(out.tokens) == 1 and out.read == 600
    assert y.received < 400  # the answer that came back is a token, not the hidden state
    assert x.sent == 0 and x.received == 0  # the coordinator's own connection to x carried nothing
    assert [s.chunk_id for s in net.agents["x"].settled][-1].endswith(">")  # x was asked by y


def test_generating_on_one_remote_device_streams_tokens_and_stops_when_dropped(net):
    class Unhurried(FakeEngine):
        def run(self, *args, **kwargs):
            time.sleep(0.01)  # a real model takes time per token; without it all 50 are written before anyone can stop
            return super().run(*args, **kwargs)

    remote = net.device("z", WHOLE, seats=1, engine=Unhurried())
    stream = remote.generate("g", WHOLE, "job", PROMPT, 50)
    first = [next(stream), next(stream)]
    assert first == alone(net.device("w", WHOLE), n=2)
    stream.close()  # the caller walks away mid-answer
    deadline = time.time() + 5
    while net.agents["z"].live()["running"] and time.time() < deadline:
        time.sleep(0.02)
    assert remote.run("r", WHOLE, "other", tokens=PROMPT).tokens  # the only seat is free again
    assert net.agents["z"]._engine.steps < 15  # and the device did not write the other 48 tokens


def test_what_a_device_reports_arrives_intact(devices, net):
    y, _, _ = devices
    y.run("a", FRONT, "job", tokens=PROMPT)
    live = y.live()
    assert set(live["loaded"]) == {FRONT, FRONT3} and live["job_memory_bytes"][FRONT] == {"job": 24}
    assert y.table == net.agents["y"].table and y.size_of([FRONT, FRONT3]) == 20


def test_what_a_job_holds_of_each_layer_arrives_as_the_device_told_it(devices, net):
    y, _, _ = devices
    assert y.job_holds_by_layer(FRONT) is None  # the device does not say
    net.agents["y"]._engine.holds_by_layer = {2048: (1, 2, 3), 4096: (4, 5, 6)}
    assert y.job_holds_by_layer(FRONT) == {2048: (1, 2, 3), 4096: (4, 5, 6)}  # lengths as numbers, layers in order
    y.ops = frozenset(y.ops or ()) - {"job_holds_by_layer"}  # a device of a release before it: not asked, not told
    assert y.job_holds_by_layer(FRONT) is None


# -- refusals


def test_a_pass_at_the_wrong_position_is_refused(devices):
    y, x, _ = devices
    line = [(y, FRONT), (x, BACK)]
    first = one_pass(line, "job", PROMPT, at=0)
    assert first.read == 3
    with pytest.raises(AgentError, match="out of step"):
        one_pass(line, "job", [1], at=0)  # as if the first reply had been lost and the pass were sent again
    assert one_pass(line, "job", [1], at=3).read == 4


def test_errors_arrive_as_the_same_kind_of_error(devices, net):
    y, x, z = devices
    with pytest.raises(AgentError, match="not loaded here"):
        z.run("a", ChunkRef("m", Part(0, 1, True, False)), "job", tokens=PROMPT)
    z.run("b", WHOLE, "job", tokens=PROMPT)
    with pytest.raises(EngineError, match="different model chunk"):
        x.import_state(SMALL, "job", z.export_state(WHOLE, "job"))


def test_without_the_right_secret_nothing_is_answered(net):
    net.device("z", WHOLE)
    with pytest.raises(TransportError):
        net.handle("z", secret=b"not the secret").live()
    with pytest.raises(ValueError, match="secret is required"):
        net.handle("z", secret=b"")


def test_weights_not_listed_are_refused_whatever_the_request(net):
    engine = FakeEngine()
    remote = net.device("z", WHOLE, engine=engine)
    other = ChunkRef("somebody/else")
    loads, refused = list(engine.loads), "weights not allowed on this device: somebody/else"
    remote.run("c", WHOLE, "known", tokens=PROMPT)
    state = remote.export_state(WHOLE, "known")
    foreign = dataclasses.replace(state, weights="somebody/else")
    for ask in (
        lambda: remote.assign([Slot("0", 1, None, frozenset({other}))]),
        lambda: remote.size_of([other]),
        lambda: remote.run("c", other, "j", tokens=PROMPT),
        lambda: list(remote.generate("c", other, "j", PROMPT, 3)),
        lambda: remote.rewind(other, "j", 1),
        lambda: remote.export_state(other, "j"),
        lambda: remote.fork(other, "j", "k"),
        lambda: remote.import_state(other, "j", state),
        lambda: remote.import_state(WHOLE, "j", foreign),
        lambda: remote.drop("j", other),
        lambda: remote.run("c", WHOLE, "j", tokens=PROMPT, then=[(remote, other)]),
    ):
        with pytest.raises(AgentError, match=refused):
            ask()
    assert engine.loads == loads and net.agents["z"].table[0].chunks == frozenset({WHOLE})


def test_a_request_that_is_not_well_formed_is_refused_and_the_device_keeps_serving(net):
    remote = net.device("z", WHOLE)
    with pytest.raises(AgentError, match="not well formed"):
        remote._ask("rewind", ref=WHOLE)  # arguments missing
    with pytest.raises(NotImplementedError, match="unknown request"):  # its own kind, not a text to read
        remote._ask("shut down")
    assert alone(remote, "after") == alone(net.agents["z"], "local")


def test_asked_to_write_with_what_is_not_well_formed_the_caller_is_told_and_the_seat_is_free(net):
    """Also what an engine only looks at when it is asked for the first token: told as of any other request, and
    not by a connection that ends without a word."""
    remote = net.device("z", WHOLE, seats=2)
    for _ in range(3):  # (more often than there are seats)
        for most in ("3", None, [3], {"a": 3}, 1.5):
            with pytest.raises(AgentError, match="not well formed"):
                list(remote.generate("c", WHOLE, "j", PROMPT, most))
    assert not net.agents["z"]._working and not net.servers["z"].failures
    assert alone(remote, "after") == alone(net.agents["z"], "local")


def test_weights_named_by_what_is_no_name_are_not_allowed_and_the_device_keeps_serving(net):
    remote = net.device("z", WHOLE)
    for no_name in ([1], {"a": 1}, ["m"], 1, None, True):
        with pytest.raises(AgentError, match="weights not allowed on this device"):
            remote.run("c", dataclasses.replace(WHOLE, weights=no_name), "j", tokens=PROMPT)
    assert alone(remote, "after") == alone(net.agents["z"], "local")


def test_a_device_hands_on_only_to_peers_it_was_told_about(net):
    x = net.device("x", BACK)
    y = net.device("y", FRONT)
    stranger = RemoteAgent("stranger", "127.0.0.1", 9, SECRET)
    with pytest.raises(AgentError, match="no peer called stranger"):
        y.run("a", FRONT, "job", tokens=PROMPT, then=[(stranger, BACK)])
    with pytest.raises(AgentError, match="no peer called y"):
        x.run("a", BACK, "job", hidden=Array((1,), "int64", bytes(8)), then=[(y, FRONT)])  # x started before y


def test_a_message_over_the_limit_drops_the_connection(net):
    remote = net.device("z", WHOLE, max_message=200)
    with pytest.raises(TransportError):
        remote.import_state(WHOLE, "job", JobState(100, {0: LayerState(Array((100,), "int64", bytes(800)), Array((0,), "int64", b""))}, "m"))
    assert remote.live()["device"] == "z"  # a fresh connection still works


def test_listening_beyond_this_machine_has_to_be_asked_for():
    agent = DeviceAgent("z", FakeEngine(), 1000)
    with pytest.raises(ValueError, match="only loopback"):
        AgentServer(agent, SECRET, allowed_weights={"m"}, bind="0.0.0.0")


def test_a_peer_that_never_answers_gives_up_within_the_timeout():
    listener = socket.create_server(("127.0.0.1", 0))
    held = []
    threading.Thread(target=lambda: held.append(listener.accept()), daemon=True).start()
    silent = RemoteAgent("silent", "127.0.0.1", listener.getsockname()[1], SECRET, timeout=0.5)
    started = time.time()
    with pytest.raises(TransportError):
        silent.live()
    assert time.time() - started < 3
    listener.close()


# -- a job's state handed from device to device


def test_state_goes_straight_from_one_device_to_the_other_and_the_answer_is_unchanged(net):
    from fjotur.coordinate import read_elsewhere

    writer = net.device("w", WHOLE)
    reader = net.device("r", WHOLE)  # started second, so it knows w as a peer
    reference = net.device("z", WHOLE)
    got = list(read_elsewhere((reader, WHOLE), (writer, WHOLE), "job", PROMPT, 12))
    assert got == alone(reference)
    assert net.agents["w"].live()["job_memory_bytes"][WHOLE]["job"] > 0
    assert WHOLE not in net.agents["r"].live()["job_memory_bytes"] or not net.agents["r"].live()["job_memory_bytes"][WHOLE]


def test_handing_state_to_a_device_that_is_not_a_peer_is_refused(net):
    writer = net.device("w", WHOLE)
    reader = net.device("r", WHOLE)
    writer.run("p", WHOLE, "job", tokens=PROMPT)
    with pytest.raises(AgentError, match="no peer called r"):
        writer.give_state(WHOLE, "job", (reader, WHOLE))  # w was started first and does not know r
    reader.run("p", WHOLE, "mine", tokens=PROMPT)
    assert reader.give_state(WHOLE, "mine", (writer, WHOLE), as_job="yours") > 0
    assert "yours" in net.agents["w"].live()["job_memory_bytes"][WHOLE]


def test_a_device_behind_a_connection_measures_no_further_than_a_budget_per_token_could_seat(net):
    remote = net.device("d", WHOLE)
    net.agents["d"].assign([])
    timing = remote.time_concurrency(WHOLE, [PROMPT, PROMPT], batch=True, counts=None, tokens=3, repeats=1, budget_ms=1e-6)
    assert sorted(timing.curve.ms_per_token) == [1, 2, 4]  # every count over so small a budget: 4 ends it
    assert net.agents["d"].table == ()


def test_a_device_behind_a_connection_says_why_its_reading_was_not_timed(net):
    """The device times its own layers, with its own code: what it turned away while it timed its reading is known
    only there, and comes back with the timing."""
    from fjotur.engine import NoRoom

    remote = net.device("d", WHOLE)
    net.agents["d"].assign([])
    assert remote.time_layers("m", 4, layers=2).read_not_timed is None
    engine = net.agents["d"]._engine
    real_run = engine.run

    def run(ref, job, **kwargs):
        if kwargs.get("tokens") is not None and len(kwargs["tokens"]) > 16:
            raise NoRoom("no room to read so many at once")
        return real_run(ref, job, **kwargs)

    engine.run = run
    timing = remote.time_layers("m", 4, layers=2)
    assert timing.read_ms_per_position is None and "no room to read so many at once" in timing.read_not_timed
    assert timing.ms_per_layer >= 0


def test_a_device_behind_a_connection_measures_its_own_concurrency_curve(net):
    from fjotur.capability import Capabilities
    from fjotur.measure import survey

    remote = net.device("d", WHOLE)
    net.agents["d"].assign([])
    timing = remote.time_concurrency(WHOLE, [PROMPT, PROMPT], batch=False, counts=(1, 2), tokens=5, repeats=2)
    assert set(timing.curve.ms_per_token) == {1, 2} and (timing.curve.device, timing.curve.chunk) == ("d", WHOLE)
    assert len(timing.samples[2]) == 2 and net.agents["d"].table == ()
    layers = remote.time_layers("m", 4)
    assert layers.ms_per_layer >= 0 and layers.state_bytes > 0 and len(layers.samples["one_layer"]) == 8
    assert layers.positions is None and layers.pieces  # nothing fixes how far a job grows; a fake reads in pieces exactly
    engine = net.agents["d"]._engine
    engine.most_positions, engine.pieces = 2048, False  # a file of so many positions, read by floating point
    layers = remote.time_layers("m", 4, layers=2)
    assert layers.positions == 2048 and not layers.pieces  # said across the connection as on the device itself
    assert (layers.takes_back, layers.given_back, layers.goes_back) == (True, None, None)
    engine.gives_back = engine.rests_back = 64  # a core whose layers keep the last positions they look at, and so many more
    layers = remote.time_layers("m", 4, layers=2)
    assert (layers.takes_back, layers.given_back, layers.goes_back) == (False, 64, 64)
    engine.rests_back = 0  # one whose layers keep a matrix: none at rest, which is what not saying it reads as
    layers = remote.time_layers("m", 4, layers=2)
    assert (layers.takes_back, layers.given_back, layers.goes_back) == (False, 64, None)
    del engine.gives_back, engine.rests_back
    cap = Capabilities()
    survey(cap, remote, "m", 4, [PROMPT, PROMPT], when="now", counts=(1, 2), steady=lambda: True)
    assert {(device, batch) for device, _, batch in cap.curves} == {("d", False), ("d", True)}
    # Whether this machine was steady says nothing about a device measured elsewhere.
    assert all(source.steady is None for _, source in [*cap.curves.values(), *cap.timings.values()])


def test_a_device_measures_one_thing_at_a_time_when_two_callers_ask_at_once(net, monkeypatch):
    """A front restarted part way through a measurement leaves it running on the device; the next front's own
    measurement waits for it rather than running beside it, which found its chunk unloaded under it."""
    from fjotur import measure

    at_once, most, lock = [0], [0], threading.Lock()

    def one_at_a_time(real):
        def measured(*args, **kwargs):
            with lock:
                at_once[0] += 1
                most[0] = max(most[0], at_once[0])
            try:
                time.sleep(0.2)
                return real(*args, **kwargs)
            finally:
                with lock:
                    at_once[0] -= 1
        return measured

    monkeypatch.setattr(measure, "time_layers", one_at_a_time(measure.time_layers))
    monkeypatch.setattr(measure, "time_concurrency", one_at_a_time(measure.time_concurrency))
    net.device("d", WHOLE)
    net.agents["d"].assign([])
    first, second = net.handle("d", caller="front"), net.handle("d", caller="next front")
    answers = []
    curve = threading.Thread(target=lambda: answers.append(
        first.time_concurrency(WHOLE, [PROMPT, PROMPT], batch=False, counts=(1, 2), tokens=5, repeats=2)))
    curve.start()
    time.sleep(0.05)
    answers.append(second.time_layers("m", 4))
    curve.join(10)
    assert most[0] == 1 and len(answers) == 2


def test_a_job_takes_over_from_another_job_on_the_same_device_over_a_connection(net):
    """What carrying a conversation on does: the device hands the state to
    itself under the new job's name, and the earlier job is forgotten."""
    from fjotur.coordinate import carry_on, generate

    device = net.device("w", WHOLE)
    reference = net.device("z", WHOLE)
    first = list(generate([(device, WHOLE)], "one", PROMPT, 4))
    held = len(PROMPT) + len(first) - 1
    carry_on([(device, WHOLE)], "one", "two", held, held - 1)  # all but the last token read is kept
    more = first[-2:] + [40, 41]
    assert list(generate([(device, WHOLE)], "two", more, 5)) == list(
        generate([(reference, WHOLE)], "ref", PROMPT + first + [40, 41], 5))
    assert set(net.agents["w"].live()["job_memory_bytes"][WHOLE]) == {"two"}


def test_work_stopped_through_the_transport_is_remembered_and_says_where_it_stands(net):
    from fjotur.coordinate import generate, stopped_and_remembered

    device, reference = net.device("w", WHOLE), net.device("z", WHOLE)
    line = [(device, WHOLE)]
    stream = generate(line, "job", PROMPT, 9)
    got = [next(stream), next(stream)]
    stream.close()
    # Two tokens were taken, so the prompt and the first of them were read. The device may have
    # written on before it heard: whatever it read beyond the tokens that were taken is taken back.
    assert stopped_and_remembered(line, "job", len(PROMPT) + 2, ask_every=1) in (len(PROMPT) + 1, len(PROMPT) + 2)
    assert stopped_and_remembered(line, "job", len(PROMPT), ask_every=1) == len(PROMPT)  # no further than is asked
    assert list(generate(line, "job", [*got, 40], 3)) == list(generate([(reference, WHOLE)], "r", [*PROMPT, *got, 40], 3))


def test_a_training_step_is_taken_across_connections(net):
    from fjotur.train import loss_of, step

    data = [([5, 6, 7], [10.0, 10.0, 10.0]), ([8, 9], [14.0, 14.0])]
    writer, helper = net.device("w", WHOLE), net.device("h", WHOLE)
    writer.assign([Slot("0", 2, None, frozenset({WHOLE}), writable=frozenset({WHOLE}))])
    assert net.agents["w"].table[0].writable == {WHOLE}  # the mark crosses the connection
    before = loss_of((writer, WHOLE), data)
    taken = step((writer, WHOLE), [(helper, WHOLE)], {"w": data[:1], "h": data[1:]}, rate=0.25)
    (_, new), (_, same) = taken.copies
    assert new == same and new.version == taken.version != "base" and not taken.without and not taken.left_behind
    assert loss_of((writer, new), data) == loss_of((helper, new), data) < before
    assert net.agents["h"].table[0].chunks == {new}
    with pytest.raises(AgentError, match="not the writable one"):
        helper.apply_update(new, [], 0.1)


def test_a_copy_here_and_a_copy_behind_a_connection_arrive_at_the_same_version(net):
    from fjotur.train import step

    data = [([5, 6, 7], [10.0, 10.0, 10.0]), ([8, 9], [14.0, 14.0])]
    here = DeviceAgent("w", FakeEngine(), 1000)
    here.assign([Slot("0", 2, None, frozenset({WHOLE}), writable=frozenset({WHOLE}))])
    there = net.device("h", WHOLE)
    taken = step((here, WHOLE), [(there, WHOLE)], {"w": data[:1], "h": data[1:]}, rate=1)  # a whole-number rate
    assert not taken.left_behind and {ref.version for _, ref in taken.copies} == {taken.version}
    assert net.agents["h"].table[0].chunks == {ChunkRef("m", version=taken.version)}


def test_a_device_that_connects_out_is_reached_over_the_connections_it_opened():
    import threading
    import time

    from fjotur.coordinate import generate
    from fjotur.transport import MeetingPoint

    point = MeetingPoint(SECRET)
    agent = DeviceAgent("w", FakeEngine(), 1000)
    server = AgentServer(agent, SECRET, allowed_weights={"m"}, join=point.address, spare=2)
    reference = DeviceAgent("z", FakeEngine(), 1000)
    reference.assign([Slot("0", 4, None, frozenset({WHOLE}))])
    try:
        assert server.address is None  # it listens nowhere
        device = point.agent("w", wait=5)
        device.assign([Slot("0", 4, None, frozenset({WHOLE}))])
        assert agent.table[0].chunks == {WHOLE}
        expected = list(generate([(reference, WHOLE)], "r", PROMPT, 9))
        assert list(generate([(device, WHOLE)], "one", PROMPT, 9)) == expected
        # Several things at once: two streams being read and a question in between, more than it kept spare.
        streams = [device.generate(f"c{n}", WHOLE, f"job{n}", PROMPT, 9) for n in range(3)]
        firsts = [next(stream) for stream in streams]
        assert device.numerics(WHOLE) == ("fake", "exact")
        assert [[first, *stream] for first, stream in zip(firsts, streams)] == [expected] * 3
        # Connections that have answered are kept by the handle for its next requests; those the
        # device opened beyond them wait at the meeting point. Together they are at least its spares.
        deadline = time.monotonic() + 3
        while point.waiting().get("w", 0) + len(device._idle) < 2 and time.monotonic() < deadline:
            time.sleep(0.01)
        assert point.waiting().get("w", 0) + len(device._idle) >= 2
        assert list(generate([(device, WHOLE)], "again", PROMPT, 9)) == expected
        with pytest.raises(TransportError, match="no connection waiting"):
            point.agent("nobody", wait=0.2).table
    finally:
        server.close()
        point.close()


def test_a_meeting_point_answers_nothing_without_the_secret():
    import socket as sockets

    from fjotur.transport import MeetingPoint

    point = MeetingPoint(SECRET)
    agent = DeviceAgent("w", FakeEngine(), 1000)
    stranger = AgentServer(agent, b"another secret", allowed_weights={"m"}, join=point.address, spare=1)
    try:
        with pytest.raises(TransportError, match="no connection waiting"):
            point.agent("w", wait=0.5).table
        raw = sockets.create_connection(point.address, timeout=2)
        raw.sendall(b"hello")
        raw.settimeout(2)
        try:
            # Closed with nothing said, or with TLS's own word that this was not TLS (an alert, 7 bytes: OpenSSL on Linux).
            said = raw.recv(100)
            assert said == b"" or (said[:1] == b"\x15" and len(said) == 7)
        except (ConnectionError, TimeoutError):
            pass
        raw.close()
    finally:
        stranger.close()
        point.close()


def test_a_device_that_went_away_and_came_back_is_reached_again_under_its_name():
    from fjotur.coordinate import generate
    from fjotur.transport import MeetingPoint

    point = MeetingPoint(SECRET)
    rows = [Slot("0", 2, None, frozenset({WHOLE}))]
    first = AgentServer(DeviceAgent("w", FakeEngine(), 1000), SECRET, allowed_weights={"m"}, join=point.address, spare=2)
    second = None
    try:
        device = point.agent("w", wait=5)
        device.assign(rows)
        expected = list(generate([(device, WHOLE)], "one", PROMPT, 5))
        first.close()  # the device is gone; its connections here are dead, used and unused alike
        time.sleep(0.2)
        again = DeviceAgent("w", FakeEngine(), 1000)
        second = AgentServer(again, SECRET, allowed_weights={"m"}, join=point.address, spare=2)
        device.assign(rows)  # reaches the one that came back, not a dead connection
        assert again.table[0].chunks == {WHOLE}
        assert list(generate([(device, WHOLE)], "two", PROMPT, 5)) == expected
    finally:
        first.close()
        if second is not None:
            second.close()
        point.close()


def test_a_device_restarted_on_the_same_address_is_reached_again_and_a_lost_peer_is_reported(net):
    from fjotur.coordinate import one_pass

    back = net.device("x", BACK)
    front = net.device("y", FRONT)  # knows x as a peer
    assert one_pass([(front, FRONT), (back, BACK)], "one", PROMPT).tokens
    host, port = net.servers["x"].address
    net.servers["x"].close()  # x goes away; y and the coordinator still hold connections to it
    time.sleep(0.1)
    with pytest.raises(TransportError, match="could not reach a peer"):
        one_pass([(front, FRONT), (back, BACK)], "two", PROMPT)  # said by y, whose own connection stays usable
    again = DeviceAgent("x", FakeEngine(), 1000)
    again.assign([Slot("0", 4, None, frozenset({BACK}))])
    net.servers["x"] = AgentServer(again, SECRET, allowed_weights={"m", "small"}, port=port)
    assert one_pass([(front, FRONT), (back, BACK)], "three", PROMPT).tokens  # both reach the one that came back


def test_devices_that_came_to_a_meeting_point_hand_work_to_each_other_through_it():
    from fjotur.coordinate import generate, one_pass
    from fjotur.transport import MeetingPoint

    point = MeetingPoint(SECRET)
    front, back = DeviceAgent("y", FakeEngine(), 1000), DeviceAgent("x", FakeEngine(), 1000)
    servers = [AgentServer(agent, SECRET, allowed_weights={"m"}, join=point.address) for agent in (front, back)]
    reference = DeviceAgent("z", FakeEngine(), 1000)
    reference.assign([Slot("0", 4, None, frozenset({WHOLE}))])
    try:
        y, x = point.agent("y", wait=5), point.agent("x", wait=5)
        y.assign([Slot("0", 4, None, frozenset({FRONT}))])
        x.assign([Slot("0", 4, None, frozenset({BACK}))])
        line = [(y, FRONT), (x, BACK)]
        # Neither was told about the other, and neither listens anywhere: the hidden state goes through the meeting point.
        assert list(generate(line, "cut", PROMPT, 9)) == list(generate([(reference, WHOLE)], "r", PROMPT, 9))
        assert front.settled and back.settled and not y.sent == 0
        with pytest.raises(TransportError, match="could not reach a peer"):
            y.run("lost", FRONT, "lost", tokens=PROMPT, then=[(type("Named", (), {"name": "nobody"})(), BACK)])
        assert one_pass(line, "again", PROMPT).tokens  # and the connection to y is still usable afterwards
        # Something large goes through as well: what one device remembers of a long job, handed to the other.
        y.assign([Slot("0", 4, None, frozenset({WHOLE}))])
        x.assign([Slot("0", 4, None, frozenset({WHOLE}))])
        long = list(range(1000, 31000))
        y.run("read", WHOLE, "long", tokens=long)
        assert y.give_state(WHOLE, "long", (x, WHOLE)) > 500_000  # bytes, in many pieces
        assert back.tokens_read(WHOLE, "long") == len(long)
        assert x.run("go", WHOLE, "long", tokens=[7]).tokens == y.run("go", WHOLE, "long", tokens=[7]).tokens
    finally:
        for server in servers:
            server.close()
        point.close()


def test_a_device_with_the_wrong_secret_is_turned_away_and_both_ends_keep_why():
    import time

    from fake_engine import FakeEngine

    from fjotur.agent import DeviceAgent
    from fjotur.transport import AgentServer, MeetingPoint

    point = MeetingPoint(b"the right secret of this test")
    server = AgentServer(DeviceAgent("a", FakeEngine(), 100), b"another secret altogether", allowed_weights={"m"}, join=point.address)
    try:
        deadline = time.monotonic() + 5
        while not (point.turned_away and server.join_failures) and time.monotonic() < deadline:
            time.sleep(0.05)
        assert point.turned_away and server.join_failures and not point.came("a", 0)
    finally:
        server.close()
        point.close()


def test_a_name_belongs_to_one_process_at_a_time_and_a_restarted_device_gets_it_back(monkeypatch):
    import time

    from fake_engine import FakeEngine

    from fjotur import transport
    from fjotur.agent import DeviceAgent
    from fjotur.transport import AgentServer, MeetingPoint

    monkeypatch.setattr(transport, "STILL_HERE", 0.2)
    monkeypatch.setattr(transport, "REFUSED_AGAIN", 0.1)
    secret = b"the secret of this very test"
    point = MeetingPoint(secret, reserved={"front"})
    first = AgentServer(DeviceAgent("a", FakeEngine(), 100), secret, allowed_weights={"m"}, join=point.address)
    servers = [first]
    try:
        assert point.came("a", 5) and point.id_of("a") == first.instance
        second = AgentServer(DeviceAgent("a", FakeEngine(), 200), secret, allowed_weights={"m"}, join=point.address)
        servers.append(second)
        deadline = time.monotonic() + 5
        while not second.join_failures and time.monotonic() < deadline:
            time.sleep(0.05)
        assert "refused: another device holds that name" in second.join_failures and not second.joined
        assert first.joined  # the meeting point has carried requests to it
        assert point.id_of("a") == first.instance and point.agent("a").live()["free_memory_bytes"] == 100  # still the first one's

        first.close()  # the holder goes: the other, still asking, gets the name
        deadline = time.monotonic() + 5
        while point.id_of("a") != second.instance and time.monotonic() < deadline:
            time.sleep(0.05)
        assert point.id_of("a") == second.instance and point.agent("a").live()["free_memory_bytes"] == 200
        assert second.joined  # refused before, joined now: what its process says last

        for name in ("front", "not a plain name", "../x"):
            servers.append(AgentServer(DeviceAgent(name, FakeEngine(), 100), secret, allowed_weights={"m"}, join=point.address))
        deadline = time.monotonic() + 5
        while not (point.turned_away.get("that name is not given out") and point.turned_away.get("not a plain name")) \
                and time.monotonic() < deadline:  # each refused on the meeting point's own threads
            time.sleep(0.05)
        assert point.turned_away["that name is not given out"] and point.turned_away["not a plain name"]
        assert point.id_of("front") is None and set(point.waiting()) == {"a"}
    finally:
        for server in servers:
            server.close()
        point.close()


def test_a_holder_that_has_gone_silent_without_closing_does_not_keep_its_name(monkeypatch):
    import socket
    import time

    from fake_engine import FakeEngine

    from fjotur import transport
    from fjotur.agent import DeviceAgent
    from fjotur.transport import AgentServer, MeetingPoint

    monkeypatch.setattr(transport, "STILL_HERE", 0.2)
    monkeypatch.setattr(transport, "REFUSED_AGAIN", 0.1)
    monkeypatch.setattr(transport, "HOLDER_ANSWERS", 0.3)
    secret = b"the secret of this very test"
    point = MeetingPoint(secret)
    # A device whose connection stays open and never says anything again: as after a power cut.
    silent = transport._context(secret, server=False).wrap_socket(socket.create_connection(point.address))
    link = transport._Link(silent, transport.MAX_MESSAGE)
    link.send({"hello": "a", "id": "the one that went silent"})
    server = None
    try:
        assert point.came("a", 5) and point.id_of("a") == "the one that went silent"
        server = AgentServer(DeviceAgent("a", FakeEngine(), 200), secret, allowed_weights={"m"}, join=point.address)
        deadline = time.monotonic() + 5
        while point.id_of("a") != server.instance and time.monotonic() < deadline:
            time.sleep(0.05)
        assert point.id_of("a") == server.instance and point.agent("a").live()["free_memory_bytes"] == 200
    finally:
        silent.close()
        if server is not None:
            server.close()
        point.close()


def test_a_device_that_ends_while_it_is_asked_through_a_meeting_point_ends_the_asking():
    """A front reaches a device through the meeting point, which passes on what each says to the other. A device
    that ends while the front waits for its answer (its machine's host starts it again while it loads a model) ends
    the front's connection too: the front is told at once, and does not wait out its patience for a device that is
    gone. (The meeting point closed the front's connection while its other thread was reading it, which neither
    woke that thread nor ended the connection: the front waited for all the time a model may take to load, half an
    hour, holding what would have told it another process had come under the device's name.)"""
    import threading
    import time

    from fake_engine import FakeEngine

    from fjotur.agent import DeviceAgent
    from fjotur.contract import ChunkRef, Slot
    from fjotur.transport import AgentServer, MeetingPoint, MeetingPointClient, TransportError

    began_loading = threading.Event()

    class Loading(FakeEngine):  # as a device still loading a model when it is told to stop
        def run(self, *args, **kwargs):
            began_loading.set()
            time.sleep(30)
            return super().run(*args, **kwargs)

    secret, coordinator, whole = b"the secret of this very test", b"this run's coordinator secret", ChunkRef("m")
    point = MeetingPoint(secret, coordinators={"c:front": coordinator})
    device = DeviceAgent("a", Loading(), 100)
    device.assign([Slot("0", 1, None, frozenset({whole}))])
    server = AgentServer(device, secret, allowed_weights={"m"}, join=point.address)
    client = MeetingPointClient(point.address, coordinator, "c:front")
    try:
        assert client.came("a", 5)
        agent, raised = client.agent("a"), []

        def ask():
            try:
                list(agent.generate("w", whole, "job", [1, 2, 3], 4))
            except Exception as error:
                raised.append(error)

        waiting = threading.Thread(target=ask, daemon=True)
        waiting.start()
        assert began_loading.wait(5)
        began = time.monotonic()
        server.close()  # (as when its standard input ends, or its process does: its connections end)
        server = None
        waiting.join(5)
        assert not waiting.is_alive(), "the front still waits for a device that has ended"
        assert time.monotonic() - began < 5 and len(raised) == 1 and isinstance(raised[0], TransportError), raised
    finally:
        if server is not None:
            server.close()
        point.close()


def test_cutting_a_device_off_wakes_whoever_waits_for_its_answer():
    import threading
    import time

    from fake_engine import FakeEngine

    from fjotur.agent import DeviceAgent
    from fjotur.contract import ChunkRef, Slot
    from fjotur.transport import AgentServer, MeetingPoint, TransportError

    class Stuck(FakeEngine):  # as a device that froze in the middle of a pass
        def run(self, *args, **kwargs):
            time.sleep(30)
            return super().run(*args, **kwargs)

    secret, whole = b"the secret of this very test", ChunkRef("m")
    point = MeetingPoint(secret)
    device = DeviceAgent("a", Stuck(), 100)
    device.assign([Slot("0", 1, None, frozenset({whole}))])
    server = AgentServer(device, secret, allowed_weights={"m"}, join=point.address)
    try:
        assert point.came("a", 5)
        agent, raised = point.agent("a"), []

        def ask():
            try:
                list(agent.generate("w", whole, "job", [1, 2, 3], 4))
            except Exception as error:
                raised.append(error)

        waiting = threading.Thread(target=ask, daemon=True)
        waiting.start()
        time.sleep(0.5)
        began = time.monotonic()
        agent.cut()
        waiting.join(5)
        assert not waiting.is_alive() and time.monotonic() - began < 3 and isinstance(raised[0], TransportError)
    finally:
        server.close()
        point.close()


def test_a_device_is_not_made_to_load_weights_it_does_not_allow_by_asking_it_to_time_them():
    from fake_engine import FakeEngine

    from fjotur.agent import AgentError, DeviceAgent
    from fjotur.transport import AgentServer, RemoteAgent

    secret, engine = b"the secret of this very test", FakeEngine()
    server = AgentServer(DeviceAgent("a", engine, 1000), secret, allowed_weights={"m"})
    try:
        remote = RemoteAgent("a", *server.address, secret)
        with pytest.raises(AgentError, match="weights not allowed on this device: somebody/else"):
            remote.time_layers("somebody/else", 4, layers=2)
        assert not engine.loads  # nothing of it was loaded, not even to be measured
        assert remote.time_layers("m", 4, layers=2).ms_per_layer >= 0  # what it allows it still times
    finally:
        server.close()


def test_what_goes_wrong_on_a_device_while_it_does_what_was_asked_is_answered_and_kept():
    from fake_engine import FakeEngine

    from fjotur.agent import AgentError, DeviceAgent
    from fjotur.contract import ChunkRef
    from fjotur.transport import AgentServer, RemoteAgent

    class NotThere(FakeEngine):  # weights that are allowed, and whose files this device cannot get at
        def numerics(self, ref):
            raise OSError("We couldn't connect to the hub to load the files, and couldn't find them in the cached files.\nCheck your connection.")

    secret = b"the secret of this very test"
    server = AgentServer(DeviceAgent("a", NotThere(), 1000), secret, allowed_weights={"m"})
    try:
        remote = RemoteAgent("a", *server.address, secret)
        with pytest.raises(AgentError, match="a could not do this .numerics.: OSError: We couldn't connect to the hub"):
            remote.numerics(ChunkRef("m"))
        assert len(server.failures) == 1 and next(iter(server.failures)).startswith("OSError: We couldn't connect") and "Check" not in next(iter(server.failures))
        assert remote.table is not None  # and the connection to it is still good
    finally:
        server.close()


# -- what the format will not carry, and which version of it a device speaks

def test_a_number_that_is_not_finite_is_neither_sent_nor_read():
    for bad in (float("nan"), float("inf"), -float("inf")):
        with pytest.raises(wire.WireError, match="cannot send"):
            wire.encode({"ok": {"loss": bad}})
    for text in (b'{"ok":NaN}', b'{"ok":Infinity}', b'{"ok":-Infinity}'):
        with pytest.raises(wire.WireError, match="not valid"):
            wire.decode(struct.pack(">IQ", len(text), 0) + text)


def test_a_seed_is_a_whole_number_every_reader_can_hold():
    assert Sampling(0.7, 2**53 - 1).seed == 2**53 - 1
    for bad in (-1, 2**53):
        with pytest.raises(ValueError, match="a seed is a whole number"):
            Sampling(0.7, bad)
    text = b'{"s":{"$":"sampling","v":[0.7,9007199254740992]}}'
    with pytest.raises(wire.WireError):
        wire.decode(struct.pack(">IQ", len(text), 0) + text)


def test_a_device_says_which_version_of_the_format_it_speaks_and_another_version_is_told_so():
    from fjotur.transport import MeetingPoint, _context, _Link

    point = MeetingPoint(SECRET)
    server = AgentServer(DeviceAgent("ours", FakeEngine(), 1000), SECRET, allowed_weights={"m"}, join=point.address)
    try:
        assert point.came("ours", 5)  # it says the version this code speaks, and is taken

        def come(hello):
            raw = socket.create_connection(point.address, timeout=5)
            link = _Link(_context(SECRET, server=False, identity="x").wrap_socket(raw), 2**20)
            link.send(hello)
            return link

        n = wire.NEWEST
        newer = come({"hello": "newer", "id": "1", "wire": n + 2, "wire_oldest": n + 1})  # nothing in common with this one
        assert newer.receive() == {"refused": f"newer speaks versions {n + 1}–{n + 2} of the protocol and the pool's driver "
                                              f"{wire.OLDEST}–{n}: update the app on the pool's driver"}
        older = come({"hello": "older", "id": "2"})  # one written before versions were said: taken as speaking the first
        overlapping = come({"hello": "overlapping", "id": "3", "wire": n + 1, "wire_oldest": n})  # newer, and still speaks ours
        assert point.came("older", 5) and point.came("overlapping", 5) and not point.came("newer", 0.2)
        assert point.said_by("older") == {"wire": [1, 1], "ops": None, "build": None}  # kept as said: the front agrees with it itself
        assert point.said_by("overlapping")["wire"] == [n, n + 1] and point.agent("overlapping").version == n
        assert point.said_by("ours") == {"wire": [wire.OLDEST, n], "ops": sorted([*DEVICE_OPS, TAKES_DRAFT]), "build": None}
        gone = come({"hello": "gone", "id": "4", "wire": 0})
        assert "not a range" in gone.receive()["refused"]
        for link in (older, newer, overlapping, gone):
            link.close()
    finally:
        server.close()
        point.close()


def test_a_device_whose_waiting_connections_are_closed_on_it_does_not_come_back_at_once():
    listener = socket.create_server(("127.0.0.1", 0))
    came = []

    def shut_each():
        from fjotur.transport import _context
        context = _context(SECRET, server=True)
        while True:
            try:
                raw, _ = listener.accept()
            except OSError:
                return
            try:
                sock = context.wrap_socket(raw, server_side=True)
                came.append(time.monotonic())
                sock.close()  # taken, and closed on it without a word
            except (ssl.SSLError, OSError):
                raw.close()

    threading.Thread(target=shut_each, daemon=True).start()
    server = AgentServer(DeviceAgent("d", FakeEngine(), 1000), SECRET, allowed_weights={"m"}, join=listener.getsockname()[:2], spare=1)
    try:
        time.sleep(2.6)
        assert 1 <= len(came) <= 4  # about one a second; without the wait it was hundreds
    finally:
        server.close()
        listener.close()


def test_an_answer_that_cannot_be_sent_is_said_and_the_connection_goes_on():
    class Odd(DeviceAgent):
        def live(self):
            return {"free_memory_bytes": float("nan")}

    server = AgentServer(Odd("odd", FakeEngine(), 1000), SECRET, allowed_weights={"m"})
    remote = RemoteAgent("odd", *server.address, SECRET)
    try:
        with pytest.raises(AgentError, match="cannot send its answer"):
            remote.live()
        assert tuple(remote.table) == ()  # over the same connection, which is as it was
    finally:
        remote.close()
        server.close()


def test_a_device_that_says_its_machine_is_known_to_be_on_it():
    import time

    from fjotur.transport import MeetingPoint

    point = MeetingPoint(SECRET)
    servers = [AgentServer(DeviceAgent("pc.card", FakeEngine(), 1000), SECRET, allowed_weights={"m"}, join=point.address, spare=1, machine="pc"),
               AgentServer(DeviceAgent("loner", FakeEngine(), 1000), SECRET, allowed_weights={"m"}, join=point.address, spare=1),
               AgentServer(DeviceAgent("odd", FakeEngine(), 1000), SECRET, allowed_weights={"m"}, join=point.address, spare=1, machine="a b")]
    try:
        for name in ("pc.card", "loner", "odd"):
            assert point.came(name, 5)
        deadline = time.monotonic() + 3
        while point.machine_of("pc.card") is None and time.monotonic() < deadline:
            time.sleep(0.01)
        assert point.machine_of("pc.card") == "pc"
        assert point.machine_of("loner") is None  # said nothing
        assert point.machine_of("odd") is None  # said something that is not a name
    finally:
        for server in servers:
            server.close()
        point.close()


def test_generate_without_sampling_takes_temperature_zero_as_the_wire_document_says():
    agent = DeviceAgent("w", FakeEngine(), 1000)
    agent.assign([Slot("0", 1, None, frozenset({WHOLE}))])
    reference = DeviceAgent("z", FakeEngine(), 1000)
    reference.assign([Slot("0", 1, None, frozenset({WHOLE}))])
    expected = list(generate([(reference, WHOLE)], "r", PROMPT, 5))
    server = AgentServer(agent, SECRET, allowed_weights={"m"})
    remote = RemoteAgent("w", *server.address, SECRET)
    try:
        link = remote._take()
        # what a device written from docs/wire.md alone may send: no sampling, no stop, no at
        remote._say(link, {"op": "generate", "args": {"chunk_id": "c", "ref": WHOLE, "job": "j", "tokens": PROMPT, "max_tokens": 5}})
        got = []
        while "end" not in (message := remote._reply(link)):
            got.append(message["token"])
        assert got == expected
    finally:
        server.close()


def test_units_of_one_machine_hand_work_to_each_other_without_the_meeting_point():
    import time

    from fjotur.coordinate import one_pass
    from fjotur.transport import MeetingPoint

    point = MeetingPoint(SECRET)
    front, back = ChunkRef("m", Part(0, 2, reads_tokens=True, gives_scores=False)), ChunkRef("m", Part(2, None, reads_tokens=False, gives_scores=True))
    second = AgentServer(DeviceAgent("pc.cpu", FakeEngine(), 1000), SECRET, allowed_weights={"m"}, join=point.address, spare=1,
                         machine="pc", local_port=0)
    first = AgentServer(DeviceAgent("pc.card", FakeEngine(), 1000), SECRET, allowed_weights={"m"}, join=point.address, spare=1,
                        machine="pc", local_port=0, peers={"pc.cpu": RemoteAgent("pc.cpu", *second.local_address, SECRET, caller="pc.card")})
    reference = DeviceAgent("z", FakeEngine(), 1000)
    reference.assign([Slot("0", 1, None, frozenset({WHOLE}))])
    try:
        for name in ("pc.card", "pc.cpu"):
            assert point.came(name, 5)
        deadline = time.monotonic() + 3
        while not point.direct_of("pc.card") and time.monotonic() < deadline:
            time.sleep(0.01)
        assert point.direct_of("pc.card") == {"pc.cpu"} and point.direct_of("pc.cpu") == frozenset()
        a, b = point.agent("pc.card"), point.agent("pc.cpu")
        a.assign([Slot("0", 1, None, frozenset({front}))])
        b.assign([Slot("0", 1, None, frozenset({back}))])
        expected = one_pass([(reference, WHOLE)], "r", PROMPT).tokens
        assert one_pass([(a, front), (b, back)], "j", PROMPT).tokens == expected
        assert point.put_through == 0  # the hidden state went over the loopback, not through the meeting point
        assert second.local_address[0] == "127.0.0.1"
    finally:
        for server in (first, second):
            server.close()
        point.close()


def test_a_front_reaches_devices_through_a_meeting_point_in_another_program_as_if_it_were_its_own():
    from fjotur.coordinate import generate
    from fjotur.transport import MeetingPoint, MeetingPointClient

    coordinator = b"this run's coordinator secret"
    point = MeetingPoint(SECRET, coordinators={"c:front": coordinator})
    agent = DeviceAgent("w", FakeEngine(), 1000)
    server = AgentServer(agent, SECRET, allowed_weights={"m"}, join=point.address, spare=2, machine="pc")
    reference = DeviceAgent("z", FakeEngine(), 1000)
    reference.assign([Slot("0", 4, None, frozenset({WHOLE}))])
    client = MeetingPointClient(point.address, coordinator, "c:front")
    try:
        assert client.came("w", 5) and client.here("w") and client.machine_of("w") == "pc"
        assert client.waiting().get("w", 0) >= 1 and client.id_of("w") == server.instance
        device = client.agent("w")
        device.assign([Slot("0", 4, None, frozenset({WHOLE}))])
        assert agent.table[0].chunks == {WHOLE}
        assert list(generate([(device, WHOLE)], "one", PROMPT, 9)) == list(generate([(reference, WHOLE)], "r", PROMPT, 9))
        assert point.put_through >= 1  # it went through the meeting point, as any device's would
        assert not client.came("nobody", 0.2)
        with pytest.raises(TransportError):  # a device's secret does not make it a coordinator
            MeetingPointClient(point.address, SECRET, "w").came("w", 0)
        with pytest.raises(TransportError):
            MeetingPointClient(point.address, b"wrong", "c:front").came("w", 0)
    finally:
        server.close()
        point.close()


@pytest.mark.parametrize("reached", ["put through", "in this process"])
def test_a_device_too_busy_to_answer_is_here_while_it_sends_work_back_and_gone_once_it_has_not_for_a_while(monkeypatch, reached):
    """The question whether a device is there can go unanswered in time when every core of its machine (or of this
    one) is busy; a device that is sending work back is there all the same. One that sends nothing either is not."""
    import time

    from fake_engine import FakeEngine

    from fjotur import transport
    from fjotur.agent import DeviceAgent
    from fjotur.transport import AgentServer, MeetingPoint, MeetingPointClient

    monkeypatch.setattr(transport, "HOLDER_ANSWERS", 0.1)
    monkeypatch.setattr(transport, "HEARD_WITHIN", 0.5)
    secret = b"the secret of this very test"
    point = MeetingPoint(secret)
    server = AgentServer(DeviceAgent("a", FakeEngine(), 200), secret, allowed_weights={"m"}, join=point.address)
    try:
        assert point.came("a", 5)
        handle = MeetingPointClient(point.address, secret, "front").agent("a") if reached == "put through" else point.agent("a")
        monkeypatch.setattr(MeetingPoint, "_answers", lambda self, link: False)  # it answers nothing in time
        assert handle.live()["free_memory_bytes"] == 200  # yet it sends back what it is asked
        assert point.here("a", wait=0.2)
        time.sleep(0.6)  # and then nothing for longer than that
        assert not point.here("a", wait=0.2)
    finally:
        server.close()
        point.close()



def test_a_request_the_device_does_not_answer_is_not_sent_and_a_device_with_no_version_in_common_is_refused(monkeypatch):
    from fjotur.transport import DEVICE_OPS, TAKES_DRAFT, MeetingPoint, _bind

    point = MeetingPoint(SECRET)
    agent = DeviceAgent("d", FakeEngine(), 1000)
    server = AgentServer(agent, SECRET, allowed_weights={"m"}, join=point.address)
    try:
        assert point.came("d", 5)
        handle = point.agent("d")
        assert handle.version == wire.NEWEST and handle.ops == frozenset({*DEVICE_OPS, TAKES_DRAFT}) and handle.table == ()
        handle.ops = frozenset(DEVICE_OPS) - {"table"}  # as a device that does not answer it would have said
        with pytest.raises(NotImplementedError, match="does not answer table"):
            handle.table
        _bind(handle, {"wire": [1, 1], "ops": None})  # one from before the list: by the version each request came in
        monkeypatch.setitem(wire.SINCE, "table", 2)
        with pytest.raises(NotImplementedError):
            handle.table
        _bind(handle, {"wire": [wire.NEWEST + 1, wire.NEWEST + 2], "ops": list(DEVICE_OPS)})
        with pytest.raises(AgentError, match="update the app on the pool's driver"):
            handle.live()
    finally:
        server.close()
        point.close()


def test_a_device_answers_every_request_it_says_it_does_and_says_an_unknown_one_is_not_implemented():
    from fjotur.transport import DEVICE_OPS

    server = AgentServer(DeviceAgent("d", FakeEngine(), 1000), SECRET, allowed_weights={"m"})
    try:
        for op in DEVICE_OPS:
            if op == "generate":
                continue  # a stream, answered before the other requests are (``_answer``)
            try:
                server._call(op, {})
            except NotImplementedError as error:
                assert "unknown request" not in str(error), op  # it said it answers this one
            except Exception:  # noqa: BLE001 - empty arguments: any other refusal is an answer
                pass
        with pytest.raises(NotImplementedError, match="unknown request"):
            server._call("no such request", {})
    finally:
        server.close()


def test_two_sides_agree_on_the_newest_version_both_speak_and_say_by_name_who_has_to_update():
    assert wire.agree((1, 3), (2, 5)) == 3 and wire.agree((4, 9), (2, 5)) == 5
    with pytest.raises(wire.NoCommonVersion, match="update the app on mbp.cpu"):
        wire.agree((1, 1), (2, 3), who="mbp.cpu")
    with pytest.raises(wire.NoCommonVersion, match="update the app on the pool's driver"):
        wire.agree((4, 5), (2, 3), who="mbp.cpu", us="the pool's driver")
    assert wire.speaks({}) == (1, 1) and wire.speaks({"wire": 2}) == (2, 2) and wire.speaks({"wire": 3, "wire_oldest": 2}) == (2, 3)
    with pytest.raises(wire.WireError):
        wire.speaks({"wire": 2, "wire_oldest": 3})


class KeepsAMatrix(FakeEngine):
    """Takes a job back whole or not at all, as an engine does where a layer keeps a matrix."""

    def _refuse_part(self, ref, job, tokens):
        if 0 < tokens < len(self.history.get((ref, job), ())):
            raise CannotTakeBack(f"cannot take back {tokens} of what {job} read: all of them or none")

    def rewind(self, ref, job, tokens):
        self._refuse_part(ref, job, tokens)
        super().rewind(ref, job, tokens)

    def run(self, ref, job, *, rewind=0, **kwargs):
        self._refuse_part(ref, job, rewind)
        return super().run(ref, job, rewind=rewind, **kwargs)

    def fork(self, ref, job, as_job, upto=None):
        if upto is not None and upto != len(self.history.get((ref, job), ())):
            raise CannotTakeBack(f"cannot fork {job} at {upto}: all of it or none")
        super().fork(ref, job, as_job, upto)


def test_a_job_that_cannot_be_taken_back_part_of_the_way_says_so_by_name_and_the_next_turn_reads_it_all():
    from fjotur.dispatch import HelpTheWaiting
    from fjotur.jobs import JobQueue

    net = Network()
    try:
        main = net.device("m", WHOLE, seats=1, engine=KeepsAMatrix())
        main.run("c", WHOLE, "j", tokens=PROMPT)
        with pytest.raises(CannotTakeBack, match="all of them or none"):  # across the connection, as itself
            main.rewind(WHOLE, "j", 1)
        main.drop("j", WHOLE)
        queue = JobQueue(HelpTheWaiting(), [(main, WHOLE)], 1, keep=2, keep_least=1)
        first = [token for token, _ in queue.submit("one", PROMPT, 5)]
        turn = PROMPT + first[:2] + [40, 41]  # shares less than the first turn left read: that would be taken back
        plain = DeviceAgent("plain", FakeEngine(), 1000)
        plain.assign([Slot("0", 1, None, frozenset({WHOLE}))])
        assert [token for token, _ in queue.submit("two", turn, 5)] == list(generate([(plain, WHOLE)], "r", turn, 5))
        assert queue.began == {"carried on": 0, "read whole": 2, "lost": 1}
    finally:
        net.close()


def test_a_pass_over_many_positions_is_waited_for_longer_and_a_streams_tokens_after_the_first_as_usual():
    from fjotur.transport import READING_S_PER_POSITION

    class Asked(RemoteAgent):
        def __init__(self):
            self._timeout, self.asked = 30.0, []

        def _ask(self, op, timeout=None, **args):
            self.asked.append((op, timeout))
            return None

    remote = Asked()
    remote.run("c", WHOLE, "j", tokens=list(range(4000)))
    remote.run("c", FRONT, "j", hidden=Array((1, 7, 3), "float16", bytes(42)))
    remote.run("c", WHOLE, "j", tokens=[5])
    assert remote.asked == [("run", 30.0 + 4000 * READING_S_PER_POSITION), ("run", 30.0 + 7 * READING_S_PER_POSITION),
                            ("run", 30.0 + READING_S_PER_POSITION)]

    net = Network()
    try:
        device = net.device("w", WHOLE)
        stream = device.generate("c", WHOLE, "long", list(range(1, 2001)), 3)
        assert stream._link.sock.gettimeout() == device.reading(2000)  # the prompt is read before the first token
        tokens = list(stream)
        assert len(tokens) == 3
    finally:
        net.close()


def test_a_slots_room_is_sent_only_when_said_and_a_row_from_before_it_reads_as_none():
    def raw(description):
        text = json.dumps(description).encode()
        return struct.pack(">IQ", len(text), 0) + text

    said = wire.encode({"s": Slot("a", 1, None, frozenset(), room=4096)})
    assert b'"room": 4096' in said or b'"room":4096' in said
    assert b"room" not in wire.encode({"s": Slot("a", 1, None, frozenset())})  # an older device sees what it always did
    old = {"s": {"$": "slot", "v": ["a", 1, None, False], "chunks": []}}
    assert wire.decode(raw(old))["s"].room is None
    for bad in (0, -1, 2.5, "8192", True):
        with pytest.raises(wire.WireError, match="room"):
            wire.decode(raw({"s": {**old["s"], "room": bad}}))


def test_a_job_is_forked_on_the_device_and_the_copy_goes_its_own_way(net):
    engine = FakeEngine()
    remote = net.device("z", WHOLE, engine=engine)
    remote.run("c", WHOLE, "kept", tokens=PROMPT)
    remote.fork(WHOLE, "kept", "next", upto=2)
    assert remote.tokens_read(WHOLE, "next") == 2 and remote.tokens_read(WHOLE, "kept") == len(PROMPT)
    remote.fork(WHOLE, "kept", "whole")
    assert remote.tokens_read(WHOLE, "whole") == len(PROMPT)
    with pytest.raises(EngineError, match="nothing remembered"):
        remote.fork(WHOLE, "nobody", "x")
    remote.drop("next", WHOLE)
    assert remote.tokens_read(WHOLE, "next") == 0 and remote.tokens_read(WHOLE, "kept") == len(PROMPT)


class ChoosesWithin(FakeEngine):
    """Chooses, at each last position under a set, the lowest allowed token, and says what it held back."""

    chooses_within = True

    def run(self, ref, job, *, allowed=None, last=1, **kwargs):
        out = super().run(ref, job, last=last, **kwargs)
        if allowed is None:
            return out
        tokens, unmasked = list(out.tokens), []
        for n, which in enumerate(allowed.at):
            if which is None:
                unmasked.append(None)
                continue
            bits = allowed.masks[which].data
            chosen = next(t for t in range(len(bits) * 8) if bits[t // 8] >> (t % 8) & 1)
            unmasked.append((tokens[n], 7, 5))
            tokens[n] = chosen
        return dataclasses.replace(out, tokens=tuple(tokens), unmasked=tuple(unmasked))


def test_a_device_whose_engine_chooses_within_allowed_tokens_says_so_and_is_sent_them():
    from fjotur.contract import Allowed, Array

    net = Network()
    try:
        from types import SimpleNamespace

        from fjotur.agent import DeviceAgent
        from fjotur.transport import AgentServer

        said = {name: AgentServer._ops(SimpleNamespace(_agent=DeviceAgent(name, engine, 1000)))
                for name, engine in (("p", FakeEngine()), ("c", ChoosesWithin()))}
        assert "allowed" not in said["p"] and "allowed" in said["c"]  # what each device says in its hello
        plain = net.device("p", WHOLE)
        choosing = net.device("c", WHOLE, engine=ChoosesWithin())
        assert not plain.can("allowed")  # a device that said nothing (no list) does not choose within them
        plain.ops, choosing.ops = frozenset(said["p"]), frozenset(said["c"])  # as the meeting point records them
        mask = bytes([0b00000100]) + bytes(3)  # token 2 only, of 32
        allowed = Allowed((Array((4,), "uint8", mask),), (0,))
        out = choosing.run("c", WHOLE, "j", tokens=PROMPT, allowed=allowed)
        assert out.tokens == (2,) and out.unmasked[0][1:] == (7, 5)  # across the connection, both ways
        with pytest.raises(NotImplementedError, match="does not choose among allowed tokens"):
            plain.run("c", WHOLE, "k", tokens=PROMPT, allowed=allowed)  # refused before it is sent: never chosen loosely
    finally:
        net.close()


def test_allowed_tokens_what_was_held_back_and_what_positions_are_chosen_by_cross_the_wire_as_they_are():
    from fjotur.contract import Allowed, Array, ChosenState, JobState, LayerState, Output

    a = Array((2,), "uint8", b"\x01\x02")
    allowed = Allowed((a,), (0, None))
    out = Output(None, (3, 4), None, 9, ((5, 100, 90), None))
    state = JobState(3, {0: LayerState(a, a)}, "m", chosen={4: ChosenState(Array((1,), "int16", b"\x00\x00"), Array((1,), "int64", bytes(8)))})
    got = wire.decode(wire.encode({"a": allowed, "o": out, "s": state}))
    assert got["a"] == allowed and got["o"].unmasked == ((5, 100, 90), None) and set(got["s"].chosen) == {4}
    assert "chosen" not in wire.encode({"s": JobState(3, {0: LayerState(a, a)}, "m")}).decode("latin-1")  # only where there is one


# -- drawing with more than a temperature


class Counting(FakeEngine):
    """Draws with top_k, top_p and penalties (it says so), and keeps what each pass was given beside its hidden state."""

    draws_narrowed = True

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.given = []

    def run(self, ref, job, *, tokens=None, hidden=None, rewind=0, last=1, sampling=Sampling(), **kwargs):
        if hidden is not None:
            self.given.append((ref, None if tokens is None else list(tokens), sampling))
            tokens = None  # the fake reads its hidden state as tokens; what came beside it is for counting only
        return super().run(ref, job, tokens=tokens, hidden=hidden, rewind=rewind, last=last, sampling=sampling, **kwargs)


def test_a_draw_beyond_a_temperature_crosses_the_wire_whole_and_a_plain_one_as_before():
    narrowed = Sampling(0.7, 11, top_k=20, top_p=62259, presence=6144, frequency=-1024, counted_from=9)
    for sampling in (narrowed, Sampling(presence=1, counted_from=0), Sampling(0.7, 11), Sampling()):
        assert wire.decode(wire.encode({"s": sampling}))["s"] == sampling
    assert wire._pack(Sampling(0.7, 11), []) == {"$": "sampling", "v": [0.7, 11]}  # read by a device of an earlier release
    assert wire._pack(narrowed, [])["v"] == [0.7, 11, 20, 62259, 6144, -1024, 9]


def test_with_a_penalty_the_tokens_go_with_the_hidden_state_to_the_device_that_chooses_and_only_there(net):
    back, middle = Counting(), Counting()
    x = net.device("x", BACK3, engine=back)
    w = net.device("w", ChunkRef("m", Part(2, 3, False, False)), engine=middle)
    y = net.device("y", ChunkRef("m", Part(0, 2, True, False)))
    x.ops = frozenset([*DEVICE_OPS, "narrowed"])  # as the pool learns it from x's hello
    counting = Sampling(presence=4096, counted_from=3)
    y.run("a", ChunkRef("m", Part(0, 2, True, False)), "job", tokens=PROMPT, sampling=counting,
          then=[(w, ChunkRef("m", Part(2, 3, False, False))), (x, BACK3)])
    assert [given for _, given, _ in back.given] == [list(PROMPT)]
    assert [given for _, given, _ in middle.given] == [None]  # handed on, not given to a chunk that does not choose
    y.run("b", ChunkRef("m", Part(0, 2, True, False)), "plain", tokens=PROMPT, then=[(w, ChunkRef("m", Part(2, 3, False, False))), (x, BACK3)])
    assert back.given[-1][1] is None  # without a penalty nothing goes beside the hidden state


def test_a_draw_beyond_a_temperature_is_not_sent_to_a_device_that_does_not_say_it_makes_it(net):
    z = net.device("z", WHOLE)
    with pytest.raises(NotImplementedError, match="does not draw with top_k"):
        z.run("c", WHOLE, "j", tokens=PROMPT, sampling=Sampling(0.7, 1, top_p=100))
    with pytest.raises(NotImplementedError, match="does not draw with top_k"):
        list(z.generate("c", WHOLE, "j", PROMPT, 3, Sampling(presence=1, counted_from=0)))
    counting = net.device("n", WHOLE, engine=Counting())
    assert "narrowed" in net.servers["n"]._ops() and "narrowed" not in net.servers["z"]._ops()
    counting.ops = frozenset(net.servers["n"]._ops())  # as the pool learns it from the hello
    assert len(list(counting.generate("c", WHOLE, "j", PROMPT, 3, Sampling(presence=1, counted_from=0)))) == 3


def test_what_a_penalty_counted_moves_with_a_job_and_a_state_without_it_is_written_as_before():
    plain = JobState(3, {0: LayerState(Array((1,), "int64", bytes(8)), Array((0,), "int64", b""))}, "m")
    counted = dataclasses.replace(plain, written=(2, (7, 9)))
    assert wire.decode(wire.encode({"s": counted}))["s"] == counted
    assert wire.decode(wire.encode({"s": plain}))["s"] == plain and "written" not in wire._pack(plain, [])
    with pytest.raises(wire.WireError, match="what a penalty counts"):
        wire.decode(wire.encode({"s": dataclasses.replace(plain, written=(2, (7, -1)))}))


def test_a_coordinators_question_and_a_call_put_through_say_their_versions_and_another_version_is_told_so():
    from fjotur.transport import MeetingPoint, MeetingPointClient, _context, _Link

    coordinator = b"this run's coordinator secret"
    point = MeetingPoint(SECRET, coordinators={"c:front": coordinator})
    server = AgentServer(DeviceAgent("w", FakeEngine(), 1000), SECRET, allowed_weights={"m"}, join=point.address)
    n = wire.NEWEST
    told = (f"speaks versions {n + 1}–{n + 2} of the protocol and the pool's driver {wire.OLDEST}–{n}: "
            "update the app on the pool's driver")
    try:
        client = MeetingPointClient(point.address, coordinator, "c:front")
        assert client.came("w", 5)  # this code says its versions on both, and is answered

        def ask(message):
            raw = socket.create_connection(point.address, timeout=5)
            link = _Link(_context(coordinator, server=False, identity="c:front").wrap_socket(raw), 2**20)
            link.send(message)
            try:
                return link.receive()
            finally:
                link.close()

        newer = {"wire": n + 2, "wire_oldest": n + 1}
        assert ask({"ask": "who", **newer}) == {"error": "NoCommonVersion", "message": f"the pool's coordinator {told}"}
        assert ask({"to": "w", **newer}) == {"error": "NoCommonVersion", "message": f"whoever asked for w {told}"}
        assert "who" in ask({"ask": "who"})  # one written before versions were said: taken as speaking the first
    finally:
        server.close()
        point.close()


def a_form_opened(net):
    """A device with one seat that chooses among allowed tokens; what it writes by itself of a short answer; and a
    form opened by the third token of that."""
    from fake_engine import Choosing
    from test_written_within import Steps

    z = net.device("z", WHOLE, seats=1, engine=Choosing())
    z.ops = frozenset(AgentServer._ops(net.servers["z"]))  # as the meeting point records them
    free = list(generate([(z, WHOLE)], "free", PROMPT, 12))
    return z, free, lambda: Steps(free[2])


def test_a_form_begins_only_once_the_device_has_let_go_of_its_seat(net, monkeypatch):
    """A device with one seat writes up to what opens the form by itself. On a busy machine it lets go of the seat
    well after that token has arrived; the pass that chooses under the form must not come before."""
    from fjotur.agent import _Stream

    z, free, form = a_form_opened(net)
    expected = list(generate([(net.agents["z"], WHOLE)], "here", PROMPT, 12, within=form()))
    finish = _Stream._finish

    def late(self, outcome):
        time.sleep(0.05)
        finish(self, outcome)

    monkeypatch.setattr(_Stream, "_finish", late)
    got = list(generate([(z, WHOLE)], "late", PROMPT, 12, within=form()))
    assert got == expected and got[:3] == free[:3]


def test_a_device_that_never_says_it_has_ended_before_a_form_is_given_up_as_any_silent_one(net, monkeypatch):
    """It is waited for as long as for a token, no longer: the reader has the tokens that came, then an error."""
    from fjotur.agent import _Stream

    z, free, form = a_form_opened(net)
    finish, let_go = _Stream._finish, threading.Event()

    def never(self, outcome):
        let_go.wait(20)
        finish(self, outcome)

    monkeypatch.setattr(_Stream, "_finish", never)
    impatient, got = net.handle("z", timeout=0.5), []
    impatient.ops = z.ops
    began = time.monotonic()
    try:
        with pytest.raises(TransportError, match="no usable answer from z"):
            for token in generate([(impatient, WHOLE)], "silent", PROMPT, 12, within=form()):
                got.append(token)
        assert got == free[:3] and 0.4 < time.monotonic() - began < 10
    finally:
        let_go.set()
