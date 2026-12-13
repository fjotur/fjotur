"""The device a phone runs (phone/device: Swift over the processor core's C), set against the Python device.

Both hold the same small model, one from its file of whole numbers and one from that file laid out beforehand,
and both come to one meeting point. They are asked the same things over the wire: whoever asks should not be
able to tell them apart, in what they compute and in what they refuse. They are also set to work together: the
model cut between them, and a job's memory handed from one to the other.

It needs a Swift compiler and Apple's Network framework (the device's encrypted connections), so it runs on a Mac.
"""

from __future__ import annotations

import hashlib
import os
import pathlib
import shutil
import subprocess
import sys
import threading
import time

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("torch")
pytest.importorskip("safetensors")
if sys.platform != "darwin" or shutil.which("swiftc") is None:
    pytest.skip("the phone's device is built with a Swift compiler, on a Mac", allow_module_level=True)

from test_integer_forward import LAYERS, LONG, SHORT, exported, exported_mixture  # noqa: E402, F401  (it puts the spec's folder on the path; ``files`` takes both)
from test_whole_engine import AS_USED, files, locate_in  # noqa: E402, F401

from fjotur.agent import DeviceAgent  # noqa: E402
from fjotur.contract import ChunkRef, JobState, Output, Part, Sampling, Slot  # noqa: E402
from fjotur.engines.whole import forward, holds, image  # noqa: E402
from fjotur.engines.whole.engine import WholeEngine  # noqa: E402
from fjotur.transport import AgentServer, MeetingPoint  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parent.parent
SECRET = b"only for this test"
NAME = AS_USED
WHOLE = ChunkRef(NAME)
FRONT, BACK = ChunkRef(NAME, Part(0, 1, True, False)), ChunkRef(NAME, Part(1, None, False, True))
ROWS = [Slot("main", 2, None, frozenset({WHOLE}), True, room=2048)]  # two seats, sharing passes, for as long a job as a front plans: as a front lays a model out


@pytest.fixture(scope="module")
def program(tmp_path_factory):
    """The device as a program on this machine: the C core and the Swift device, built once."""
    made = tmp_path_factory.mktemp("device")
    compiler, native, system, _ = forward.compiling()
    core = ROOT / "src/fjotur/engines/whole"
    subprocess.run([*compiler, "-O3", "-c", "-o", str(made / "forward.o"), str(core / "forward.c"), "-I", str(core), *native, *system], check=True)
    sources = sorted(str(source) for source in (ROOT / "phone/device").glob("*.swift"))
    built = subprocess.run(["swiftc", "-O", "-swift-version", "5", "-import-objc-header", str(ROOT / "phone/device/Whole.h"), *sources,
                            str(made / "forward.o"), "-o", str(made / "device")], capture_output=True, text=True)
    assert built.returncode == 0, built.stderr[-3000:]
    assert "warning:" not in built.stderr, built.stderr[-3000:]
    return made / "device"


@pytest.fixture(scope="module")
def pair(program, files, tmp_path_factory):  # noqa: F811
    """A Python device ("py") and the Swift one ("sw") at one meeting point, each holding the same model."""
    folder = tmp_path_factory.mktemp("pair")
    arrays = np.load(locate_in(files)(NAME))
    lib = forward.build()
    ways = {way.name: (way, handle) for way, handle in forward.ways_here(lib, forward.run_of(arrays))}
    way, handle = next(iter(ways.values())) if ways else (None, None)  # as a phone's file is laid out: for a way this processor has
    laid = forward.Whole(arrays, lib, (1, 2), room=400, way=way, handle=handle, from_=1 if way else None)
    image.write(laid, folder / "model.img", holds.of(arrays))
    point = MeetingPoint(SECRET)
    agent = DeviceAgent("py", WholeEngine(locate_in(files), forward.Processor((1, 2), laid=None)), 1 << 30)
    server = AgentServer(agent, SECRET, allowed_weights=[NAME], join=point.address)
    notes = open(folder / "notes.txt", "w")
    swift = subprocess.Popen([str(program), "--join", f"127.0.0.1:{point.address[1]}", "--name", "sw", "--weights", NAME, "--image", str(folder / "model.img"),
                              "--threads", "1,2", "--memory-gb", "1", "--machine", "pocket"],
                             env={**os.environ, "FJOTUR_SECRET": SECRET.decode()}, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=notes)
    try:
        assert swift.stdout.readline().startswith(b"READY")
        for name in ("py", "sw"):
            began = time.monotonic()
            while not point.here(name, wait=1.0):
                assert time.monotonic() - began < 30, f"{name} did not come: {(folder / 'notes.txt').read_text()[-600:]}"
        both = {"py": point.agent("py"), "sw": point.agent("sw")}
        for one in both.values():
            one.assign(ROWS)
        yield both, point, folder / "notes.txt"
    finally:
        swift.stdin.close()
        try:
            swift.wait(timeout=10)
        except subprocess.TimeoutExpired:
            swift.kill()
        server.close()
        point.close()
        notes.close()


def shown(value):
    """An answer as something that can be set beside another."""
    if isinstance(value, Output):
        hidden, scores = (None if array is None else (tuple(array.shape), array.dtype, hashlib.sha256(array.data).hexdigest()) for array in (value.hidden, value.scores))
        return ("output", tuple(value.tokens), hidden, scores, value.read)
    if isinstance(value, JobState):
        said = hashlib.sha256()
        for number in sorted(value.layers):
            for array in (value.layers[number].keys, value.layers[number].values):
                said.update(repr((number, tuple(array.shape), array.dtype)).encode())
                said.update(array.data)
        return ("state", value.tokens_read, sorted(value.layers), value.weights, value.version, said.hexdigest())
    if isinstance(value, (list, tuple)):
        return [shown(item) for item in value]
    return value


def asked(both, ask):
    """What each of the two answers: its answer, or the kind of refusal and its words."""
    got = {}
    for name, one in both.items():
        try:
            got[name] = ("ok", shown(ask(one)))
        except Exception as error:  # noqa: BLE001  (the refusal is the answer)
            got[name] = (type(error).__name__, str(error))
    return got


def test_it_comes_as_a_device_of_a_machine(pair):
    both, point, _ = pair
    from fjotur.transport import DEVICE_OPS

    said = point.said_by("sw")  # the versions it speaks, and the requests it answers, as its hello says (docs/wire.md 9.5)
    assert said["wire"] == [1, 1] and said["ops"] and set(said["ops"]) <= set(DEVICE_OPS) and "loading" not in said["ops"]
    assert point.machine_of("sw") == "pocket"
    assert point.id_of("sw") and point.id_of("sw") != point.id_of("py")


def test_they_say_they_compute_the_same_model(pair):
    """What lets a front put one in the other's place without testing them against each other."""
    both, _, _ = pair
    said = asked(both, lambda one: tuple(one.numerics(WHOLE)))
    assert said["py"][0] == "ok" and said["py"] == said["sw"], said
    assert said["sw"][1][0] == "whole numbers"


def test_what_a_front_asks_of_a_device_that_has_just_come(pair):
    both, _, _ = pair
    # Timing itself reads tokens numbered from 1000, which this small model does not have: both refuse alike, having
    # gone the same way up to there, and both put their table back. (With a real model the two were set side by side
    # by hand: the same bytes a layer remembers per token and the same bytes of a hidden state, which is what a front
    # compares before it cuts a model between two devices.)
    timed = asked(both, lambda one: one.time_layers(NAME, LAYERS))
    assert timed["py"][0] == "EngineError" and timed["py"] == timed["sw"], timed
    parts = [[ChunkRef(NAME, Part(0, 0, True, False))], [ChunkRef(NAME, Part(LAYERS, None, False, True))],
             [ChunkRef(NAME, Part(0, 0, True, False)), ChunkRef(NAME, Part(LAYERS, None, False, True))], [ChunkRef(NAME, Part(0, LAYERS, False, False))], [WHOLE]]
    sizes = {name: [one.size_of(refs) for refs in parts] for name, one in both.items()}
    for name, (table, scores, ends, layers, whole) in sizes.items():
        assert 0 < table < ends <= whole and 0 < scores < ends and 0 < layers < whole, (name, sizes)  # each is the device's own count
    assert both["sw"].size_of([]) == 0
    assert [(slot.name, slot.max_concurrency, slot.batch, slot.chunks) for slot in both["sw"].table] == [("main", 2, True, frozenset({WHOLE}))]  # and its table is as it was


def test_they_answer_alike(pair):
    """The same requests to both, one after another: every answer and every refusal is the same."""
    both, _, _ = pair
    prompt = SHORT[:12]
    wrote = list(both["py"].generate("w0", WHOLE, "written", prompt, 9))
    requests = {
        "weights it was not started with": lambda one: one.numerics(ChunkRef("someone/else")),
        "another precision": lambda one: one.numerics(ChunkRef(NAME, quantization="4bit")),
        "a version it does not hold": lambda one: one.numerics(ChunkRef(NAME, version="trained")),
        "rows that repeat": lambda one: one.assign([Slot("a", 1, None, frozenset({WHOLE})), Slot("a", 1, None, frozenset({WHOLE}))]),
        "a row with too little memory": lambda one: one.assign([Slot("a", 1, 1000, frozenset({WHOLE}))]),
        "a chunk that is not loaded": lambda one: one.run("a1", FRONT, "a", tokens=[1, 2, 3]),
        "a part there is no such": lambda one: one.size_of([ChunkRef(NAME, Part(1, None, True, True))]),
        "writing": lambda one: list(one.generate("a2", WHOLE, "a", prompt, 9)),
        "how far it read": lambda one: one.tokens_read(WHOLE, "a"),
        "writing on": lambda one: list(one.generate("a3", WHOLE, "a", [wrote[-1]], 5)),
        "writing up to a token": lambda one: list(one.generate("a4", WHOLE, "b", prompt, 30, stop=[wrote[2]])),
        "writing from an earlier place": lambda one: list(one.generate("a5", WHOLE, "a", [prompt[6], 5, 6, 7], 6, at=6)),
        "writing from a place not read yet": lambda one: list(one.generate("a6", WHOLE, "a", [5], 2, at=300)),
        "writing by chance": lambda one: list(one.generate("a7", WHOLE, "c", prompt, 12, Sampling(1.5, 1))),
        "reading that again by chance": lambda one: one.run("a7b", WHOLE, "c", tokens=[31, 32, 33, 34, 35], rewind=4, last=5, sampling=Sampling(0.6, 2**53 - 1)),
        "writing at the hottest": lambda one: list(one.generate("a7c", WHOLE, "c hot", prompt, 6, Sampling(1e30, 0))),
        "writing at next to nothing": lambda one: list(one.generate("a7d", WHOLE, "c cold", prompt, 6, Sampling(1e-9, 7))),
        "writing with nothing to read": lambda one: list(one.generate("a8", WHOLE, "d", [], 4)),
        "writing no tokens": lambda one: list(one.generate("a9", WHOLE, "e", prompt, 0)),
        "checking guesses": lambda one: one.run("a10", WHOLE, "a", tokens=[11, 12, 13, 14], rewind=3, last=3, with_scores=True),
        "a pass where it stands": lambda one: one.run("a11", WHOLE, "a", tokens=[21], at=one.tokens_read(WHOLE, "a")),
        "a pass out of step": lambda one: one.run("a12", WHOLE, "a", tokens=[21], at=3),
        "more positions than the pass has": lambda one: one.run("a13", WHOLE, "a", tokens=[21], last=4),
        "a token that is not one": lambda one: one.run("a14", WHOLE, "a", tokens=[10**7]),
        "neither tokens nor a stream": lambda one: one.run("a15", WHOLE, "a"),
        "taking back too much": lambda one: one.rewind(WHOLE, "a", 10**6),
        "taking back": lambda one: one.rewind(WHOLE, "a", 2),
        "how far it read then": lambda one: one.tokens_read(WHOLE, "a"),
        "a job never seen": lambda one: one.tokens_read(WHOLE, "nobody"),
        "what it remembers": lambda one: one.export_state(WHOLE, "a"),
        "what it remembers of nobody": lambda one: one.export_state(WHOLE, "nobody"),
        "handing a job to itself": lambda one: one.give_state(WHOLE, "a", (one, WHOLE), as_job="a again"),
        "the job handed over goes on": lambda one: list(one.generate("a16", WHOLE, "a again", [7], 4)),
        "is it idle": lambda one: one.idle("a", None, 1.0),
        "stopping what is not running": lambda one: one.stop("a"),
        "cancelling nothing": lambda one: one.cancel("nothing"),
        "forgetting": lambda one: one.drop("a"),
        "how far it read once forgotten": lambda one: one.tokens_read(WHOLE, "a"),
        "a request nobody knows": lambda one: one._ask("nonsense"),
        "training": lambda one: one._ask("train_step", chunk_id="t", ref=WHOLE, job="t", examples=[]),
        "what was settled": lambda one: [(r.chunk_id, r.job, r.kind, r.outcome, r.tokens, r.read) for r in one.settled_since(0, 5000)["records"] if r.chunk_id.startswith("a")],
        "what it holds": lambda one: (lambda live: (sorted(live), list(live["loaded"]), live["draining"], live["waiting_for_memory"], dict(live["failed_to_load"]),
                                                    live["owner"], live["running"],
                                                    {ref: {job: taken for job, taken in jobs.items() if job != "written"} for ref, jobs in live["job_memory_bytes"].items()}))(one.live()),
    }
    differing, kinds = [], {}
    for what, ask in requests.items():
        got = asked(both, ask)
        kinds[what] = got["sw"][0]
        for name in both:  # a refusal may name the device that refuses
            got[name] = (got[name][0], got[name][1].replace(f" {name} ", " it ") if isinstance(got[name][1], str) else got[name][1])
        if got["py"] != got["sw"]:
            differing.append((what, got))
    assert not differing, differing
    # drawing by chance is answered, at any temperature there is
    assert [kinds[what] for what in ("writing by chance", "reading that again by chance", "writing at the hottest", "writing at next to nothing")] == ["ok"] * 4
    # and they were asked something: the writing was the model's own, the refusals the kinds a caller is told
    assert asked(both, lambda one: list(one.generate("z1", WHOLE, "written again", prompt, 9)))["sw"] == ("ok", wrote)
    by_chance = asked(both, lambda one: list(one.generate("z2", WHOLE, "f", prompt, 9, Sampling(1.5, 1))))["sw"]
    assert by_chance[0] == "ok" and by_chance[1] != wrote  # (drawn, not the best: nine draws at that temperature)
    assert asked(both, lambda one: one.run("z3", WHOLE, "f", tokens=[21], at=3))["sw"][0] == "AgentError"
    assert asked(both, lambda one: one.rewind(WHOLE, "f", 10**6))["sw"][0] == "EngineError"


def test_the_model_cut_between_them(pair):
    """Each way round, and with the Swift device handing on to itself: what the whole model gives."""
    both, point, _ = pair
    text = LONG[:40]
    try:
        alone = shown(both["py"].run("w1", WHOLE, "alone", tokens=text, last=2, with_scores=True))
        more = shown(both["py"].run("w2", WHOLE, "alone", tokens=[5, 9], last=1))
        for first, second in (("py", "sw"), ("sw", "py"), ("sw", "sw")):
            a, b = both[first], both[second]
            if a is b:
                a.assign([*ROWS, Slot("front", 1, None, frozenset({FRONT})), Slot("back", 1, None, frozenset({BACK}))])
            else:
                a.assign([*ROWS, Slot("front", 1, None, frozenset({FRONT}))])
                b.assign([*ROWS, Slot("back", 1, None, frozenset({BACK}))])
            job = f"cut {first} {second}"
            assert shown(a.run("k1", FRONT, job, tokens=text, last=2, with_scores=True, then=[(b, BACK)])) == alone, (first, second)
            assert shown(a.run("k2", FRONT, job, tokens=[5, 9], last=1, then=[(b, BACK)], at=len(text))) == more, (first, second)
            assert a.tokens_read(FRONT, job) == b.tokens_read(BACK, job) == len(text) + 2
        with pytest.raises(Exception) as told:  # noqa: PT011  (the kind is what is looked at)
            both["sw"].run("k3", FRONT, "to nobody", tokens=text, then=[(point.agent("nobody"), BACK)])
        assert type(told.value).__name__ == "TransportError" and "nobody" in str(told.value)
    finally:
        for one in both.values():
            one.assign(ROWS)


def test_a_job_handed_from_one_to_the_other(pair):
    """A job read on one goes on from the other, exactly where it stood."""
    both, _, _ = pair
    prompt = SHORT[:15]
    wrote = list(both["py"].generate("h1", WHOLE, "reference", prompt, 6))
    on = list(both["py"].generate("h2", WHOLE, "reference", [wrote[-1]], 7))
    for giver, taker in (("py", "sw"), ("sw", "py")):
        job = f"from {giver}"
        assert list(both[giver].generate(f"g1 {giver}", WHOLE, job, prompt, 6)) == wrote
        handed = both[giver].give_state(WHOLE, job, (both[taker], WHOLE), as_job=job + " taken")
        assert handed > 0
        assert both[taker].tokens_read(WHOLE, job + " taken") == len(prompt) + 5
        assert list(both[taker].generate(f"g2 {giver}", WHOLE, job + " taken", [wrote[-1]], 7)) == on, (giver, taker)
    state = both["py"].export_state(WHOLE, "reference")
    assert shown(both["sw"].export_state(WHOLE, "from py taken")) == shown(state)  # the memory itself, number for number


def test_it_says_its_table_while_it_computes(pair):
    """A meeting point asks a device whether it is there by asking for its table, and waits two seconds."""
    both, _, _ = pair
    sw = both["sw"]
    done = []
    writing = threading.Thread(target=lambda: done.append(len(list(sw.generate("t1", WHOLE, "long", SHORT[:8], 250)))))
    writing.start()
    try:
        slowest, asked_times = 0.0, 0
        while writing.is_alive() and asked_times < 200:
            began = time.monotonic()
            assert [slot.name for slot in sw.table] == ["main"]
            assert sw.live()["device"] == "sw"
            slowest, asked_times = max(slowest, time.monotonic() - began), asked_times + 1
        assert asked_times > 3 and slowest < 2.0, (asked_times, slowest)
    finally:
        writing.join(timeout=120)
    assert done == [250]


def test_a_caller_that_stops_listening(pair):
    """It stops writing when the connection goes, gives the seat back, and remembers what it wrote."""
    both, _, notes = pair
    for name, one in both.items():
        stream = one.generate(f"c {name}", WHOLE, "cut off", SHORT[:8], 300)
        first = [next(stream) for _ in range(3)]
        stream.close()
        assert one.idle("cut off", None, 20.0), name
        read = one.tokens_read(WHOLE, "cut off")
        assert 8 + 2 <= read < 8 + 300, (name, read)
        assert [r.outcome for r in one.settled_since(0, 5000)["records"] if r.chunk_id == f"c {name}"] == ["cancelled"], name
        assert len(first) == 3
    assert ", then: " in notes.read_text()  # and its own notes say the writing was cut off, not that it ended
