"""The frames written out in docs/wire.md are the frames this code sends and reads."""

import json
import re
import struct
from pathlib import Path

from fjotur import wire
from fjotur.contract import Array, ChunkRef, Output, Sampling, Slot

DOC = Path(__file__).parent.parent / "docs" / "wire.md"
BLOCK = re.compile(r"<!-- frame: (\w+) -->\n```json\n(.*?)\n```\n```hex\n(.*?)```", re.S)


def frames() -> dict[str, tuple[str, bytes]]:
    return {name: (text, bytes.fromhex("".join(hexed.split()))) for name, text, hexed in BLOCK.findall(DOC.read_text(encoding="utf-8"))}


def test_every_frame_in_the_document_is_one_this_code_reads_and_writes_back_the_same():
    found = frames()
    assert len(found) >= 8
    for name, (text, frame) in found.items():
        described, carried = struct.unpack(">IQ", frame[:12])
        assert len(frame) == 12 + described + carried, name
        assert frame[12:12 + described].decode() == text, name  # the description shown is the one in the frame
        json.loads(text)
        assert wire.encode(wire.decode(frame)) == frame, name


def test_the_frames_mean_what_the_document_says_they_mean():
    found = {name: wire.decode(frame) for name, (_, frame) in frames().items()}
    assert found["hello"] == {"hello": "phone", "id": "0123456789abcdef", "wire": wire.VERSION}
    assert found["probe"] == {"op": "table", "args": {}}
    assert found["token"] == {"token": 40} and found["end"] == {"end": True}
    asked = found["generate"]["args"]
    assert asked["ref"] == ChunkRef("mlx-community/Qwen2.5-0.5B-Instruct-4bit") and asked["sampling"] == Sampling()
    assert asked["tokens"] == [151644, 872, 198] and asked["stop"] == [151645] and asked["at"] is None
    hidden = found["hidden"]["ok"]
    assert isinstance(hidden, Output) and hidden.read == 3 and hidden.tokens == ()
    # 1.0, 2.0, -1.0, 0.5 as half-precision numbers, least significant byte first
    assert hidden.hidden == Array((1, 1, 4), "float16", bytes.fromhex("003c" "0040" "00bc" "0038"))
    assert found["assign"]["args"]["slots"] == [Slot("small (guesses)", 1, None, frozenset({ChunkRef("small")}))]


def test_the_limits_and_number_types_the_document_gives_are_the_ones_enforced():
    text = DOC.read_text(encoding="utf-8")
    assert "4 MiB" in text and wire.MAX_DESCRIPTION == 4 * 2**20
    for dtype, size in wire.ITEM_BYTES.items():
        assert re.search(rf"\| `{dtype}` \| {size} \|", text), dtype
    listed = set(re.findall(r"^\| `((?:b?float|u?int|bool)\w*)` \| \d \|", text, re.M))
    assert listed == set(wire.ITEM_BYTES)  # and none the code would refuse
    kinds = set(re.findall(r'"\$": "(\w+)"', Path(wire.__file__).read_text(encoding="utf-8")))
    table = set(re.findall(r"^\| `(\w+)` \| ", text, re.M))
    assert kinds <= table, kinds - table  # every kind of value the code sends has a row in the document


def test_the_small_things_the_document_says_of_a_device_are_so():
    import pytest

    from fake_engine import FakeEngine
    from fjotur.agent import AgentError, DeviceAgent

    agent = DeviceAgent("x", FakeEngine(), 1000)
    assert tuple(agent.table) == ()  # asked for its table before it was ever given one
    ref = ChunkRef("m")
    row = Slot("s", 1, None, frozenset({ref}))
    agent.assign([row])
    # a job it has never heard of
    assert agent.tokens_read(ref, "nobody") == 0
    assert agent.idle("nobody", ref, 0.0) is True and agent.idle("nobody", None, 0.0) is True
    assert agent.stop("nobody", ref) is None and agent.drop("nobody", ref) is None and agent.drop("nobody") is None
    assert agent.cancel("no such work") is None
    assert agent.size_of([]) == 0
    # a table that is refused leaves the one that stands
    with pytest.raises(AgentError, match="slot names repeat"):
        agent.assign([row, row])
    assert tuple(agent.table) == (row,)
    # the last token written has not been read: 3 read and 4 written is 6
    written = list(agent.generate("w", ref, "j", [1, 2, 3], 4))
    assert len(written) == 4 and agent.tokens_read(ref, "j") == 6
    record = agent.settled[-1]
    assert (record.tokens, record.read, record.outcome, record.seq) == (4, 3, "done", 0)
