"""What a connection can do to a device or the meeting point before it is trusted, and right after.

Trust here is the pre-shared-key handshake: until it completes nothing of the protocol is read. So what comes before
it is bytes the encryption layer reads, and what comes right after is the first message (a meeting point's hello, a
device's first request), sent by someone who holds a key but may hold only a weak one (an invite) or misbehave.

Each case is one that has broken other programs of this kind: a length too large or negative, lengths that overflow
when multiplied, a message other than a hello first, a handshake that never ends, a large error, a message cut off
half way. Everything listens on loopback and is closed when the test ends.
"""

import json
import socket
import ssl
import struct
import threading
import time

import pytest
from fake_engine import FakeEngine

from fjotur import members, wire
from fjotur.agent import DeviceAgent
from fjotur.contract import ChunkRef, Slot
from fjotur.link import _context, _Link
from fjotur.members import Members
from fjotur.transport import AgentServer, MeetingPoint, RemoteAgent

if not hasattr(ssl.SSLContext, "set_psk_server_callback"):
    pytest.skip("this Python cannot do pre-shared-key TLS", allow_module_level=True)

SECRET = b"a secret only these tests know"
HEAD = struct.Struct(">IQ")


def frame(description: bytes, payload: bytes = b"", *, described: int | None = None, carried: int | None = None) -> bytes:
    """A frame as it goes over the wire, with the lengths in its head said as given (true or not)."""
    return HEAD.pack(len(description) if described is None else described,
                     len(payload) if carried is None else carried) + description + payload


class Reader:
    """``read_exactly`` over bytes held here, which notes every count asked of it."""

    def __init__(self, data: bytes):
        self.data, self.asked = data, []

    def __call__(self, n: int) -> bytes:
        self.asked.append(n)
        if n > len(self.data):
            raise wire.WireError("cut short")
        taken, self.data = self.data[:n], self.data[n:]
        return taken


# -- the frame: sizes are checked before anything is read or set aside


def test_a_description_said_to_be_as_long_as_the_head_allows_is_refused_before_it_is_read():
    reader = Reader(frame(b"{}", described=2**32 - 1))
    with pytest.raises(wire.WireError, match="description"):
        wire.read_frame(reader, 2**20)
    assert reader.asked == [HEAD.size]  # only the head was read


def test_a_payload_said_to_be_as_long_as_the_head_allows_is_refused_before_it_is_read():
    # 2^64 - 1 is what a length of -1 looks like to a reader of unsigned numbers.
    reader = Reader(frame(b"{}", carried=2**64 - 1))
    with pytest.raises(wire.WireError, match="over the limit"):
        wire.read_frame(reader, 8 * 2**30)
    assert reader.asked == [HEAD.size]


@pytest.mark.parametrize("carried", [2**62, 2**20 + 1])
def test_a_payload_over_the_cap_is_refused_however_far_over(carried):
    reader = Reader(frame(b"{}", carried=carried))
    with pytest.raises(wire.WireError):
        wire.read_frame(reader, 2**20)
    assert reader.asked == [HEAD.size]


def array(shape, n, at=0, dtype="float32"):
    return json.dumps({"$": "array", "shape": shape, "dtype": dtype, "at": at, "n": n}).encode()


@pytest.mark.parametrize("description", [
    array([2**62, 2**62], 0),  # a product no machine word holds: Python's numbers do not wrap, and it matches nothing
    array([2**62, 4], 0),  # wraps to 0 in 64 bits, which a reader in C would take for an empty array
    array([2**31, 2**31, 4], 2**64),  # wraps to 0 again, with a byte count that would itself wrap
    array([-1, 4], 16),  # a negative side
    array([4], -16),  # a negative byte count
    array([4], 16, at=-16),  # a negative start
    array([4.0], 16),  # a side that is not a whole number
    array([True, 4], 16),  # nor is true, though Python counts it as 1
    array([4], 16, at=2**63),  # a start far past the end of the message
    array([4], 16, dtype="object"),  # a number type not on the list
    json.dumps({"$": "bytes", "at": 0, "n": 2**62}).encode(),
    json.dumps({"$": "bytes", "at": -1, "n": 1}).encode(),
])
def test_array_sizes_that_overflow_or_lie_are_refused_without_setting_memory_aside(description):
    with pytest.raises(wire.WireError):
        wire.read_frame(Reader(frame(description, b"\0" * 16)), 2**20)


@pytest.mark.parametrize("description", [
    b"[" * 200_000 + b"]" * 200_000,  # nested deeper than a reader's stack
    b'{"n": ' + b"9" * 100_000 + b"}",  # a number too long to read in reasonable time
    b'{"n": NaN}',
    b'{"n": Infinity}',
    b"\xff\xfe not text",
    b'{"$": "nothing we know"}',
    b'{"$": "ref", "weights": "m"}',  # shaped like a value with fields missing
])
def test_a_description_that_is_not_one_of_our_values_is_refused(description):
    with pytest.raises(wire.WireError):
        wire.read_frame(Reader(frame(description)), 2**20)


@pytest.mark.parametrize("cut", [0, 5, HEAD.size, HEAD.size + 3])
def test_a_frame_cut_off_part_way_is_refused(cut):
    whole = wire.encode({"hello": "x", "id": "p1"})
    with pytest.raises(wire.WireError):
        wire.decode(whole[:cut])


# -- before the handshake


def device(**options):
    agent = DeviceAgent("x", FakeEngine(), 1000)
    agent.assign([Slot("0", 4, None, frozenset({ChunkRef("m")}))])
    return AgentServer(agent, SECRET, allowed_weights={"m"}, **options)


@pytest.fixture(params=["device", "meeting point"])
def listener(request):
    """Something that takes connections: a device that listens, or a meeting point. Its address, and a check that it
    still answers someone who holds the key."""
    if request.param == "device":
        server = device(timeout=1.0)  # its handshake is bounded by timeout: CPython waits for the whole of it at most that long

        def still_answers():
            remote = RemoteAgent("x", *server.address, SECRET, timeout=5.0)
            try:
                return remote.table is not None and list(remote.table) == [Slot("0", 4, None, frozenset({ChunkRef("m")}))]
            finally:
                remote.close()
    else:
        server = MeetingPoint(SECRET, timeout=1.0, greeting_within=1.0, coordinators={"c:front": b"front-secret"})

        def still_answers():
            return ask(server, {"ask": "who"}, identity="c:front", secret=b"front-secret").get("who") is not None
    yield server, still_answers
    server.close()


def ask(point, message, *, identity="caller", secret=SECRET, max_message=2**20):
    raw = socket.create_connection(point.address, timeout=5)
    link = _Link(_context(secret, server=False, identity=identity).wrap_socket(raw), max_message)
    try:
        link.send(message)
        return link.receive()
    finally:
        link.close()


def closed_within(sock: socket.socket, seconds: float) -> float | None:
    """How long until the other end closed this connection, reading and dropping whatever comes; None if it had not
    within ``seconds``."""
    start = time.monotonic()
    sock.settimeout(0.1)
    while time.monotonic() - start < seconds:
        try:
            if not sock.recv(65536):
                return time.monotonic() - start
        except TimeoutError:
            continue
        except OSError:
            return time.monotonic() - start
    return None


def test_bytes_that_are_not_our_handshake_are_answered_with_nothing_and_the_connection_closed(listener):
    server, still_answers = listener
    raw = socket.create_connection(server.address, timeout=5)
    raw.sendall(b"GET / HTTP/1.1\r\nHost: x\r\n\r\n")
    raw.settimeout(5)
    answered = b""
    try:
        while chunk := raw.recv(65536):
            answered += chunk
    except OSError:
        pass
    raw.close()
    assert b"HTTP" not in answered and len(answered) < 64  # at most the encryption layer's own short alert
    assert still_answers()


def test_a_wrong_key_gets_no_further_than_the_handshake(listener):
    server, still_answers = listener
    raw = socket.create_connection(server.address, timeout=5)
    with pytest.raises((ssl.SSLError, OSError)):
        _context(b"not the secret", server=False, identity="caller").wrap_socket(raw)
    raw.close()
    assert still_answers()


def test_a_connection_that_says_nothing_is_closed(listener):
    server, still_answers = listener
    raw = socket.create_connection(server.address, timeout=5)
    assert closed_within(raw, 5.0) is not None
    raw.close()
    assert still_answers()


def client_hello() -> bytes:
    """The first bytes a client of ours sends: its part of the handshake."""
    incoming, outgoing = ssl.MemoryBIO(), ssl.MemoryBIO()
    tls = _context(SECRET, server=False, identity="caller").wrap_bio(incoming, outgoing)
    with pytest.raises(ssl.SSLWantReadError):
        tls.do_handshake()
    return outgoing.read()


def test_a_handshake_sent_a_byte_at_a_time_is_cut_off_after_a_while_in_all(listener):
    # Each byte comes well within the wait for the next one, so only a limit on the whole handshake ends it. Without
    # one, a few such connections from anywhere that can reach the port hold a thread each for as long as they like.
    server, still_answers = listener
    raw = socket.create_connection(server.address, timeout=5)
    hello = client_hello()
    ended = threading.Event()

    def drip():
        try:
            for byte in hello:
                if ended.is_set():
                    return
                raw.sendall(bytes([byte]))
                time.sleep(0.3)  # under the 1 s the server waits for each read
        except OSError:
            pass

    threading.Thread(target=drip, daemon=True).start()
    took = closed_within(raw, 6.0)
    ended.set()
    raw.close()
    assert took is not None and took < 4.0, f"a handshake dripped in was still open after {took or 6.0:.1f} s"
    assert still_answers()


def test_a_handshake_held_open_from_many_connections_at_once_does_not_keep_the_key_holders_out(listener):
    """As many as one address may hold, less one: the key holder (here from the same address, as a test can only
    be) still gets through. From another address it would whatever this one held."""
    from fjotur.transport import UNVERIFIED_PER_ADDRESS

    server, still_answers = listener
    held = [socket.create_connection(server.address, timeout=5) for _ in range(UNVERIFIED_PER_ADDRESS - 1)]
    try:
        for raw in held:
            raw.sendall(client_hello()[:20])  # a part of a handshake, and then nothing
        assert still_answers()
    finally:
        for raw in held:
            raw.close()


# -- the meeting point's first message


@pytest.fixture
def point():
    meeting = MeetingPoint(SECRET, timeout=5.0, greeting_within=1.0)
    yield meeting
    meeting.close()


def trusted(point, identity="caller", secret=SECRET) -> _Link:
    raw = socket.create_connection(point.address, timeout=5)
    return _Link(_context(secret, server=False, identity=identity).wrap_socket(raw), 2**20)


@pytest.mark.parametrize("first", [
    {"op": "run", "args": {}},  # a request, as if this were a device
    {"ask": "who"},  # a coordinator's question from someone who is not one
    ["hello", "x"],
    "hello",
    {"hello": 7, "id": "p1"},
    {"hello": "", "id": "p1"},
    {"hello": "../../x", "id": "p1"},
    {"hello": "x" * 100, "id": "p1"},
    {"to": None},
])
def test_a_first_message_that_is_not_a_hello_is_not_acted_on(point, first):
    link = trusted(point)
    link.send(first)
    link.sock.settimeout(5)
    try:
        answer = link.receive()
    except Exception:  # noqa: BLE001 - closed without a word
        answer = None
    link.close()
    assert answer is None or set(answer) == {"refused"}
    assert point.waiting() == {} and point.put_through == 0


def test_a_hello_said_to_carry_a_large_payload_is_refused_before_it_is_read(point):
    # A hello carries no arrays. Whoever has a key, even only an invite's, should not make the meeting point wait
    # for and hold gigabytes.
    link = trusted(point)
    link.sock.sendall(frame(json.dumps({"hello": "x", "id": "p1"}).encode(), carried=2**30))
    took = closed_within(link.sock, 4.0)
    link.close()
    assert took is not None and took < 0.9, "the meeting point waited for a gigabyte hello"
    assert point.waiting() == {}


def test_a_hello_cut_off_half_way_leaves_nothing_behind(point):
    link = trusted(point)
    whole = wire.encode({"hello": "x", "id": "p1"})
    link.sock.sendall(whole[: len(whole) // 2])
    link.close()
    deadline = time.monotonic() + 3
    while not point.turned_away and time.monotonic() < deadline:
        time.sleep(0.05)
    assert point.turned_away and point.waiting() == {}


def test_a_hello_sent_a_byte_at_a_time_is_cut_off_after_a_while_in_all(point):
    link = trusted(point)
    whole = wire.encode({"hello": "x", "id": "p1"})
    ended = threading.Event()

    def drip():
        try:
            for byte in whole:
                if ended.is_set():
                    return
                link.sock.sendall(bytes([byte]))
                time.sleep(0.3)
        except OSError:
            pass

    threading.Thread(target=drip, daemon=True).start()
    took = closed_within(link.sock, 6.0)
    ended.set()
    link.close()
    assert took is not None and took < 4.0
    assert point.waiting() == {}


def test_reasons_for_turning_away_stay_few_and_short_whatever_is_said(point):
    # What a refused hello said goes into the reasons the meeting point keeps and prints; a key holder who says a
    # different long thing each time should not grow them without end.
    for n in range(150):
        link = trusted(point)
        link.send({"hello": f"x{n}", "id": "p1", "wire": 10**50 + n, "wire_oldest": 10**50 + n})
        link.sock.settimeout(5)
        try:
            link.receive()
        except Exception:  # noqa: BLE001
            pass
        link.close()
    assert len(point.turned_away) <= 101
    assert all(len(why) <= 200 for why in point.turned_away)


def test_an_invite_holder_cannot_send_more_than_a_hello(tmp_path):
    folder = tmp_path / "pool"
    members.create(folder)
    point = MeetingPoint(None, members=Members(folder), timeout=5.0, greeting_within=1.0)
    try:
        invite = members.decode_invite(members.invite(folder, "mbp", f"127.0.0.1:{point.address[1]}"))
        link = trusted(point, identity=f"j:{invite['c']}", secret=invite["k"].encode())
        link.sock.sendall(frame(json.dumps({"join": True}).encode(), carried=2**30))
        took = closed_within(link.sock, 4.0)
        link.close()
        assert took is not None and took < 0.9
        # and the invite is still there to be used: nothing was handed out
        credential, _ = members.take_invite(members.encode_invite({**invite, "a": f"127.0.0.1:{point.address[1]}"}))
        assert credential.machine == "mbp"
    finally:
        point.close()


# -- a device's answers


def test_an_error_a_device_sends_back_is_kept_short_whatever_the_request_said():
    server = device()
    try:
        answer = ask(server, {"op": "x" * 2**20, "args": {}}, max_message=2**20)
        assert answer.get("error") == "NotImplementedError"
        assert len(wire.encode(answer)) <= 64 * 2**10
    finally:
        server.close()


def test_a_request_cut_off_half_way_leaves_the_device_answering_others():
    server = device(timeout=1.0)
    try:
        raw = socket.create_connection(server.address, timeout=5)
        link = _Link(_context(SECRET, server=False, identity="caller").wrap_socket(raw), 2**20)
        whole = wire.encode({"op": "table", "args": {}})
        link.sock.sendall(whole[: len(whole) - 3])
        link.close()
        remote = RemoteAgent("x", *server.address, SECRET, timeout=5.0)
        assert list(remote.table)
        remote.close()
    finally:
        server.close()


def test_a_real_device_hello_with_many_peers_named_is_far_under_the_greeting_limit():
    # The largest hello a device sends names every device it hands work to directly; with fifty of the longest names
    # allowed it still comes in, and is a small part of the limit.
    from fjotur.transport import GREETING_PAYLOAD

    point = MeetingPoint(SECRET, timeout=5.0, greeting_within=5.0)
    names = [f"{n:02d}" + "p" * 62 for n in range(50)]
    peers = {name: RemoteAgent(name, "127.0.0.1", 9, SECRET) for name in names}
    agent = DeviceAgent("x" * 64, FakeEngine(), 1000)
    server = AgentServer(agent, SECRET, allowed_weights={"m"}, join=point.address, peers=peers, machine="m" * 64,
                         build="b" * 64, spare=1)
    try:
        assert point.came("x" * 64, 5.0)
        assert point.direct_of("x" * 64) == frozenset(names)
        hello = {"hello": agent.name, "id": server.instance, **wire.hello_versions(), "ops": server._ops(),
                 "build": server.build, "machine": server.machine, "direct": sorted(names)}
        assert len(wire.encode(hello)) < GREETING_PAYLOAD / 10  # what transport sends, written out
    finally:
        server.close()
        point.close()


def open_files() -> int:
    import os

    return len(os.listdir("/dev/fd"))


@pytest.mark.skipif(not __import__("os").path.isdir("/dev/fd"), reason="counts open files through /dev/fd")
def test_a_failed_handshake_leaves_no_connection_open_at_the_meeting_point(point):
    before = open_files()
    for n in range(20):
        raw = socket.create_connection(point.address, timeout=5)
        if n % 2:
            raw.sendall(b"not a handshake\r\n\r\n")
            closed_within(raw, 3.0)
        else:
            try:
                _context(b"not the secret", server=False, identity="caller").wrap_socket(raw)
            except (ssl.SSLError, OSError):
                pass
        raw.close()
    deadline = time.monotonic() + 3
    while open_files() > before + 2 and time.monotonic() < deadline:
        time.sleep(0.05)
    assert open_files() <= before + 2
    assert sum(point.turned_away.values()) >= 20


def test_connections_waiting_to_be_verified_are_bounded_by_address_and_let_go_once_through():
    from fjotur.transport import _Unverified

    waiting = _Unverified(per_address=2, in_all=3)
    assert waiting.enter("a") and waiting.enter("a") and not waiting.enter("a")  # a third from one address: no
    assert waiting.enter("b") and not waiting.enter("c")  # three in all: no more from anyone
    leave = waiting.leaving("a")
    leave()
    leave()  # once, however often it is called
    assert waiting.enter("c") and not waiting.enter("a")


def test_an_address_that_only_opens_connections_is_held_to_a_few_and_others_are_answered_after(listener):
    from fjotur.transport import UNVERIFIED_PER_ADDRESS

    server, still_answers = listener
    silent = [socket.create_connection(server.address, timeout=5) for _ in range(UNVERIFIED_PER_ADDRESS)]
    time.sleep(0.2)  # taken, each waiting for its handshake
    one_more = socket.create_connection(server.address, timeout=5)
    one_more.settimeout(2)
    assert one_more.recv(1) == b""  # closed at once: no thread is kept for it
    one_more.close()
    for sock in silent:
        sock.close()
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:  # their places go as their handshakes fail
        try:
            if still_answers():
                break
        except Exception:  # noqa: BLE001 - still full a moment longer
            time.sleep(0.1)
    assert still_answers()
    if isinstance(server, MeetingPoint):
        assert server.turned_away.get("too many waiting from 127.0.0.1") == 1


def test_connections_past_their_hello_hold_no_place_among_the_unverified():
    # A machine's units each keep connections waiting at the meeting point, and a host with several units keeps many
    # from one address. Once past their hello they are verified: they must not count against those still waiting to
    # be, or a busy machine would shut out the next one to come from it.
    from fjotur.transport import UNVERIFIED_PER_ADDRESS

    point = MeetingPoint(SECRET, timeout=5.0, greeting_within=5.0, coordinators={"c:front": b"front-secret"})
    many = UNVERIFIED_PER_ADDRESS + 8
    server = AgentServer(DeviceAgent("busy", FakeEngine(), 1000), SECRET, allowed_weights={"m"}, join=point.address,
                         spare=many)
    try:
        deadline = time.monotonic() + 15
        while point.waiting().get("busy", 0) < many and time.monotonic() < deadline:
            time.sleep(0.05)
        assert point.waiting().get("busy", 0) >= many  # all from 127.0.0.1, all still open
        assert ask(point, {"ask": "who"}, identity="c:front", secret=b"front-secret").get("who")
        assert not any(why.startswith("too many waiting") for why in point.turned_away)
    finally:
        server.close()
        point.close()


def test_connections_past_their_handshake_hold_no_place_at_a_device():
    from fjotur.transport import UNVERIFIED_PER_ADDRESS

    server = device()
    remotes = [RemoteAgent("x", *server.address, SECRET, timeout=5.0) for _ in range(UNVERIFIED_PER_ADDRESS + 8)]
    try:
        for remote in remotes:  # each keeps its connection open and idle once answered
            assert list(remote.table)
        late = RemoteAgent("x", *server.address, SECRET, timeout=5.0)
        assert list(late.table)
        late.close()
    finally:
        for remote in remotes:
            remote.close()
        server.close()


def test_every_shared_key_context_speaks_tls_1_2_and_nothing_older():
    """The floor is written down, not left to what this Python and OpenSSL happen to default to."""
    from fjotur.link import server_context_for

    class NoOne:
        def secret_for(self, identity):
            return None

    contexts = [_context(SECRET, server=True), _context(SECRET, server=False), server_context_for(NoOne(), {})]
    for context in contexts:
        assert (context.minimum_version, context.maximum_version) == (ssl.TLSVersion.TLSv1_2, ssl.TLSVersion.TLSv1_2)
