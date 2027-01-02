from fake_engine import Choosing

from fjotur.agent import DeviceAgent
from fjotur.contract import Array, ChunkRef, Part, Slot
from fjotur.coordinate import generate

WHOLE = ChunkRef("m")
FRONT = ChunkRef("m", Part(0, 2, True, False))
BACK = ChunkRef("m", Part(2, None, False, True))
PROMPT = [5, 6, 7]


def device(name, *refs):
    engine = Choosing()
    agent = DeviceAgent(name, engine, 1000)
    agent.assign([Slot("0", 4, None, frozenset(refs))])
    return agent, engine


def mask(*tokens):
    bits = bytearray(Choosing.SCORED // 8)
    for t in tokens:
        bits[t >> 3] |= 1 << (t & 7)
    return Array((len(bits),), "uint8", bytes(bits))


class Steps:
    """A form of three steps: one of {100, 200}, then 300 alone, then one of {400, 500, 600}."""

    SETS = [(100, 200), (300,), (400, 500, 600)]
    narrows = True

    def __init__(self, opens, begins=True, forced_after=None, checks=(), instead_of=None, reserve=0):
        self.opens, self.begins, self.seen, self.began_after = frozenset({opens}), begins, [], []
        self.checks, self.forced_after, self.asked = frozenset(checks), forced_after, []
        self.instead_of, self.reserve, self.pending = instead_of, reserve, forced_after is not None or instead_of is not None

    def forced(self, written, left):
        """The opening, written for the model just after ``forced_after`` (a list: [] for the start), or where
        ``reserve`` or fewer tokens are left (a lead-in token 950 before it)."""
        self.asked.append(list(written))
        if not self.pending:
            return None
        if self.forced_after is not None and list(written) == self.forced_after:
            return [next(iter(self.opens))]
        if written and left <= self.reserve:
            return [950, next(iter(self.opens))]
        return None

    def instead(self, written, token):
        """In place of ``instead_of`` (a token the model chose): a lead-in token 950, then the opening."""
        return [950, next(iter(self.opens))] if token == self.instead_of else None

    def begin(self, written):
        self.began_after.append(list(written))
        if self.begins:
            self.pending = False
        return 0 if self.begins else None

    def allowed(self, state):
        return mask(*self.SETS[state])

    def only(self, state):
        return self.SETS[state][0] if len(self.SETS[state]) == 1 else None

    def after(self, state, token):
        assert token in self.SETS[state]
        return state + 1

    def complete(self, state):
        return state == len(self.SETS)

    def chosen(self, unmasked):
        self.seen.append(unmasked)


def test_a_form_is_kept_from_the_token_that_opens_it_and_the_model_writes_by_itself_after():
    z, engine = device("z", WHOLE)
    free = list(generate([(z, WHOLE)], "free", PROMPT, 12))
    opens = free[2]
    form = Steps(opens)
    got = list(generate([(z, WHOLE)], "kept", PROMPT, 12, within=form))
    assert got[:3] == free[:3] and form.began_after == [free[:3]]
    assert got[3] in (100, 200) and got[4] == 300 and got[5] in (400, 500, 600) and len(got) == 12
    assert len(form.seen) == 2 and all(u is not None and u[1] >= u[2] for u in form.seen)  # 300 was not chosen: no pass
    # over two devices the same: the last one chooses under the set, the first only reads
    y, _ = device("y", FRONT)
    x, _ = device("x", BACK)
    assert list(generate([(y, FRONT), (x, BACK)], "kept over two", PROMPT, 12, within=Steps(opens))) == got


def test_a_form_not_begun_there_changes_nothing_and_one_cut_by_the_limit_is_left_as_it_is():
    z, _ = device("z", WHOLE)
    free = list(generate([(z, WHOLE)], "free", PROMPT, 12))
    assert list(generate([(z, WHOLE)], "not begun", PROMPT, 12, within=Steps(free[2], begins=False))) == free
    cut = list(generate([(z, WHOLE)], "cut", PROMPT, 5, within=Steps(free[2])))
    assert len(cut) == 5 and cut[:3] == free[:3] and cut[3] in (100, 200) and cut[4] == 300
    ends = list(generate([(z, WHOLE)], "ends", PROMPT, 12, stop={free[1]}, within=Steps(free[2])))
    assert ends == free[:2]


def test_over_the_wire_the_same_is_written_whole_on_one_device_or_over_two():
    import ssl
    from types import SimpleNamespace

    import pytest

    from fjotur.transport import AgentServer, RemoteAgent

    if not hasattr(ssl.SSLContext, "set_psk_server_callback"):
        pytest.skip("this Python cannot do pre-shared-key TLS")
    secret, servers, remotes = b"only this test knows it", [], []

    def remote(name, ref, peers=()):
        agent = DeviceAgent(name, Choosing(), 1000)
        agent.assign([Slot("0", 4, None, frozenset({ref}))])
        known = {}
        for peer in peers:  # the device ahead hands its hidden state on to these
            known[peer.name] = RemoteAgent(peer.name, *peer.address, secret, caller=name)
            remotes.append(known[peer.name])
        server = AgentServer(agent, secret, allowed_weights={"m"}, peers=known)
        servers.append(server)
        handle = RemoteAgent(name, *server.address, secret, caller="coordinator")
        handle.ops = frozenset(AgentServer._ops(SimpleNamespace(_agent=agent)))  # as the meeting point records them
        handle.address = server.address
        remotes.append(handle)
        return handle

    try:
        z, _ = device("z", WHOLE)
        free = list(generate([(z, WHOLE)], "free", PROMPT, 12))
        here = list(generate([(z, WHOLE)], "here", PROMPT, 12, within=Steps(free[2])))
        whole = remote("w", WHOLE)
        assert list(generate([(whole, WHOLE)], "whole", PROMPT, 12, within=Steps(free[2]))) == here
        x = remote("x", BACK)
        line = [(remote("y", FRONT, peers=[x]), FRONT), (x, BACK)]
        assert list(generate(line, "over two", PROMPT, 12, within=Steps(free[2]))) == here
    finally:
        for handle in remotes:
            handle.close()
        for server in servers:
            server.close()


def test_a_form_the_model_must_begin_is_opened_for_it_at_the_start_and_the_prompt_is_read_first():
    z, engine = device("z", WHOLE)
    free = list(generate([(z, WHOLE)], "free", PROMPT, 12))
    opening = 900
    form = Steps(opening, forced_after=[])
    got = list(generate([(z, WHOLE)], "forced", PROMPT, 12, within=form))
    assert got[0] == opening and form.began_after == [[opening]]
    assert got[1] in (100, 200) and got[2] == 300 and got[3] in (400, 500, 600) and len(got) == 12
    assert engine.history[(WHOLE, "forced")][:len(PROMPT) + 1] == [*PROMPT, opening]  # the prompt, then the opening
    y, _ = device("y", FRONT)
    x, _ = device("x", BACK)
    assert list(generate([(y, FRONT), (x, BACK)], "forced over two", PROMPT, 12, within=Steps(opening, forced_after=[]))) == got


def test_after_a_check_token_the_form_is_opened_for_the_model_or_the_model_goes_on():
    z, engine = device("z", WHOLE)
    free = list(generate([(z, WHOLE)], "free", PROMPT, 12))
    opening = 900
    form = Steps(opening, forced_after=free[:2], checks=[free[1]])
    got = list(generate([(z, WHOLE)], "after", PROMPT, 12, within=form))
    assert got[:2] == free[:2] and got[2] == opening and form.began_after == [[*free[:2], opening]]
    assert got[3] in (100, 200) and got[4] == 300 and got[5] in (400, 500, 600) and len(got) == 12
    assert engine.history[(WHOLE, "after")][len(PROMPT):len(PROMPT) + 3] == [*free[:2], opening]
    not_here = Steps(opening, forced_after=["never"], checks=[free[1]])
    assert list(generate([(z, WHOLE)], "goes on", PROMPT, 12, within=not_here)) == free
    assert [*free[:2]] in not_here.asked


def test_in_place_of_an_end_the_model_chose_the_form_is_opened_for_it_and_the_end_is_never_read():
    z, engine = device("z", WHOLE)
    free = list(generate([(z, WHOLE)], "free", PROMPT, 12))
    opening = 900
    form = Steps(opening, instead_of=free[2])
    got = list(generate([(z, WHOLE)], "instead", PROMPT, 12, stop={free[2]}, within=form))
    assert got[:2] == free[:2] and got[2:4] == [950, opening] and form.began_after == [[*free[:2], 950, opening]]
    assert got[4] in (100, 200) and got[5] == 300 and got[6] in (400, 500, 600)
    assert engine.history[(WHOLE, "instead")][len(PROMPT):len(PROMPT) + 4] == [*free[:2], 950, opening]
    assert list(generate([(z, WHOLE)], "kept end", PROMPT, 12, stop={free[2]}, within=Steps(opening))) == free[:3]


def test_where_few_tokens_are_left_the_form_is_opened_so_that_it_has_room():
    z, engine = device("z", WHOLE)
    free = list(generate([(z, WHOLE)], "free", PROMPT, 12))
    opening = 900
    form = Steps(opening, forced_after=["never"], reserve=8)
    got = list(generate([(z, WHOLE)], "room", PROMPT, 12, within=form))
    # Twelve to write and eight kept: after the fourth token, the form is opened for the model.
    assert got[:4] == free[:4] and got[4:6] == [950, opening] and got[6] in (100, 200) and got[7] == 300
    assert engine.history[(WHOLE, "room")][len(PROMPT):len(PROMPT) + 6] == [*free[:4], 950, opening]


def test_over_the_wire_a_device_that_writes_by_itself_is_cut_only_where_it_was_told_and_writes_the_same():
    """A device holding the whole model writes ahead by itself (``generate`` on the device): the form's checks and
    the room kept for it are where its writing is told to stop, so over the wire the same tokens come as in process."""
    from test_transport import Network

    z, _ = device("z", WHOLE)
    free = list(generate([(z, WHOLE)], "free", PROMPT, 12))
    opening = 900
    cases = [dict(instead_of=free[2]), dict(forced_after=["never"], reserve=8),
             dict(forced_after=free[:2], checks=[free[1]])]
    net = Network()
    try:
        engine = Choosing()
        remote = net.device("w", WHOLE, engine=engine)
        from types import SimpleNamespace

        from fjotur.transport import AgentServer
        remote.ops = frozenset(AgentServer._ops(SimpleNamespace(_agent=net.agents["w"])))  # as the meeting point records them
        for n, case in enumerate(cases):
            stop = {free[2]} if "instead_of" in case else set()
            here, _ = device(f"here{n}", WHOLE)
            local = list(generate([(here, WHOLE)], f"local-{n}", PROMPT, 12, stop=stop, within=Steps(opening, **case)))
            far = list(generate([(remote, WHOLE)], f"far-{n}", PROMPT, 12, stop=stop, within=Steps(opening, **case)))
            assert far == local and opening in far, (case, far, local)
            read = engine.history[(WHOLE, f"far-{n}")][len(PROMPT):]
            assert len(read) <= len(far) and read == far[:len(read)]  # what it read is what was given: none written ahead
    finally:
        net.close()
