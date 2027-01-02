import json
import socket
import time

import pytest

from fjotur import members
from fjotur.link import _context, _Link
from fjotur.members import Credential, Members
from fjotur.transport import MeetingPoint

SHARED = b"the-old-shared-secret"


@pytest.fixture
def pool(tmp_path):
    folder = tmp_path / "pool"
    members.create(folder)
    point = MeetingPoint(None, members=Members(folder, shared=SHARED))
    yield folder, point
    point.close()


def address(point):
    return f"127.0.0.1:{point.address[1]}"


def hello(point, identity, secret, name, machine=None):
    """Say a name as a device would; the answer, or None when it was kept (no refusal comes)."""
    raw = socket.create_connection(point.address, timeout=5)
    link = _Link(_context(secret, server=False, identity=identity).wrap_socket(raw), 2**20)
    link.send({"hello": name, "id": "p1", **({"machine": machine} if machine else {})})
    link.sock.settimeout(0.5)
    try:
        return link.receive()
    except Exception:  # noqa: BLE001 - nothing said back: it was taken and waits
        return None


def wait_here(point, name, present=True):
    end = time.monotonic() + 5
    while time.monotonic() < end:
        if point.came(name, 0) == present:
            return True
        time.sleep(0.05)
    return False


def test_an_invite_is_traded_once_for_the_machines_own_credential(pool):
    folder, point = pool
    text = members.invite(folder, "mbp", address(point))
    credential, at = members.take_invite(text)
    assert credential.machine == "mbp" and at == address(point)
    assert json.loads((folder / "members.json").read_text())["members"][credential.id]["machine"] == "mbp"
    assert (folder / "members.json").stat().st_mode & 0o777 == 0o600
    with pytest.raises(ValueError, match="did not take"):
        members.take_invite(text)  # used up
    old = members.invite(folder, "pc", address(point), hours=-1)
    with pytest.raises(ValueError, match="did not take"):
        members.take_invite(old)  # ended


def test_an_invite_lives_an_hour_unless_said(tmp_path):
    folder = tmp_path / "pool"
    members.create(folder)
    members.invite(folder, "mbp", "127.0.0.1:1", clock=lambda: 1000.0)
    members.invite(folder, "pc", "127.0.0.1:1", hours=3, clock=lambda: 1000.0)
    ends = {f["machine"]: f["ends"] for f in (json.loads(p.read_text()) for p in (folder / "invites").glob("*.json"))}
    assert ends == {"mbp": 1000.0 + 3600, "pc": 1000.0 + 3 * 3600}


def test_a_credential_says_only_its_own_machines_units(pool):
    folder, point = pool
    credential, _ = members.take_invite(members.invite(folder, "mbp", address(point)))
    assert hello(point, credential.identity(), credential.secret.encode(), "mbp.cpu", machine="pc") is None
    assert wait_here(point, "mbp.cpu") and point.machine_of("mbp.cpu") == "mbp"  # the credential's machine, not what it said
    refused = hello(point, credential.identity(), credential.secret.encode(), "pc.card")
    assert "not a unit of mbp" in refused["refused"]


def test_the_shared_secret_is_taken_only_for_machines_without_a_credential(pool):
    folder, point = pool
    assert hello(point, "pc.card", SHARED, "pc.card") is None and wait_here(point, "pc.card")
    assert "only say the name it came in by" in hello(point, "pc.card", SHARED, "pc.cpu")["refused"]
    members.take_invite(members.invite(folder, "mbp", address(point)))
    with pytest.raises(Exception):  # mbp has a credential now: the shared secret no longer opens it
        hello(point, "mbp.cpu", SHARED, "mbp.cpu")


def test_a_machine_taken_out_is_dropped_at_once_and_kept_out(pool):
    folder, point = pool
    credential, _ = members.take_invite(members.invite(folder, "mbp", address(point)))
    assert hello(point, credential.identity(), credential.secret.encode(), "mbp.cpu") is None and wait_here(point, "mbp.cpu")
    members.remove(folder, "mbp")
    assert point.drop_revoked() == ["mbp.cpu"] and not point.came("mbp.cpu", 0)
    with pytest.raises(Exception):
        hello(point, credential.identity(), credential.secret.encode(), "mbp.cpu")
    members.take_invite(members.invite(folder, "mbp", address(point)))  # invited again: back in, with a new credential


def test_inviting_a_machine_taken_out_does_not_let_its_old_credential_in(pool):
    folder, point = pool
    stolen, _ = members.take_invite(members.invite(folder, "mbp", address(point)))
    members.remove(folder, "mbp")
    text = members.invite(folder, "mbp", address(point))  # the owner invites the machine again, made anew
    with pytest.raises(Exception):  # until the invite is used, the old credential is still out
        hello(point, stolen.identity(), stolen.secret.encode(), "mbp.cpu")
    fresh, _ = members.take_invite(text)
    assert not (folder / "revoked" / "mbp").exists()
    with pytest.raises(Exception):  # and after: joining replaced it
        hello(point, stolen.identity(), stolen.secret.encode(), "mbp.cpu")
    assert hello(point, fresh.identity(), fresh.secret.encode(), "mbp.cpu") is None and wait_here(point, "mbp.cpu")


def test_taking_a_machine_out_ends_its_invites_not_used_yet(pool):
    folder, point = pool
    text = members.invite(folder, "mbp", address(point))
    members.remove(folder, "mbp")
    with pytest.raises(ValueError, match="did not take"):
        members.take_invite(text)


def test_a_machines_name_has_no_dot(pool):
    folder, point = pool
    for name in ("lab.gpu", ".", "..", "-x"):
        with pytest.raises(ValueError):
            members.invite(folder, name, address(point))
    with pytest.raises(ValueError):
        members.remove(folder, "..")


def test_one_invite_gives_one_credential_however_many_connections_use_it_at_once(tmp_path):
    import threading

    folder = tmp_path / "pool"
    members.create(folder)
    code = members.decode_invite(members.invite(folder, "mbp", "127.0.0.1:1"))["c"]
    kept, given, failed = Members(folder), [], []
    start = threading.Barrier(8)

    def join():
        start.wait()
        try:
            given.append(kept.join(f"j:{code}"))
        except ValueError:
            failed.append(1)

    threads = [threading.Thread(target=join) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(given) == 1 and len(failed) == 7
    assert list(json.loads((folder / "members.json").read_text())["members"]) == [given[0].id]


def test_a_device_on_the_shared_secret_is_dropped_once_its_machine_joins(pool):
    folder, point = pool
    assert hello(point, "pc.card", SHARED, "pc.card") is None and wait_here(point, "pc.card")
    members.take_invite(members.invite(folder, "pc", address(point)))
    assert point.drop_revoked() == ["pc.card"]


def test_leaving_takes_the_machine_out(pool):
    folder, point = pool
    credential, at = members.take_invite(members.invite(folder, "mbp", address(point)))
    assert members.leave_pool(at, credential) == {"left": True}
    assert (folder / "revoked" / "mbp").exists()


def test_an_invite_names_the_machine_and_a_joiner_cannot_choose_another(pool):
    folder, point = pool
    text = members.invite(folder, "mbp", address(point))
    data = members.decode_invite(text)
    data["m"] = "pc"  # what the invite says of the machine is not what the pool goes by
    credential, _ = members.take_invite(members.encode_invite(data))
    assert credential.machine == "mbp"


def test_a_credential_reads_back_and_refuses_another_format():
    c = Credential("abc", "mbp", "s", "p")
    assert Credential.from_json(c.to_json()) == c
    with pytest.raises(ValueError, match="format"):
        Credential.from_json({**c.to_json(), "v": 2})


def test_a_member_asks_which_models_the_pool_serves_and_only_a_coordinator_says_them(tmp_path):
    from fjotur.transport import MeetingPointClient

    folder = tmp_path / "pool"
    members.create(folder)
    point = MeetingPoint(None, members=Members(folder), coordinators={"c:front": b"front-secret"})
    try:
        credential, at = members.take_invite(members.invite(folder, "mbp", address(point)))
        assert members.pool_models(at, credential) is None  # the front has not said yet
        MeetingPointClient(point.address, b"front-secret", "c:front").say_serving([{"name": "o/m", "fingerprint": "abc"}])
        assert members.pool_models(at, credential) == [{"name": "o/m", "fingerprint": "abc"}] and members.ask_pool(at, credential)["coming"] == []
        later = [{"name": "o/later", "fingerprint": "def"}]  # what the pool's owner has downloaded without serving it
        MeetingPointClient(point.address, b"front-secret", "c:front").say_serving([{"name": "o/m", "fingerprint": "abc"}], later)
        asks = [{"id": "a" * 32, "model": "o/m", "left_s": 30.0, "machines": ["mbp"]}, {"id": "b" * 32, "model": "o/m", "left_s": 30.0, "machines": ["pc"]}]
        MeetingPointClient(point.address, b"front-secret", "c:front").say_serving([{"name": "o/m", "fingerprint": "abc"}], later, asks)
        told = members.ask_pool(at, credential)["delete"]  # only what is asked of this machine, and how long it stands
        assert [(one["id"], one["model"]) for one in told] == [("a" * 32, "o/m")] and 20 < told[0]["left_s"] <= 30 and set(told[0]) == {"id", "model", "left_s"}
        with pytest.raises(Exception):  # a member asks no other to delete anything
            members.ask(point.address, credential.identity(), credential.secret, {"ask": "serving", "models": [], "delete": asks})["serving"]
        assert members.ask_pool(at, credential)["coming"] == later and members.pool_models(at, credential) == [{"name": "o/m", "fingerprint": "abc"}]
        invite = members.decode_invite(members.invite(folder, "pc", address(point)))
        assert "refused" in members.ask(point.address, f"j:{invite['c']}", invite["k"], {"models": True})  # an invite only joins
        with pytest.raises(Exception):  # a member does not say what the pool serves
            members.ask(point.address, credential.identity(), credential.secret, {"ask": "serving", "models": []})["serving"]
        assert members.pool_models(at, credential) == [{"name": "o/m", "fingerprint": "abc"}]
        front = MeetingPointClient(point.address, b"front-secret", "c:front")
        assert front.machine_reports() == {}
        members.pool_models(at, credential, report={"disk_free_bytes": 5, "units": {"mbp.cpu": {"state": "waiting"}}})
        reports = front.machine_reports()
        assert list(reports) == ["mbp"] and reports["mbp"]["disk_free_bytes"] == 5 and reports["mbp"]["reported_at"] > 0
    finally:
        point.close()


def test_a_machine_that_left_or_was_taken_out_is_no_longer_listed_and_one_that_is_only_silent_is(tmp_path):
    from fjotur.transport import MeetingPointClient

    folder = tmp_path / "pool"
    members.create(folder)
    point = MeetingPoint(None, members=Members(folder), coordinators={"c:front": b"front-secret"})
    try:
        front = MeetingPointClient(point.address, b"front-secret", "c:front")
        of = {}
        for machine in ("mbp", "pc", "silent"):
            of[machine], at = members.take_invite(members.invite(folder, machine, address(point)))
            members.pool_models(at, of[machine], report={"units": {}})
        assert set(front.machine_reports()) == Members(folder).machines() == {"mbp", "pc", "silent"}
        members.leave_pool(at, of["mbp"])
        assert set(front.machine_reports()) == {"pc", "silent"}  # at once: it said so itself
        members.remove(folder, "pc")
        point.drop_revoked()  # as the meeting point's program does every little while
        assert set(front.machine_reports()) == Members(folder).machines() == {"silent"}
        again, _ = members.take_invite(members.invite(folder, "mbp", address(point)))  # it may come back
        members.pool_models(at, again, report={"units": {}})
        point.drop_revoked()
        assert set(front.machine_reports()) == {"mbp", "silent"}
    finally:
        point.close()


def test_a_host_tells_a_machine_taken_out_from_a_driver_that_is_off_or_just_starting(tmp_path):
    from fjotur.joining import Known

    folder, known = tmp_path / "pool", Known()
    members.create(folder)
    point = MeetingPoint(None, members=Members(folder))
    credential, at = members.take_invite(members.invite(folder, "mbp", address(point)))

    def ask():  # as the host does every little while
        try:
            members.ask_pool(at, credential, report={"units": {}})
            known.answered()
        except (OSError, ValueError) as e:
            known.failed(e)
        return known.taken_out

    try:
        assert not ask()
        (folder / "revoked" / "mbp").touch()  # once is no more than a network that failed just then
        assert not ask()
        (folder / "revoked" / "mbp").unlink()
        assert not ask()
        members.remove(folder, "mbp")
        assert not ask() and ask()
    finally:
        point.close()
    assert ask()  # the driver is off now, and it is no more a member than before
    known.answered()
    assert not known.taken_out
    for _ in range(5):
        assert not ask()  # a member whose driver is off


def test_only_a_member_whose_role_may_see_it_is_told_how_the_pool_stands(tmp_path):
    from fjotur.transport import MeetingPointClient

    folder = tmp_path / "pool"
    members.create(folder)
    point = MeetingPoint(None, members=Members(folder), coordinators={"c:front": b"front-secret"})
    try:
        owner, at = members.take_invite(members.invite(folder, "mbp", address(point)))
        supplier, _ = members.take_invite(members.invite(folder, "rented", address(point), role="supplier"))
        assert (owner.role, supplier.role) == ("owner", "supplier")
        with pytest.raises(ValueError):
            members.invite(folder, "x", address(point), role="admin")
        MeetingPointClient(point.address, b"front-secret", "c:front").say_pool({"models": {"o/m": {}}}, "mini")
        seen = members.ask_pool(at, owner)
        assert seen["pool"] == {"models": {"o/m": {}}} and seen["role"] == "owner" and seen["driver"] == "mini"
        hidden = members.ask_pool(at, supplier)
        assert "pool" not in hidden and hidden["role"] == "supplier"
        # what the member says of its own role does not count: the driver's list does
        forged = members.Credential(supplier.id, supplier.machine, supplier.secret, supplier.pool, "owner")
        assert "pool" not in members.ask_pool(at, forged)
    finally:
        point.close()


def test_a_members_ask_reaches_the_drivers_host_as_its_own_and_only_for_a_role_that_asks(tmp_path):
    folder = tmp_path / "pool"
    members.create(folder)
    handed, whose = [], []

    def relay(caller, method, path, body, member):
        whose.append(member)
        handed.append((caller, method, path, body))
        return 200, {"job_id": "ask-aaaaaaaaaaaa", "state": "queued"}

    point = MeetingPoint(None, members=Members(folder), relay_asks=relay)
    try:
        owner, at = members.take_invite(members.invite(folder, "mbp", address(point)))
        supplier, _ = members.take_invite(members.invite(folder, "rented", address(point), role="supplier"))
        status, answer = members.relay_asks(at, owner, "owner", "POST", "/api/asks", {"model": "o/m", "prompt": "hi"})
        assert (status, answer["job_id"]) == (200, "ask-aaaaaaaaaaaa")
        assert handed == [("mbp.owner", "POST", "/api/asks", {"model": "o/m", "prompt": "hi"})]  # under its machine's name
        assert whose == [owner.identity()]  # ... and as who its credential proved it to be
        status, answer = members.relay_asks(at, supplier, "owner", "POST", "/api/asks", {})
        assert (status, answer["code"]) == (403, "not_allowed")
        status, answer = members.relay_asks(at, owner, "owner", "POST", "/api/invite", {"name": "x"})  # only asks go through
        assert (status, answer["code"]) == (400, "bad_request") and len(handed) == 1
        status, answer = members.relay_asks(at, owner, "x.y", "GET", "/api/asks", None)  # a caller may not say another machine
        assert answer["code"] == "bad_request"
    finally:
        point.close()
    point = MeetingPoint(None, members=Members(folder))
    try:
        owner, at = members.take_invite(members.invite(folder, "pc", address(point)))
        assert members.relay_asks(at, owner, "owner", "GET", "/api/asks", None)[1]["code"] == "not_driver"
    finally:
        point.close()


def test_a_machine_lent_in_by_someone_else_is_given_nothing_that_holds_what_is_asked(tmp_path):
    """A device that computes part of a model sees what is asked half-way through, and a helper reads all of it: a
    supplier's units are not taken in at all, it is told of no model to keep, and the pool's page sees its role as
    the driver gave it, whatever the machine says of itself."""
    from fjotur.transport import MeetingPointClient

    folder = tmp_path / "pool"
    members.create(folder)
    point = MeetingPoint(None, members=Members(folder), coordinators={"c:front": b"front-secret"})
    try:
        owner, at = members.take_invite(members.invite(folder, "mbp", address(point)))
        supplier, _ = members.take_invite(members.invite(folder, "rented", address(point), role="supplier"))
        refused = hello(point, supplier.identity(), supplier.secret.encode(), "rented.card")
        assert refused is not None and "given no work that holds what is asked" in refused["refused"]
        assert not point.came("rented.card", 0)
        forged = members.Credential(supplier.id, supplier.machine, supplier.secret, supplier.pool, "owner")
        assert hello(point, forged.identity(), forged.secret.encode(), "rented.cpu")["refused"]  # its own word does not count
        assert hello(point, owner.identity(), owner.secret.encode(), "mbp.cpu") is None and wait_here(point, "mbp.cpu")

        MeetingPointClient(point.address, b"front-secret", "c:front").say_serving([{"name": "o/m", "fingerprint": "abc"}])
        assert members.pool_models(at, owner) == [{"name": "o/m", "fingerprint": "abc"}]
        told = members.ask_pool(at, forged, report={"units": {"rented.card": {"state": "waiting"}}, "role": "owner"})
        assert told["models"] == [] and told["role"] == "supplier"  # nothing to download, and why
        reports = MeetingPointClient(point.address, b"front-secret", "c:front").machine_reports()
        assert reports["rented"]["role"] == "supplier"
    finally:
        point.close()


@pytest.mark.parametrize("taken_out", ["the one that asked", "the one whose unit it is"])
def test_a_machine_taken_out_has_everything_it_has_open_ended_within_seconds(tmp_path, taken_out):
    """Also what was put through to another machine before, with something on its way: it does not run on until it ends."""
    import threading

    from fjotur import wire
    from fjotur.meet import DROPS_EVERY_S

    folder, ended = tmp_path / "pool", threading.Event()
    members.create(folder)
    point = MeetingPoint(None, members=Members(folder), coordinators={"c:front": b"front-secret"})

    def come(credential, message):
        raw = socket.create_connection(point.address, timeout=10)
        link = _Link(_context(credential.secret.encode(), server=False, identity=credential.identity()).wrap_socket(raw), 2**20)
        link.send({**wire.hello_versions(), **message})
        return link

    def look():  # as the meeting point's program does
        while not ended.wait(DROPS_EVERY_S):
            point.drop_revoked()

    looking = threading.Thread(target=look, daemon=True)
    try:
        mbp, at = members.take_invite(members.invite(folder, "mbp", address(point)))
        pc, _ = members.take_invite(members.invite(folder, "pc", address(point)))
        other, _ = members.take_invite(members.invite(folder, "other", address(point)))
        unit, theirs = come(mbp, {"hello": "mbp.cpu", "id": "p1"}), come(other, {"hello": "other.cpu", "id": "p2"})
        assert wait_here(point, "mbp.cpu") and wait_here(point, "other.cpu")
        asking = come(pc, {"to": "mbp.cpu"})
        assert asking.receive() == {"ok": True}
        bystander = come(pc if taken_out != "the one that asked" else mbp, {"to": "other.cpu"})
        if taken_out == "the one that asked":
            assert bystander.receive() == {"ok": True}
        looking.start()
        for n in range(3):  # one works through the other, over more than one look
            asking.send({"n": n})
            assert unit.receive() == {"n": n}
            time.sleep(DROPS_EVERY_S / 2)
        members.remove(folder, "pc" if taken_out == "the one that asked" else "mbp")
        began = time.monotonic()
        for link in (asking, unit):
            link.sock.settimeout(DROPS_EVERY_S + 3)
            with pytest.raises(Exception) as why:
                link.receive()
            assert not isinstance(why.value, TimeoutError)  # told that it has ended, not left waiting
        assert time.monotonic() - began < DROPS_EVERY_S + 2
        if taken_out == "the one that asked":  # and those who stay notice nothing
            bystander.send({"still": True})
            assert theirs.receive() == {"still": True}
            assert members.ask_pool(at, mbp)["role"] == "owner"
    finally:
        ended.set()
        point.close()


def test_a_list_of_members_that_cannot_be_read_takes_no_one_out(pool, monkeypatch):
    folder, point = pool
    credential, _ = members.take_invite(members.invite(folder, "mbp", address(point)))
    assert hello(point, credential.identity(), credential.secret.encode(), "mbp.cpu") is None and wait_here(point, "mbp.cpu")
    whole = (folder / "members.json").read_text()
    (folder / "members.json").write_text("")
    assert point.drop_revoked() == [] and point.came("mbp.cpu", 0)
    (folder / "members.json").write_text(whole)
    reads, real = [], members._read

    def fails_later(path):  # read once, and being replaced as it is read again (Windows)
        reads.append(path)
        if len(reads) > 1:
            raise PermissionError(13, "in use", str(path))
        return real(path)

    monkeypatch.setattr(members, "_read", fails_later)
    assert point.drop_revoked() == [] and point.came("mbp.cpu", 0) and len(reads) > 1
    monkeypatch.setattr(members, "_read", real)
    members.remove(folder, "mbp")
    assert point.drop_revoked() == ["mbp.cpu"]


def test_a_member_is_put_through_to_the_pools_units_only_where_its_role_has_it_so(tmp_path):
    """A unit of the pool is reached by the pool's coordinators and by the machines of its owner, which hand work to one
    another by way of the meeting point; by no one else, whatever they say of themselves."""
    from fake_engine import FakeEngine

    from fjotur.agent import DeviceAgent
    from fjotur.transport import AgentServer

    folder = tmp_path / "pool"
    members.create(folder)
    point = MeetingPoint(None, members=Members(folder), coordinators={"c:front": b"front-secret"})
    unit = None
    try:
        mbp, at = members.take_invite(members.invite(folder, "mbp", address(point)))
        pc, _ = members.take_invite(members.invite(folder, "pc", address(point)))
        lent, _ = members.take_invite(members.invite(folder, "rented", address(point), role="supplier"))
        unit = AgentServer(DeviceAgent("mbp.cpu", FakeEngine(), 1000), mbp.secret.encode(), allowed_weights={"m"}, join=point.address,
                           machine="mbp", identity=mbp.identity())
        assert point.came("mbp.cpu", 30)
        said = members.ask(point.address, lent.identity(), lent.secret, {"to": "mbp.cpu"})
        assert "ok" not in said and "role" in said["message"]
        assert members.ask_pool(at, lent)["role"] == "supplier"  # what its role has, it still has
        assert members.ask(point.address, pc.identity(), pc.secret, {"to": "mbp.cpu"}) == {"ok": True}
        assert members.ask(point.address, "c:front", "front-secret", {"to": "mbp.cpu"}) == {"ok": True}
        invite = members.decode_invite(members.invite(folder, "new", address(point)))
        with pytest.raises(Exception):  # an invite: nothing is answered
            members.ask(point.address, f"j:{invite['c']}", invite["k"], {"to": "mbp.cpu"})["ok"]
        members.remove(folder, "pc")
        with pytest.raises(Exception):
            members.ask(point.address, pc.identity(), pc.secret, {"to": "mbp.cpu"})["ok"]
    finally:
        if unit is not None:
            unit.close()
        point.close()


def test_only_an_owner_sees_content_and_a_machine_from_before_roles_is_one():
    assert members.sees_content("owner") and members.sees_content(None)
    assert not members.sees_content("supplier") and not members.sees_content("anything-else")


def test_the_drivers_own_credential_replaces_its_last_one_and_says_when_it_was_issued(tmp_path):
    folder = tmp_path / "pool"
    members.create(folder)
    first = members.own(folder, "mini", clock=lambda: 100.0)
    second = members.own(folder, "mini", clock=lambda: 200.0)
    held = json.loads((folder / "members.json").read_text())["members"]
    assert list(held) == [second.id] and first.id != second.id
    assert held[second.id] == {"machine": "mini", "secret": second.secret, "issued": 200.0, "role": "owner"}


def test_a_members_ask_from_a_version_the_driver_does_not_speak_is_refused_by_name_of_the_side_to_update(tmp_path, monkeypatch):
    from fjotur import wire

    folder = tmp_path / "pool"
    members.create(folder)
    point = MeetingPoint(None, members=Members(folder), relay_asks=lambda *asked: (200, {}))
    try:
        owner, at = members.take_invite(members.invite(folder, "mbp", address(point)))
        monkeypatch.setattr(wire, "hello_versions", lambda: {"wire": wire.NEWEST + 2, "wire_oldest": wire.NEWEST + 1})
        with pytest.raises(ValueError, match="update the app on the pool's driver"):
            members.relay_asks(at, owner, "owner", "POST", "/api/asks", {})
    finally:
        point.close()


def test_a_name_from_the_system_is_a_machine_name_the_pool_takes():
    from fjotur.setup import machine_name

    for node, name in (("Studio.local", "studio"), ("box.lan", "box"), ("My Box", "my-box"), ("..", "machine"), ("_x_", "x")):
        assert machine_name(node) == name and members.MACHINE.match(name)


def test_a_machine_is_shown_by_a_name_people_give_it_and_keeps_its_own(pool):
    folder, point = pool
    mbp, at = members.take_invite(members.invite(folder, "mbp", address(point)))
    pc, _ = members.take_invite(members.invite(folder, "pc", address(point), role="supplier"))
    assert members.name_machine(at, mbp, "mbp", "  書房的 Mac ") == {"machine": "mbp", "display_name": "書房的 Mac"}
    assert members.Members(folder).names() == {"mbp": "書房的 Mac"}
    assert members.name_machine(at, mbp, "pc", "客廳的電腦")["display_name"] == "客廳的電腦"  # an owner names any machine
    assert "names only itself" in members.name_machine(at, pc, "mbp", "x")["refused"]
    assert members.name_machine(at, pc, "pc", "")["display_name"] is None  # taken away: shown by its own name again
    assert members.Members(folder).names() == {"mbp": "書房的 Mac"}
    assert "control" in members.name_machine(at, mbp, "mbp", "a\nb")["refused"]
    assert "at most" in members.name_machine(at, mbp, "mbp", "x" * 41)["refused"]
    assert "no machine" in members.name_machine(at, mbp, "nobody", "x")["refused"]
    assert members.ask_pool(at, mbp, report={"units": {}})  # its next report carries the name it is shown by
    assert point.reports["mbp"]["display_name"] == "書房的 Mac"
    members.name_machine(at, mbp, "mbp", "Mac")
    assert point.reports["mbp"]["display_name"] == "Mac"  # at once, not only at the next report
    assert json.loads((folder / "members.json").read_text())["members"][mbp.id]["machine"] == "mbp"  # credential untouched


def test_the_driver_is_listed_with_the_machines_by_what_its_front_hands_on_and_a_member_that_sees_the_pool_names_it(tmp_path):
    from fjotur.members import Members
    from fjotur.transport import MeetingPoint

    folder = tmp_path / "pool"
    members.create(folder)
    point = MeetingPoint(None, members=Members(folder))
    try:
        at = f"127.0.0.1:{point.address[1]}"
        credential, _ = members.take_invite(members.invite(folder, "pc", at))
        with pytest.raises(ValueError):  # before its front has said which machine the driver is, there is no such machine
            members.Members(folder).name(credential.identity(), "mini", "x")
        report = {"os": "macOS 26", "hardware": {"mini.commands": {"kind": "mac"}},
                  "units": {"mini.commands": {"state": "running", "does": "commands", "memory_bytes": 40 * 2**30}}}
        point.say_pool({"models": {}}, "mini", report)
        assert point.reports["mini"]["role"] == "owner" and point.reports["mini"]["units"]["mini.commands"]["does"] == "commands"
        answer = members.name_machine(at, credential, "mini", "客廳的 mini")  # pc's role (owner) sees the pool
        assert answer["display_name"] == "客廳的 mini"
        point.say_pool({"models": {}}, "mini", report)
        assert point.reports["mini"]["display_name"] == "客廳的 mini"
    finally:
        point.close()


def test_a_name_given_reaches_the_members_pool_at_once_not_at_the_fronts_next_say(tmp_path):
    from fjotur.members import Members
    from fjotur.transport import MeetingPoint

    folder = tmp_path / "pool"
    members.create(folder)
    point = MeetingPoint(None, members=Members(folder))
    try:
        at = f"127.0.0.1:{point.address[1]}"
        mbp, _ = members.take_invite(members.invite(folder, "mbp", at))
        members.ask_pool(at, mbp, report={"units": {}})
        point.say_pool({"models": {}, "machines": {"mbp": dict(point.reports["mbp"]), "mini": {"role": "owner"}}}, "mini")
        members.name_machine(at, mbp, "mbp", "書房的 Mac")  # the front has not said the pool again since
        shown = members.ask_pool(at, mbp)["pool"]["machines"]
        assert shown["mbp"]["display_name"] == "書房的 Mac" and "display_name" not in shown["mini"]
        Members(folder).name_by_owner("mini", "客廳的 mini", "mini")  # the driver's owner, from the driver's page
        assert members.ask_pool(at, mbp)["pool"]["machines"]["mini"]["display_name"] == "客廳的 mini"
        members.name_machine(at, mbp, "mbp", "")  # taken away: shown by its own name again, at once
        assert "display_name" not in members.ask_pool(at, mbp)["pool"]["machines"]["mbp"]
        assert point.pool_summary["machines"]["mini"] == {"role": "owner"}  # what the front said is left as it said it
    finally:
        point.close()


def test_a_unit_restarted_on_its_own_machine_takes_its_name_back_at_once(pool):
    import time

    from fake_engine import FakeEngine

    from fjotur.agent import DeviceAgent
    from fjotur.transport import AgentServer

    folder, point = pool
    mbp, _ = members.take_invite(members.invite(folder, "mbp", address(point)))
    pc, _ = members.take_invite(members.invite(folder, "pc", address(point)))

    def unit(credential, name, memory):
        return AgentServer(DeviceAgent(name, FakeEngine(), memory), credential.secret.encode(), allowed_weights={"m"}, join=point.address,
                           machine=credential.machine, identity=credential.identity())

    first = unit(mbp, "mbp.cpu", 100)
    servers = [first]
    try:
        assert point.came("mbp.cpu", 30)
        first.close()  # its host started it again at once (what it offers changed)
        again = unit(mbp, "mbp.cpu", 200)
        servers.append(again)
        began = time.monotonic()
        while point.id_of("mbp.cpu") != again.instance and time.monotonic() - began < 30:
            time.sleep(0.02)
        # Not held for the one before for its last seconds: that would be a refusal and a try again. How long joining
        # takes is not asked, nor whether a try timed out: on a busy machine (a merge's tests running beside others)
        # that happens even when nothing is refused. The waits above only bound a failure; a pass goes on at once.
        refused = [why for why in again.join_failures if str(why).startswith("refused")]
        assert point.id_of("mbp.cpu") == again.instance and not refused, again.join_failures
        other = unit(pc, "pc.cpu", 300)  # another machine's name is not this one's to take, nor this one's that
        servers.append(other)
        assert point.came("pc.cpu", 30) and point.id_of("mbp.cpu") == again.instance
    finally:
        for server in servers:
            server.close()


def test_a_machine_named_from_a_long_system_name_leaves_room_for_its_units(tmp_path):
    from fjotur.setup import machine_name
    from fjotur.transport import NAME

    long = "lvl10-bj367-f774251d-daf5-40b4-aabe-2edc72e4d184-b656538dbe06"  # a CI Mac: 62 characters
    name = machine_name(long)
    assert len(name) <= members.MACHINE_NAME_MOST and not name.endswith("-")
    assert all(NAME.match(f"{name}.{unit}") for unit in ("cpu", "card", "metal", "programs", "commands"))


def test_an_invite_says_the_address_behind_a_name_for_a_machine_that_cannot_look_it_up(pool, monkeypatch):
    folder, point = pool
    port = point.address[1]
    looked_up, real = [], socket.getaddrinfo

    def getaddrinfo(host, *rest, **more):
        looked_up.append(host)
        if host == "mini.local":
            raise socket.gaierror(socket.EAI_NONAME, "nodename nor servname provided")
        return real(host, *rest, **more)

    monkeypatch.setattr(socket, "getaddrinfo", getaddrinfo)
    credential, at = members.take_invite(members.invite(folder, "box", f"mini.local:{port}", ip="127.0.0.1"))
    assert credential.machine == "box" and at == f"127.0.0.1:{port}" and looked_up[0] == "mini.local"  # the name first
    with pytest.raises(socket.gaierror):  # an invite made before this says no address: as it was
        members.take_invite(members.invite(folder, "old", f"mini.local:{port}"))
    assert members.take_invite(members.invite(folder, "mbp", f"localhost:{port}", ip="192.0.2.1"))[1] == f"localhost:{port}"


def test_only_a_home_network_s_name_needs_the_address_behind_it():
    from fjotur.reach import behind_name

    assert behind_name("mini.local:47311", lambda: "192.0.2.7") == "192.0.2.7"
    assert behind_name("192.0.2.7:47311", lambda: "192.0.2.7") is None and behind_name("mini.tail1234.ts.net:47311", lambda: "x") is None


def test_a_machine_that_left_or_was_taken_out_is_shown_no_more_and_a_late_report_does_not_bring_it_back(tmp_path):
    from fjotur.transport import MeetingPointClient

    folder = tmp_path / "pool"
    members.create(folder)
    point = MeetingPoint(None, members=Members(folder), coordinators={"c:front": b"front-secret"})
    try:
        at = f"127.0.0.1:{point.address[1]}"
        joined = {name: members.take_invite(members.invite(folder, name, at))[0] for name in ("stays", "leaves", "taken")}
        for credential in joined.values():
            members.ask_pool(at, credential, report={"units": {}})
        seen = lambda: set(MeetingPointClient(point.address, b"front-secret", "c:front").machine_reports())  # noqa: E731
        assert seen() == {"stays", "leaves", "taken"}
        members.leave_pool(at, joined["leaves"])
        members.remove(folder, "taken")
        assert seen() == {"stays"}
        point.reports["taken"] = {"units": {}}  # as one that was on its way when it was taken out
        assert seen() == {"stays"}
        again = members.take_invite(members.invite(folder, "taken", at))[0]
        members.ask_pool(at, again, report={"units": {}})
        assert seen() == {"stays", "taken"}  # invited again, it is there again
    finally:
        point.close()
