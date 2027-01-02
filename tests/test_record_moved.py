import json
import os
import stat
import sys

import pytest

from fjotur import record as rules
from fjotur import record_moved as moved
from fjotur.host.record_state import RecordState, RecordUnreadable, key_of

GIB = 2**30


def month_of(at):
    """Months of 100 seconds, from 2025-01."""
    n = max(0, int(at)) // 100
    return f"{2025 + n // 12}-{n % 12 + 1:02d}"


KIND = {"mini": "mac", "pc": "nvidia", "old": "cpu", "new": "mac"}


class Machine:
    """A first machine: its record, and what its pool did."""

    def __init__(self, tmp_path, name, born=0.0):
        self.name, self.now, self.did, self.members, self.wrote = name, born, {}, set(), 0
        folder = tmp_path / name
        folder.mkdir()
        self.path = folder / "record.json"
        code = f"{len(list(tmp_path.iterdir())):032x}"
        self.state = RecordState(self.path, lambda: self.now, lambda: born, lambda: code, origin=lambda: code, month_of=month_of,
                                 members=lambda: self.members, say=lambda line: None)

    def view(self):
        here = {self.name, *self.members}
        hardware = {m: {"hardware": {f"{m}.x": {"kind": KIND[m], "memory_total_bytes": 16 * GIB}}} for m in here}
        return ({"front": f"front of {self.name}", "machines": hardware, "did": {"m": {f"{m}.x": n for m, n in self.did.items()}},
                 "models": {"m": {"served": {"tokens": sum(self.did.values())}, "wrote": {f"{self.name}.x": {"answers": self.wrote}}}}},
                {"machine": self.name, "hardware": hardware[self.name]["hardware"]})

    def works(self, at, **did):
        self.now, self.wrote = at, self.wrote + 1
        for machine, n in did.items():
            self.did[machine] = self.did.get(machine, 0) + n
        self.state.observe(*self.view())

    def card(self):
        return self.state.card(*self.view())

    def months(self):
        shown = self.card()
        kinds = {c["id"]: c["kind"] for c in shown["computers"]}
        return {m["month"]: {kinds[k]: n for k, n in m["work"].items()} for m in shown["months"]}

    def save(self):
        return json.dumps(self.state.backup(*self.view())).encode()

    def restore(self, raw):
        self.state.put_back(raw, *self.view())


@pytest.fixture
def two(tmp_path):
    """The one before, with a card and an old machine that left; and a new first machine, which has begun a month."""
    before = Machine(tmp_path, "mini")
    before.members = {"pc", "old"}
    before.works(10.0, mini=10, pc=30, old=5)
    before.works(110.0, mini=20, pc=60)
    before.members = {"pc"}
    before.works(210.0, mini=1, pc=2)
    before.state.name("深夜食堂")
    after = Machine(tmp_path, "new", born=220.0)
    after.works(230.0, new=100)
    return before, after


def test_the_rings_the_name_and_the_machines_go_along_and_the_same_month_is_added(two):
    before, after = two
    looked = after.state.look(before.save(), *after.view())
    assert looked["adds"] and looked["found"]["card"]["name"] == "深夜食堂" and after.card()["name"] is None  # only looked at
    after.restore(before.save())
    shown = after.card()
    for computer in shown["computers"]:
        del computer["model"]  # said of what is here now, and not of a file
    assert shown.pop("backup_saved") is None  # so is this
    assert shown == looked["after"]["card"]
    first_two = {"2025-01": {"mac": 10, "nvidia": 30, "cpu": 5}, "2025-02": {"mac": 20, "nvidia": 60}}
    assert {m: did for m, did in after.months().items() if m in first_two} == first_two
    assert [sum(m["work"].values()) for m in shown["months"]] == [45, 80, 103]
    assert (shown["name"], shown["since_month"], shown["tokens"]) == ("深夜食堂", "2025-01", 220)
    assert sorted((c["kind"], c["joined"], c["left"]) for c in shown["computers"]) == [
        ("cpu", "2025-01", "2025-03"), ("mac", "2025-01", "2025-03"), ("mac", "2025-03", None), ("nvidia", "2025-01", "2025-03")]
    events = after.state.view(*after.view())["events"]
    assert [e["code"] for e in events].count("installed") == 1 and [e["code"] for e in events].count("machine_joined") == 4
    assert [e["code"] for e in events].count("model_first") == 1 and events == sorted(events, key=lambda e: e["at"])


def test_put_back_twice_adds_nothing_and_a_newer_one_only_what_is_new(two):
    before, after = two
    first = before.save()
    after.restore(first)
    once = after.card()
    after.restore(first)
    assert after.card() == once and not after.state.look(first, *after.view())["adds"]
    before.works(240.0, pc=7)
    newer = before.save()
    after.now = 245.0
    assert after.state.look(newer, *after.view())["adds"]
    after.restore(newer)
    assert [sum(m["work"].values()) for m in after.card()["months"]] == [45, 80, 110]
    after.restore(first)  # and the older one again
    assert [sum(m["work"].values()) for m in after.card()["months"]] == [45, 80, 110]


def test_a_machine_of_the_same_name_goes_on_as_the_one_it_was(two):
    before, after = two
    after.restore(before.save())
    was = {c["kind"]: c for c in after.card()["computers"] if c["kind"] == "nvidia"}["nvidia"]
    after.members = {"pc", "mini"}  # both come over: the card's machine, and the one that was first
    after.works(330.0, pc=1000, mini=50)
    shown = after.card()
    assert len(shown["computers"]) == 4 and [c["left"] for c in shown["computers"]].count(None) == 3
    pc = next(c for c in shown["computers"] if c["kind"] == "nvidia")
    assert pc["joined"] == was["joined"] == "2025-01"
    assert [m["work"].get(pc["id"]) for m in shown["months"]] == [30, 60, 2, 1000]
    joined = [e for e in after.state.view(*after.view())["events"] if e["code"] == "machine_joined"]
    assert len(joined) == 4  # it did not join a second time
    after.members = {"mini"}
    after.works(430.0, new=1)
    [left] = [e for e in after.state.view(*after.view())["events"] if e["code"] == "machine_left" and e["kind"] == "nvidia"]
    assert "months" not in left  # it was here longer than this machine knows


def test_there_and_back_again_and_by_a_third_machine_nothing_is_counted_twice(two, tmp_path):
    before, after = two
    after.restore(before.save())
    after.members = {"pc"}
    after.works(330.0, new=8, pc=9)
    before.now = 340.0
    before.restore(after.save())
    assert [sum(m["work"].values()) for m in before.card()["months"]] == [45, 80, 103, 17]
    assert len(before.card()["computers"]) == 4
    third = Machine(tmp_path, "old", born=350.0)
    third.works(360.0, old=1)
    for raw in (after.save(), before.save(), after.save()):
        third.restore(raw)
    assert [sum(m["work"].values()) for m in third.card()["months"]] == [45, 80, 103, 18]
    assert len(third.card()["computers"]) == 4  # the old one is the third machine itself, back again
    assert next(c for c in third.card()["computers"] if c["kind"] == "cpu")["left"] is None


def test_what_two_earned_together_is_earned(tmp_path):
    one, other = Machine(tmp_path, "mini"), Machine(tmp_path, "new", born=100.0)
    one.works(10.0, mini=600_000)
    other.works(110.0, new=500_000)
    assert "million" not in str(other.state.view(*other.view())["badges"])
    other.restore(one.save())
    shown = other.state.view(*other.view())
    assert [b["id"] for b in shown["badges"]] == ["million"] and shown["tokens_written"] == 1_100_000
    assert shown["level"]["reached"] >= one.state.view(*one.view())["level"]["reached"]


def test_milestones_keep_the_month_they_were_reached_in(two):
    before, after = two
    before.works(240.0, pc=50_000)
    after.now = 345.0
    after.restore(before.save())
    shown = {m["id"]: m["on"] for m in after.card()["milestones"]}
    assert shown["tokens_10000"] == shown["tokens_30000"] == "2025-03" and shown["installed"] == shown["first_answer"] == "2025-01"
    assert shown["machines_3"] == "2025-01" and shown["months_3"] == "2025-03"


def test_a_backup_holds_no_name_of_a_machine_and_what_was_there_is_kept_for_its_owner_alone(two):
    before, after = two
    raw = before.save()
    assert not any(name in raw.decode() for name in ('mini', '"pc', '"old', ".x", "front of"))
    kept = after.path.read_bytes()
    after.restore(raw)
    old = after.path.with_name("record-before-restore.json")
    assert json.loads(old.read_bytes()) == json.loads(kept)
    if sys.platform != "win32":
        assert {stat.S_IMODE(os.stat(p).st_mode) for p in (old, after.path)} == {0o600}


def test_the_card_says_in_which_month_the_record_was_last_saved_on_this_machine(two):
    before, after = two
    assert before.card()["backup_saved"] is None
    first = before.save()
    assert before.card()["backup_saved"] == month_of(before.now)
    before.works(310.0, mini=1)
    assert before.card()["backup_saved"] == month_of(210.0) != month_of(310.0)
    raw = before.save()
    assert before.card()["backup_saved"] == month_of(310.0)
    assert b"backup_saved" not in first + raw
    after.now = 320.0
    looked = after.state.look(raw, *after.view())
    assert not any("backup_saved" in looked[which]["card"] for which in ("found", "after"))
    after.restore(raw)
    assert after.card()["backup_saved"] is None  # what was saved there is no file of this machine's record
    after.save()
    before.restore(after.save())
    assert before.card()["backup_saved"] == month_of(310.0)


def test_a_clock_that_was_wrong_once_does_not_make_a_backup_that_is_refused(tmp_path):
    one, other = Machine(tmp_path, "mini"), Machine(tmp_path, "new", born=100.0)
    one.works(100 * 12 * 60.0, mini=5)  # sixty years ahead
    one.works(10.0, mini=7)
    other.works(110.0, new=1)
    other.restore(one.save())
    assert [sum(m["work"].values()) for m in other.card()["months"]] == [7, 1]


def change(said, path, value):
    *way, last = path
    for step in way:
        said = said[step]
    if value is KeyError:
        del said[last]
    else:
        said[last] = value


P = ("parts", 0)
WRONG = {
    "another format": (("format",), "other"), "a later version": (("version",), 2), "a version that is true": (("version",), True),
    "a field not known": (("more",), 1), "a field missing": (("same",), KeyError), "saved in the future": (("at",), 1e12),
    "no parts": (("parts",), []), "a part twice": (("parts",), "twice"), "too many parts": (("parts",), "many"),
    "a name too long": (("name",), "a" * 41), "a name with a line in it": (("name",), "a\nb"), "a name turned round": (("name",), "a‮b"), "no name but a list": (("name",), ["a"]),
    "a part's field not known": ((*P, "path"), "/x"), "a part's field missing": ((*P, "events"), KeyError), "an origin that is none": ((*P, "origin"), "../../x"),
    "a salt that is none": ((*P, "salt"), ""), "since the future": ((*P, "since"), 9e9), "since before time": ((*P, "since"), -1), "since a word": ((*P, "since"), "now"),
    "tokens below none": ((*P, "tokens_written"), -5), "tokens past counting": ((*P, "tokens_written"), 10**14), "tokens and a half": ((*P, "tokens_written"), 1.5), "tokens that are true": ((*P, "tokens_written"), True),
    "a machine that is no code": ((*P, "machines"), {"<img src=x>": ["mac"]}), "a kind not known": ((*P, "machines"), {"0" * 16: ["toaster"]}), "a kind that is a list": ((*P, "machines"), {"0" * 16: [["mac"]]}),
    "too many machines": ((*P, "machines"), {f"{n:016x}": ["mac"] for n in range(257)}),
    "a model with a line in it": ((*P, "models"), ["a\nb"]), "a model of any length": ((*P, "models"), ["a" * 201]), "models by number": ((*P, "models"), [1]),
    "a badge not known": ((*P, "badges"), {"admin": 1.0}), "a badge from the future": ((*P, "badges"), {"million": 9e9}),
    "a month from the future": ((*P, "months"), {"2099-01": {"answers": 1, "work": {}}}), "a month that is none": ((*P, "months"), {"2025-13": {"answers": 1, "work": {}}}),
    "a month as it is not written": ((*P, "months"), {"2025-1": {"answers": 1, "work": {}}}), "a month that is a number": ((*P, "months"), {"2025-01": 3}),
    "work below none": ((*P, "months"), {"2025-01": {"answers": 1, "work": {"0" * 16: -1}}}), "work past counting": ((*P, "months"), {"2025-01": {"answers": 1, "work": {"0" * 16: 10**14}}}),
    "work of no machine": ((*P, "months"), {"2025-01": {"answers": 1, "work": {"x": 1}}}),
    "a computer's memory not known": ((*P, "computers"), "memory"), "a computer that is none": ((*P, "computers"), {"f" * 16: {}}),
    "an event not known": ((*P, "events"), [{"at": 1.0, "code": "won"}]), "an event with more": ((*P, "events"), [{"at": 1.0, "code": "installed", "html": "<b>"}]),
    "an event from the future": ((*P, "events"), [{"at": 9e9, "code": "installed"}]), "an event without its kind": ((*P, "events"), [{"at": 1.0, "code": "machine_joined"}]),
    "an event whose code is a list": ((*P, "events"), [{"at": 1.0, "code": ["installed"]}]), "too many events": ((*P, "events"), [{"at": 1.0, "code": "installed"}] * 5001),
    "a milestone not known": ((*P, "reached"), {"tokens_5": 1.0}), "a milestone from the future": ((*P, "reached"), {"tokens_10000": 9e9}),
    "a size that is none": ((*P, "sizes"), {"m": -1}), "the same by a name": (("same",), {"mini": "0" * 16}), "the same as a list": (("same",), {"0" * 16: ["0" * 16]}),
}


@pytest.mark.parametrize("wrong", WRONG)
def test_a_file_with_one_thing_wrong_is_refused_whole_and_changes_nothing(two, wrong):
    before, after = two
    said = json.loads(before.save())
    path, value = WRONG[wrong]
    if value == "twice":
        value = said["parts"] * 2
    elif value == "many":
        value = [{**said["parts"][0], "origin": f"{n:032x}"} for n in range(33)]
    elif value == "memory":
        value = {key: {"tier_gb": 7} for key in said["parts"][0]["machines"]}
    change(said, path, value)
    kept, there = after.path.read_bytes(), sorted(p.name for p in after.path.parent.iterdir())
    for does in (after.restore, lambda raw: after.state.look(raw, *after.view())):
        with pytest.raises(moved.NotABackup):
            does(json.dumps(said).encode())
    assert after.path.read_bytes() == kept and sorted(p.name for p in after.path.parent.iterdir()) == there


@pytest.mark.parametrize("raw", [b"", b"{", b"[]", b"null", b"3", b"\xff\xfe", b"[" * 100_000, b'{"format": "fjotur-record", "format": "fjotur-record"}',
                                 b'{"format": "fjotur-record", "version": 1, "at": NaN}', b" " * (moved.MOST_BYTES + 1)])
def test_what_is_no_backup_at_all_is_refused(two, raw):
    _, after = two
    kept = after.path.read_bytes()
    with pytest.raises(moved.NotABackup):
        after.restore(raw)
    assert after.path.read_bytes() == kept


def test_every_backup_a_record_gives_is_one_it_takes(two):
    before, after = two
    after.restore(before.save())
    given = after.state.backup(*after.view())
    assert moved.checked(json.dumps(given).encode(), after.now, month_of(after.now)) == given
    assert set(given["parts"][0]) == set(moved.COUNTED)


def test_a_record_whose_parts_are_damaged_is_a_damaged_record(two):
    before, after = two
    after.restore(before.save())
    said = json.loads(after.path.read_bytes())
    said["others"] = {"x": {"origin": "x"}}
    after.path.write_text(json.dumps(said))
    after.path.with_name("record-copy.json").unlink(missing_ok=True)
    with pytest.raises(RecordUnreadable):
        after.card()


def test_codes_that_lead_to_each_other_in_a_circle_end():
    one, other = "0" * 16, "1" * 16
    record = {**rules.started(1.0, "a" * 32), "origin": "a" * 32, "same": {one: other, other: one},
              "others": {"b" * 32: {**moved.own_part(rules.started(1.0, "b" * 32)), "origin": "b" * 32, "machines": {one: ["mac"], other: ["cpu"]}}}}
    assert moved.whole(record)["machines"] and key_of("a", "b") != key_of("b", "b")


def test_the_commands_save_a_file_for_its_owner_and_put_it_back_after_asking(two, tmp_path):
    import io

    from fjotur.app import main
    from fjotur.mcp import ToolFailed

    before, after = two

    class Host:
        def __init__(self, machine):
            self.machine = machine

        def call(self, method, path, body=None):
            state, view = self.machine.state, self.machine.view()
            raw = json.dumps(body).encode()
            try:
                if (method, path) == ("GET", "/api/record/backup"):
                    return state.backup(*view)
                if (method, path) == ("POST", "/api/record/backup/look"):
                    return state.look(raw, *view)
                assert (method, path) == ("PUT", "/api/record/backup")
                return state.put_back(raw, *view)
            except moved.NotABackup as error:
                raise ToolFailed("bad_backup", str(error), "") from error

    def run(machine, *words, answer="n"):
        out = io.StringIO()
        code = main(["record", *words], environ={}, out=out, system="Darwin", home=tmp_path, host=Host(machine), ask=lambda question: answer)
        return code, out.getvalue()

    file = tmp_path / "saved.json"
    assert run(before, "save", str(file))[0] == 0 and run(before, "save", str(file))[0] == 1  # never over another file
    if sys.platform != "win32":
        assert stat.S_IMODE(file.stat().st_mode) == 0o600
    kept = after.path.read_bytes()
    code, said = run(after, "restore", str(file))
    assert code == 1 and "nothing was changed" in said and "深夜食堂: 3 months of rings, 3 machines" in said and after.path.read_bytes() == kept
    assert run(after, "restore", str(file), answer="y")[0] == 0 and after.card()["name"] == "深夜食堂"
    assert "nothing to add" in run(after, "restore", str(file))[1]
    kept = after.path.read_bytes()
    for raw in (b"{", b"[]", b'{"format": "x"}', b" " * (moved.MOST_BYTES + 1)):
        file.write_bytes(raw)
        code, said = run(after, "restore", str(file), "--yes")
        assert code == 1 and said.startswith("not restored") and after.path.read_bytes() == kept
    assert run(after, "restore")[0] == 2 and run(after)[0] == 2 and run(after, "restore", str(tmp_path / "none"), "--yes")[0] == 1
