import io

import pytest

from fjotur.host.plan import GIB, Settings, Unit, plan, propose, read_settings
from fjotur.host.supervise import Rules, Supervisor


def engine(name, usable, reason="ok"):
    return {"engine": name, "usable": usable, "reason": reason}


PC = {
    "processor": {"system": "Windows", "memory_bytes": 64 * GIB},
    "cards": [{"kind": "cuda", "name": "RTX 4070 Ti", "memory_bytes": 12 * GIB, "free_bytes": 11 * GIB}],
    "engines": [engine("whole-cpu", True), engine("whole-card", True), engine("mlx", False, "MLX runs on Apple silicon only"),
                engine("torch-cuda", True), engine("torch-cpu", True)],
}
MAC = {"processor": {"system": "Darwin", "memory_bytes": 64 * GIB}, "cards": [{"kind": "metal"}],
       "engines": [engine("whole-cpu", True), engine("whole-card", False, "no CUDA"), engine("mlx", True)]}

SETTINGS = """
machine = "pc"
join = "127.0.0.1:47311"
weights = ["Qwen/Qwen2.5-1.5B-Instruct"]
whole_models = "D:/models"

[[unit]]
name = "card"
engine = "whole"
device = "cuda"
memory_gib = 10

[[unit]]
name = "cpu"
engine = "whole"
threads = "8,16"
memory_gib = 40
"""


def test_settings_become_one_serve_command_a_unit():
    planned = plan(read_settings(SETTINGS), PC)
    assert planned.refused == () and not planned.proposed
    card, cpu = planned.workers
    assert card.device == "pc.card" and cpu.device == "pc.cpu"
    assert card.args == ("--name", "pc.card", "--machine", "pc", "--engine", "whole", "--memory-gib", "10", "--join", "127.0.0.1:47311",
                         "--whole-models", "D:/models", "--device", "cuda", "--weights", "Qwen/Qwen2.5-1.5B-Instruct")
    assert ("--threads", "8,16") == cpu.args[cpu.args.index("--threads"):cpu.args.index("--threads") + 2]
    assert "--device" not in cpu.args


def test_a_unit_this_machine_cannot_run_is_refused_with_the_engines_reason():
    settings = read_settings(SETTINGS.replace('engine = "whole"\ndevice = "cuda"', 'engine = "mlx"'))
    planned = plan(settings, PC)
    assert [w.device for w in planned.workers] == ["pc.cpu"]
    assert planned.refused == (("card", "mlx cannot run here: MLX runs on Apple silicon only"),)


def test_units_on_the_machines_memory_may_not_lend_more_than_it_has():
    settings = read_settings(SETTINGS.replace("memory_gib = 40", "memory_gib = 70"))
    (refused,) = plan(settings, PC).refused
    assert refused[0] == "cpu" and "64.0 GiB" in refused[1]


def test_a_card_unit_may_not_lend_more_than_the_card_has():
    settings = read_settings(SETTINGS.replace("memory_gib = 10", "memory_gib = 16"))
    (refused,) = plan(settings, PC).refused
    assert refused == ("card", "lends 16 GiB of a card that has 12.0")


def test_the_whole_number_engine_needs_its_models_folder():
    settings = read_settings(SETTINGS.replace('whole_models = "D:/models"\n', ""))
    assert {why for _, why in plan(settings, PC).refused} == {"the whole-number engine needs 'whole_models', the folder of the models' files"}


def test_without_units_some_are_proposed_and_marked_so():
    planned = plan(Settings("pc", "h:1", ("w",), "D:/m"), PC)
    assert planned.proposed and [w.device for w in planned.workers] == ["pc.card", "pc.cpu"]
    card, cpu = propose(PC)
    assert card.memory_gib == 10.0 and cpu.memory_gib == 16.0  # the card less a GiB; a quarter of the machine
    (metal,) = propose({**MAC, "engines": [engine("whole-cpu", False), engine("whole-card", False), engine("mlx", True)]})
    assert metal.engine == "mlx"


def test_bad_names_are_refused():
    with pytest.raises(ValueError, match="machine's name"):
        plan(Settings("p c", "h:1", ("w",), units=(Unit("cpu", "whole"),)), PC)
    planned = plan(Settings("pc", "h:1", ("w",), "D:/m", units=(Unit("a/b", "whole"), Unit("x", "whole"), Unit("x", "whole"))), PC)
    assert [why for _, why in planned.refused] == ["a unit's name may hold only letters, digits, '.', '-' and '_'",
                                                    "another unit has this name"]


class FakeProcess:
    def __init__(self, lines=()):
        self.stdin, self.stdout, self.code, self.killed = io.StringIO(), iter(lines), None, False

    def poll(self):
        return self.code

    def wait(self, timeout=None):
        return self.code

    def kill(self):
        self.killed = True


class Clock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now


def test_a_worker_that_ends_is_started_again_after_a_wait_that_grows():
    started, said, clock = [], [], Clock()

    def spawn(command):
        started.append(FakeProcess())
        return started[-1]

    sup = Supervisor({"pc.cpu": ["serve"]}, spawn, said.append, clock, Rules(first_wait=1, longest_wait=4, most_ends=10))
    sup.step()
    assert len(started) == 1
    for expected_wait in (1, 2, 4, 4):
        started[-1].code = 1
        sup.step()
        assert f"starting it again in {expected_wait} s" in said[-1]
        clock.now += expected_wait - 0.1
        sup.step()
        n = len(started)
        clock.now += 0.2
        sup.step()
        assert len(started) == n + 1


def test_a_worker_that_keeps_ending_is_left_stopped_with_why():
    started, said, clock = [], [], Clock()
    sup = Supervisor({"pc.card": ["serve"]}, lambda c: started.append(FakeProcess()) or started[-1], said.append, clock,
                     Rules(first_wait=1, most_ends=2, window=100))
    sup.step()
    for _ in range(3):
        started[-1].code = 3
        sup.step()
        clock.now += 10  # three ends inside the 100 s window
        sup.step()
    assert any(line.startswith("GAVE UP pc.card") for line in said)
    count = len(started)
    clock.now += 1000
    sup.step()
    assert len(started) == count  # not started again


def test_stopping_closes_each_workers_input():
    started = []
    sup = Supervisor({"a": ["x"], "b": ["y"]}, lambda c: started.append(FakeProcess(["READY 1\n"])) or started[-1], lambda s: None)
    sup.step()
    sup.stop()
    assert all(p.stdin.closed for p in started) and not any(p.killed for p in started)


def test_units_are_wired_to_each_other_on_ports_given():
    planned = plan(read_settings(SETTINGS), PC, ports={"card": 41001, "cpu": 41002})
    card, cpu = planned.workers
    assert card.args[-4:] == ("--local-port", "41001", "--peer", "pc.cpu=127.0.0.1:41002")
    assert cpu.args[-4:] == ("--local-port", "41002", "--peer", "pc.card=127.0.0.1:41001")
    unwired = plan(read_settings(SETTINGS + "\n"), PC)  # no ports: as before
    assert "--local-port" not in unwired.workers[0].args
    off = plan(read_settings("direct = false\n" + SETTINGS), PC, ports={"card": 1, "cpu": 2})
    assert "--local-port" not in off.workers[0].args


FRONT_ONLY = """
machine = "mini"
secret_file = "/somewhere/secret"
key_file = "/somewhere/key"

[front]
model = "Qwen/Qwen2.5-14B-Instruct"
layers = 48
meet_port = 47311
http_port = 47312
args = ["--anyone", "--copy-patience", "2"]
"""


def test_a_machine_that_runs_the_front_and_lends_nothing_runs_the_front_only():
    settings = read_settings(FRONT_ONLY)
    assert settings.join == "127.0.0.1:47311" and settings.weights == ("Qwen/Qwen2.5-14B-Instruct",)
    planned = plan(settings, PC)
    assert planned.workers == () and not planned.proposed  # nothing proposed: it said what it runs
    assert planned.front == ("--model", "Qwen/Qwen2.5-14B-Instruct", "--layers", "48", "--meet-port", "47311",
                             "--http-port", "47312", "--anyone", "--copy-patience", "2")


def test_the_front_and_this_machines_units_together():
    units = SETTINGS[SETTINGS.index("[[unit]]"):]
    text = FRONT_ONLY.replace('key_file = "/somewhere/key"\n', 'key_file = "/somewhere/key"\nwhole_models = "D:/models"\n') + units
    planned = plan(read_settings(text), PC)
    assert planned.front and [w.device for w in planned.workers] == ["mini.card", "mini.cpu"]
    assert all("127.0.0.1:47311" in w.args for w in planned.workers)  # they come to the front this machine runs


def test_what_calls_the_entry_from_the_host_reads_its_key_where_the_front_was_given_it():
    """Settings with a front and no ``key_file``, the key set in the environment, were taken by the front and then
    stopped the host as it started: its questions and batches read the key from the file alone, and there was none."""
    from fjotur.host.__main__ import entry_key

    files = {"/somewhere/key": "k3y\n"}
    settings = read_settings(FRONT_ONLY)
    read = entry_key(settings, {"FJOTUR_KEY": "not this one"}, files.__getitem__)
    assert read() == "k3y"
    files["/somewhere/key"] = "a new one\n"  # (the page makes a new key while the host runs)
    assert read() == "a new one"
    no_file = read_settings(FRONT_ONLY.replace('key_file = "/somewhere/key"\n', ""))
    assert no_file.key_file is None and entry_key(no_file, {"FJOTUR_KEY": "from the environment"})() == "from the environment"
    with pytest.raises(SystemExit, match="key of its HTTP entry"):  # neither: said when the host starts
        entry_key(no_file, {})


def test_secrets_come_from_the_files_named_else_the_environment():
    from fjotur.host.__main__ import secrets_for

    files = {"/somewhere/secret": "s3cret\n", "/somewhere/key": "k3y\n"}
    settings = read_settings(FRONT_ONLY)
    assert secrets_for(settings, {}, files.__getitem__) == {"FJOTUR_SECRET": "s3cret", "FJOTUR_KEY": "k3y"}
    worker_only = read_settings(SETTINGS)
    assert secrets_for(worker_only, {"FJOTUR_SECRET": "e"}) == {"FJOTUR_SECRET": "e"}
    with pytest.raises(SystemExit, match="no secret"):
        secrets_for(worker_only, {})
    no_key = read_settings(FRONT_ONLY.replace('key_file = "/somewhere/key"\n', ""))
    with pytest.raises(SystemExit, match="key of its HTTP entry"):
        secrets_for(no_key, {}, files.__getitem__)


def test_a_machine_that_takes_command_jobs_runs_the_job_runner_within_its_memory():
    text = FRONT_ONLY + '\n[commands]\nthreads = 8\nmemory_gib = 40\ncallers = ["research-project", "owner"]\n'
    planned = plan(read_settings(text), MAC)
    assert planned.workers == () and not planned.proposed
    assert planned.jobs == ("work", "--folder", "jobs", "--machine", "mini", "--threads", "8", "--memory-gib", "40",
                            "--callers", "research-project,owner")
    units = SETTINGS[SETTINGS.index("[[unit]]"):].replace('device = "cuda"\n', "").replace("memory_gib = 10", "memory_gib = 20")
    crowded = plan(read_settings(text.replace('key_file = "/somewhere/key"\n', 'key_file = "/somewhere/key"\nwhole_models = "m"\n') + units), MAC)
    assert crowded.jobs is None and crowded.refused[-1][0] == "commands"  # 20 + 40 + 40 > 64


def test_a_whole_unit_can_be_told_to_write_one_token_a_pass():
    planned = plan(read_settings(SETTINGS.replace('threads = "8,16"\n', 'threads = "8,16"\none_token_a_pass = true\n')), PC)
    cpu, card = [w for w in planned.workers if w.unit.name == "cpu"][0], [w for w in planned.workers if w.unit.name == "card"][0]
    assert "--one-token-a-pass" in cpu.args and "--one-token-a-pass" not in card.args


def test_a_driver_can_run_its_meeting_point_as_a_program_of_its_own():
    text = FRONT_ONLY + '\n[pool]\nfolder = "/p"\naddress = "h:47311"\nmeeting_point = "its own"\n'
    planned = plan(read_settings(text), MAC)
    assert planned.meet == ("--port", "47311", "--members", "/p", "--accept-shared-secret")
    assert planned.front[-2:] == ("--meet-at", "127.0.0.1:47311") and "--members" not in planned.front
    inside = plan(read_settings(text.replace('meeting_point = "its own"\n', "")), MAC)
    assert inside.meet is None and "--members" in inside.front  # as before, the way back


def test_a_program_unit_runs_here_or_inside_wsl_and_the_job_service_finds_it_at_the_meeting_point():
    from fjotur.host.__main__ import launch

    pc = read_settings('machine = "pc"\njoin = "100.1.1.1:47311"\nweights = []\ncredential_file = "C:/c.json"\n'
                       '[[unit]]\nname = "programs"\nengine = "program"\nthreads = "8"\nmemory_gib = 24\nfolder = "/home/h/jobs"\n'
                       'wsl = "Ubuntu-24.04"\nwsl_user = "lender"\npython = "/home/h/py/bin/python3.13"\ncode = "/home/h/src"\n'
                       'credential = "/home/h/credential.json"\n')
    worker = plan(pc, PC, {"programs": 5}).workers[0]
    assert worker.module == "fjotur.job" and "--local-port" not in worker.args
    assert worker.unit.does == "commands"  # the page does not count it as a second processor beside pc.cpu
    assert launch(worker, "python")[:9] == ["wsl.exe", "-d", "Ubuntu-24.04", "-u", "lender", "--", "env", "PYTHONPATH=/home/h/src",
                                            "/home/h/py/bin/python3.13"]
    assert worker.args[-2:] == ("--credential-file", "/home/h/credential.json") and "--join" in worker.args
    mac = read_settings('machine = "mbp"\njoin = "h:1"\nweights = []\n[[unit]]\nname = "programs"\nengine = "program"\nfolder = "/j"\n')
    assert launch(plan(mac, MAC).workers[0], "/py")[:3] == ["/py", "-m", "fjotur.job"]
    model = read_settings('machine = "mbp"\njoin = "h:1"\nweights = []\n[[unit]]\nname = "cpu"\nengine = "whole"\n').units[0]
    assert model.does == "model"
    driver = read_settings(FRONT_ONLY + '\n[commands]\nthreads = 8\nmemory_gib = 40\ncallers = ["owner"]\n'
                           '[pool]\nfolder = "/p"\naddress = "h:47311"\nmeeting_point = "its own"\n')
    assert plan(driver, MAC).jobs[-2:] == ("--meet-at", "127.0.0.1:47311")


def _given(words, flag):
    return words[words.index(flag) + 1] if flag in words else None


def test_one_context_in_the_settings_reaches_the_front_and_every_unit_alike():
    units = SETTINGS[SETTINGS.index("[[unit]]"):]
    text = "context = 8192\n" + FRONT_ONLY.replace('key_file = "/somewhere/key"\n',
                                                  'key_file = "/somewhere/key"\nwhole_models = "D:/models"\n') + units
    planned = plan(read_settings(text), PC)
    assert _given(planned.front, "--context") == "8192"
    assert [_given(w.args, "--context") for w in planned.workers] == ["8192", "8192"]
    # a machine that only lends gives its units the same, from its own settings
    member = plan(read_settings("context = 8192\n" + SETTINGS), PC)
    assert [_given(w.args, "--context") for w in member.workers] == ["8192", "8192"]


def test_without_a_context_nothing_is_said_and_each_program_keeps_its_own_default():
    planned = plan(read_settings(FRONT_ONLY), PC)
    assert "--context" not in planned.front
    assert all("--context" not in w.args for w in plan(read_settings(SETTINGS), PC).workers)


def test_the_context_is_said_once_not_also_among_the_fronts_own_words():
    with pytest.raises(ValueError, match="once"):
        read_settings(FRONT_ONLY.replace('args = ["--anyone"', 'args = ["--context", "4096", "--anyone"'))
    for bad in ("0", "-5", '"8192"', "true", "2.5"):
        with pytest.raises(ValueError, match="context"):
            read_settings(f"context = {bad}\n" + SETTINGS)


TWO_CARDS = {**PC, "cards": [{"kind": "cuda", "name": "RTX 4090", "memory_bytes": 24 * GIB, "free_bytes": 23 * GIB},
                             {"kind": "cuda", "name": "RTX 3060", "memory_bytes": 12 * GIB, "free_bytes": 11 * GIB}]}


def test_each_of_several_cards_is_a_unit_of_its_own_and_one_card_keeps_its_name():
    from fjotur.host.plan import lendable

    first, second, cpu = propose(TWO_CARDS)
    assert (first.name, first.device, first.memory_gib) == ("card0", "cuda:0", 22.0)
    assert (second.name, second.device, second.memory_gib) == ("card1", "cuda:1", 10.0) and cpu.name == "cpu"
    assert [w.device for w in plan(Settings("pc", "h:1", ("w",), "D:/m"), TWO_CARDS).workers] == ["pc.card0", "pc.card1", "pc.cpu"]
    found = lendable(TWO_CARDS)
    assert found["card0"]["model"] == "RTX 4090" and found["card1"]["model"] == "RTX 3060" and found["card1"]["device"] == "cuda:1"
    (card, _) = propose(PC)
    assert (card.name, card.device) == ("card", "cuda") and lendable(PC)["card"]["device"] == "cuda"


def test_an_amd_card_is_in_the_stock_but_not_yet_a_unit():
    with_amd = {**PC, "cards": [*PC["cards"], {"kind": "cuda", "maker": "amd", "name": "AMD Radeon RX 9060 XT",
                                               "memory_bytes": 16 * GIB, "free_bytes": 15 * GIB}]}
    assert [unit.name for unit in propose(with_amd)] == [unit.name for unit in propose(PC)]
    from fjotur.host.plan import unused

    assert unused(with_amd) == [{"kind": "amd", "model": "AMD Radeon RX 9060 XT", "memory_total_bytes": 16 * GIB}]  # said to its owner
    assert unused(PC) == [] == unused({})
    nameless = {"cards": [{"kind": "cuda", "maker": "amd", "name": "AMD card 0x7590", "memory_bytes": GIB}, {"kind": "metal", "name": "Apple M4"}]}
    assert unused(nameless) == [{"kind": "amd", "model": None, "memory_total_bytes": GIB}]


def test_a_card_unit_is_held_to_its_own_cards_memory_and_to_a_card_that_is_here():
    settings = Settings("pc", "h:1", ("w",), "D:/m", units=(Unit("card1", "whole", device="cuda:1", memory_gib=16),
                                                              Unit("card0", "whole", device="cuda:0", memory_gib=16),
                                                              Unit("card5", "whole", device="cuda:5", memory_gib=1)))
    assert dict(plan(settings, TWO_CARDS).refused) == {"card1": "lends 16 GiB of a card that has 12.0",
                                                     "card5": "there is no card cuda:5 here"}


def test_each_card_unit_says_its_own_cards_model():
    from fjotur.host.catalog_report import hardware_of
    from fjotur.host.plan import lendable

    found = hardware_of({"pc.card0": "cuda:0", "pc.card1": "cuda:1", "pc.cpu": None}, lendable(TWO_CARDS))
    assert found["pc.card0"]["model"] == "RTX 4090" and found["pc.card1"]["model"] == "RTX 3060"
    assert found["pc.cpu"]["kind"] == "cpu" and "model" not in found["pc.cpu"]  # the processor's own, not a card's
    assert hardware_of({"pc.card": "cuda"}, lendable(PC))["pc.card"]["model"] == "RTX 4070 Ti"


def test_a_unit_on_one_of_several_cards_sees_only_that_card():
    from fjotur.serve import one_card

    environ = {}
    assert one_card("cuda:1", environ) == "cuda" and environ == {"CUDA_DEVICE_ORDER": "PCI_BUS_ID", "CUDA_VISIBLE_DEVICES": "1"}
    environ = {}
    assert one_card("cuda", environ) == "cuda" and one_card(None, environ) is None and environ == {}


def test_a_unit_turned_away_by_the_meeting_point_says_so_while_it_runs_until_it_joins():
    import time as _time

    lines = ["JOINING x\n", "CANNOT JOIN: refused: not a plain name\n"]
    sup = Supervisor({"m.cpu": ["serve"]}, lambda c: FakeProcess(lines), lambda s: None)
    sup.step()
    until = _time.monotonic() + 10  # (its lines are read by a thread of the unit's own: looked at once that has read them)
    while not sup.snapshot()["m.cpu"]["cannot_join"] and _time.monotonic() < until:
        _time.sleep(0.01)
    assert sup.snapshot()["m.cpu"]["cannot_join"] == "refused: not a plain name"
    lines += ["JOINED x\n"]
    sup.workers["m.cpu"].process = FakeProcess(["JOINED x\n"])
    sup._pass_on(sup.workers["m.cpu"], sup.workers["m.cpu"].process)
    assert sup.snapshot()["m.cpu"]["cannot_join"] is None


def test_a_unit_whose_full_name_the_pool_would_not_take_is_refused_saying_so():
    planned = plan(read_settings(SETTINGS.replace('machine = "pc"', 'machine = "' + "m" * 61 + '"')), PC)
    assert planned.workers == () and all("longer than the pool takes" in why for _, why in planned.refused)


def test_the_job_service_says_its_jobs_for_the_host_and_not_for_its_log():
    said = []
    sup = Supervisor({"jobs": ["jobs"]}, lambda c: FakeProcess([]), said.append)
    sup.step()
    worker = sup.workers["jobs"]
    worker.process = FakeProcess(['JOBS NOW {"running": 1, "queued": 6, "memory_bytes": 9126805504}\n', "JOB a/b RUNNING\n"])
    sup._pass_on(worker, worker.process)
    assert sup.snapshot()["jobs"]["jobs_now"] == {"running": 1, "queued": 6, "memory_bytes": 9126805504}
    assert not any("JOBS NOW" in line for line in said) and any("JOB a/b RUNNING" in line for line in said)
    assert sup.snapshot()["jobs"]["last"] == ["JOB a/b RUNNING"]  # where it ends, why is looked for in its last lines
