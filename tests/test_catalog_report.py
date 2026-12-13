import json

import pytest

from fjotur.host import catalog_report
from fjotur.host.catalog_report import ReportFailed, build, hardware_of, os_name, run, standard_ask

# What a pool of two machines says of itself, with what must never be shared in it: names that hold a person's, an
# address, a path, a key, and the text of the answer.
MACHINES = {
    "alices-macbook": {"os": "macOS 26", "hardware": {"alices-macbook.cpu": {"kind": "mac", "model": "Apple M4 Pro",
                                                                             "memory_total_bytes": 64 * 2**30, "threads": 14}}},
    "bobs-pc": {"os": "Windows 11", "hardware": {"bobs-pc.card": {"kind": "nvidia", "model": "NVIDIA GeForce RTX 4070 Ti",
                                                                  "memory_total_bytes": 12 * 2**30},
                                                 "bobs-pc.cpu": {"kind": "cpu", "model": "12th Gen Intel(R) Core(TM) i7-12700K",
                                                                 "memory_total_bytes": 32 * 2**30, "threads": 20}},
                "join": "100.64.0.9:47311", "models_folder": "/Users/alice/secret-folder", "key": "sk-the-pool-key"},
}
ANSWER = {"text": "A bridge carries the weight of the cars by ... (Alice asked this at 100.64.0.9)", "model": "Qwen/Qwen2.5-14B-Instruct",
          "model_revision": "3680d0ca4103", "finish_reason": "length", "interrupted": None,
          "served_by": {"layers": [{"device": "alices-macbook.cpu", "first": 1, "last": 30},
                                   {"device": "bobs-pc.card", "first": 31, "last": 48}], "helpers": ["bobs-pc.cpu"]},
          "metrics": {"first_token_ms": 400, "total_ms": 10_600, "input_tokens": 40, "output_tokens": 256}}


def test_the_report_has_only_the_chosen_fields_and_nothing_that_names_a_person_a_place_or_a_secret():
    report = build(ANSWER, MACHINES, "1.2.0")
    text = json.dumps(report)
    for never in ("alice", "bob", "100.104", "/Users", "secret-folder", "sk-the-pool-key", "Alice asked", "47311", "tailscale"):
        assert never not in text.lower(), never
    assert set(report) == {"format", "fjotur", "test", "machines", "devices", "speed", "answer_sha256"}
    assert report["machines"] == 2 and [d["device"] for d in report["devices"]] == [1, 2, 3]
    first, second, helper = report["devices"]
    assert first == {"device": 1, "kind": "mac", "model": "Apple M4 Pro", "memory_gb": 64, "threads": 14, "os": "macOS 26",
                     "layers": [1, 30], "helper": False}
    assert second["kind"] == "nvidia" and second["layers"] == [31, 48] and second["os"] == "Windows 11"
    assert helper["helper"] and helper["layers"] is None
    assert report["speed"] == {"read_tokens_per_s": 100.0, "write_tokens_per_s": 25.0, "input_tokens": 40, "output_tokens": 256}
    assert report["test"]["temperature"] == 0 and report["test"]["max_tokens"] == 256 and len(report["answer_sha256"]) == 64
    assert build(dict(ANSWER), MACHINES, "1.2.0")["answer_sha256"] == report["answer_sha256"]  # the same text, the same hash


def test_a_test_cut_short_is_refused_not_half_shared():
    held = {**ANSWER, "interrupted": {"why": "no device", "held_for": {"bobs-pc": "input"}}}
    with pytest.raises(ReportFailed) as raised:
        build(held, MACHINES, "1.2.0")
    assert raised.value.code == "yielded" and raised.value.next_step


def test_the_largest_standard_model_served_is_tested_and_none_is_said():
    assert standard_ask(["Qwen/Qwen2.5-1.5B-Instruct", "Qwen/Qwen2.5-14B-Instruct"])["model"] == "Qwen/Qwen2.5-14B-Instruct"
    small = standard_ask(["Qwen/Qwen2.5-1.5B-Instruct"])
    assert small == {"model": "Qwen/Qwen2.5-1.5B-Instruct", "prompt": catalog_report.PROMPT, "max_tokens": 256, "temperature": 0}
    with pytest.raises(ReportFailed) as raised:
        standard_ask(["Qwen/Qwen2.5-0.5B-Instruct"])
    assert raised.value.code == "no_standard_model"


def test_the_system_is_said_as_people_say_it():
    assert os_name("Darwin", mac_release="26.0.1") == "macOS 26"
    assert os_name("Windows", windows_version="10.0.22631") == "Windows 11"  # Windows 11 still says release 10
    assert os_name("Windows", windows_version="10.0.19045") == "Windows 10"
    assert os_name("Linux", os_release={"NAME": "Ubuntu", "VERSION_ID": "24.04", "PRETTY_NAME": "x"}) == "Ubuntu 24.04"


def test_each_lent_unit_is_matched_to_what_it_runs_on():
    lendable = {"card": {"kind": "nvidia", "model": "RTX", "memory_total_bytes": 1}, "cpu": {"kind": "cpu", "model": "i7", "memory_total_bytes": 2, "threads": 8}}
    assert hardware_of({"pc.card": "cuda", "pc.cpu": None}, lendable) == {"pc.card": lendable["card"], "pc.cpu": lendable["cpu"]}


def test_running_the_test_asks_once_waits_and_reports():
    states, asked = iter(["running", "running", "done"]), []
    report = run(lambda ask: asked.append(ask) or "ask-1", lambda job: next(states), lambda job: ANSWER,
                 ["Qwen/Qwen2.5-14B-Instruct"], lambda: MACHINES, "1.2.0", clock=lambda: 0.0)
    assert asked[0]["temperature"] == 0 and report["devices"][0]["kind"] == "mac"
    with pytest.raises(ReportFailed) as raised:
        run(lambda ask: "ask-2", lambda job: "lost", lambda job: ANSWER, ["Qwen/Qwen2.5-14B-Instruct"], lambda: MACHINES, "1.2.0",
            clock=lambda: 0.0)
    assert raised.value.code == "yielded"


def test_the_command_prints_the_hosts_report_and_says_why_there_is_none(tmp_path):
    import io

    from fjotur.app import main
    from fjotur.mcp import ToolFailed

    class Host:
        def __init__(self, answer):
            self.answer, self.calls = answer, []

        def call(self, method, path, body=None, timeout=None):
            self.calls.append((method, path))
            if isinstance(self.answer, Exception):
                raise self.answer
            return self.answer

    out, host = io.StringIO(), Host({"format": 1, "answer_sha256": "ab"})
    assert main(["catalog", "--settings", str(tmp_path / "host.toml")], environ={}, out=out, home=tmp_path, host=host) == 0
    assert host.calls == [("POST", "/api/catalog/report")] and '"answer_sha256": "ab"' in out.getvalue()
    out = io.StringIO()
    failed = Host(ToolFailed("yielded", "the test was cut short", "run it again"))
    assert main(["catalog", "--settings", str(tmp_path / "host.toml")], environ={}, out=out, home=tmp_path, host=failed) == 1
    assert "cut short" in out.getvalue() and "run it again" in out.getvalue()


def test_what_the_driver_lends_to_command_jobs_runs_on_its_processor():
    from fjotur.host.catalog_report import hardware_of

    lendable = {"cpu": {"kind": "mac", "model": "Apple M4", "memory_total_bytes": 64 * 2**30, "threads": 10}}
    assert hardware_of({"mini.commands": None}, lendable) == {"mini.commands": {"kind": "mac", "model": "Apple M4",
                                                                                "memory_total_bytes": 64 * 2**30, "threads": 10}}
