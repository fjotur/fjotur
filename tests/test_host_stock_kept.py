import json
import subprocess
import types

import pytest

from fjotur.host import __main__ as host

WHOLE = {"processor": {"memory_bytes": 64 * 2**30}, "cards": [], "engines": [], "problems": [], "incomplete": []}


def ran(stdout="", returncode=0, stderr="", raises=None):
    def run(words, **_):
        if raises:
            raise raises
        return types.SimpleNamespace(stdout=stdout, returncode=returncode, stderr=stderr)

    return run


def test_a_whole_stock_is_kept(tmp_path):
    kept = tmp_path / "stock.json"
    assert host.take_stock(False, kept, run=ran(json.dumps(WHOLE))) == WHOLE
    assert json.loads(kept.read_text())["processor"] == WHOLE["processor"]


@pytest.mark.parametrize("run", [ran(raises=subprocess.TimeoutExpired("inventory", 600)), ran(returncode=1, stderr="Traceback"),
                                 ran("not json")])
def test_a_failed_stock_starts_from_the_one_kept(tmp_path, run):
    kept, said = tmp_path / "stock.json", []
    host.take_stock(False, kept, run=ran(json.dumps(WHOLE)))
    assert host.take_stock(False, kept, say=said.append, run=run) == WHOLE
    assert "starting from the stock kept" in said[0]


def test_a_partial_stock_starts_from_the_one_kept_and_does_not_replace_it(tmp_path):
    kept, said = tmp_path / "stock.json", []
    host.take_stock(False, kept, run=ran(json.dumps(WHOLE)))
    partial = {**WHOLE, "cards": [], "incomplete": ["cards"], "problems": ["the cards could not be asked: timed out"]}
    assert host.take_stock(False, kept, say=said.append, run=ran(json.dumps(partial))) == WHOLE
    assert "cards" in said[0] and json.loads(kept.read_text())["incomplete"] == []


def test_a_partial_stock_with_none_kept_is_used_as_it_is(tmp_path):
    partial = {**WHOLE, "incomplete": ["cards"]}
    said = []
    assert host.take_stock(False, tmp_path / "stock.json", say=said.append, run=ran(json.dumps(partial))) == partial
    assert not (tmp_path / "stock.json").exists() and "no whole stock" in said[0]


def test_no_stock_and_none_kept_stops_the_host(tmp_path):
    with pytest.raises(SystemExit, match="did not end in 600"):
        host.take_stock(False, tmp_path / "stock.json", run=ran(raises=subprocess.TimeoutExpired("inventory", 600)))


def test_the_built_stock_is_kept_apart():
    assert host.kept_stock_file(host.pathlib.Path("/x"), True).name != host.kept_stock_file(host.pathlib.Path("/x"), False).name
