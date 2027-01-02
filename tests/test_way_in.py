import io
import json
import os
import stat
import sys

import pytest

from fjotur.app import main
from fjotur.host.way_in import PageToken, address, opening, token_file


def test_the_token_is_kept_while_the_host_starts_again_and_only_its_owner_can_read_it(tmp_path):
    settings = tmp_path / "host.toml"
    first = PageToken(settings, 47315).token
    assert PageToken(settings, 47315).token == first and len(first) >= 32
    assert json.loads(token_file(settings).read_text())["port"] == 47315
    if sys.platform != "win32":
        assert stat.S_IMODE(token_file(settings).stat().st_mode) == 0o600


def test_a_token_another_may_have_had_is_not_kept(tmp_path):
    settings = tmp_path / "host.toml"
    token_file(settings).parent.mkdir()
    token_file(settings).write_text(json.dumps({"token": "served-to-whoever-asked", "port": 47315}))  # as 1.11.1 wrote it
    first = PageToken(settings, 47315).token
    assert first != "served-to-whoever-asked"
    token_file(settings).write_text("not json")
    assert PageToken(settings, 47315).token not in (first, "not json")


def test_a_port_anothers_for_a_while_opens_with_a_new_token_and_one_held_for_a_moment_does_not(tmp_path):
    now, taken = [0.0], [True]

    def server(token):
        if taken[0]:
            raise OSError("in use")
        return token

    for waited, changed in ((10.0, False), (40.0, True)):
        page = PageToken(tmp_path / "host.toml", 47315, clock=lambda: now[0])
        before, taken[0] = page.token, True
        with pytest.raises(OSError):
            page.open(server)
        now[0] += waited
        taken[0] = False
        opened = page.open(server)
        assert (opened != before) is changed and json.loads(token_file(tmp_path / "host.toml").read_text())["token"] == opened


def test_the_browser_is_handed_a_file_and_the_token_only_inside_it(tmp_path):
    settings = tmp_path / "a folder" / "host.toml"
    assert opening(settings, 47315) == address(settings, 47315) == "http://127.0.0.1:47315/"  # no host has run yet
    token = PageToken(settings, 47315).token
    handed = opening(settings, 47315)
    file = settings.parent / "secrets" / "open-page.html"
    assert handed == file.resolve().as_uri() and token not in handed and " " not in handed
    assert f'location.replace("http://127.0.0.1:47315/#token={token}")' in file.read_text()
    if os.name != "nt":
        assert stat.S_IMODE(file.stat().st_mode) == 0o600


def test_open_says_the_token_only_where_asked_for_an_address_to_paste(tmp_path):
    settings = tmp_path / "host.toml"
    token, opened = PageToken(settings, 47315).token, []
    here = dict(page_answers=lambda port: True, listening=lambda port: True, open_page=lambda url: opened.append(url) or True, system="Darwin", environ={})
    said = io.StringIO()
    assert main(["open", "--settings", str(settings)], out=said, **here) == 0
    assert token not in said.getvalue() and opened == [opening(settings, 47315)]
    assert main(["open", "--no-browser", "--settings", str(settings)], out=said, **here) == 0
    assert f"http://127.0.0.1:47315/#token={token}" in said.getvalue() and len(opened) == 1


@pytest.mark.parametrize("terminal", [True, False])
def test_the_installers_last_words_hold_the_token_only_on_a_terminal(tmp_path, terminal):
    class Out(io.StringIO):
        def isatty(self):
            return terminal

    settings, said = tmp_path / "host.toml", Out()
    token = PageToken(settings, 47315).token
    assert main(["setup", "--no-browser", "--settings", str(settings)], out=said, page_answers=lambda port: True, listening=lambda port: True) == 0
    assert "http://127.0.0.1:47315/" in said.getvalue() and (token in said.getvalue()) is terminal
    assert ("fjotur open --no-browser" in said.getvalue()) is not terminal


@pytest.mark.parametrize("terminal", [True, False])
def test_open_where_no_browser_can_be_in_front_of_its_owner_says_the_address_and_waits_for_its_host(tmp_path, terminal):
    class Out(io.StringIO):
        def isatty(self):
            return terminal

    settings, said, opened, waited = tmp_path / "host.toml", Out(), [], []
    token = PageToken(settings, 47315).token
    assert main(["open", "--wait", "--settings", str(settings)], out=said, system="Linux", environ={}, sleep=waited.append,
                page_answers=lambda port: len(waited) > 3, listening=lambda port: True, open_page=opened.append) == 0
    assert len(waited) == 4 and opened == [] and "http://127.0.0.1:47315/" in said.getvalue()
    assert (token in said.getvalue()) is terminal and ("--no-browser" in said.getvalue()) is not terminal
