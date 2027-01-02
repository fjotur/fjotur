"""A pool of two real hosts on this machine, each started by its own command as its service starts it: what is put
together only there (``host.__main__``: the meeting point, the front, the job service, the page) is there and answers.
No model is computed: what is looked at is that every part starts, and that the two find each other."""

import fnmatch
import json
import os
import pathlib
import re
import signal
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

import pytest

from fjotur.models import catalog
from fjotur.new_pool import make_pool
from fjotur.only_the_owners import BY_ITSELF, FILES, FOLDERS

pytest.importorskip("transformers")  # what a front reads a model's texts with: there where Fjotur is installed whole

ROOT = pathlib.Path(__file__).resolve().parent.parent
MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
WAIT_S = 90.0


def free_ports(count: int) -> list[int]:
    held = [socket.create_server(("127.0.0.1", 0)) for _ in range(count)]
    try:
        return [each.getsockname()[1] for each in held]
    finally:
        for each in held:
            each.close()


class Machine:
    def __init__(self, folder: pathlib.Path, page: int):
        self.folder, self.page, self.settings, self.process = folder, page, folder / "settings" / "host.toml", None
        self.said = folder / "said.txt"
        self.env = {**os.environ, "HOME": str(folder / "home"), "USERPROFILE": str(folder / "home"), "FJOTUR_SETTINGS": str(self.settings),
                    "PYTHONPATH": str(ROOT / "src"), "PYTHONUNBUFFERED": "1", "HF_HUB_OFFLINE": "1"}
        for part in ("home", "settings", "models"):
            (folder / part).mkdir(parents=True)

    def own(self, text: str, more: str = "") -> None:
        """Its settings, with a page and a folder of models of its own."""
        self.settings.write_text(f"page_port = {self.page}\nmodels_folder = {json.dumps(str(self.folder / 'models'))}\n{text}{more}", encoding="utf-8")

    def command(self, *words: str, given: str = "") -> str:
        done = subprocess.run([sys.executable, "-c", "import sys; from fjotur.app import main; sys.exit(main(sys.argv[1:]))", *words],
                              env=self.env, cwd=self.folder, input=given, capture_output=True, text=True, timeout=120)
        assert done.returncode == 0, done.stdout + done.stderr
        return done.stdout

    def start(self) -> None:
        with open(self.said, "ab") as said:
            self.process = subprocess.Popen([sys.executable, "-m", "fjotur.host", "run", "--settings", str(self.settings)], env=self.env,
                                            cwd=self.folder, stdin=subprocess.PIPE, stdout=said, stderr=subprocess.STDOUT)

    def end(self) -> None:
        if self.process is None:
            return
        self.process.stdin.close()  # as it ends where no service keeps it: the end of its input
        try:
            self.process.wait(60)
        except subprocess.TimeoutExpired:
            self.process.send_signal(signal.SIGKILL if hasattr(signal, "SIGKILL") else signal.SIGTERM)
            raise

    def reads(self, path: str, method: str = "GET"):
        kept = json.loads((self.settings.parent / "secrets" / "page-token.json").read_text(encoding="utf-8"))
        asked = urllib.request.Request(f"http://127.0.0.1:{kept['port']}{path}", method=method, data=b"{}" if method != "GET" else None,
                                       headers={"X-Fjotur-Token": kept["token"], "Content-Type": "application/json"})
        try:
            return json.loads(urllib.request.urlopen(asked, timeout=20).read())
        except urllib.error.HTTPError as error:
            return json.loads(error.read())

    def until(self, what, looked) -> object:
        """What ``looked`` finds, once it finds anything; a host that ended, or never comes to it, is said with its words."""
        end = time.monotonic() + WAIT_S
        while time.monotonic() < end:
            assert self.process.poll() is None, f"{what}: its host ended\n{self.words()}"
            try:
                if found := looked():
                    return found
            except (OSError, ValueError, KeyError):
                pass
            time.sleep(0.25)
        raise AssertionError(f"{what}: not in {WAIT_S:.0f} s\n{self.words()}")

    def words(self) -> str:
        return self.said.read_text(encoding="utf-8", errors="replace")[-4000:]


@pytest.fixture
def two(tmp_path):
    meet, http, *pages = free_ports(4)
    driver, member = Machine(tmp_path / "driver", pages[0]), Machine(tmp_path / "member", pages[1])
    make_pool(driver.settings, machine="first", model=catalog.shipped()[MODEL], address="127.0.0.1", network="home network")
    text = driver.settings.read_text(encoding="utf-8")
    assert text.count("47311") and text.count("http_port = 47312") == 1
    driver.own(text.replace("47311", str(meet)).replace("http_port = 47312", f"http_port = {http}"))
    try:
        yield driver, member, http
    finally:
        for machine in (member, driver):
            machine.end()


def test_the_host_that_drives_a_pool_and_the_one_that_joins_it_start_and_find_each_other(two):
    driver, member, http = two
    driver.start()
    driver.until("its page", lambda: driver.reads("/api/status").get("machine") == "first")
    parts = lambda: driver.reads("/api/status")["processes"]  # noqa: E731
    driver.until("its parts", lambda: all((parts().get(name) or {}).get("state") == "running" for name in ("front", "meet")))
    key = (driver.settings.parent / "secrets" / "key").read_text(encoding="utf-8").strip()
    asked = urllib.request.Request(f"http://127.0.0.1:{http}/v1/models", headers={"Authorization": f"Bearer {key}"})
    assert MODEL in driver.until("its entry", lambda: urllib.request.urlopen(asked, timeout=10).read().decode())

    invite = re.search(r"fj1\.[^\s`]+", driver.command("invite", "second"))[0]
    member.command("join", "--no-install", "--yes", given=invite + "\n")
    joined = re.sub(r"(?ms)^\[\[unit\]\].*?(?=^\[|\Z)", "", member.settings.read_text(encoding="utf-8")).rstrip()
    member.own(joined, '\n\n[[unit]]\nname = "cpu"\nengine = "whole"\nthreads = "1,1"\nmemory_gib = 1\n')  # whatever this machine is, it lends little
    member.start()
    member.until("its page", lambda: member.reads("/api/status").get("machine") == "second")
    assert set(driver.until("the other in its pool", lambda: "second" in (m := driver.reads("/api/pool")["machines"]) and m)) == {"first", "second"}
    assert member.until("the pool, as the other sees it", lambda: "first" in member.reads("/api/pool").get("machines", {}))

    # A model downloaded for later: this machine and the other fetch it, and nothing is started again or served anew.
    later, began = "Qwen/Qwen2.5-1.5B-Instruct", driver.words().count("\nWORKER front")
    said = driver.reads(f"/api/models/{urllib.parse.quote(later, safe='')}/download", "POST")
    assert said == {"models": [MODEL], "restarting": False}
    assert set(driver.until("the files its front reads by", lambda: driver.reads("/api/status")["models"].get(later))) >= {"front"}
    driver.until("what it downloads for later", lambda: driver.reads("/api/status").get("downloads") == [later])
    assert set(member.until("the other's files of it", lambda: member.reads("/api/status")["models"].get(later))) == {"whole"}
    assert driver.reads(f"/api/models/{urllib.parse.quote(later, safe='')}", "DELETE") == {"models": [MODEL], "restarting": False}
    driver.until("nothing downloaded for later", lambda: driver.reads("/api/status").get("downloads") == [])
    member.until("the other letting it go", lambda: later not in member.reads("/api/status")["models"])
    assert parts()["front"]["state"] == "running" and driver.words().count("\nWORKER front") == began and driver.process.poll() is None
    for machine in two[:2]:  # nothing either said is a fault
        assert "Traceback" not in machine.words(), machine.words()

    # What they leave beside their settings, in a folder of their owner's choosing that others may come into, is all known by name
    # (``only_the_owners``: a file added there is added to it) and closed to every other account.
    member.command("leave", "--no-uninstall")  # (no service was installed, and one of this account's own is not to be stopped)
    driver.until("what the front says of itself", lambda: (driver.settings.parent / "front-alive.json").exists())
    for machine in two[:2]:
        kept = [path for path in machine.settings.parent.iterdir() if not path.name.endswith((".part", ".partial"))]  # (being written)
        named = lambda path: path.name in (*FOLDERS, *BY_ITSELF) if path.is_dir() else any(  # noqa: E731
            fnmatch.fnmatch(path.name, name) for name in ("host.toml", "host.toml.*", *FILES))
        assert not [path.name for path in kept if not named(path)]
        assert os.name != "posix" or not [f"{path.name} {path.stat().st_mode & 0o777:o}" for path in kept if path.stat().st_mode & 0o077]
        assert {"host.toml", "status.json", "secrets"} <= {path.name for path in kept}
