import json
import pathlib
import zlib

from fjotur.host.way_in import PageToken
from fjotur.tray import mark
from fjotur.tray.host import LocalHost
from fjotur.tray.menu import Menu, shown, state_of
from fjotur.tray.words import language, words_for

WORDS = words_for(["zh-TW"])


class Host:
    def __init__(self, status=None, age=1.0, pool=None, pool_age=1.0, entry=None):
        self._status, self._age, self._pool, self._pool_age, self._entry = status, age, pool, pool_age, entry
        self.did = []

    def status(self):
        return self._status, (self._age if self._status is not None else None)

    def pool(self):
        return self._pool, (self._pool_age if self._pool is not None else None)

    def page(self):
        return "http://127.0.0.1:47315/"

    def entry(self):
        return self._entry

    def pause(self):
        self.did.append("pause")

    def resume(self):
        self.did.append("resume")


DRIVER = {"machine": "mini", "driver": True, "role": "owner", "paused": False, "yielding": {"held": False}, "lent": {}}
MEMBER = {"machine": "pc", "driver": False, "role": "owner", "join": "100.1.2.3:47311", "paused": False,
          "yielding": {"held": False}, "lent": {"pc.cpu": {}, "pc.card": {}}}
POOL = {"via": "mini", "models": {"Qwen/Qwen4-35B-A3B": {"devices": ["pc.cpu", "pc.card"], "working": False,
                                                          "warmth": {"state": "warm"}}}}


def labels(s):
    return [i.label for i in s.items if i.label]


def test_the_line_says_the_state_and_the_model_the_pool_serves_and_the_driver_offers_its_api_address():
    s = shown(Host(DRIVER, pool=POOL, entry="http://127.0.0.1:47312/v1"), WORDS)
    assert s.line == "閒置 · Qwen4-35B-A3B" and not s.faded
    assert labels(s) == ["閒置 · Qwen4-35B-A3B", "打開網頁", "複製 API 位址", "暫停提供", "結束"]
    assert s.items[0].key is None  # the status line is only read


def test_a_member_has_no_api_address_and_computes_while_the_pool_works_on_its_units():
    working = {"models": {"Qwen/Qwen4-35B-A3B": {**POOL["models"]["Qwen/Qwen4-35B-A3B"], "working": True}}, "via": "mini"}
    s = shown(Host(MEMBER, pool=working), WORDS)
    assert s.state == "computing" and s.line == "運算中 · Qwen4-35B-A3B" and not s.faded
    assert "複製 API 位址" not in labels(s)
    cold = {"models": {"Qwen/Qwen4-35B-A3B": {**working["models"]["Qwen/Qwen4-35B-A3B"], "warmth": {"state": "cold"}}}}
    assert state_of(MEMBER, 1.0, cold) == "idle"  # placed but let go holds nothing, so works on nothing


def test_paused_yielded_and_offline_fade_the_icon_and_paused_offers_to_resume():
    paused = shown(Host({**MEMBER, "paused": True}, pool=POOL), WORDS)
    assert (paused.state, paused.faded) == ("paused", True) and "恢復提供" in labels(paused) and "暫停提供" not in labels(paused)
    yielded = shown(Host({**MEMBER, "yielding": {"held": True}}, pool=POOL), WORDS)
    assert (yielded.state, yielded.faded) == ("yielded", True)
    for host in (Host(None), Host(MEMBER, age=60.0, pool=POOL)):  # no report, or one too old: the host is not running
        gone = shown(host, WORDS)
        assert (gone.state, gone.faded, gone.line) == ("offline", True, "離線")


def test_a_member_that_has_not_heard_from_the_driver_says_so_by_its_name():
    assert shown(Host(MEMBER, pool=POOL, pool_age=90.0), WORDS).line == "連不到 mini"
    assert shown(Host(MEMBER), WORDS).line == "連不到 100.1.2.3:47311"  # never reached: the address it joins
    supplier = shown(Host({**MEMBER, "role": "supplier"}), WORDS)  # a role not shown the pool is not told it is missing
    assert supplier.line == "閒置"


def test_each_choice_does_what_the_host_already_offers():
    host, said = Host(DRIVER, pool=POOL, entry="http://127.0.0.1:47312/v1"), []
    menu = Menu(host, WORDS, copy=lambda t: said.append(("copy", t)), open_page=lambda u: said.append(("open", u)),
                quit=lambda: said.append(("quit",)))
    for key in ("open", "copy", "pause", "resume", "quit"):
        menu.choose(key)
    assert said == [("open", "http://127.0.0.1:47315/"), ("copy", "http://127.0.0.1:47312/v1"), ("quit",)]
    assert host.did == ["pause", "resume"]


def test_the_words_follow_the_systems_language_and_english_otherwise():
    assert [language([t]) for t in ("zh-TW", "zh_Hant_HK", "zh-Hant", "zh-Hans-CN", "zh-CN", "ja-JP", "en-GB", "fr-FR")] == \
        ["zh-Hant", "zh-Hant", "zh-Hant", "zh-Hans", "zh-Hans", "ja", "en", "en"]
    assert language(["fr-FR", "ja-JP"]) == "ja" and language([]) == "en"
    words = json.loads((pathlib.Path(mark.__file__).with_name("words.json")).read_text(encoding="utf-8"))
    assert all(set(each) == set(words["en"]) for each in words.values())  # every language says everything


def test_the_local_host_reads_the_settings_folder_and_pauses_by_the_hosts_own_file(tmp_path):
    settings = tmp_path / "host.toml"
    settings.write_text('machine = "mini"\njoin = "127.0.0.1:47311"\nweights = []\npage_port = 47999\n'
                        '[front]\nmodel = "m"\nlayers = 2\nmeet_port = 47311\nhttp_port = 47400\n', encoding="utf-8")
    (tmp_path / "status.json").write_text(json.dumps({"at": 100.0, "paused": False}), encoding="utf-8")
    host = LocalHost(settings, clock=lambda: 103.0)
    assert host.status() == ({"at": 100.0, "paused": False}, 3.0) and host.pool() == (None, None)
    assert host.page() == "http://127.0.0.1:47999/"  # no host ran here yet
    PageToken(settings, 47999, boot="b")
    assert host.page() == (tmp_path / "secrets" / "open-page.html").resolve().as_uri() and host.entry() == "http://127.0.0.1:47400/v1"
    host.pause()
    assert (tmp_path / "pause").exists()
    host.resume()
    assert not (tmp_path / "pause").exists()


def _alphas(data: bytes, size: int) -> list[int]:
    length = int.from_bytes(data[33:37], "big")  # the image data's chunk follows the 8-byte signature and the header's
    raw = zlib.decompress(data[41:41 + length])
    rows = [raw[r * (1 + 4 * size) + 1:(r + 1) * (1 + 4 * size)] for r in range(size)]
    return [row[4 * i + 3] for row in rows for i in range(size)]


def test_the_mark_is_drawn_as_a_png_of_the_size_asked_and_fades_by_its_opacity():
    data = mark.png(16)
    assert data[:8] == b"\x89PNG\r\n\x1a\n" and int.from_bytes(data[16:20], "big") == 16
    assert max(_alphas(data, 16)) == 255 and min(_alphas(data, 16)) == 0
    assert max(_alphas(mark.png(16, opacity=mark.FADED_OPACITY), 16)) == round(255 * mark.FADED_OPACITY)


def test_the_icon_is_started_at_login_only_and_the_host_again_whenever_it_ends():
    from fjotur.host.service import HOST_PROCESS, Job, launchd_plist, windows_task_xml
    import plistlib

    host = Job("fjotur host", "py", ("-m", "fjotur.host"), "w", alone=HOST_PROCESS)
    icon = Job("fjotur tray", "py", ("-m", "fjotur.tray"), "w", stays=False, what="fjotur's icon")
    assert (host.label, icon.label) == ("fjotur.host", "fjotur.tray")
    kept, shown = plistlib.loads(launchd_plist(host)), plistlib.loads(launchd_plist(icon))
    assert kept["KeepAlive"] is True and "LimitLoadToSessionType" not in kept
    assert shown["KeepAlive"] is False and shown["LimitLoadToSessionType"] == "Aqua"  # quitting it holds; only with a screen
    assert "<TimeTrigger>" in windows_task_xml(host, "PC\\me", "2026-12-09T16:00:00")
    task = windows_task_xml(icon, "PC\\me", "2026-12-09T16:00:00")
    assert "<TimeTrigger>" not in task and "<LogonTrigger>" in task and "fjotur tray: fjotur's icon" in task


def test_installing_the_icon_on_a_mac_is_not_refused_by_the_host_already_running(tmp_path):
    from fjotur.host.service import HOST_PROCESS, Job, Launchd

    said = []

    def run(words):
        said.append(words)
        if words[0] == "pgrep":
            return "4242\n"  # the host runs
        if words[:2] == ["launchctl", "print"]:
            raise SystemExit("not loaded")
        return ""

    agents = Launchd(run, agents=tmp_path, uid=501, app=tmp_path / "Fjotur.app")
    agents.install(Job("fjotur tray", "py", ("-m", "fjotur.tray"), "w", stays=False))
    assert (tmp_path / "fjotur.tray.plist").exists() and ["launchctl", "bootstrap", "gui/501", str(tmp_path / "fjotur.tray.plist")] in said
    try:
        agents.install(Job("fjotur host", "py", ("-m", "fjotur.host"), "w", alone=HOST_PROCESS))
        raise AssertionError("a second host was installed beside one already running")
    except SystemExit as e:
        assert "a machine has one host" in str(e) and "another user" in str(e) and "brunna" not in str(e)  # read by strangers


def test_a_machine_not_lending_says_why_in_place_of_the_model():
    battery = shown(Host({**MEMBER, "yielding": {"held": True, "for": "on_battery"}}, pool=POOL), WORDS)
    assert battery.line == "暫時不借 · 正在用電池"
    unknown = shown(Host({**MEMBER, "yielding": {"held": True, "for": "something new"}}, pool=POOL), WORDS)
    assert unknown.line == "暫時不借"
    silent = shown(Host({**MEMBER, "yielding": {"held": True}}, pool=POOL), WORDS)
    assert silent.line == "暫時不借"
