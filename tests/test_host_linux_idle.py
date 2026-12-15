"""The owner's input on Linux, asked of the desktop over the session bus."""

import pathlib


def test_linux_idle_is_asked_of_gnome_then_kde_and_the_one_that_answered_first_after():
    from fjotur.host.owner import LinuxIdle

    answers = {"org.gnome.Mutter.IdleMonitor": None, "org.kde.screensaver": 4500}
    asked = []

    def call(name, *rest):
        asked.append(name)
        return answers[name]

    idle = LinuxIdle(call)
    assert idle.seconds() == 4.5 and idle.said_by == "kde"
    asked.clear()
    assert idle.seconds() == 4.5 and asked == ["org.kde.screensaver"]
    answers.update({"org.kde.screensaver": None, "org.gnome.Mutter.IdleMonitor": 120000})
    assert idle.seconds() == 120.0 and idle.said_by == "gnome"


def test_linux_with_no_desktop_answering_cannot_tell_and_holds_nothing():
    from fjotur.host.owner import LinuxIdle, Yielding

    idle = LinuxIdle(lambda *where: None)
    assert idle.seconds() is None and idle.said_by is None
    assert Yielding(idle, 60, 600, pathlib.Path("/nonexistent/pause")).look() is False


def test_the_session_bus_is_the_environment_s_or_systemd_s_for_a_host_started_before_any_login():
    from fjotur.host.owner import session_bus_address

    assert session_bus_address({}, lambda: 1000) == "unix:path=/run/user/1000/bus"
    assert session_bus_address({"DBUS_SESSION_BUS_ADDRESS": "unix:path=/x"}, lambda: 1000) == "unix:path=/x"


def test_a_session_bus_not_there_is_tried_again_only_after_a_while():
    from fjotur.host.owner import SessionBus

    now = [0.0]
    bus = SessionBus(lambda: "unix:path=/nonexistent/bus", clock=lambda: now[0], retry=30, library="libdbus-none.so")
    loads = []
    bus._load = lambda: loads.append(now[0])  # no libdbus: nothing answers
    assert bus.call("a", "/a", "a", "A") is None and bus.call("a", "/a", "a", "A") is None and loads == [0.0]
    now[0] = 31.0
    assert bus.call("a", "/a", "a", "A") is None and loads == [0.0, 31.0]


def test_full_screen_on_linux_cannot_be_told_in_a_wayland_session_or_with_no_display():
    from fjotur.host.owner import FullScreen, X11FullScreen

    for environment in ({"WAYLAND_DISPLAY": "wayland-0", "DISPLAY": ":0"}, {}, None):
        check = X11FullScreen(lambda: environment, library="libxcb-none.so")
        check._load = lambda: (_ for _ in ()).throw(AssertionError("no X server is asked"))  # noqa: E731
        assert check() is None and FullScreen(check).now() is None


def test_the_session_s_display_is_looked_for_again_only_after_a_while():
    from fjotur.host.owner import X11FullScreen

    now, asked = [0.0], []
    check = X11FullScreen(lambda: asked.append(now[0]) or {}, clock=lambda: now[0], retry=30)
    assert check() is None and check() is None and asked == [0.0]
    now[0] = 30.0
    assert check() is None and asked == [0.0, 30.0]


def test_the_user_s_environment_is_read_from_their_systemd_and_none_where_it_cannot_be():
    from fjotur.host.owner import user_environment

    assert user_environment(lambda words: "DISPLAY=:0\nXAUTHORITY=/run/user/1000/gdm/Xauthority\n") == \
        {"DISPLAY": ":0", "XAUTHORITY": "/run/user/1000/gdm/Xauthority"}

    def refused(words):
        raise OSError("no systemctl")
    assert user_environment(refused) is None


def test_linux_is_asked_whether_something_fills_the_screen():
    from fjotur.host.owner import conditions_for

    found, cannot = conditions_for("Linux", True, True)
    assert [c.code for c in found] == ["on_battery", "full_screen"] and cannot == []


def test_the_session_s_x11_cookie_is_found_in_its_xauthority_file_for_that_display():
    from fjotur.host.owner import xauthority_cookie

    def entry(family, address, number, name, data):
        return family.to_bytes(2, "big") + b"".join(len(f).to_bytes(2, "big") + f for f in (address, number, name, data))

    raw = entry(256, b"desk", b"1", b"MIT-MAGIC-COOKIE-1", b"one") + entry(256, b"desk", b"0", b"MIT-MAGIC-COOKIE-1", b"zero")
    assert xauthority_cookie("/x", ":0", lambda p: raw) == b"zero"
    assert xauthority_cookie("/x", ":1.0", lambda p: raw) == b"one"
    assert xauthority_cookie("/x", ":2", lambda p: raw) is None
    assert xauthority_cookie(None, ":0") is None and xauthority_cookie("/nonexistent/Xauthority", ":0") is None
    assert xauthority_cookie("/x", ":0", lambda p: raw[:7]) is None  # cut short
