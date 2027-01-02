"""Which window fills a Mac's screen, by the sizes and layers the window server gives."""
import pytest

from fjotur.host.owner import MAC_DESKTOP_ICONS, MAC_DESKTOP_TOP, MAC_ORDINARY, mac_filled_by, mac_full_screen

LAPTOP = (0.0, 0.0, 1512.0, 982.0)  # a MacBook's own screen, its camera housing 32 points high
BESIDE = (1512.0, -103.0, 2560.0, 1440.0)  # one beside it, which does not begin at 0
HOUSING, BAR = 32.0, 33.0
MENU_BAR = 24  # the menu bar's layer: in the list or not, it decides nothing


def desktop(screen, bar=True):
    """What a screen that shows a desktop has behind and above its windows."""
    x, y, wide, high = screen
    return [(MAC_DESKTOP_ICONS, screen, "Finder")] + ([(MENU_BAR, (x, y, wide, BAR), "Window Server")] if bar else [])


def window(screen, above=0.0, below=0.0):
    x, y, wide, high = screen
    return (MAC_ORDINARY, (x, y + above, wide, high - above - below), "a film")


def filled(screens, windows):
    return mac_filled_by(screens, windows)


@pytest.mark.parametrize("own", [True, False])
def test_a_window_as_large_as_its_screen_fills_it(own):
    assert filled([(LAPTOP, own)], [window(LAPTOP)]) == "a film"
    assert filled([(LAPTOP, own)], [window(LAPTOP), *desktop(LAPTOP)]) == "a film"  # a game without a space of its own


def test_a_full_screen_below_the_camera_housing_fills_it():
    assert filled([(LAPTOP, True)], [window(LAPTOP, above=HOUSING)]) == "a film"
    assert filled([(LAPTOP, True), (BESIDE, False)], [window(LAPTOP, above=HOUSING), *desktop(BESIDE)]) == "a film"


@pytest.mark.parametrize("above", [HOUSING, BAR])
@pytest.mark.parametrize("bar", [True, False])
def test_a_window_made_as_large_as_it_goes_with_the_dock_hidden_does_not(above, bar):
    assert filled([(LAPTOP, True)], [window(LAPTOP, above=above), *desktop(LAPTOP, bar)]) is None


def test_nor_with_the_dock_shown():
    assert filled([(LAPTOP, True)], [window(LAPTOP, above=BAR, below=70), *desktop(LAPTOP)]) is None
    assert filled([(LAPTOP, True)], [window(LAPTOP, above=BAR, below=70)]) is None


def test_a_screen_beside_it_is_judged_by_its_own_place():
    both = [(LAPTOP, True), (BESIDE, False)]
    assert filled(both, [window(BESIDE), *desktop(LAPTOP)]) == "a film"
    assert filled(both, [window(BESIDE, above=30), *desktop(LAPTOP), *desktop(BESIDE)]) is None
    assert filled(both, [window(BESIDE, above=30), *desktop(LAPTOP)]) is None  # no housing on a screen that is not its own
    assert filled([(BESIDE, True)], [window(BESIDE, above=HOUSING)]) == "a film"


def test_the_systems_own_windows_fill_nothing():
    for owner in ("Finder", "Dock", "Window Server", ""):
        assert filled([(LAPTOP, True)], [(MAC_ORDINARY, LAPTOP, owner), (MAC_ORDINARY, window(LAPTOP, HOUSING)[1], owner)]) is None


# A MacBook's own screen as it was read on 2026-12-28, 1,512 by 982 with a housing of 32, the menu bar in the list all along:
# (from the top, height) of each window as wide as the screen, and whether the desktop was behind.
BROWSER = [(33.0, 41.0), (74.0, 81.0), (33.0, 158.0), (155.0, 827.0)]  # its tabs, its tools, what is behind both, its page


def of(owner, *spans):
    return [(MAC_ORDINARY, (0.0, top, 1512.0, high), owner) for top, high in spans]


def test_a_full_screen_in_pieces_is_one_where_the_desktop_is_gone():
    bar = (MENU_BAR, (0.0, 0.0, 1512.0, BAR), "Window Server")
    assert filled([(LAPTOP, True)], [bar, *of("a browser", *BROWSER)]) == "a browser"
    assert filled([(LAPTOP, True)], [bar, *of("a browser", (33.0, 949.0))]) == "a browser"
    for behind in (layers(1, 1, 1), layers(1, 1, 0), layers(1, 0, 1)):
        assert filled([(LAPTOP, True)], [*of("a browser", *BROWSER), *behind]) is None
        assert filled([(LAPTOP, True)], [*of("a browser", (33.0, 949.0)), *behind]) is None


@pytest.mark.parametrize("spans", [BROWSER[:3], BROWSER[3:], [(33.0, 41.0), (155.0, 827.0)], [(33.0, 41.0), (74.0, 81.0), (155.0, 700.0)]])
def test_pieces_that_leave_a_part_of_the_screen_free_fill_nothing(spans):
    assert filled([(LAPTOP, True)], of("a browser", *spans)) is None


def test_a_window_kept_beside_the_screen_is_none_of_its_pieces():  # read there too: one as wide, 113 points above the screen
    beside = of("a letter", (-113.0, 81.0))
    assert filled([(LAPTOP, True)], [*beside, *of("a letter", (33.0, 149.0), (33.0, 949.0))]) == "a letter"
    assert filled([(LAPTOP, True)], [*beside, *of("a letter", (33.0, 949.0)), *layers(1, 1, 1)]) is None
    assert filled([(LAPTOP, True)], [*beside, *of("a letter", (33.0, 700.0))]) is None


def test_the_pieces_are_one_programs():
    assert filled([(LAPTOP, True)], of("a browser", *BROWSER[:3]) + of("a letter", BROWSER[3])) is None


def test_windows_that_cannot_be_read_say_neither():
    assert mac_full_screen(lambda: None) is None
    assert mac_full_screen(lambda: ([(LAPTOP, True)], [])) is False
    assert mac_full_screen(lambda: ([(LAPTOP, True)], [window(LAPTOP)])) == "a film"


# What a Mac on macOS 27 has behind and above its windows, read there one after another: whether the menu bar, the
# desktop's icons and the desktop's top strip are in the list, and whether a full screen was shown.
READ = {"a desktop, the Dock shown": (1, 1, 1, False), "a full screen": (0, 0, 0, True), "a full screen, no icons": (0, 0, 0, True),
        "as large as it goes, the Dock hidden": (1, 1, 1, False), "the same, no icons": (1, 0, 1, False),
        "as large as it goes, the Dock and the menu bar hidden": (0, 1, 1, False), "the same, no icons either": (0, 0, 1, False)}


def layers(bar, icons, top):
    return ([(MENU_BAR, (0.0, 0.0, 1512.0, BAR), "Window Server")] * bar + [(MAC_DESKTOP_ICONS, LAPTOP, "Finder")] * icons
            + [(MAC_DESKTOP_TOP, (0.0, 0.0, 1512.0, 65.0), "Window Server")] * top)


@pytest.mark.parametrize("what", READ)
def test_what_was_read_of_each_way_a_window_can_be_large_is_told_apart_below_the_housing(what):
    *seen, full = READ[what]
    assert filled([(LAPTOP, True)], [window(LAPTOP, above=HOUSING), *layers(*seen)]) == ("a film" if full else None)
