"""A model said to fit with hardly enough memory free is not stopped by its host as free memory goes up and down: on the
page that makes a pool, by ``fjotur pool create`` and by ``fjotur join``, each against the host's own rule (``host.memory``)."""

import pytest

from fjotur.host.memory import GIB, LOW_FOR_S, Lending
from fjotur.host.memory_now import Reading
from fjotur.host.no_pool import least_given_gib
from fjotur.host.plan import Unit, read_settings
from fjotur.models import catalog

from test_app_command import A_MAC, run
from test_app_command import Reach as CommandReach
from test_no_pool import lend_the_processor, no_pool  # noqa: F401 - the first is a fixture

SMALL = "Qwen/Qwen2.5-0.5B-Instruct"
# Measured on a virtual Mac with 8 GB: what the front, the meeting point, the host and the menu bar's program hold once the
# pool runs, and the furthest that free memory went down by itself (0.31 in the first minute of serving; 0.43 with nothing
# of Fjotur's on it, in half an hour). It went down 0.64 in ten minutes after a test had taken 2 GiB and let them go: that
# is more than there is room for with 8 GB.
OWN_PROGRAMS, GOES_DOWN = 0.27, 0.43


def stopped(total: int, available: float, lent: float, keep: float | None, *model) -> bool:
    """Whether the host stops what is lent, as free memory stays down for minutes, with none of the model's own in use yet.
    ``model``: the bytes of its files and the least it takes, where the host goes by them (``Lending.given``)."""
    free, now = [available - OWN_PROGRAMS], [0.0]

    class Reader:
        now = staticmethod(lambda: Reading(total * GIB, int(free[0] * GIB), "normal"))
        holds = staticmethod(lambda pid: 0)

    lending = Lending(Reader(), {"box.cpu": int(lent * GIB)}, (), lambda *_: True, lambda _: 1, keep_free_gib=keep, clock=lambda: now[0], say=lambda line: None)
    if model:
        lending.given("box.cpu", *model)
    for down in (0.0, GOES_DOWN, 0.0):
        free[0] = available - OWN_PROGRAMS - down
        for _ in range(60):
            lending.look()
            now[0] += LOW_FOR_S / 2
    return bool(lending.out)


def least_said_to_fit(fits, total: int) -> float:
    """The least memory free, in hundredths of a GiB, with which ``fits(available)``."""
    low, high = 0, total * 100
    assert fits(high / 100) and not fits(low / 100)
    while high - low > 1:
        middle = (low + high) // 2
        low, high = (low, middle) if fits(middle / 100) else (middle, high)
    return high / 100


@pytest.mark.parametrize("system", ["Darwin", "Linux", "Windows"])
@pytest.mark.parametrize("total", [8, 16])
def test_a_pool_made_on_the_page_with_just_what_is_said_to_fit_goes_on(tmp_path, total, system):
    actions, _, _, _ = no_pool(tmp_path, system=system)
    free = [0.0]
    actions._memory_now = lambda: Reading(total * GIB, int(free[0] * GIB), "normal")

    def fits(available):
        free[0] = available
        return next(m for m in actions.setup()["models"] if m["name"] == SMALL)["fits_here"]

    free[0] = available = least_said_to_fit(fits, total)
    actions.create_pool({"model": SMALL})
    made = read_settings((tmp_path / "host.toml").read_text())
    assert not stopped(total, available, made.units[0].memory_gib, made.keep_free_gib)


@pytest.mark.parametrize("system", ["Darwin", "Linux", "Windows"])
@pytest.mark.parametrize("total", [8, 16])
def test_a_pool_made_by_the_command_with_just_enough_goes_on_and_with_less_its_owner_is_told(tmp_path, total, system):
    tried = []

    def create(available):
        tried.append(tmp_path / str(len(tried)) / "host.toml")
        code, said = run(["pool", "create", "--no-wait", "--yes", "--settings", str(tried[-1])], tmp_path, reach=CommandReach(), stock=lambda: A_MAC,
                         memory_now=lambda: Reading(total * GIB, int(available * GIB), "normal"), system=system)
        return code == 0 and "little memory to spare" not in said, code, said

    available = least_said_to_fit(lambda gib: create(gib)[0], total)
    assert create(available)[0]
    made = read_settings(tried[-1].read_text())
    assert made.front.model == SMALL and not stopped(total, available, made.units[0].memory_gib, made.keep_free_gib)
    enough, code, said = create(available - 0.1)
    assert not enough and code == 0 and "It is 0.1 GiB short of what it needs to keep running." in said
    # What is to be typed is a line by itself, and does what is said of it on the pool just made.
    line = next(line.strip() for line in said.splitlines() if line.startswith("  fjotur pool create --keep-free-gib "))
    less = float(line.split()[-1])
    assert f"keep {less:g} GiB for yourself instead of 4 (the model stops by itself when memory runs low). Run:" in said and less < 4  # the most kept where nothing is said
    code, said = run([*line.split()[1:], "--settings", str(tried[-1])], tmp_path)
    now = read_settings(tried[-1].read_text())
    assert code == 0 and f"From now on, {less:g} GiB of this computer's memory is kept for you." in said and now.keep_free_gib == less
    assert not stopped(total, available - 0.1, now.units[0].memory_gib, less)


@pytest.mark.parametrize("total, available", [(8, 2.05), (8, 4.5), (16, 3.0)])
def test_a_pool_made_with_too_little_is_said_to_start_with_as_much_more_free_as_it_does(tmp_path, total, available):
    """What is free may be less than its owner keeps: that is lacking too. With 2.05 of 8 GiB free, 2.0 more was said to be enough, and was not."""
    settings = tmp_path / "host.toml"
    code, said = run(["pool", "create", "--model", SMALL, "--no-wait", "--yes", "--settings", str(settings)], tmp_path, reach=CommandReach(),
                     stock=lambda: A_MAC, memory_now=lambda: Reading(total * GIB, int(available * GIB), "normal"), system="Darwin")
    made, more = read_settings(settings.read_text()), float(said.split("it starts once ")[1].split(" GiB")[0])
    assert code == 0 and stopped(total, available, made.units[0].memory_gib, made.keep_free_gib)
    assert not stopped(total, available + more, made.units[0].memory_gib, made.keep_free_gib)


@pytest.mark.parametrize("total", [8, 16])
def test_a_machine_that_joins_and_is_told_of_nothing_lacking_goes_on(tmp_path, total):
    from fjotur.app import lends_too_little

    models, shelf, lends = catalog.shipped(), catalog.Shelf(tmp_path), (Unit("cpu", "whole", memory_gib=2.0),)
    available = least_said_to_fit(lambda gib: lends_too_little(lends, Reading(total * GIB, int(gib * GIB), "normal"), models.values(), shelf) == "", total)
    files = sum(models[SMALL].held(w.file) for w in catalog.needs(models[SMALL], catalog.WHOLE, shelf, lambda origin: ()))
    assert not stopped(total, available, 2.0, None, files, int(least_given_gib(models[SMALL], lends[0], shelf) * GIB))
