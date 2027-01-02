import types

from fjotur.full_speed import RELEASE_AFTER_S, WhileWorking, WindowsPowerSaving, for_system


class Saving:
    def __init__(self, takes=True):
        self.told, self.takes = [], takes

    def forbid(self):
        self.told.append("forbid")
        return self.takes

    def allow(self):
        self.told.append("allow")
        return self.takes


def looked(saving, battery=lambda: False):
    clock, said = types.SimpleNamespace(t=0.0), []
    unit = WhileWorking(saving, battery, lambda: clock.t, said.append)

    def look(working, after=2.0):
        clock.t += after
        unit.look(working)
    return look, said


def test_it_is_said_while_it_works_and_taken_back_once_it_has_been_idle_a_while():
    saving = Saving()
    look, _ = looked(saving)
    look(False)
    assert saving.told == []  # an idle pool says nothing
    look(True)
    look(True)
    look(False, RELEASE_AFTER_S - 4)
    look(True)  # the next question comes soon: nothing is switched in between
    assert saving.told == ["forbid"]
    look(False)
    look(False, RELEASE_AFTER_S)
    look(False)
    assert saving.told == ["forbid", "allow"]
    look(True)
    assert saving.told == ["forbid", "allow", "forbid"]


def test_on_its_battery_a_machine_goes_by_its_system_and_again_once_it_is_plugged_in():
    saving, on = Saving(), types.SimpleNamespace(battery=True)
    look, _ = looked(saving, lambda: on.battery)
    look(True)
    assert saving.told == []
    on.battery = False
    look(True)
    on.battery = True  # unplugged while it works
    look(True)
    assert saving.told == ["forbid", "allow"]
    saving = Saving()
    looked(saving, lambda: None)[0](True)  # it cannot be told: as plugged in
    assert saving.told == ["forbid"]


def test_a_system_that_does_not_take_it_is_asked_once_and_the_unit_goes_on():
    saving = Saving(takes=False)
    look, _ = looked(saving)
    for _ in range(3):
        look(True)
    assert saving.told == ["forbid"]

    class Older(Saving):
        def forbid(self):
            raise AttributeError("function 'SetProcessInformation' not found")

    look, said = looked(Older())
    look(True)
    look(True)
    assert said == ["FULL SPEED: this system cannot be told: function 'SetProcessInformation' not found"]
    look, _ = looked(None)
    look(True)


def test_windows_is_told_of_this_process_alone_and_what_is_controlled():
    import ctypes

    asked = []

    def told(process, kind, state, size):
        found = ctypes.cast(state, ctypes.POINTER(WindowsPowerSaving._State)).contents
        asked.append((process, kind, found.Version, found.ControlMask, found.StateMask, size))
        return 1

    class Call:
        def __init__(self, does):
            self.does = does

        def __call__(self, *given):
            return self.does(*given)

    saving = WindowsPowerSaving(types.SimpleNamespace(GetCurrentProcess=Call(lambda: 7), SetProcessInformation=Call(told)))
    size = ctypes.sizeof(WindowsPowerSaving._State)
    assert saving.forbid() and saving.allow()
    assert asked == [(7, 4, 1, 1, 0, size), (7, 4, 1, 0, 0, size)]
    assert for_system("Linux") is None
