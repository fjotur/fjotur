"""What every engine asks of the numbers it is handed before it goes by them: that a token is one the model has,
that what is taken back is a number of tokens the job has read, and that a state says its job has read a number
of tokens. And the wire, of a state that crosses it."""

import dataclasses
import json

import pytest

from fjotur import wire
from fjotur.contract import Array, JobState, LayerState
from fjotur.engine import EngineError, read_fits, taken_back_fits, tokens_fit

np = pytest.importorskip("numpy")

NOT_WHOLE_NUMBERS = (True, False, 1.0, 2.5, "3", None, (1,), float("nan"))


def test_tokens_are_whole_numbers_that_name_a_row_of_the_table():
    tokens_fit([], 320)
    tokens_fit([0, 5, 319], 320)
    tokens_fit(np.array([0, 319], dtype=np.int64), 320)  # (as an engine's own passes hand them on)
    tokens_fit((n for n in (1, 2)), 320)
    for token in (320, 321, 10**6, 2**31, 2**63, 2**70, -1, -320, -321, -(2**63)):
        with pytest.raises(EngineError, match="not a token of this model"):
            tokens_fit([5, token], 320)
    for token in NOT_WHOLE_NUMBERS:
        with pytest.raises(EngineError, match="not a token of this model"):
            tokens_fit([token], 320)
    with pytest.raises(EngineError, match=r"its tokens are 0 to 319"):
        tokens_fit([np.int64(320)], 320)
    with pytest.raises(EngineError) as told:  # (what is said of it is short, whatever came)
        tokens_fit(["x" * 100_000], 320)
    assert len(str(told.value)) < 200


def test_what_is_taken_back_is_a_number_of_tokens_the_job_has_read():
    for count in (0, 1, 7):
        taken_back_fits(count, 7, "j")
    taken_back_fits(np.int64(3), 7, "j")
    with pytest.raises(EngineError, match="cannot take back 8 tokens of j: only 7 were read"):
        taken_back_fits(8, 7, "j")
    for count in (-1, -8, -(2**63)):
        with pytest.raises(EngineError, match="that is not a number of tokens"):
            taken_back_fits(count, 7, "j")
    for count in NOT_WHOLE_NUMBERS:
        with pytest.raises(EngineError, match="that is not a number of tokens"):
            taken_back_fits(count, 7, "j")


def test_a_state_says_its_job_has_read_a_number_of_tokens():
    for read in (0, 1, 2**40):
        read_fits(read, "j")
    for read in (-1, -(2**63), *NOT_WHOLE_NUMBERS):
        with pytest.raises(EngineError, match="that is not a number of tokens"):
            read_fits(read, "j")


def test_a_state_that_does_not_say_how_many_tokens_were_read_does_not_cross_the_wire():
    state = JobState(3, {0: LayerState(Array((1,), "int64", bytes(8)), Array((0,), "int64", b""))}, "m")
    assert wire.decode(wire.encode({"s": state}))["s"] == state
    assert wire.decode(wire.encode({"s": dataclasses.replace(state, tokens_read=0)}))["s"].tokens_read == 0
    for read in (-1, -(2**40), True, 1.0, "3", None, [3]):
        with pytest.raises(wire.WireError, match="how many tokens a job has read"):
            wire.decode(wire.encode({"s": dataclasses.replace(state, tokens_read=read)}))


def written_by_hand(description: str) -> bytes:
    """A frame whose description nothing on the sending side has looked at."""
    return wire._HEAD.pack(len(description.encode()), 0) + description.encode()


@pytest.mark.parametrize("number", ["1e400", "-1e400", "1e999"])
def test_a_number_past_every_number_where_a_whole_one_is_read_is_a_message_not_valid(number):
    """Written out long enough, a number is read as one without end: what makes a whole number of it then fails as
    arithmetic does, not as a value of the wrong kind. Whoever reads a frame is told it is not valid, as of any other."""
    array = '{"$":"array","shape":[0],"dtype":"int64","at":0,"n":0}'
    layer = '{"$":"layer","k":%s,"v":%s}' % (array, array)
    for description in (
        '{"s":{"$":"state","read":3,"layers":[[%s,%s]],"v":["m","","",""]}}' % (number, layer),
        '{"s":{"$":"state","read":3,"layers":[],"tables":[[%s,{"tail":%s,"last":%s}]],"v":["m","","",""]}}' % (number, array, array),
        '{"s":{"$":"state","read":3,"layers":[],"chosen":[[%s,{"keys":%s,"filling":%s}]],"v":["m","","",""]}}' % (number, array, array),
        '{"u":{"$":"update","v":["m",0,%s,0.5,"",""],"part":{"$":"part","v":[0,null,true,true]},"arrays":[]}}' % number,
    ):
        json.loads(description)  # (it is JSON)
        with pytest.raises(wire.WireError, match="not valid"):
            wire.decode(written_by_hand(description))
    with pytest.raises(wire.WireError, match="not valid"):  # ... and a whole number too long to be made a fraction of
        wire.decode(written_by_hand('{"u":{"$":"update","v":["m",0,1,%s,"",""],"part":{"$":"part","v":[0,null,true,true]},"arrays":[]}}' % ("9" * 400)))


def test_within_held_to_a_process_that_takes_far_more_memory_ends_itself_and_one_that_does_not_goes_on():
    import pathlib
    import subprocess
    import sys

    takes = ("import sys; sys.path.insert(0, sys.argv[1]); from memory_held import held_to\n"
             "with held_to(64 * 2**20):\n"
             "    kept = [bytearray(b'x') * (8 * 2**20) for _ in range(int(sys.argv[2]))]\n"
             "    import time; time.sleep(0.5)\n"
             "print('went on')")
    here = str(pathlib.Path(__file__).parent)
    far_more = subprocess.run([sys.executable, "-c", takes, here, "64"], capture_output=True, text=True, timeout=120)
    assert far_more.returncode == 70 and "went on" not in far_more.stdout and "ended" in far_more.stderr
    little = subprocess.run([sys.executable, "-c", takes, here, "1"], capture_output=True, text=True, timeout=120)
    assert little.returncode == 0 and little.stdout.strip() == "went on"
    # (started by a process that has itself held far more, as a test late in a long run is: it is ended all the same)
    held_much = ("import subprocess, sys\n"
                 "held = bytearray(b'x') * (600 * 2**20)\n"
                 "del held\n"
                 "sys.exit(subprocess.run([sys.executable, '-c', *sys.argv[1:]]).returncode)")
    after_much = subprocess.run([sys.executable, "-c", held_much, takes, here, "64"], capture_output=True, text=True, timeout=120)
    assert after_much.returncode == 70 and "went on" not in after_much.stdout and "ended" in after_much.stderr
