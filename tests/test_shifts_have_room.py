"""Whatever grids a file says, a file the cores open is read by arithmetic C defines: every array of grids of a
small model of each kind is set far either way, and the file is then either refused, or read on a build of the C
side that stops at a shift past 64 bits or a sum past them (the compiler's check of undefined behaviour). That two
cores and the reference give the same numbers says nothing here: past 64 bits all three wrap round alike.

One process reads all of a model's files: a stop ends it, and the last line it wrote says which file it was.

Skipped where torch or numpy is missing, or where the compiler here makes no build that stops.
"""

import os
import subprocess
import sys
import textwrap

import pytest

torch = pytest.importorskip("torch")
np = pytest.importorskip("numpy")
pytest.importorskip("safetensors")

from test_gemma4_experts_on_the_processor import gemma, written  # noqa: E402, F401  (their fixtures)
from test_integer_forward import (  # noqa: E402, F401  (their fixtures)
    exported,
    exported_choosing,
    exported_gated,
    exported_mixture,
    exported_several_streams,
    exported_two_kinds,
    exported_with_a_table,
)

STOPS = ("-fsanitize=undefined", "-fno-sanitize-recover=undefined")
# Past what a core shifts by, and either side of where 15 to 46 bits run out of room; then the ends of the 32 bits a
# core is handed a shift in (a column of a row rounded once may have any shift those hold, and a core that adds
# its own places to one there must have room for them).
FAR = (-1000000, -70, -63, -45, -32, -20, 20, 32, 45, 63, 70, 1000000, -(2**31), 2**31 - 40, 2**31 - 1)

READS = textwrap.dedent("""
    import sys
    import numpy as np
    from fjotur.engines.whole import forward as core

    stops, far, file = tuple(sys.argv[1].split()), [int(n) for n in sys.argv[2].split()], sys.argv[3]
    try:
        lib = core.build(less=stops)
    except Exception as error:
        print("NO BUILD", type(error).__name__, flush=True)
        sys.exit(0)
    if file == "-":  # (does this build stop? a row shifted by 200 places)
        row, gain, out = np.ones(4, dtype=np.int32), np.ones(4, dtype=np.int32), np.zeros(4, dtype=np.int16)
        lib.norm_alone(row.ctypes.data, 4, gain.ctypes.data, 0, 200, out.ctypes.data)
        print("NOT STOPPED", flush=True)
        sys.exit(0)
    arrays = dict(np.load(file))
    tokens = len(arrays["embed.f"]) if "embed.f" in arrays else 16
    text = [int(t) for t in np.random.default_rng(1).integers(0, tokens, 24)]
    refused = read = 0
    keys = sorted(key for key in arrays if key.endswith(".f") and arrays[key].dtype.kind in "iu")
    for at, key in enumerate(keys):
        for turn, number in enumerate(far):
            everywhere = (at + turn) % 2 == 0
            print("AT", key, number, "in every place" if everywhere else "in its first place", flush=True)
            made = np.array(arrays[key]).astype(np.int64)
            made[... if everywhere else 0] = number
            try:
                model = core.Whole({**arrays, key: made}, lib, 1, pool=None)
            except ValueError:
                refused += 1
                continue
            model.model.least = 0
            model.read(text, wanted=len(text), scores=True)
            read += 1
    print("DONE", len(keys), refused, read, flush=True)
""")


def reads(*said):
    """The script above in a process of its own, which a stop ends: what it wrote, and how it ended."""
    ran = subprocess.run([sys.executable, "-c", READS, " ".join(STOPS), " ".join(str(n) for n in FAR), *said], capture_output=True, text=True,
                         env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)})
    return ran.stdout.strip().splitlines(), ran.returncode, ran.stderr[-600:]


@pytest.fixture(scope="module")
def a_build_that_stops():
    wrote, ended, _ = reads("-")
    if wrote[-1:] == ["NOT STOPPED"] or (wrote and wrote[-1].startswith("NO BUILD")):
        pytest.skip("the compiler here makes no build of the C side that stops at arithmetic C leaves undefined")
    assert ended != 0 and not wrote, (wrote, ended)


def swept(arrays, folder, has):
    """``has``: how the name of a grid ends that only a model of the kind meant has (the fixtures here come from
    several files' and some share a name)."""
    assert any(key.endswith(has) for key in arrays), sorted(arrays)
    file = folder / "model.npz"
    np.savez(file, **arrays)
    wrote, ended, said = reads(str(file))
    assert ended == 0 and wrote and wrote[-1].startswith("DONE"), f"the build stopped {wrote[-1:]}: {said}"
    keys, refused, read = (int(n) for n in wrote[-1].split()[1:])
    # (the sweep is no sweep if everything is refused, or nothing is: some far grids leave every shift one a core does)
    assert keys >= 30 and refused + read == keys * len(FAR) and refused > keys and read > keys, wrote[-1]


def test_a_model_with_a_grid_set_far_is_refused_or_read_by_defined_arithmetic(a_build_that_stops, exported, tmp_path):
    swept(exported["runs of 16"], tmp_path, "curve.f")


def test_so_is_a_mixture_of_experts_with_one_every_position_goes_through(a_build_that_stops, exported_mixture, tmp_path):
    swept(exported_mixture["a mixture named apart with a shared expert, runs of 16"], tmp_path, "shared_curve.f")


def test_so_is_a_model_with_a_dense_step_beside_its_experts(a_build_that_stops, gemma, tmp_path):
    swept(gemma, tmp_path, "G_beside_dense.f")


def test_so_is_a_model_whose_attention_has_a_gate(a_build_that_stops, exported_gated, tmp_path):
    swept(exported_gated, tmp_path, ".let.f")


def test_so_is_a_model_of_layers_that_keep_a_matrix(a_build_that_stops, exported_two_kinds, tmp_path):
    swept(exported_two_kinds, tmp_path, ".read.gain.f")


def test_so_is_a_model_of_several_streams(a_build_that_stops, exported_several_streams, tmp_path):
    swept(exported_several_streams, tmp_path, "hc.x.f")


def test_so_is_one_that_chooses_positions_and_reads_a_table(a_build_that_stops, exported_choosing, tmp_path):
    swept(exported_choosing, tmp_path, "choose.f")


def test_so_is_one_that_reads_a_table_by_its_tokens(a_build_that_stops, exported_with_a_table, tmp_path):
    swept(exported_with_a_table, tmp_path, "table.added.f")
