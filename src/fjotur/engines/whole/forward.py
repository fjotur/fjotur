"""The whole-number model computed in whole numbers on a processor (``forward.c``): the model's numbers laid
out for the C code, the ways its products can be done, and how many threads to give them.

Every step is the reference's own (``reference/integer_spec.py``), in 32- and 64-bit integers, keeping what each
layer remembers so that a token costs one token's work. Many tokens can be read in one call: the same steps,
with each row of weights held against several positions at a time. Every way of doing a product gives the
same whole numbers; which one a model's products go is settled when it is loaded, by whoever loads it.

``reference/integer_forward.py`` sets this against the reference and times it.
"""
import ctypes, dataclasses, functools, hashlib, os, pathlib, platform, subprocess, sys, tempfile, time, warnings, zipfile
from typing import Callable
import numpy as np

from . import built
from . import chance as by_chance
from . import curves
from . import runs as by_runs
from . import shifts as by_grids
from . import table as by_tokens
from .sizes import refuse_unless_sized
from .shifts import LOGIT, SCORE  # noqa: F401  (said once, there; kept under these names for whoever takes them from here)


TOP = 2**15 - 1
ROUNDING = pathlib.Path(__file__).with_name("rounding.h")  # the steps that round, written once: this core includes it, the card's kernels are given its text
BLOCK = 8  # positions a product takes at a time against all its rows (the fastest of those timed)
c_int64, c_int32, ptr = ctypes.c_int64, ctypes.c_int32, ctypes.c_void_p  # the C side's whole numbers are 64-bit on every system


class Product(ctypes.Structure):
    __slots__ = ()  # a name that is not a field is a mistake, not a new attribute
    _fields_ = [("w", ptr), ("by", ptr), ("bias", ptr), ("outs", c_int64), ("cols", c_int64), ("pair", ptr), ("many", ptr), ("laid", ptr), ("runs", ptr)]


class Runs(ctypes.Structure):
    """A matrix kept in runs of small whole numbers, as the C side has it (``runs_t``)."""
    _fields_ = [("kind", c_int32), ("small", ptr), ("scale", ptr), ("less", ptr), ("block_scale", ptr), ("block_less", ptr)]


class Layer(ctypes.Structure):
    _fields_ = [(name, Product) for name in ("q", "k", "v", "o", "gate", "up", "down")] + [
        ("gain_attn", ptr), ("gain_mlp", ptr), ("bare_attn", c_int32), ("by_attn", c_int32), ("bare_mlp", c_int32), ("by_mlp", c_int32),
        ("by_scores", c_int32), ("by_mixed", c_int32), ("by_inner", c_int32), ("stream_in", c_int32), ("stream_mid", c_int32), ("curve", ptr), ("fine", c_int32),
        ("mixture", ptr),
        # what mixes the layer's positions, and what attention with a gate has besides (``layer_t`` in forward.c)
        ("kind", c_int32), ("let", Product), ("gain_q", ptr), ("gain_k", ptr), ("by_gain_q", c_int32), ("by_gain_k", c_int32), ("by_let", c_int32),
        ("matrix", ptr),  # what a layer that keeps a matrix has besides (``Matrix``)
        # a layer that looks only at positions chosen for it: its small queries' and small key's sums, their gains and the shifts after, and a query against a group's key
        ("choose_q", Product), ("choose_k", Product), ("gain_cq", ptr), ("gain_ck", ptr), ("by_gain_cq", c_int32), ("by_gain_ck", c_int32), ("by_choose", c_int32),
        # the layer's own sizes where it looks back, and the table its heads' first columns are turned by (``shifts.At``)
        ("heads", c_int64), ("kv_heads", c_int64), ("head", c_int64), ("turned", c_int64), ("cos", ptr), ("sin", ptr), ("window", c_int64), ("v_from_k", c_int64),
        # what the stream's two readings have besides: a shift after the gain for each column, and what stands under the root with its root
        ("each_attn", ptr), ("each_mlp", ptr), ("floor_attn", c_int64 * 2), ("floor_mlp", c_int64 * 2),
        ("down_by", ptr),  # where a position's inner values are on a grid of its own: the shift after each row's sum of the last product
        # of a layer of normalised attention: what stands under the root of a head's query, key and value, and what is added to a value's own shift
        ("floor_q", c_int64 * 2), ("floor_k", c_int64 * 2), ("floor_v", c_int64 * 2), ("by_value", c_int64),
        # where what a step makes is normalised before it is added: its gains, each column's shift once it took them, what stands under the root
        ("gain_back_attn", ptr), ("gain_back_mlp", ptr), ("each_back_attn", ptr), ("each_back_mlp", ptr), ("floor_back_attn", c_int64 * 2), ("floor_back_mlp", c_int64 * 2),
        ("beside", ptr)]  # its feed-forward step as a dense step beside a mixture of experts (``Beside``)


class Matrix(ctypes.Structure):
    """What a layer that keeps a matrix has besides its q, k, v and o, as the C side has it (``matrix_t``)."""
    _fields_ = [("z", Product), ("write", Product), ("fade", Product), ("taps", ptr), ("by_taps", ptr), ("to_table", c_int32 * 3), ("by_value", c_int32),
                ("finer_read", c_int32), ("rate", ptr), ("gain", ptr), ("floor", c_int64 * 2), ("gate_to_table", c_int32), ("by_given", c_int32),
                ("gate_alone", c_int32)]


class Mixture(ctypes.Structure):
    """A layer's feed-forward step as a mixture of experts, as the C side has it (``mixture_t``)."""
    _fields_ = [("route", Product), ("experts", ptr), ("count", c_int64), ("chosen", c_int64), ("fine", c_int32), ("mixing", c_int32),
                ("shared", ptr), ("share", Product), ("shared_curve", ptr), ("by_shared_inner", c_int32), ("sigmoid", ptr), ("joined", c_int32),
                ("most", c_int64)]


class Beside(ctypes.Structure):
    """A layer's feed-forward step as a dense step beside a mixture of experts, as the C side has it (``beside_t``)."""
    _fields_ = [("gain_asked", ptr), ("each_asked", ptr), ("gain_read", ptr), ("each_read", ptr), ("floor_asked", c_int64 * 2), ("floor_read", c_int64 * 2),
                ("route", ptr), ("by_route", ptr), ("experts", ptr), ("down_by", ptr), ("curve", ptr), ("count", c_int64), ("chosen", c_int64),
                ("fine", c_int32), ("joined", c_int32), ("most", c_int64), ("gain_dense", ptr), ("each_dense", ptr), ("gain_made", ptr), ("each_made", ptr),
                ("floor_dense", c_int64 * 2), ("floor_made", c_int64 * 2)]


class Mixing(ctypes.Structure):
    """How a model that keeps several streams to a position mixes them at one place, as the C side has it (``mixing_t``)."""
    _fields_ = [("down", Product), ("up", Product), ("back", Product), ("gain", ptr), ("bare", c_int32), ("by", c_int32), ("to_table", c_int32), ("read", c_int32),
                ("floor", c_int64 * 2)]


FINER, SHARE = by_grids.FINER, by_grids.SHARE  # said once, there (the C side has its own FINER: ``forward.c``)
STREAM_LIMIT = by_grids.STREAM_MOST  # the stream's limit either way (the C side's STREAM)


class Table(ctypes.Structure):
    """What a model adds to its streams from a table read by its tokens, as the C side has it (``table_t``)."""
    _fields_ = [("layer", c_int64), ("wide", c_int64), ("taps", c_int64), ("apart", c_int64), ("key", Product), ("value", Product),
                ("gain_key", ptr), ("gain_asked", ptr), ("gain_again", ptr), ("bare", c_int32 * 3), ("by", c_int32 * 3), ("root", c_int64),
                ("told", c_int32), ("added", c_int32), ("taps_w", ptr), ("by_taps", ptr), ("to_table", c_int32), ("to_stream", c_int32 * 2),
                ("floor", (c_int64 * 2) * 3)]


class Model(ctypes.Structure):
    __slots__ = ()
    _fields_ = [(name, c_int64) for name in ("layers", "width", "vocab", "positions")] + [
        ("layer", ptr), ("embed", ptr), ("embed_in", ptr), ("scores", Product), ("gain_last", ptr), ("bare_last", c_int32), ("by_last", c_int32),
        ("exp", ptr), ("threads", ctypes.c_int), ("threads_one", ctypes.c_int), ("least", c_int64), ("pool", ptr), ("from_", c_int64), ("block", c_int64),
        ("run", c_int64), ("mix", c_int64), ("signs", ptr), ("dot8", ctypes.c_int), ("pairs", ctypes.c_int), ("spent", ptr), ("done", ptr),
        ("below", ptr), ("from_below", c_int64), ("sigmoid", ptr),
        # a model with layers that keep a matrix: the matrices' sizes, how many positions a column is summed over, the tables a head's fading is read by
        # (and in which order its heads of values are given to such a layer's last product)
        ("key_heads", c_int64), ("value_heads", c_int64), ("key_wide", c_int64), ("wide", c_int64), ("taps", c_int64), ("heads_out", c_int64), ("soft", ptr), ("keep", ptr),
        ("embed_runs", ptr),  # the token table kept in runs of small whole numbers, in place of ``embed``
        # a model that keeps several streams to a position: how many, how they are mixed at each place (``Mixing``), and the shift after what goes back
        ("streams", c_int64), ("mixing", ptr), ("back", c_int32),
        ("table", ptr),  # what such a model reads from a table by its tokens (``Table``), while the layer it is read before is held
        # a model whose attention looks only at positions chosen for it: at how many, in groups of how many, by how many small queries, how wide
        ("budget", c_int64), ("group", c_int64), ("small_queries", c_int64), ("small_wide", c_int64),
        # the stream's limit, whether its rows are past 24 bits and go to their gains as the division leaves them, and what the last reading has besides
        ("most", c_int64), ("wide_rows", c_int32), ("as_left", c_int32), ("each_last", ptr), ("floor_last", c_int64 * 2),
        # of a model that bends its scores before it gives them out: the table they are bent by (``chance.Bent``)
        ("cap", ptr), ("cap_count", c_int64)]


class State(ctypes.Structure):
    _fields_ = [("read", c_int64), ("room", c_int64), ("keys", ptr), ("values", ptr), ("matrix", ptr), ("share", ptr), ("coarser", ptr), ("tail", ptr),
                ("table_tail", ptr), ("chose", ptr), ("filling", ptr), ("back", ptr), ("start", ptr), ("rows", ptr), ("oldest", ptr)]


class Entering(ctypes.Structure):
    """What enters a layer a model carries for guessing at tokens to come, as the C side has it (``entering_t``)."""
    _fields_ = [("token", Product), ("stream", Product), ("gain_token", ptr), ("gain_stream", ptr), ("bare", c_int32 * 2), ("by", c_int32 * 2),
                ("floor", (c_int64 * 2) * 3), ("embed_in", ptr)]


class Back(ctypes.Structure):  # what a job keeps of a pass to give back its positions by (``back_t``)
    _fields_ = [("wanted", c_int64), ("rows", c_int64), ("from_", c_int64), ("count", c_int64), ("stands", c_int64),
                ("keeping", c_int64), ("looking", c_int64), ("table_rows", c_int64), ("chooses", ptr),
                ("matrix", ptr), ("share", ptr), ("coarser", ptr), ("tail", ptr), ("table_tail", ptr), ("filling", ptr),
                ("unit_q", ptr), ("unit_k", ptr), ("value", ptr), ("written", ptr), ("keeps", ptr), ("entering", ptr), ("again", ptr), ("small", ptr)]


WITHOUT_FOUR_PRODUCTS = ("-U__AVXVNNI__",)  # an x86 processor with 256-bit vectors but no instruction adding four byte products at once
WITHOUT_BYTE_SUMS = ("-U__ARM_FEATURE_DOTPROD", "-U__ARM_FEATURE_MATMUL_INT8", "-U__ARM_FEATURE_SME")  # a 64-bit Arm processor with vector instructions but none that sums 8-bit products
PLAIN = ("-U__ARM_NEON", "-U__ARM_FEATURE_DOTPROD", "-U__ARM_FEATURE_SME", "-U__AVX2__")  # as a processor without vector instructions or a matrix unit would have it


COMPILER_VARIABLE = "FJOTUR_CC"  # "ziglang": the ziglang package's compiler even where the system has one (for checking it)


# What the C side includes and is linked with, and nothing else: a compiler that makes a library of this makes the C side.
A_LIBRARY = "#include <math.h>\n#include <pthread.h>\n#include <stdio.h>\nint fjotur_asks(void) { return printf(\"%f\", sqrt(2.0)) + (pthread_self() != 0); }\n"


def _system_cc(system: str, run=subprocess.run) -> bool:
    """Whether this system's own C compiler is there and makes a library. On a Mac ``cc`` is only a stand-in until
    Xcode's command line tools are installed, and running it then opens an installer instead of compiling: so it is
    asked of xcode-select first. Tools that are there are not yet tools that work: after a system's upgrade, or cut
    short while they were installed, they say their version and find no SDK (a Linux without its C library's
    headers does the same). So it is given a small library to make, of what the C side is made of."""
    import shutil
    import tempfile

    try:
        if system == "Darwin":
            if run(["/usr/bin/xcode-select", "-p"], capture_output=True, timeout=30).returncode:
                return False
        elif shutil.which("cc") is None:
            return False
        with tempfile.TemporaryDirectory() as folder:
            source = pathlib.Path(folder) / "asks.c"
            source.write_text(A_LIBRARY, encoding="ascii")
            return run(["cc", "-shared", "-fPIC", "-o", str(source.with_suffix(".so")), str(source), "-lm", "-lpthread"],
                       capture_output=True, timeout=120, cwd=folder).returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


@functools.lru_cache(maxsize=None)
def _has_system_cc(system: str) -> bool:
    """``_system_cc``, asked once a process: a machine is looked at again and again, and the answer is a compiling."""
    return _system_cc(system)


def compiling(system: str | None = None, environ=os.environ, has_system_cc=_has_system_cc) -> tuple[list, list, list, str]:
    """How the C side is compiled here: the compiler, what makes it use this processor's instructions, what this
    system adds, and what a library it can load is called. The system's own compiler where it has one that works; else the one
    the ziglang package brings (in this Python environment only: nothing to install system-wide); on Windows, which
    has none, always that one."""
    import importlib.util

    system = system or platform.system()
    arm = platform.machine().lower() in ("arm64", "aarch64")
    native = ["-mcpu=native"] if arm else ["-march=native"]
    zig = [sys.executable, "-m", "ziglang", "cc"]
    has_zig = importlib.util.find_spec("ziglang") is not None
    if system == "Windows":
        if not has_zig:
            raise RuntimeError("the processor's whole-number engine is C and has to be compiled: on Windows, install the ziglang package "
                               "(it brings a C compiler, into this Python environment only)")
        return zig, native, [], ".dll"
    if environ.get(COMPILER_VARIABLE) == "ziglang" or not has_system_cc(system):
        if not has_zig:
            raise RuntimeError("the processor's whole-number engine is C and has to be compiled, and there is no C compiler here that can: "
                               "install the ziglang package into this Python environment"
                               + (" (or Xcode's command line tools: xcode-select --install)" if system == "Darwin" else ""))
        # ziglang links no Apple runtime, which has the routines a function using the matrix unit (SME) needs to save
        # its state: built with it, the C side goes without the matrix unit (the M1 to M3 have none; an M4 is slower)
        return zig, native, ["-fPIC", *(["-U__ARM_FEATURE_SME"] if system == "Darwin" and arm else [])], ".so"
    return ["cc"], native, ["-fPIC"], ".so"


def build(plain=False, less=(), keeping=built.own) -> ctypes.CDLL:
    """The C side, built for this processor; or, with ``plain``, with none of its vector instructions used, which is
    what a processor that has none would run (for checking that those lines give the same numbers); or with
    ``less``, told that this processor lacks something it has (as ``WITHOUT_FOUR_PRODUCTS``, ``WITHOUT_BYTE_SUMS``).
    ``keeping``: what gives the keeper of what is built (``built``): it is made once and loaded from there after,
    and a keeper that will not have its folder or the file in it says why (``built.Refused``)."""
    source = pathlib.Path(__file__).with_suffix(".c")
    extra = (list(PLAIN) if plain else []) + list(less)
    compiler, for_this_processor, system, suffix = compiling()
    # kept by what the source says (and the steps that round, which it includes), not by when it was written: two
    # copies written in the same second are two builds
    said = hashlib.sha256(source.read_bytes() + ROUNDING.read_bytes() + " ".join(compiler + for_this_processor + system + extra).encode()).hexdigest()[:16]
    name, kept = f"integer_forward_{said}{suffix}", keeping()
    try:
        if not kept.has(name):
            made = kept.being_made(name)
            try:
                subprocess.run(compiler + ["-O3", "-shared", "-o", str(made), str(source), "-lm", "-lpthread"] + for_this_processor + system + extra, check=True)
            except BaseException:
                kept.discard(made)  # (nothing half made stays)
                raise
            kept.take(made, name)
        lib = kept.load(name)
    finally:
        kept.close()
    lib.step.argtypes, lib.step.restype = [ptr, ptr, c_int64, ptr, ptr], c_int64
    lib.read_tokens.argtypes, lib.read_tokens.restype = [ptr, ptr, ptr, c_int64, c_int64, ptr, ptr, ptr], c_int64
    lib.read_part.argtypes, lib.read_part.restype = [ptr, ptr, c_int64, c_int64, ptr, ptr, c_int64, c_int64, ptr, ptr, ptr, ptr], c_int64
    lib.step_together.argtypes, lib.step_together.restype = [ptr, ptr, ptr, c_int64, ptr, ptr], c_int64
    lib.read_part_with.argtypes, lib.read_part_with.restype = [ptr, ptr, c_int64, c_int64, ptr, ptr, c_int64, c_int64, ptr, ptr, ptr, ptr, ptr], c_int64
    lib.step_together_with.argtypes, lib.step_together_with.restype = [ptr, ptr, ptr, c_int64, ptr, ptr, ptr], c_int64
    lib.read_part_leaving.argtypes, lib.read_part_leaving.restype = [ptr, ptr, c_int64, c_int64, ptr, ptr, c_int64, c_int64, ptr, ptr, ptr, ptr, ptr], c_int64
    lib.step_together_leaving.argtypes, lib.step_together_leaving.restype = [ptr, ptr, ptr, c_int64, ptr, ptr, ptr, ptr], c_int64
    lib.enter.argtypes, lib.enter.restype = [ptr, ptr, ptr, ptr, ctypes.c_int, c_int64, ptr], c_int64
    lib.signed_root_alone.argtypes, lib.signed_root_alone.restype = [c_int64], c_int64
    lib.arithmetic.argtypes, lib.arithmetic.restype = [], c_int64
    if lib.arithmetic() != by_grids.ARITHMETIC:
        raise RuntimeError(f"the C side computes by arithmetic {lib.arithmetic()} and shifts.py says {by_grids.ARITHMETIC}: they are changed together")
    lib.norm_under_alone.argtypes, lib.norm_under_alone.restype = [ptr, c_int64, ptr, ctypes.c_int, ctypes.c_int, ptr, ptr], None
    lib.rewind_to.argtypes, lib.rewind_to.restype = [ptr, c_int64], c_int64
    lib.stand_at.argtypes, lib.stand_at.restype = [ptr, ptr, c_int64], c_int64
    lib.kinds_known.argtypes, lib.kinds_known.restype = [], c_int64
    lib.runs_known.argtypes, lib.runs_known.restype = [], c_int64
    lib.unpack_alone.argtypes, lib.unpack_alone.restype = [ctypes.c_int, ptr, ptr], None
    lib.runs_row_alone.argtypes, lib.runs_row_alone.restype = [ptr, c_int64, c_int64, ptr], None
    lib.runs_reach_alone.argtypes, lib.runs_reach_alone.restype = [ptr] * 4 + [c_int64] * 7 + [ptr], c_int64
    lib.rows_room_alone.argtypes, lib.rows_room_alone.restype = [ptr, c_int64, ptr, ptr] + [c_int64] * 4, c_int64
    lib.matrix_alone.argtypes, lib.matrix_alone.restype = [ptr] * 8 + [c_int64] * 4 + [ptr], None
    lib.to_length_one_alone.argtypes, lib.to_length_one_alone.restype = [ptr, c_int64, ptr, ctypes.c_int, ptr], None
    lib.hand_out_nothing.argtypes, lib.hand_out_nothing.restype = [ptr, ctypes.c_int, c_int64], None
    lib.pool_new.argtypes, lib.pool_new.restype = [ctypes.c_int, c_int64], ptr
    lib.pool_free.argtypes, lib.pool_free.restype = [ptr], None
    lib.way_at.argtypes, lib.way_at.restype = [c_int64], ptr
    lib.way_name.argtypes, lib.way_name.restype = [ptr], ctypes.c_char_p
    lib.way_takes.argtypes, lib.way_takes.restype = [ptr, c_int64], ctypes.c_int
    lib.matrix_unit_bits.argtypes, lib.matrix_unit_bits.restype = [], c_int64
    lib.sums_alone.argtypes, lib.sums_alone.restype = [ptr, ptr, ptr, c_int64, ptr], None
    lib.asked_alone.argtypes, lib.asked_alone.restype = [ptr, c_int64, ptr, ptr], None
    lib.routed_alone.argtypes, lib.routed_alone.restype = [ptr, c_int64, ptr, ptr], None
    lib.sum16_alone.argtypes, lib.sum16_alone.restype = [ptr, ptr, c_int64], ctypes.c_int64
    lib.row8_alone.argtypes, lib.row8_alone.restype = [ptr, ptr, c_int64, ptr, c_int64], ctypes.c_int64
    lib.scratch_release.argtypes, lib.scratch_release.restype = [], ctypes.c_int64
    lib.scratch_kept.argtypes, lib.scratch_kept.restype = [], ctypes.c_int64
    lib.scratch_taken.argtypes, lib.scratch_taken.restype = [], ctypes.c_int64
    lib.scratch_alone.argtypes, lib.scratch_alone.restype = [c_int64], ctypes.c_int64
    lib.norm_alone.argtypes, lib.norm_alone.restype = [ptr, c_int64, ptr, ctypes.c_int, ctypes.c_int, ptr], None
    lib.reading_alone.argtypes, lib.reading_alone.restype = [ptr, c_int64, ctypes.c_int, ptr, ptr], None
    lib.once_over_root_alone.argtypes, lib.once_over_root_alone.restype = [ptr, c_int64, ptr, ctypes.c_int, ptr, ptr, c_int64, c_int64, ptr], None
    lib.turn_alone.argtypes, lib.turn_alone.restype = [ptr, c_int64, ptr, c_int64, c_int64, ptr], None
    lib.length_one_alone.argtypes, lib.length_one_alone.restype = [ptr, c_int64, ptr, ctypes.c_int, ptr], None
    lib.attend_alone.argtypes, lib.attend_alone.restype = [ptr, c_int64, ptr, ptr, ptr, c_int64, ptr], None
    lib.curve_alone.argtypes, lib.curve_alone.restype = [ptr, c_int64, ptr, ptr, c_int64, ptr], c_int64
    lib.layer_goes_together.argtypes, lib.layer_goes_together.restype = [ptr, c_int64], c_int64
    lib.mixings_known.argtypes, lib.mixings_known.restype = [], c_int64
    lib.image_open.argtypes, lib.image_open.restype = [ctypes.c_char_p, ctypes.c_int, ctypes.c_int, ctypes.c_char_p, ctypes.c_size_t], ptr
    lib.image_model.argtypes, lib.image_model.restype = [ptr], ptr
    lib.image_close.argtypes, lib.image_close.restype = [ptr], None
    lib.image_bytes.argtypes, lib.image_bytes.restype = [ptr, c_int64], c_int64
    lib.image_hold.argtypes, lib.image_hold.restype = [ptr, c_int64], c_int64
    lib.image_let_go.argtypes, lib.image_let_go.restype = [ptr, c_int64], None
    lib.image_use_pool.argtypes, lib.image_use_pool.restype = [ptr, ptr], None
    lib.image_tied.argtypes, lib.image_tied.restype = [ptr], ctypes.c_int
    lib.image_holds.argtypes, lib.image_holds.restype = [ptr], ctypes.c_char_p
    lib.model_bends.argtypes, lib.model_bends.restype = [ptr], ctypes.c_int
    lib.model_layers_alike.argtypes, lib.model_layers_alike.restype = [ptr], ctypes.c_int
    lib.bent.argtypes, lib.bent.restype = [ptr, ptr, c_int64], None
    return lib


def _tiles(w, run):
    """For the matrix unit's sums of 8-bit numbers: rows in groups of 16, filled out with nothing to a multiple of 64
    rows, and for each 4 columns the 16 rows' 4 weights side by side."""
    outs, cols = w.shape
    if cols % 4:
        return None
    full = np.concatenate([w, np.zeros((-outs % 64, cols), dtype=w.dtype)])
    return full.reshape(-1, 16, cols // 4, 4).transpose(0, 2, 1, 3), np.int8


@dataclasses.dataclass(frozen=True)
class Way:
    """One way of doing a product's sums in a call of many positions, as the loader sees it: the C side does the sums
    (``name`` is its name there, and it says whether this processor and this model's format can take it); here is
    what the weights have to be laid out as, and when it is worth it."""
    name: str
    label: str
    from_: int  # with fewer positions in a call than this it was the slower way
    lay: Callable  # a product's weights -> (what the C side wants kept, its type), or None where these weights cannot go this way
    suits: Callable[[int], bool]  # worth it for values in runs of this many columns?
    scores: bool  # lay the scores' weights out too (a large table: as much room again)
    room: Callable[[int, int], int] = lambda outs, cols: 0  # bytes that layout takes for outs x cols weights (0 where they cannot go this way)
    needs: str = ""  # what a processor has to have for it, in a few words: said where a machine cannot go this way
    runs: bool = False  # it is for weights kept in runs of small whole numbers, which it takes as they are kept; and for no others


# Timed on an i7-12700K (inside WSL; one thread and eight, made-up matrices of 2048 to 21504 columns, every kind of runs;
# experiments/time_runs_ways.py): the lanes' way was the faster at every count of positions, 1.05 to 1.3 times at one
# position, 1.2 to 1.5 at two to four, 1.5 to 2 from twelve. One position is left to the own sums all the same: that is
# a token being written, whose time in a pool has not been taken with it.
LANES_FROM = 2
LONG_RUN = 256  # with 8-bit values in shorter runs than this, a run's sums are read out of the matrix unit too often to be worth it
# In the order they are preferred where more than one can be used. The matrix unit takes up to 16 positions in one
# reading of the weights and costs the same however full its squares are; the sums of 16 rows against 4 positions
# read the weights once for every 4. Timed on a quiet M4 Pro, jobs sharing a pass, 0.5B and 1.5B: up to 8
# positions the second is faster (8 positions: 13.4 against 15.7 ms), from 9 to 12 they are level, from 13 the
# unit is (16: 21.0 against 23.7 ms). What was timed and taken out: the system's floating point products (never the fastest at
# the threads a device runs with, and four times the weights' room), and every way of 16-bit values (a format no
# model is written in any more).
WAYS = [
    Way("unit, 8-bit", "the processor's matrix unit, 8-bit sums", 9, _tiles, lambda run: run >= LONG_RUN, True, lambda outs, cols: 0 if cols % 4 else (outs + -outs % 64) * cols,
        needs="a matrix unit (Arm SME) whose vectors hold 512 bits"),
    Way("sixteens, 8-bit", "this program's sums of 16 rows against 4 positions", 1, _tiles, lambda run: run >= 64, True, lambda outs, cols: 0 if cols % 4 else (outs + -outs % 64) * cols,
        needs="an instruction that sums several 8-bit products at once (Arm's dot product, or AVX2 on x86)"),
    # Weights kept in runs: every group of rows is unpacked and laid out once for all the positions of a call, which
    # a call of few does not pay back. Timed on an M4 Pro (8 threads, the first 8 layers of a 27B model whose
    # weights are 4 and 8 bits in runs): 16 and 17 positions level with the own sums, 24 positions 1.18 times as
    # fast, 32: 1.36, 64: 1.78, 128: 2.0.
    Way("unit, in runs", "the processor's matrix unit, weights kept in runs", 24, lambda w, run: None, lambda run: run == by_runs.VALUES_RUN, True,
        needs="a matrix unit (Arm SME) whose vectors hold 512 bits", runs=True),
    # On x86 such weights' own sums give every position's values the weights' signs and add four columns' sums up
    # to runs; this way lays a call's values and a row's columns out so that neither is needed (see the C side).
    Way("lanes, in runs", "this program's sums with a run of the weights to a lane of a vector, weights kept in runs", LANES_FROM, lambda w, run: None,
        lambda run: run == by_runs.VALUES_RUN, True, needs="AVX2 on x86", runs=True),
]


def ways_here(lib, run):
    """The ways this build of the C side has that this processor can use for values in runs of ``run`` columns,
    with the C side's handle for each, in the order of WAYS."""
    handles, number = {}, 0
    while (handle := lib.way_at(number)) is not None:
        if lib.way_takes(handle, run):
            handles[lib.way_name(handle).decode()] = handle
        number += 1
    return [(way, handles[way.name]) for way in WAYS if way.name in handles]


def way_names(lib):
    names, number = [], 0
    while (handle := lib.way_at(number)) is not None:
        names.append(lib.way_name(handle).decode())
        number += 1
    return names


class Checked:
    """What a matrix kept in runs and a product's rows are held against as a piece is held
    (``runs.refuse_past_limits``, ``runs.refuse_without_room``), done by the compiled library. A model of tens of
    billions of weights has tens of thousands of matrices, and each of those checks is a run of small operations
    on small arrays, whose cost is in the calling: together they took as long as everything else a piece is held
    by. What the library takes, it takes as they do, and gives the same numbers; what it refuses is handed to
    them, and they say what is wrong. Whatever is not laid out as the library reads it goes to them as it comes."""

    def __init__(self, lib):
        self.lib = lib

    def past_limits(self, name: str, kind: int, cols: int, block_scale, run_scale=None, run_less=None, block_less=None):
        """As ``runs.refuse_past_limits``."""
        return self.held_to_limits(name, kind, cols, block_scale, run_scale, run_less, block_less)[0]

    def held_to_limits(self, name: str, kind: int, cols: int, block_scale, run_scale=None, run_less=None, block_less=None):
        """What ``runs.refuse_past_limits`` gives, and where the four arrays lie that were gone through for it (None
        for one the kind has none of), or None in place of all four where the reference was asked. A caller that
        hands the arrays on to the C side hands on those places: what is read later is what was held to the
        limits here, and no array is asked where it lies a second time (which costs as much as going through a
        small one)."""
        given = (name, kind, cols, block_scale, run_scale, run_less, block_less)
        if not (_whole(kind) and 0 <= kind < len(by_runs.KINDS) and cols <= by_runs.EXACT_COLUMNS and _lies_as(block_scale, np.int32) and block_scale.ndim == 2):
            return by_runs.refuse_past_limits(*given), None
        a_run, to_a_block, _, scaled, offsets = by_runs.KINDS[kind]
        rows, blocks = block_scale.shape
        of_runs = lambda array, dtype: _lies_as(array, dtype) and array.ndim and len(array) == rows and array.size == rows * blocks * to_a_block  # noqa: E731
        if (scaled and not of_runs(run_scale, np.int8)) or (offsets and not (scaled and of_runs(run_less, np.uint8) and _lies_as(block_less, np.int32)
                                                                              and block_less.shape == block_scale.shape)):
            return by_runs.refuse_past_limits(*given), None
        together = np.empty(rows, dtype=np.int64)
        where = (block_scale.ctypes.data, run_scale.ctypes.data if scaled else None, run_less.ctypes.data if offsets else None, block_less.ctypes.data if offsets else None)
        if self.lib.runs_reach_alone(*where, rows, blocks, to_a_block, by_runs.MOST[kind], by_runs.WIDE, a_run * to_a_block,
                                     max(1, by_runs.CHECKED_AT_ONCE // max(1, blocks * to_a_block)), together.ctypes.data):
            by_runs.refuse_past_limits(*given)
            raise RuntimeError(f"{name}: the two ways a matrix kept in runs is held against a core's limits do not agree on it")
        return together, where

    def without_room(self, name: str, reach, by, bias=None, times: int = 1, shared: int = 1, back: int = 0) -> None:
        """As ``runs.refuse_without_room``."""
        given = (name, reach, by, bias, times, shared, back)
        # (what multiplies a sum is reckoned by the reference as the kind of number it comes as: only Python's own whole numbers are the library's)
        if not (type(by) is np.ndarray and by.ndim and all(type(number) is int and _whole(number) for number in (times, shared, back))):
            return by_runs.refuse_without_room(*given)
        rows = np.ascontiguousarray(by, dtype=np.int64).reshape(-1)
        if not rows.size:
            return
        if _lies_as(reach, np.int64) and reach.ndim == 1 and reach.size == rows.size:
            most = reach
        elif _whole(reach) and reach >= 0:
            most = np.array([reach], dtype=np.int64)
        else:
            return by_runs.refuse_without_room(*given)
        try:
            added = None if bias is None else np.ascontiguousarray(bias, dtype=np.int64).reshape(-1)
        except Exception:  # noqa: BLE001 (the reference refuses a bias that is no row of such numbers, after all it looks at first)
            return by_runs.refuse_without_room(*given)
        if (added is not None and (added.size != rows.size or not added.flags.aligned)) or not rows.flags.aligned:
            return by_runs.refuse_without_room(*given)
        if self.lib.rows_room_alone(most.ctypes.data, most.size, rows.ctypes.data, None if added is None else added.ctypes.data, rows.size, int(times), int(shared), int(back)):
            by_runs.refuse_without_room(*given)
            raise RuntimeError(f"{name}: the two ways a product's rows are held against the room their sums have do not agree on it")


def _whole(number) -> bool:
    """Whether this is one whole number that 64 bits with a sign hold."""
    return isinstance(number, (int, np.integer)) and not isinstance(number, bool) and -(2**63) <= number < 2**63


def _lies_as(array, dtype) -> bool:
    """Whether these are numbers of this kind lying one after another in memory, each where such a number may
    start, as the compiled library reads them; and an array of numpy's own and no other kind of one (one that
    reckons in its own way, or says of itself what it likes, is the reference's to read)."""
    return type(array) is np.ndarray and array.dtype == dtype and (lies := array.flags).c_contiguous and lies.aligned


# The kinds of number a model's file is written in: whole numbers a core can take as they are, or widen, with
# nothing lost. (One of 64 bits without a sign, or one that is not whole, changes as it is brought to the 64 bits
# with a sign the checks and the cores reckon in: a check would then pass a number that is not the file's.)
WRITTEN_AS = frozenset(np.dtype(kind) for kind in (np.int8, np.uint8, np.int16, np.int32, np.int64))


def written_of(arrays):
    """The shape of every array by name, and the kind of number it is written as. For a file of arrays opened and
    not read (what ``numpy.load`` gives for an .npz), from each array's own header; nothing else of the file is
    read. Such a file has each array once, as the member called by its name and ".npy": in one that has a member
    called otherwise, two by one name, or one that goes by another name where it lies than in the file's list,
    the array looked at here need not be the one that is read, and the file is refused (ValueError). Every member
    is looked at as the file's list has it, so with each name there once, whoever reads an array by its name reads
    the member that was looked at."""
    opened = getattr(arrays, "zip", None)
    if opened is None:
        return {key: (np.asarray(value).shape, np.asarray(value).dtype) for key, value in arrays.items()}
    from ...npz_map import header
    from . import stored

    found = {}
    for called, listed in stored.members(opened).items():
        name = listed.filename
        try:
            with opened.open(listed) as member:
                shape, _, kind = header(member)
        except zipfile.BadZipFile as error:  # (as where the member lies it goes by another name than the list's)
            raise ValueError(f"{name}: this member of the file cannot be read as the file's list has it ({error}): the file is not a model's") from None
        found[called] = (shape, kind)
    return found


def refuse_other_numbers(kinds) -> None:
    """A file with an array written as another kind of number than a model's file has (``WRITTEN_AS``) is refused.
    ``kinds``: every array's name -> the kind its header says."""
    other = sorted(name for name, kind in kinds.items() if np.dtype(kind) not in WRITTEN_AS)
    if other:
        raise ValueError(f"{other[0]}: written as numbers of the kind {np.dtype(kinds[other[0]])}, where a model's file has whole numbers "
                         f"of 8, 16, 32 or 64 bits with a sign, or of 8 without: the file is not a model's")


def shapes_of(arrays):
    """The shape of every array by name (``written_of``)."""
    return {name: shape for name, (shape, _) in written_of(arrays).items()}


def written_as_a_models(arrays):
    """``written_of``, of a file written in the kinds of number a model's file has (``refuse_other_numbers``).
    The first thing a core asks of a file, before it reads a number of it: every number it then reads, as a
    whole number of 64 bits with a sign, is the number the file says."""
    written = written_of(arrays)
    refuse_other_numbers({name: kind for name, (_, kind) in written.items()})
    return written


def shapes_with_runs(written, in_runs):
    """The shape of every array by name, of what ``written_as_a_models`` gave; and for a matrix kept in runs of
    small whole numbers the shape its 8-bit weights would have, under their name ("….w"). A file whose weights are
    not written as the numbers a core reads them as is refused here, where both cores come for the shapes."""
    by_runs.refuse_other_kinds({name: kind for name, (_, kind) in written.items()}, in_runs)
    shapes = {name: shape for name, (shape, _) in written.items()}
    for name, kind in in_runs.items():
        shapes[name + ".w"] = by_runs.shape(shapes, kind, name)
    return shapes


def run_of(arrays):
    """How many columns a run of a model's 8-bit values has. A model that does not say (its sums took 16-bit values)
    is one no core computes any more: said here, for every core, before anything is laid out or handed to C."""
    if "values.run" not in arrays.keys():
        raise ValueError("its sums take 16-bit values (it has no 'values.run'): that format is no longer computed. "
                         "Write the model again with integer_spec.py --run N: 8-bit values")
    return int(arrays["values.run"][0])


def preferred(lib, arrays):
    """The way a model's products of many positions go where nobody says: the first that can be used and suits it, or None."""
    run, kept_in_runs = run_of(arrays), bool(by_runs.names(arrays))
    return next((way for way, _ in ways_here(lib, run) if way.suits(run) and (kept_in_runs or not way.runs)), None)


def below_of(lib, arrays, way):
    """The way products go in a call of fewer positions than ``way`` is worth it from: one that is worth it from
    fewer, suits the model and takes the weights as ``way`` lays them (so nothing more is kept). With the C
    side's handle for it; or None. The matrix unit's squares of 16 positions are for 8 and more; a pass shared
    by 3 or 6 jobs is between that and the sums of one position."""
    run = run_of(arrays)
    return next(((found, handle) for found, handle in ways_here(lib, run)
                 if found.from_ < way.from_ and found.lay is way.lay and found.suits(run)), None) if way else None


def threads_measured(model, counts, tokens=12, guesses=16, prompt=200, rounds=3, margin=0.05, job=None):
    """How many threads to give a product over one position, and how many a step over several, by timing both on
    this machine as it is now. For each count: a few tokens one at a time; then ``guesses`` checked after the rest
    of ``prompt`` tokens (the best token after each), and the ``prompt`` read in one call. The two calls lean on
    different steps (the scores and looking back over what was read; the products of many positions, which may go
    a way that does not care how many threads it is given), so their times are added. The counts are taken in turn
    ``rounds`` times and the middle time of each kept: other work on the machine comes and goes, and a count that
    is fast only when the machine happens to be free is not the one wanted. Of counts within ``margin`` of the
    fastest the smallest is taken, which leaves the most for that other work. The model's state is left empty
    (or ``job``, if the reading is to be done in a job's memory and not the model's own: it needs room for ``prompt``).
    Gives the two counts, and what was timed (seconds a token, seconds for the two calls together) for each count."""
    if job is not None:  # the same three calls, in a job's memory
        model = _InAJob(model, job)
    text = [(7919 * n + 13) % min(150000, model.vocab) for n in range(max(prompt, tokens + 1))]
    one, several = {count: [] for count in counts}, {count: [] for count in counts}
    for _ in range(rounds):
        for count in counts:
            model.use(count)
            model.rewind()
            model.step(text[0])  # the first call after a change of count wakes threads
            took = []
            for token in text[1:1 + tokens]:
                began = time.perf_counter()
                model.step(token)
                took.append(time.perf_counter() - began)
            one[count].append(sorted(took)[len(took) // 2])
            model.rewind()
            model.read(text[:prompt - guesses], wanted=0)
            began = time.perf_counter()
            model.read(text[prompt - guesses:prompt], wanted=guesses)
            checked = time.perf_counter() - began
            model.rewind()
            began = time.perf_counter()
            model.read(text[:prompt], wanted=1)
            several[count].append(checked + time.perf_counter() - began)
    model.rewind()
    one, several = ({count: sorted(took)[len(took) // 2] for count, took in timed.items()} for timed in (one, several))

    def least(took):
        best = min(took.values())
        return min(count for count, t in took.items() if t <= best * (1 + margin))
    return least(one), least(several), one, several


class _InAJob:
    """A model read in a job's memory through the calls ``threads_measured`` makes of a model's own."""

    def __init__(self, whole, job):
        self._whole, self._job, self.vocab = whole, job, whole.vocab

    def use(self, one, several=None):
        self._whole.use(one, several)

    def rewind(self):
        self._job.take_back(self._job.read)

    def step(self, token):
        return self._whole.part(self._job, tokens=[token])[0]

    def read(self, tokens, wanted=1):
        return self._whole.part(self._job, tokens=list(tokens), wanted=wanted)


# How many jobs a pass is shared by at most. What a pass costs is mostly its sums, which a position more adds
# little to; what it adds is each job's look back over its own text, which is not shared.
MOST_TAKEN_BACK = 64  # positions a pass is asked to keep to be given back one by one, at most: what a guess reads ahead is a few, and a text read whole is not a guess
TOGETHER = 16


def nothing_yet(count, dtype):
    """So many numbers, all zero, for a job to remember in. A large run of them is the system's own memory, not
    the allocator's: when the job is gone it is the system's again at once. (Handed back to an allocator it may
    stay with the process: on macOS a gigabyte of jobs long gone did, for good.)"""
    size = count * np.dtype(dtype).itemsize
    if size < 256 << 10:
        return np.zeros(count, dtype=dtype)
    import mmap

    return np.frombuffer(mmap.mmap(-1, size), dtype=dtype)


def kept_at_most(window: int, gives_back: int) -> int:
    """The most positions a job keeps of a layer that looks at its last ``window``, where ``gives_back`` positions of
    a pass are given back: the ones the next position looks at, and those given back (one at the least, the
    position being read)."""
    return window - 1 + max(gives_back, 1)


class Job:
    """What one job remembers of a part of the model (layers ``first`` up to ``last``), by what mixes each layer's
    positions. A layer that looks back: its keys and values, with room for so many tokens; or, where it looks at
    its last positions only and ``gives_back`` is said, of the last of them: the ones a position looks at and so many
    less one to spare, written round a ring, so that as many positions as that can be read in one go or given back
    before a position still looked at is written over (None: every position's, and any number given back). What
    the rows no longer hold is refused in words, here and by the C side, never read. A layer that keeps a
    matrix: each head's matrix, how much of it counts and how coarse it stands, and what the last few positions'
    queries, keys and values were summed to: the same room however long the text, and a way back to how it stood
    a token ago only through the last pass, where that was read to be taken back (``take_back``,
    ``keep_to_take_back``). ``reads_tokens`` and ``gives_scores`` say whether the part, where it
    starts or ends the model, also turns tokens into the stream and the stream into scores (a part can start at
    the first layer and still be handed the stream, or end at the last and hand it on)."""

    def __init__(self, whole, room, first=0, last=None, reads_tokens=None, gives_scores=None, gives_back=None):
        self.first, self.last, self.room = first, whole.layers if last is None else last, room
        self.reads_tokens = first == 0 if reads_tokens is None else reads_tokens
        self.gives_scores = self.last == whole.layers if gives_scores is None else gives_scores
        if (self.reads_tokens and first != 0) or (self.gives_scores and self.last != whole.layers) or not 0 <= first <= self.last <= whole.layers:
            raise ValueError(f"no such part of a model of {whole.layers} layers: {first} to {self.last}, tokens in {self.reads_tokens}, scores out {self.gives_scores}")
        self.lib, self._model = whole.lib, whole.model
        # where each layer of the part lies among those of its sort: the ones that look back, the ones that keep a matrix
        keeping = [whole.kinds[n] == by_grids.MATRIX for n in range(first, self.last)]
        self.looking = {first + at: sum(not kept for kept in keeping[:at]) for at, kept in enumerate(keeping) if not kept}
        self.keeping = {first + at: sum(keeping[:at]) for at, kept in enumerate(keeping) if kept}
        # numbers each layer that looks back remembers of one token (keys, and as many values), in the part's order;
        # how many positions it looks at (0: every one), how many it has rows for, and where its rows begin
        self.each = [whole.at[number].kept for number in sorted(self.looking)]
        self.windows = [int(whole.at[number].window) for number in sorted(self.looking)]
        self.gives_back = gives_back
        some = max(len(self.each), 1)
        self.rows = np.full(some, room, dtype=np.int64)
        for slot, window in enumerate(self.windows):
            if gives_back is not None and window and kept_at_most(window, gives_back) < room:
                self.rows[slot] = kept_at_most(window, gives_back)
        self.start = np.zeros(some, dtype=np.int64)
        self.start[1:len(self.each)] = np.cumsum(self.rows[:len(self.each)] * np.array(self.each, dtype=np.int64))[:-1]
        self.oldest = np.zeros(some, dtype=np.int64)  # the earliest position each still has (the C side moves it)
        count = max(int(sum(int(rows) * each for rows, each in zip(self.rows, self.each))), 1)
        self.keys, self.values = nothing_yet(count, np.int16), nothing_yet(count, np.int16)
        self.kept = []  # what the layers that keep a matrix remember, and the shape of a layer's: matrices, shares, coarseness, last positions
        if self.keeping:
            m = whole.model
            heads, entering = int(m.value_heads), 2 * int(m.key_heads * m.key_wide) + int(m.value_heads * m.wide)
            shapes = ((heads, int(m.wide), int(m.key_wide)), (heads,), (heads,), (int(m.taps) - 1, entering))  # (a matrix: a value's column after another)
            self.kept = [(nothing_yet(len(self.keeping) * int(np.prod(shape)), dtype), shape) for shape, dtype in zip(shapes, (np.int32, np.int64, np.int64, np.int16))]
        self.state = State(0, room, self.keys.ctypes.data, self.values.ctypes.data, *(numbers.ctypes.data for numbers, _ in self.kept))
        self.state.start, self.state.rows, self.state.oldest = self.start.ctypes.data, self.rows.ctypes.data, self.oldest.ctypes.data
        # A part with the layer a table is read before: what the last positions added from it, brought to length one
        # (so many positions x the stream's width, the earliest first), which the next pass's sums over positions take.
        # ... and the last tokens it read, by which (with the next ones) the next positions' rows of the table are found:
        # as many as a row is found by besides a position's own, the end-of-text token where the text has not that many yet.
        reads = getattr(whole, "table_before", None)
        self.reads_table = reads is not None and first <= reads[0] < self.last
        self.table_tail = self.table_last = None
        if self.reads_table:
            if not self.reads_tokens:
                raise ValueError(f"a part from layer {first} with the layer a table is read before ({reads[0]}): the rows are found by the tokens, so such a part reads them (it starts the model)")
            self.table_at, self._no_token = reads[0], reads[3]
            self.table_tail = nothing_yet(reads[1] * whole.stream_width, np.int16).reshape(reads[1], whole.stream_width)
            self.table_last = np.full(reads[2], reads[3], dtype=np.int64)
            self.state.table_tail = self.table_tail.ctypes.data
        # A model whose attention looks only at positions chosen for it: for each layer of the part that looks back,
        # the key of every group of positions read whole (room for as many as the job's positions make), and the small
        # keys of the group not yet whole, added up. The sum is kept as it stands only.
        self.chooses = getattr(whole, "chooses", None) if self.looking else None
        self.chose = self.filling = None
        # ... A job brought here without those keys (from a core that does not choose) reads no further than such a
        # model always looks at: up to there nothing is chosen. ``reads_to``: that many positions; None: as far as there is room.
        self.reads_to = None
        if self.chooses:
            self.group, self.small = self.chooses[1], self.chooses[3]
            self.chose = nothing_yet(len(self.looking) * (room // self.group) * self.small, np.int16)
            self.filling = np.zeros(len(self.looking) * self.small, dtype=np.int64)
            self.state.chose, self.state.filling = self.chose.ctypes.data, self.filling.ctypes.data
        # What stands only as it is (matrices, what a table gave the last positions, a group's keys added up): where
        # it stands, and, of a pass read to be taken back, what gives its last positions back one by one (``Back``;
        # the room for that is made when such a pass first comes, ``keep_to_take_back``).
        self.back, self._back, self._stood, self._brought = None, [], [], []
        if self.keeping or self.reads_table or self.chooses:
            self.back = Back()
            self.state.back = ctypes.addressof(self.back)
        self._last_through = None if not self.reads_table else self.table_last.copy()  # the last tokens before the last pass, then that pass's: ``table_last`` at each of its positions
        self._last_from = 0  # ... which began after so many positions

    @property
    def read(self):
        return int(self.state.read)

    @property
    def nbytes(self):
        return (self.keys.nbytes + self.values.nbytes + sum(numbers.nbytes for numbers, _ in self.kept) + (self.table_tail.nbytes if self.reads_table else 0)
                + (self.chose.nbytes + self.filling.nbytes if self.chooses else 0) + sum(numbers.nbytes for numbers in self._back))

    def a_position_takes(self):
        """Bytes it remembers of each position read: of the layers that look back, a position's keys and values,
        and where positions are chosen its share of its group's key (rounded up). Not what stands as it is
        however long the text."""
        chosen_by = -(-2 * self.small // self.group) if self.chooses else 0
        return 2 * 2 * sum(self.each) + len(self.looking) * chosen_by

    def marked_and_given_back_take(self):
        """Bytes giving positions back and a mark of the job (``marked``) come to at most, over what it remembers by
        position: the record of a pass read for that and what stands only as it is, and the mark's copy of both."""
        return 2 * (self.most_to_take_back() + (self.filling.nbytes if self.filling is not None else 0))

    @staticmethod
    def mark_takes(mark):
        """Bytes a mark holds (``marked``): its copy of what stands only as it is, and of what the last pass kept."""
        if len(mark) == 1:
            return 0
        _, stood, _, record = mark
        return stood.nbytes + sum(numbers.nbytes for numbers in record)

    def keep_to_take_back(self, positions):
        """Ask the next pass to keep what gives its last ``positions`` back one by one (``take_back``): what stands
        only as it is as it stood before the first of them, and what each of them brought to it. Costs the pass a
        copy of that, and the job that much more memory from the first such pass on; a job of layers that look
        back only keeps every position anyway, and nothing is asked. More than ``MOST_TAKEN_BACK`` are not kept:
        such a pass is taken back as any other."""
        if self.back is None or positions > MOST_TAKEN_BACK:
            return
        if positions > self.back.rows:
            self._room_to_take_back(min(max(positions, 2 * int(self.back.rows)), MOST_TAKEN_BACK))
        self.back.wanted = positions

    def _stands_only_as_it_is(self):
        """What a copy is kept of, as it stood before the first position that may be given back (each, or None where
        the job has none such): which of the layers that look back choose (said by the pass, ``back_t``), then the
        matrices, shares, coarseness and last positions, what a table gave the last positions, a group's keys added up."""
        return ([np.zeros(max(len(self.looking), 1), dtype=np.int64)] + ([numbers for numbers, _ in self.kept] or [None] * 4)
                + [self.table_tail if self.reads_table else None, self.filling if self.chooses else None])

    def _a_position_brings(self):
        """What is kept of each position that may be given back: how many numbers, of which kind (or None), in the order ``back_t`` has them."""
        m, keeping, looking = self._model, len(self.keeping), len(self.looking)
        keys, values, heads = (int(m.key_heads * m.key_wide), int(m.value_heads * m.wide), int(m.value_heads)) if keeping else (0, 0, 0)
        a_row = [(keeping * size, dtype) if keeping else None for size, dtype in (
            (keys, np.int16), (keys, np.int16), (values, np.int32), (heads, np.int32), (heads, np.int64), (2 * keys + values, np.int16))]
        return a_row + [(self.table_tail.shape[1], np.int16) if self.reads_table else None, (looking * self.small, np.int64) if self.chooses else None]

    def most_to_take_back(self):
        """The most memory this job comes to spend on giving positions back (``keep_to_take_back``), over what it
        spends before any pass asks: the copy of what stands only as it is, and what ``MOST_TAKEN_BACK`` positions
        bring. Nothing where every position is kept anyway."""
        if self.back is None:
            return 0
        return (sum(like.nbytes for like in self._stands_only_as_it_is() if like is not None)
                + MOST_TAKEN_BACK * sum(of[0] * np.dtype(of[1]).itemsize for of in self._a_position_brings() if of is not None))

    def _room_to_take_back(self, rows):
        """Room for what ``rows`` positions bring, and (made once) for what stands only as it is as it stood. Made
        for as many as are asked for and no more at first, twice as many each time more are: what 64 positions
        bring is more than the matrices themselves, and what guesses ahead asks for 16. What the rows held is
        carried over: a pass kept before gives its positions back until another is read, and the pass this is
        made for may not be."""
        if not self._stood:
            self._stood = [None if like is None else np.zeros_like(like) for like in self._stands_only_as_it_is()]
        a_row = self._a_position_brings()
        brought = []
        for of, had in zip(a_row, self._brought or [None] * len(a_row), strict=True):
            numbers = None if of is None else np.zeros(rows * of[0], dtype=of[1])
            if had is not None:
                numbers[:had.size] = had  # (a position's numbers lie together, the first position's first)
            brought.append(numbers)
        self._brought = brought
        self._back = [numbers for numbers in self._stood + brought if numbers is not None]
        for (name, _), numbers in zip(Back._fields_[8:], self._stood + brought, strict=True):  # (after the counts: every address)
            setattr(self.back, name, None if numbers is None else numbers.ctypes.data)
        self.back.rows = rows

    def take_back(self, tokens):
        """Forget the last ``tokens`` read. (Fewer than none: tokens just taken back and not read over since are
        remembered again.) Where the part has layers that keep a matrix, all of them or none, or again where it
        stood, unless the last pass was read to be taken back (``keep_to_take_back``): a matrix is not kept as it
        stood at each token, and the positions of such a pass are brought to it again as far as is kept. Likewise
        what a table gave the last positions, and a group's keys added up."""
        keep = max(self.read - tokens, 0)
        if tokens > 0:
            self._still_has(keep, f"cannot take back {tokens} of the {self.read} tokens read")
        if self.back is None:
            if tokens < 0:
                self.state.read = keep
            else:
                self.lib.rewind_to(ctypes.byref(self.state), keep)
        elif self.lib.stand_at(ctypes.byref(self._model), ctypes.byref(self.state), keep):
            raise ValueError(f"cannot take back {tokens} of the {self.read} tokens read: " + (
                "a layer that keeps a matrix does not keep it as it stood at each token" if self.keeping else
                "what a table gave the last positions is kept as it stands only" if self.reads_table else
                "the keys positions are chosen by are kept as they stand only") + ", so all of them or none (or those of a pass read to be taken back)")
        if self.reads_table:  # the last tokens as they were at that position (nothing read: none before the next)
            through = self._last_through[:len(self.table_last) + keep - self._last_from]
            self.table_last[:] = through[-len(self.table_last):] if keep else self._no_token
        if not self.read:
            self.reads_to = None  # (it begins again: the keys its positions are chosen by are made from the first position on)

    def goes_back_to(self):
        """The earliest position, short of the first, that the job can be taken back to and read on from: where
        a layer keeps its last positions only, one whose every layer still has the earliest position it looks at
        (0: any position; past the room: none, a layer that looks at every position having lost some). By what the
        job itself knows of its layers: positions are taken back while the model's layers are out of memory too.
        (The C side asks the same of the layers a pass goes through before it reads: ``goes_on``.)"""
        return max((int(oldest) + window - 1 if window else self.room + 1 for window, oldest in zip(self.windows, self.oldest) if oldest), default=0)

    def _still_has(self, at, doing):
        """Refuse, in words, to stand at position ``at`` (other than the first) where a layer no longer has what
        that position looks at."""
        least = self.goes_back_to()
        if 0 < at < least:
            raise ValueError(f"{doing}: its layers that look at their last positions only keep those"
                             + (f" and {self.gives_back - 1} more" if self.gives_back else "") + f", and what a job that has read {at} "
                             f"tokens looks at has been written over since (it goes back to {least} tokens read at the least, or to none)")

    def stands_kept(self):
        """Refuse a job that stands where its layers no longer have what its next position looks at."""
        self._still_has(self.read, f"cannot read on from the {self.read} tokens read")

    def marked(self):
        """Where the job stands, to be put there again (``back_to``) whatever it reads meanwhile: how many
        positions it has read, what stands only as it is, and what its last pass kept to give positions back by
        (so that, put there again, it gives them back as before). Of a job whose layers all look back: what
        they remember of a position lies by position, and a position read again is written over. One with a
        layer that keeps a matrix, or the layer a table is read before, is refused: what stands only as it is
        there is the matrices themselves."""
        if self.keeping or self.reads_table:
            raise ValueError("a job of layers that look back is marked: where one keeps a matrix, or a table is read, what stands only as it is would be copied whole")
        if self.back is None:
            return (self.read,)
        counts = tuple(int(getattr(self.back, name)) for name, _ in Back._fields_[:8])
        return self.read, self.filling.copy(), counts, [numbers.copy() for numbers in self._back]

    def back_to(self, mark):
        """Put the job where it stood when ``mark`` was taken (``marked``), having read no further than that since
        but for positions past it, which are forgotten."""
        read, *kept = mark
        self._still_has(read, f"cannot go back to the {read} tokens read when it was marked")
        if kept:
            filling, counts, record = kept
            self.filling[:] = filling
            for (name, _), count in zip(Back._fields_[:8], counts):
                if name != "rows":  # (the room may have grown since: what was kept lies at its start)
                    setattr(self.back, name, count)
            for numbers, had in zip(self._back, record, strict=True):
                numbers[:had.size] = had
        self.state.read = read
        if not read:
            self.reads_to = None

    def stands_as(self, other):
        """Come to stand as ``other`` does, a job of the same part of the same model with the same room: what it
        remembers of every position read is copied, and what its last pass kept to give positions back by, so
        that this one gives them back as that one would. Of jobs whose layers all look back, as ``marked``."""
        if ((other.first, other.last, other.room, other.reads_tokens, other.gives_scores, list(other.rows))
                != (self.first, self.last, self.room, self.reads_tokens, self.gives_scores, list(self.rows))):
            raise ValueError("a job comes to stand as another of the same part and with the same room does")
        mark = other.marked()
        self.keys[:], self.values[:], self.oldest[:] = other.keys, other.values, other.oldest
        if self.chooses:
            self.chose[:] = other.chose
        if other.back is not None and int(other.back.rows) > (int(self.back.rows) if self._back else 0):
            self._room_to_take_back(int(other.back.rows))
        self.back_to(mark)
        self.reads_to = other.reads_to

    def past_what_it_reads(self, more):
        """Refuse ``more`` positions where they would take a job that came without the keys its positions are
        chosen by past what such a model always looks at."""
        if self.reads_to is not None and self.read + more > self.reads_to:
            raise ValueError(f"no room left for these positions: it was brought here without the keys its positions are chosen by, so it reads "
                             f"{self.reads_to} at most (what such a model always looks at), and has read {self.read}")

    def stands_at(self, read):
        """Say how many tokens it has read (after ``put`` brought their layers' memory from elsewhere)."""
        self.state.read = read
        if self.back is not None:
            self.back.count, self.back.stands = 0, read  # (it stands there, and nothing of a pass here gives positions back)
        if self.reads_table:
            self._last_through, self._last_from = self.table_last.copy(), read

    def layer(self, number):
        """What layer ``number`` remembers of the tokens read. A layer that looks back: keys and values, each tokens
        x numbers a token, the earliest first: of every token read, or, where it has kept its last positions only,
        of the last so many it still has. A layer that keeps a matrix: every head's matrix (heads x a value's width x a key's: a
        value's column after another, as the core keeps it), share and coarseness, and what the last positions
        were summed to (all of which stand as they are only once a token has been read)."""
        of_table = [self.table_tail, self.table_last] if self.reads_table and number == self.table_at else []  # (after the layer's own: what the table's step remembers)
        if number in self.keeping:
            return [numbers.reshape(-1, *shape)[self.keeping[number]] for numbers, shape in self.kept] + of_table
        chosen_by = []  # (after the layer's keys and values: the keys of the groups read whole, and the sum the group not yet whole has come to)
        if self.chooses:
            at = self.looking[number]
            chosen_by = [self.chose.reshape(-1, self.room // self.group, self.small)[at, :self.read // self.group], self.filling.reshape(-1, self.small)[at]]
        slot = self.looking[number]
        rows, oldest = int(self.rows[slot]), int(self.oldest[slot])
        if not oldest and self.read <= rows:  # (every position read, each in its own row)
            return [self._of(kept, number)[:self.read] for kept in (self.keys, self.values)] + chosen_by + of_table
        still = np.arange(oldest, self.read) % rows
        return [self._of(kept, number)[still] for kept in (self.keys, self.values)] + chosen_by + of_table

    def _of(self, kept, number):
        """Layer ``number``'s rows of the keys or the values the job remembers: a position in the row its number
        leaves when divided by the rows there are (its own, where there is one for every position)."""
        slot = self.looking[number]
        start, rows = int(self.start[slot]), int(self.rows[slot])
        return kept[start:start + rows * self.each[slot]].reshape(rows, self.each[slot])

    def put(self, number, *given):
        """Take what a layer remembered elsewhere (as ``layer`` gives it, and then how many tokens had been read). Of a
        layer that looks back the keys and values of the last positions read will do where it looks at its last ones
        only: at least those the next position looks at, and the job then goes back no further than they allow."""
        *given, read = given
        if self.reads_table and number == self.table_at:
            *given, tail, last = given
            self.table_tail[:], self.table_last[:] = np.asarray(tail, dtype=np.int16).reshape(self.table_tail.shape), np.asarray(last, dtype=np.int64)
        if number in self.keeping:
            for (numbers, shape), mine in zip(self.kept, given, strict=True):
                numbers.reshape(-1, *shape)[self.keeping[number]] = np.asarray(mine, dtype=numbers.dtype).reshape(shape)
            return
        if self.chooses:
            *given, groups, filling = given
            at = self.looking[number]
            self.chose.reshape(-1, self.room // self.group, self.small)[at, :read // self.group] = np.asarray(groups, dtype=np.int16).reshape(read // self.group, self.small)
            self.filling.reshape(-1, self.small)[at] = np.asarray(filling, dtype=np.int64).reshape(self.small)
        slot = self.looking[number]
        rows, window = int(self.rows[slot]), self.windows[slot]
        for kept, mine in zip((self.keys, self.values), given, strict=True):
            mine = np.asarray(mine, dtype=np.int16).reshape(-1, self.each[slot])
            came = len(mine)
            if not (min(read, window - 1) if window else read) <= came <= read:
                raise ValueError(f"layer {number} came with {came} of the {read} positions read: " + (
                    f"it looks at its last {window}, so the last {min(read, window - 1)} at least" if window else "it looks at every one, so all of them"))
            lie = min(came, rows)  # (the last so many: all that came, where every position has a row)
            self._of(kept, number)[np.arange(read - lie, read) % rows] = mine[came - lie:]
            self.oldest[slot] = read - lie


PRODUCTS = (("q", True), ("k", True), ("v", True), ("o", False), ("gate", False), ("up", False), ("down", False))  # a layer's, and whether each has a bias
BIASED = {short for short, biased in PRODUCTS if biased} | {"fade"}  # the products that can have a bias, by name: a layer's, and a head's own number in its fading


def beside(numbers: pathlib.Path) -> pathlib.Path:
    """Where a model laid out for the processor's core is kept: next to the file of its numbers."""
    return numbers.with_suffix(".img")


def lying_in(path):
    """What gives the arrays of the file of numbers at ``path`` where they lie (``stored.Together``), found when it
    is called: None where the file cannot be read that way."""
    def lying():
        from . import stored

        found = stored.where_they_lie(path)
        return found.together() if found is not None else None

    return lying


def read_through(mapped) -> None:
    """Bring an array that lies mapped into memory: a byte of every page of it is read, in order."""
    flat = mapped.reshape(-1).view(np.uint8)
    if flat.size:
        int(flat[::4096].sum()) + int(flat[-1])


def table_mapped(arrays, beside):
    """Of a model that keeps a table as its file has it (a few bits a weight, too large to read whole): the table's
    arrays mapped where they lie in the model's file ``beside``, by their names; None for any other model, or
    where no file is said (the arrays are then read as they are asked for)."""
    if beside is None or "table" not in arrays.keys():
        return None
    under = f"{int(arrays['table'][0])}.table."
    names = [under + part for part in (*by_tokens.AS_IT_LIES, "m") if under + part in arrays.keys()]
    if len(names) != 2 or under + "m" not in names:
        return None
    from ...npz_map import mapped_together

    return mapped_together(beside, names)


class Processor:
    """What computes on a processor: the C code built for it, the threads work is handed out to, and how many
    of them a product over one position gets and a step over several."""

    def __init__(self, threads=(6, 8), most=None, laid=beside):
        """``threads``: how many take a product over one position and how many a step over several. ``most``: if
        given, those two are only where it starts: with the first whole model it holds it times itself
        (``settle``) and takes what was fastest, trying up to ``most`` threads. ``laid``: where a model laid
        out for this core is kept, given the file of its numbers (``open`` maps it from there, if it is there);
        None: nowhere, every model is loaded from its numbers."""
        self.threads, self.most, self.timed, self.laid = tuple(threads), most, None, laid
        self.lib = build()
        self.pool = self.lib.pool_new(max(*self.threads, most or 0), 200)

    computes_table = True  # what a model reads from a table by its tokens: this core computes that step

    def open(self, arrays, beside=None, mapped_from=None):
        """A model from its numbers by name (a file opened and not read will do), nothing of it in memory yet.
        ``beside``: the file those numbers are in. If the model lies laid out where this core keeps such files
        (``image.lay`` writes one), as this build would lay it out on this processor now and not older than the
        file of its numbers, it is mapped from there and nothing will be loaded or laid out: see ``Mapped``.
        One that is there and cannot be used is said, with the reason, and the model is loaded as ever.
        ``mapped_from``: the same file, for whoever does not want what lies laid out beside it used: a table kept
        as the file has it is still mapped from there, not read into memory."""
        way = preferred(self.lib, arrays)
        handle = dict((found.name, handle) for found, handle in ways_here(self.lib, run_of(arrays))).get(way.name) if way else None
        loaded = Whole(arrays, self.lib, self.threads, room=1, way=way, handle=handle, pool=self.pool, pieces=[], below=below_of(self.lib, arrays, way),
                       table_numbers=table_mapped(arrays, beside if mapped_from is None else mapped_from),
                       lying=lying_in(beside if mapped_from is None else mapped_from) if (beside or mapped_from) is not None else None)
        return (self._mapped(pathlib.Path(beside), loaded) if beside is not None and self.laid is not None else None) or loaded

    def guessing(self, arrays, model, numbers, beside=None):
        """The layer a model carries for guessing at tokens to come, from the layer's own numbers by name
        (``beside``: the file they are in), nothing of it in memory yet: a model of one layer with one piece more,
        what enters it. ``model``: the model it is of, as this core opened it, and ``numbers`` that model's by name.
        The layer reads the model's token table and the weights its scores are taken against where the model holds
        them (``Whole``'s ``tables``). Raises ``ValueError`` for numbers that are no such layer, or not one of a
        model laid out as this one is."""
        if by_grids.entering_said(arrays) is None:
            raise ValueError("its file does not say what enters it ('enter.kind'): no layer for guessing, or one written before that was said")
        if isinstance(model, Mapped):  # (no model with such a layer is laid out as one file so far: nothing to set this against)
            raise ValueError("its model is mapped from a file laid out for this core, where a layer for guessing is not computed yet")
        if model.bends is not by_chance.AS_THEY_ARE or "cap" in arrays.keys():  # (no such model has such a layer: nothing to set it against)
            raise ValueError("a layer for guessing of a model that bends its scores before it gives them out is not computed yet")
        way = preferred(self.lib, arrays)
        handle = dict((found.name, handle) for found, handle in ways_here(self.lib, run_of(arrays))).get(way.name) if way else None
        return Whole(arrays, self.lib, self.threads, room=1, way=way, handle=handle, pool=self.pool, pieces=[], below=below_of(self.lib, arrays, way),
                     lying=lying_in(beside) if beside is not None else None, tables=(model, numbers))

    def _mapped(self, numbers, loaded):
        """The model laid out beside the file ``numbers``, mapped; or None, with a warning if one is there and is
        not what ``loaded`` (the same model opened from its numbers, nothing held) would be laid out as."""
        path = pathlib.Path(self.laid(numbers))
        try:
            written, of = path.stat().st_mtime_ns, numbers.stat().st_mtime_ns
        except OSError:
            return None  # none there: nobody laid this model out
        mapped, wrong = None, None
        if written < of:
            wrong = "it is older than the file of the model's numbers"
        else:
            try:
                mapped = Mapped(self.lib, path, self.threads, pool=self.pool)
            except ValueError as error:
                wrong = str(error)
        if mapped is not None:
            wrong = mapped.unlike(loaded)
            if wrong is None and not mapped.holds:
                wrong = "it does not say what the numbers it was laid out from hold"
            if wrong is not None:
                mapped.close()
        if wrong is not None:
            warnings.warn(f"{path}: the model laid out there is not used ({wrong}): it is loaded from {numbers.name} and laid out in memory, "
                          f"which takes longer and more memory. Lay it out again (python -m fjotur.engines.whole.image)", stacklevel=3)
            return None
        return mapped

    def settle(self, whole):
        """Time this machine on a model it holds whole, as it is now, and from here on give every model the
        threads that were fastest (see ``threads_measured``: the fewest within a twentieth of the fastest).
        Done once; nothing where the threads were given to stay. How many threads serve depends on the machine
        (how many cores, how fast its memory hands weights over), which no number written here can know:
        6 and 8 suit one machine, and on another 20 read a prompt in two thirds of the time 8 take."""
        if self.most is None or self.timed is not None:
            return
        counts = sorted({count for count in (2, 4, 6, 8, 10, 12, 16, 20, 24, 32, self.most) if count <= self.most})
        job = whole.job(40)
        one, several, timed_one, timed_several = threads_measured(whole, counts, tokens=4, guesses=8, prompt=32, rounds=2, job=job)
        self.threads, self.timed = (one, several), (timed_one, timed_several)
        whole.use(one, several)

    def room_bytes(self):
        return None  # the machine's memory: what the owner lends is the measure

    def close(self):
        if self.pool is not None:
            self.lib.pool_free(self.pool)
            self.pool = None
        self.lib.scratch_release()


class Passes:
    """What is read through a model the C side has its records of, however its numbers came to be in memory
    (laid out from the file of numbers, ``Whole``; or a file of them laid out and mapped, ``Mapped``)."""

    gives_back = MOST_TAKEN_BACK  # so many of the last positions of a pass read for it are given back one by one, whatever the layers keep (``part``'s ``to_take_back``)

    def use(self, one, several=None):
        """Give a product over one position this many threads, and a step over several positions that many (the same, if not said)."""
        self.model.threads_one, self.model.threads = one, one if several is None else several

    def tally(self):
        """Products done since the last tally, by the way they were done."""
        done = {name: int(count) for name, count in zip(self.names, self.done)}
        self.done[:] = 0
        return done

    def sums_alone(self, layer, short, x, expert=None):
        """One of a layer's products on its own: positions x columns of 16-bit values in, the rows' sums after the bias and the shift out.
        In a layer that is a mixture: its router ("route"), the row a shared expert is counted by ("share"), or with
        ``expert`` (a number, or "shared") that expert's gate, up or down."""
        if expert is not None and self.kept_layers[layer].beside:  # (beside a dense step: the experts are that record's)
            beside = Beside.from_address(self.kept_layers[layer].beside)
            product = (Product * (3 * beside.count)).from_address(beside.experts)[3 * expert + ("gate", "up", "down").index(short)]
        elif short in ("route", "share") or expert is not None:
            mixture = Mixture.from_address(self.kept_layers[layer].mixture)
            if expert is None:
                product = getattr(mixture, short)
            elif expert == "shared":  # the expert every position goes through
                product = (Product * 3).from_address(mixture.shared)[("gate", "up", "down").index(short)]
            else:
                product = (Product * (3 * mixture.count)).from_address(mixture.experts)[3 * expert + ("gate", "up", "down").index(short)]
        else:
            product = getattr(self.kept_layers[layer], short)
        x = np.ascontiguousarray(x, dtype=np.int16)
        out = np.zeros((x.shape[0], product.outs), dtype=np.int64)
        self.lib.sums_alone(ctypes.byref(self.model), ctypes.byref(product), x.ctypes.data, x.shape[0], out.ctypes.data)
        return out

    def asked_alone(self, layer, h):
        """What the router of a dense step beside a mixture reads of a position's stream, on its own: 32-bit numbers in, as many out."""
        h = np.ascontiguousarray(h, dtype=np.int32)
        out = np.zeros(len(h), dtype=np.int32)
        self.lib.asked_alone(ctypes.byref(self.model), layer, h.ctypes.data, out.ctypes.data)
        return out

    def routed_alone(self, layer, asked):
        """Such a router's sums on their own: what it read of a position in, every expert's score out, as the sums leave it (before the cut-off)."""
        asked = np.ascontiguousarray(asked, dtype=np.int32)
        out = np.zeros(int(Beside.from_address(self.kept_layers[layer].beside).count), dtype=np.int64)
        self.lib.routed_alone(ctypes.byref(self.model), layer, asked.ctypes.data, out.ctypes.data)
        return out

    def norm_alone(self, which, layer, h):
        """One normalisation on its own ("attn", "mlp" or "last"): a position's stream in, the values it hands on out."""
        h = np.ascontiguousarray(h, dtype=np.int32)
        out = np.zeros(len(h), dtype=np.int16)
        self.lib.reading_alone(ctypes.byref(self.model), layer, ("attn", "mlp", "last").index(which), h.ctypes.data, out.ctypes.data)
        return out

    def turn_alone(self, x, position, layer=0):
        """Heads x head numbers within the values' limit, turned as a layer turns them at this position."""
        x = np.ascontiguousarray(x, dtype=np.int64)
        out = np.zeros(x.size, dtype=np.int16)
        self.lib.turn_alone(ctypes.byref(self.model), layer, x.ctypes.data, x.size // self.at[layer].head, position, out.ctypes.data)
        return out.reshape(x.shape)

    def attend_alone(self, layer, q, keys, values):
        """A layer's attention on its own: positions x width of turned q, positions x (kv heads x head) of keys and of values in; what is mixed out."""
        q, keys, values = (np.ascontiguousarray(value, dtype=np.int16) for value in (q, keys, values))
        mixed = np.zeros(q.shape, dtype=np.int16)
        self.lib.attend_alone(ctypes.byref(self.model), layer, q.ctypes.data, keys.ctypes.data, values.ctypes.data, len(q), mixed.ctypes.data)
        return mixed

    def curve_alone(self, layer, gate, up, halved=False):
        """A layer's step between its products on its own: the gate's and up's sums in (64-bit), what goes into down
        out. ``halved``: with how many times the values were halved onto the position's own grid (0 in a layer that
        has one grid for them)."""
        gate, up = np.ascontiguousarray(gate, dtype=np.int64), np.ascontiguousarray(up, dtype=np.int64)
        inner = np.zeros(len(gate), dtype=np.int16)
        times = self.lib.curve_alone(ctypes.byref(self.model), layer, gate.ctypes.data, up.ctypes.data, len(gate), inner.ctypes.data)
        return (inner, int(times)) if halved else inner

    entering = None  # of a layer a model carries for guessing at tokens to come, while that piece is held: the C side's record of what enters it

    def enter(self, tokens, streams, own=False):
        """What enters a layer a model carries for guessing at tokens to come (this is that layer, opened with the
        model's tables beside its own numbers) at positions that read ``tokens`` and ``streams``: for each, what the
        position before it left, positions x ``stream_width``, all zeros where there is none. They are the model's
        streams as its last layer left them; with ``own``, this layer's (a guess further on reads those). Gives
        positions x ``stream_width``: what ``part`` takes as the stream handed to it."""
        if self.entering is None:
            raise ValueError("nothing enters this as a layer for guessing: it is a model, or what enters is not held")
        tokens = np.ascontiguousarray(tokens, dtype=np.int64)
        streams = np.ascontiguousarray(streams, dtype=np.int32).reshape(len(tokens), self.stream_width)
        out = np.zeros_like(streams)
        if self.lib.enter(ctypes.byref(self.model), ctypes.byref(self.entering), tokens.ctypes.data, streams.ctypes.data, int(own), len(tokens), out.ctypes.data):
            raise ValueError("not a token, or a stream past its limit")
        return out

    def _rows(self, job, tokens):
        """What a job's next tokens read from the model's table, positions x the table's width (None where the
        job's part has no layer a table is read before): found by those tokens and the last ones the job read."""
        if not job.reads_table:
            return None
        if self._by_tokens is None:  # (its numbers as they were given when the model was opened: mapped from its file, or the arrays' own)
            self._by_tokens = by_tokens.said(self.a, self.table_numbers, self.table_wide)
        tokens = np.asarray(tokens, dtype=np.int64)
        if len(tokens) and (int(tokens.min()) < 0 or int(tokens.max()) >= self.vocab):
            raise ValueError("no room left for these positions, or not a token")
        return np.ascontiguousarray(by_tokens.read(self._by_tokens, tokens, job.table_last), dtype=np.int16)

    @staticmethod
    def _read_on(job, tokens):
        """A pass over these tokens went through: they are the last the job read."""
        if job.reads_table:
            job._last_through, job._last_from = np.concatenate([job.table_last, np.asarray(tokens, dtype=np.int64)]), job.read - len(tokens)
            job.table_last[:] = job._last_through[-len(job.table_last):]

    def step(self, token, seen=None):
        """Read one token; gives the best-scoring next one. The scores are in ``self.scores``."""
        rows = self._rows(self.own, [token]) if getattr(self, "table_before", None) else None
        if rows is not None:
            best = np.zeros(1, dtype=np.int64)
            given = np.array([token], dtype=np.int64)
            if self.lib.read_part_with(ctypes.byref(self.model), ctypes.byref(self.state), 0, self.layers, given.ctypes.data, None, 1, 0, self.scores.ctypes.data,
                                       best.ctypes.data, None if seen is None else seen.ctypes.data, None, rows.ctypes.data):
                raise ValueError("no room left for another position, or not a token")
            self._read_on(self.own, [token])
            return int(best[0])
        best = self.lib.step(ctypes.byref(self.model), ctypes.byref(self.state), int(token), self.scores.ctypes.data,
                             None if seen is None else seen.ctypes.data)
        if best < 0:
            raise ValueError("no room left for another position, or not a token")
        return int(best)

    def read(self, tokens, wanted=1, scores=False, seen=None):
        """Read these tokens in one call; gives the best-scoring next token after each of the last ``wanted``
        of them (and their scores, one row each, if asked)."""
        tokens = np.ascontiguousarray(tokens, dtype=np.int64)
        best = np.zeros(max(wanted, 1), dtype=np.int64)
        rows = np.zeros((wanted, self.vocab), dtype=np.int32) if scores else None
        read = self._rows(self.own, tokens) if getattr(self, "table_before", None) else None
        if self.lib.read_part_with(ctypes.byref(self.model), ctypes.byref(self.state), 0, self.layers, tokens.ctypes.data, None, len(tokens), len(tokens) - wanted,
                                   None if rows is None else rows.ctypes.data, best.ctypes.data, None if seen is None else seen.ctypes.data, None,
                                   None if read is None else read.ctypes.data):
            raise ValueError("no room left for these positions, or not a token")
        if read is not None:
            self._read_on(self.own, tokens)
        chosen = [int(n) for n in best[:wanted]]
        return (chosen, rows) if scores else chosen

    @property
    def positions(self):
        """How many positions a text can have at most."""
        return int(self.model.positions)

    def job(self, room, first=0, last=None, reads_tokens=None, gives_scores=None, every=False):
        """Memory for one job on a part of the model: see ``Job``. A layer that looks at its last positions only
        keeps those and as many less one as a pass gives back (``gives_back``), where that is less than the room;
        ``every``: every position, as the model's own job does (which is what such a job is set against)."""
        return Job(self, room, first, last, reads_tokens, gives_scores, gives_back=None if every else self.gives_back)

    def last_only(self, first=0, last=None):
        """The layers of a part that look at their last positions only: a job on them made here (``job``) keeps
        those and gives back no more than ``gives_back`` positions at a time."""
        return [number for number in range(first, self.layers if last is None else last)
                if self.kinds[number] != by_grids.MATRIX and self.at[number].window]

    def keeps_last(self, first=0, last=None):
        """Those layers, each with the most positions a job made here keeps of it however long its text."""
        return {number: kept_at_most(int(self.at[number].window), self.gives_back) for number in self.last_only(first, last)}

    def a_job_holds(self, room):
        """Bytes a job made here that may read ``room`` positions comes to hold of each layer of the model: as
        ``Job`` makes them, a layer's keys and values (of every position it may read, or of the last a layer that
        looks at those only keeps), where positions are chosen its groups' keys and the sum of the group not yet
        whole, a layer's matrices with what goes with them, and what a table gave the last positions, with the
        layer it is read before; and, where a pass gives positions back, what the job comes to spend on that at
        the most (``Job.most_to_take_back``: the copy of what stands only as it is, and what the positions given
        back bring). A job of some of the layers holds no more than those come to together, and less by a few
        bytes at the most for each layer: the little a job has whatever its layers is counted with every one."""
        m, chooses, reads = self.model, getattr(self, "chooses", None), getattr(self, "table_before", None)
        back = bool(self.gives_back)  # (as ``WholeEngine.take_back_bytes``: nothing is read to be taken back where none is given back)
        each = []
        for number in range(self.layers):
            if self.kinds[number] == by_grids.MATRIX:
                heads, keys, values = int(m.value_heads), int(m.key_heads * m.key_wide), int(m.value_heads * m.wide)
                stands = heads * int(m.wide) * int(m.key_wide) * 4 + 2 * heads * 8 + (int(m.taps) - 1) * (2 * keys + values) * 2
                held = 4 + stands  # (and the place a job with no layer that looks back has for keys and values)
                if back:
                    held += 8 + stands + MOST_TAKEN_BACK * (2 * keys * 2 + values * 4 + heads * 4 + heads * 8 + (2 * keys + values) * 2)
            else:
                window, rows = int(self.at[number].window), room
                if self.gives_back is not None and window and kept_at_most(window, self.gives_back) < room:
                    rows = kept_at_most(window, self.gives_back)
                held = 2 * 2 * rows * self.at[number].kept
                if chooses:
                    held += (room // chooses[1]) * chooses[3] * 2 + chooses[3] * 8
                if back:
                    held += 8 + ((1 + MOST_TAKEN_BACK) * chooses[3] * 8 if chooses else 0)
            if reads is not None and number == reads[0]:
                held += reads[1] * self.stream_width * 2 + ((reads[1] + MOST_TAKEN_BACK) * self.stream_width * 2 if back else 0)
            each.append(int(held))
        return each

    def a_jobs_sizes(self):
        """Of a job of all the layers that is handed its stream (as one of a layer for guessing is): the bytes it
        remembers of each position read, and what giving positions back and a mark of it come to at most besides
        (``Job.a_position_takes``, ``Job.marked_and_given_back_take``)."""
        job = self.job(self.chooses[1] if self.chooses else 1, reads_tokens=False)  # (what it says of sizes does not go by its room)
        return job.a_position_takes(), job.marked_and_given_back_take()

    def part(self, job, tokens=None, hidden=None, wanted=1, scores=False, chance=None, to_take_back=0, left=False):
        """One pass of ``job`` through its part of the model. What comes in: ``tokens`` where the part starts the
        model, else ``hidden`` (positions x ``stream_width``, the stream as the part before left it). What comes out:
        where the part ends the model, the next token after each of the last ``wanted`` positions (and their scores if
        asked); else the stream, positions x ``stream_width``. The token is the best-scoring one, or, with ``chance`` (a
        temperature as ``chance.temperature_of`` gives it, and a seed), drawn by the number for its position.
        The scores are the ones the model's steps end in; of a model that bends them before it gives them out
        (``bends``) a token is drawn from the bent ones, and whoever gives these out bends them (``bends.given``).
        Where the part has the layer a table is read before, the rows its positions read are found here, by the
        tokens and the last ones the job read (``table``). ``to_take_back``: the job may give back some of the
        last so many of these positions before it reads on (``Job.take_back``), so what that takes is kept.
        ``left``, where the part ends the model: the stream as the last layer left it is given too, after the rest
        (positions x ``stream_width``; what a layer for guessing at tokens to come reads, ``enter``)."""
        if (tokens is not None) == (hidden is not None) or (tokens is not None) != job.reads_tokens:
            raise ValueError("this part reads " + ("tokens" if job.reads_tokens else "the stream the part before it left"))
        count = len(tokens) if tokens is not None else len(hidden)
        job.past_what_it_reads(count)
        job.stands_kept()
        read = self._rows(job, tokens)
        given = None if tokens is None else np.ascontiguousarray(tokens, dtype=np.int64)
        stream = None if hidden is None else np.ascontiguousarray(hidden, dtype=np.int32).reshape(count, self.stream_width)
        ends = job.gives_scores
        out = None if ends else np.zeros((count, self.stream_width), dtype=np.int32)
        best = np.zeros(max(wanted, 1), dtype=np.int64)
        rows = np.zeros((wanted, self.vocab), dtype=np.int32) if (scores or chance) and ends else None
        if to_take_back:
            job.keep_to_take_back(min(to_take_back, count))
        if left and not ends:
            raise ValueError("the stream is given beside the scores where the part ends the model: any other part gives it alone")
        after = np.zeros((count, self.stream_width), dtype=np.int32) if left else None
        coming = (ctypes.byref(self.model), ctypes.byref(job.state), job.first, job.last, None if given is None else given.ctypes.data,
                  None if stream is None else stream.ctypes.data, count, count - wanted if ends else count, None if rows is None else rows.ctypes.data, best.ctypes.data, None)
        going = (None if out is None else out.ctypes.data, None if read is None else read.ctypes.data)
        if self.lib.read_part_leaving(*coming, going[1], after.ctypes.data) if left else self.lib.read_part_with(*coming, *going):
            if job.back is not None:
                job.back.wanted = 0  # (asked of this pass, not of the next)
            raise ValueError("no room left for these positions, or what was given is not what this part of the model reads")
        self._read_on(job, tokens if tokens is not None else ())
        if not ends:
            return out
        chosen = [int(n) for n in best[:wanted]]
        if chance:
            chosen = [by_chance.one(self.bends.given(row), how, job.read - wanted + at, raw=self.bends.raw(row))
                      for at, (row, how) in enumerate(zip(rows, by_chance.each(chance, wanted)))]
        given_out = (chosen, rows) if scores else (chosen,)
        return (*given_out, after) if left else given_out if scores else chosen

    def fits_together(self, job, wanted=0):
        """How many jobs like this one a pass can be shared by: only jobs of the whole model share one.
        (``wanted``: how many are asking; a core that keeps room by demand goes by it, this one does not.)"""
        whole = (job.first, job.last, job.reads_tokens, job.gives_scores) == (0, self.layers, True, True)
        return TOGETHER if whole else 1

    def together(self, jobs, tokens, scores=False, chance=None, left=False):
        """One more position of each of several jobs, in one pass: the token each chooses (and, with ``scores``,
        its scores). What ``part`` of each alone gives, to the bit: the jobs share the pass's sums, and each
        looks back over its own text only. ``chance``: for each job, how its token is drawn (as ``part`` takes
        it), or None where it takes the best. The jobs are of the whole model; if one cannot go on (no room, not
        a token), none has read anything. ``left``: each job's stream as the last layer left it is given too,
        after the rest (a row a job, ``stream_width`` numbers)."""
        count = len(jobs)
        if count < 2 or count > TOGETHER or len({id(job) for job in jobs}) != count:
            raise ValueError(f"a pass is shared by 2 to {TOGETHER} jobs")
        if any(self.fits_together(job) < count for job in jobs):
            raise ValueError("jobs that share a pass are of the whole model")
        given = np.ascontiguousarray(tokens, dtype=np.int64)
        if given.shape != (count,):
            raise ValueError("a token for each job")
        for job in jobs:
            job.past_what_it_reads(1)
            job.stands_kept()
        each = (ctypes.c_void_p * count)(*(ctypes.addressof(job.state) for job in jobs))
        best = np.zeros(count, dtype=np.int64)
        chance = chance if chance and any(chance) else None
        read = np.concatenate([self._rows(job, [token]) for job, token in zip(jobs, given)]) if jobs[0].reads_table else None  # each job's own rows
        rows = np.zeros((count, self.vocab), dtype=np.int32) if scores or chance else None
        after = np.zeros((count, self.stream_width), dtype=np.int32) if left else None
        if self.lib.step_together_leaving(ctypes.byref(self.model), each, given.ctypes.data, count, None if rows is None else rows.ctypes.data, best.ctypes.data,
                                          None if read is None else read.ctypes.data, None if after is None else after.ctypes.data):
            raise ValueError("no room left for these positions, or not a token")
        for job, token in zip(jobs, given):
            self._read_on(job, [token])
        chosen = [int(n) for n in best]
        for at, how in enumerate(chance or ()):
            if how:
                chosen[at] = by_chance.one(self.bends.given(rows[at]), how, jobs[at].read - 1, raw=self.bends.raw(rows[at]))
        given_out = (chosen, rows) if scores else (chosen,)
        return (*given_out, after) if left else given_out if scores else chosen

    def remembered(self):
        """A copy of what every layer remembers of the positions read so far, a layer after another."""
        kept = [numbers.copy() for layer in range(self.layers) for numbers in self.own.layer(layer)]
        return kept + ([self.own.table_tail.copy()] if self.own.reads_table else [])  # (and what the last positions added from a table, where the model reads one)

    def rewind(self, keep=0):
        self.own.take_back(self.own.read - keep)


    def went(self):
        """In a few words, which products go the way and which do not."""
        if not self.way:
            return "every product by this program's own sums"
        own = sorted({name.split(".")[-1] for name, how in self.goes.items() if how == "own"})
        fewer = f", of {self.model.from_below} or more by {self.below.label}" if self.below else ""
        return f"calls of {self.model.from_} positions or more by {self.way.label}{fewer}" + (f" (not {', '.join(own)}: this program's own sums)" if own else "")


# What this core computes of a file's forms (``shifts.Computed``): layers of sizes of their own, where one of plain
# attention may look at its last positions only; a stream of 24 bits or of 32, read with or without a small number
# under the root, through gains with one scale or a scale to each column, on a grid of its own before the gains or not;
# what goes into a feed-forward step's last product on a grid of the layer's, or of each position's own; what a step
# makes added as it is, or normalised first; layers of normalised attention, whose values may be their keys' sums;
# and a feed-forward step that is a dense step beside a mixture of experts.
COMPUTES = dataclasses.replace(by_grids.EARLIEST, kinds=(*by_grids.EARLIEST.kinds, *by_grids.NORMED_AS), own_sizes=True, windows=(by_grids.ATTENTION, *by_grids.NORMED_AS),
                               floors=True, scales=True, values_from_keys=True, capped=True,
                               forms={**by_grids.EARLIEST.forms, "rows": (0, 1), "resid.bits": (24, 32), "inner": (0, 1), "back": (0, 1),
                                      "feed": (by_grids.DENSE_OR_MIXTURE, by_grids.BESIDE)})
PIECES = {"table": -1, "scores": -2}  # as the C side numbers the pieces of a model's file that are not layers
SAME_PRODUCTS = ("from_", "from_below", "below", "block", "run", "mix", "dot8")  # what two models' records agree on where a product goes the same way in both
ALIKE = ("layers", "width", "vocab", "positions", "bare_last", "by_last", "most", "wide_rows", "as_left", "cap_count", "least", "from_", "block", "run", "mix",
         "dot8", "pairs", "from_below")  # what a model's record says that does not depend on where its numbers lie


class Mapped(Passes):
    """A model laid out in a file (``image.write``) and mapped into memory, not loaded: its numbers are the
    file's pages. Opening it reads the records and nothing else; a piece held is read in once, as fast as the
    disk gives it, with nothing to lay out and no second copy while that is done; and every process that maps
    the file has the same pages.

    The pages are not locked into memory. Where memory runs short the system takes some back, and a pass that
    comes to one reads it from the file again: such a machine computes slower, never something else. (Numbers
    loaded into memory of the program's own would go to the system's swap there, or the program would be
    stopped.) ``held`` says what the pieces held take when they are all in memory.

    The file is what one build laid out for one kind of processor: ``unlike`` says whether it is what the
    loader here would make of the same model now."""

    def __init__(self, lib, path, threads, room=1, pool=None):
        """``threads``, ``room``: as ``Whole`` takes them. ``pool``: threads made elsewhere (``lib.pool_new``) to
        hand work out to; without it the file's own, as many as ``threads`` says. Raises ``ValueError`` with the
        C side's words for a file it will not open."""
        one, several = (threads, threads) if isinstance(threads, int) else threads
        why = ctypes.create_string_buffer(200)
        self.lib, self.path = lib, pathlib.Path(path)
        self.image = lib.image_open(os.fsencode(self.path), one, several, why, len(why))
        if not self.image:
            raise ValueError(f"{path}: {why.value.decode()}")
        if pool is not None:
            lib.image_use_pool(self.image, pool)
        self.model = m = Model.from_address(lib.image_model(self.image))
        self.layers, self.width, self.vocab = (int(n) for n in (m.layers, m.width, m.vocab))
        self.stream_width = self.width  # (a model that keeps several streams to a position is not written as one file)
        self.kept_layers = (Layer * self.layers).from_address(m.layer)
        # each layer's own sizes (which table it is turned by is not said by a name here: the layer has the table)
        self.at = tuple(by_grids.At(int(y.heads), int(y.head), int(y.kv_heads), int(y.turned), "", int(y.window), bool(y.v_from_k)) for y in self.kept_layers)
        self.kinds = [int(layer.kind) for layer in self.kept_layers]  # what mixes each layer's positions
        self.tied = bool(lib.image_tied(self.image))
        self.holds = lib.image_holds(self.image).decode()  # what the numbers it was laid out from hold ("": the file does not say)
        # how it gives its scores out: bent by the table the file has, where it has one (its pages, not a copy)
        self.bends = by_chance.bending(np.ctypeslib.as_array(ctypes.cast(m.cap, ctypes.POINTER(ctypes.c_int32)), (int(m.cap_count),)) if m.cap else None)
        self.kept = set()  # the pieces held
        by_name = {found.name: found for found in WAYS}
        self.goes = {f"{n}.{short}": lib.way_name(many).decode() if (many := getattr(self.kept_layers[n], short).many) else "own"
                     for n in range(self.layers) for short, _ in PRODUCTS}
        self.goes["scores"] = lib.way_name(m.scores.many).decode() if m.scores.many else "own"
        used = sorted({how for how in self.goes.values() if how != "own"})
        self.way = by_name[used[0]] if used else None  # a file is laid out for one way
        self.below = by_name[lib.way_name(m.below).decode()] if self.way and m.below else None
        self.names = way_names(lib)
        self.done = np.zeros(len(self.names), dtype=np.int64)
        m.done = self.done.ctypes.data
        self.own = Job(self, room)
        self.keys, self.values, self.state = self.own.keys, self.own.values, self.own.state
        self.scores = np.zeros(self.vocab, dtype=np.int32)

    def unlike(self, loaded):
        """How this file differs from the same model as the loader would lay it out here now (``loaded``: a
        ``Whole`` of it, which need hold nothing), in a few words; None if it does not. A file written before the
        loader changed where a way starts, or for another model of the same name, is found here; one written
        from other numbers of the same shape and scales is not: that is for whoever keeps the two files."""
        def ways(model):
            return " and for fewer positions ".join(found.label if found else "this program's own sums" for found in (model.way, model.below) if found or found is model.way)

        if ways(self) != ways(loaded):
            return f"its products go by {ways(self)}, and laid out here now they would go by {ways(loaded)}"
        for name in ALIKE:
            mine, theirs = getattr(self.model, name), getattr(loaded.model, name)
            if mine != theirs:
                return f"its record says {name.rstrip('_')} {mine}, and laid out here now it would say {theirs}"
        if [at.sizes for at in self.at] != [at.sizes for at in loaded.at]:
            return "its layers' own sizes are not what laid out here now they would be"
        rows = {name for name, how in self.goes.items() if how != "own" and name != "scores" and getattr(self.kept_layers[int(name.split(".")[0])], name.split(".")[1]).w}
        if bool(rows) == loaded.laid_only and self.way:
            return "it keeps its weights " + ("twice, and here they would be kept once" if rows else "once, and here they would be kept twice")
        return None

    def _piece(self, piece):
        return PIECES.get(piece, piece)

    def hold(self, piece):
        """Bring a piece into memory: its pages are read through once. Nothing happens if it is held already."""
        if piece in self.kept:
            return
        if piece == "scores" and self.tied:
            self.hold("table")
        if self.lib.image_hold(self.image, self._piece(piece)) < 0:
            raise ValueError(f"{self.path}: no piece {piece!r} in the file")
        self.kept.add(piece)

    def let_go(self, piece):
        """Say that a piece is not needed in memory for now. The system takes its pages back when it wants them."""
        if piece in self.kept:
            self.kept.discard(piece)
            self.lib.image_let_go(self.image, self._piece(piece))  # (what passes worked in goes back to the system with it)

    def held(self, piece):
        """Bytes a piece takes here when all of it is in memory (0 if it is not held)."""
        return self.room_for(piece) if piece in self.kept else 0

    def room_for(self, piece):
        """Bytes a piece would take if held: what of the file it lies in."""
        return max(int(self.lib.image_bytes(self.image, self._piece(piece))), 0)

    def close(self):
        """Give the file back. Nothing may read through the model after."""
        if self.image:
            self.lib.image_close(self.image)
            self.image = None


class Whole(Passes):
    """The model's numbers laid out for the C code, a piece at a time: a layer (its number), the token table
    ("table"), or what turns the stream into scores ("scores"). What a job remembers is a ``Job``; one of its own
    comes with the model, for whoever reads with it directly.

    A layer a model carries for guessing at tokens to come is opened the same way, from its own numbers with the
    model's tables beside them: a model of one layer, with one piece more, what enters it ("entering", ``enter``)."""

    def __init__(self, arrays, lib, threads, room=1024, way=None, handle=None, from_=None, pool=None, pieces=None, below=None, table_numbers=None,
                 lying=None, tables=None):
        """``arrays``: the model's numbers by name; only those of the pieces held are read from it, so a file
        opened without being read whole will do. ``threads``: how many take a product over one position and how
        many a step over several (one number for both, or the two; ``threads_measured`` finds them). ``way``:
        how products are done in a call of ``from_`` positions or more (the way's own number if not given), with
        the C side's ``handle`` for it (``ways_here``); without one, every product is done by this program's own
        sums. A product whose weights the way cannot take is done by the own sums too: ``self.goes`` says which
        went where. ``pool``: threads of the C side's own to hand work out to (``lib.pool_new``); without it the
        system hands it out. ``pieces``: which to hold from the start (every one, if not said); ``hold`` and
        ``let_go`` change that. ``below``: another way and its handle (``below_of``) for calls of fewer positions
        than ``way`` is used from, down to that way's own number. ``table_numbers``: of a model that reads a table
        by its tokens, the table's own arrays by their names where they are given apart (mapped from the model's
        file: a table larger than the memory there is); else they are taken from ``arrays`` when first read.
        ``lying``: what gives the file's arrays where they lie in it (``lying_in``), asked once, when the first
        matrix kept in runs is held: such a matrix is computed from its arrays as the file has them, so they are
        taken there and not read into memory of this process's own (``_in_runs``).
        ``tables``: for a layer for guessing whose ``arrays`` are its own alone, the model it is of, as this core
        opened it, and that model's numbers by name. The layer then reads the token table and the weights the
        scores are taken against where the model holds them: the same memory, nothing of them a second time, so the
        model holds its table and its scores for as long as this holds its own (``hold`` refuses otherwise). Of
        the model's numbers only each token's grid is read (and each score's). Refused where the two would not
        take a product the same way: the weights are laid out for the model's."""
        self.lib, self.a = lib, arrays
        self.checked = Checked(lib)
        written = written_as_a_models(arrays)  # (before any number of the file is read)
        self.tables = tables
        self._lying, self.lies = lying, None  # (``lies``: what it gave, once asked)
        self.kept = {}  # piece -> every array of it the C side points into; "always" for what every piece needs
        a = arrays
        layers, width = (int(n) for n in a["shape"][:2])
        self.at = by_grids.layouts(a)  # each layer's own sizes where it looks back: its heads, a head's width, how much of it is turned
        self.layers, self.width = layers, width
        self.way, self.handle, self.goes = way, handle, {}
        self.below = below[0] if way and below else None
        # Whether a product laid out for the way is done by it (or by the way below it) however few the positions:
        # then nothing reads its weights as they come, a row after another, and they are not kept a second time.
        self.laid_only = bool(way) and min(from_ or way.from_, self.below.from_ if self.below else from_ or way.from_) <= 1
        self.run = run_of(a)  # the sums take 8-bit values, scaled per run of this many columns (a model without them is refused there)
        self.mix = by_grids.mixed_said(a)  # and they are mixed in blocks of this many columns first
        # The matrices kept in runs of small whole numbers (name -> kind): done by this program's own sums, whatever the way
        self.in_runs = by_runs.refuse_unless_computed(a, self.run, self.mix, lib.runs_known())
        self.reaches: dict = {}  # a matrix kept in runs, or "scores" -> the most each row's sum can be, either way (``runs.refuse_without_room``)
        # the scores are taken against the token table itself, unless they have weights of their own
        self.tied = bool(tables[0].tied) if tables else "head.w" not in a and "head" not in self.in_runs
        self.f = {key: np.asarray(a[key]).astype(np.int64) for key in a.keys() if key.endswith(".f") and not key[0].isdigit() and key not in ("embed.f", "head.f")}
        self.shifts = by_grids.of(a, COMPUTES)  # every shift the steps take, as the model's grids give them
        self.enters = by_grids.entering_said(a)  # of a layer for guessing at tokens to come: the shifts of what enters it (None: a model)
        self.streams = self.shifts.streams  # how many streams a position keeps beside one another (1 in most models)
        self.stream_width = width * self.streams  # what a position's stream takes, as parts of the model hand it on
        self.shapes = shapes_with_runs(written, self.in_runs)
        refuse_unless_sized(a, self.shapes, self.mix)
        if tables:
            self.shapes["embed.w"] = (int(tables[0].vocab), width)
        signs = by_grids.signs_said(a, self.mix, max((shape[-1] for name, shape in self.shapes.items() if name.endswith(".w") and len(shape) >= 2), default=0))
        turned_by = curves.turnings(a, self.at)
        # What the model reads from a table by its tokens: the layer it is read before and how many positions back
        # that step's sums reach (which a job of that layer remembers), and how many numbers a position reads.
        # The rows themselves are whoever calls's to find and read (``table``): a pass is given them.
        self.table_before, self.table_wide, self.made_table, self._by_tokens, self.table_numbers = None, 0, None, None, table_numbers
        if self.shifts.table is not None:  # the layer, how many positions back, how many tokens before a position's own, and the end-of-text token
            at, size, _, end, taps = (int(n) for n in a["table"])
            self.table_before, self.table_wide = (at, (taps - 1) * size, size - 1, end), self.shapes[f"{at}.table.key.w"][1]
        # A model whose feed-forward step is a mixture of experts says so: how many experts a layer has, how many a
        # position goes through, and how they are weighted (by the number of a way the C side has).
        # ... and whether every position also goes through one expert more, counted for the sigmoid of a score of its own.
        # A model whose attention looks only at positions chosen for it, where its file has the grids to choose by: at
        # how many, in groups of how many, by how many small queries, how wide. (Without the grids nothing is chosen:
        # a text is then as long as such a model always looks at, at most.)
        said = by_grids.chosen_said(a)
        self.chooses = said[:4] if said is not None and said[4] else None
        turned = max(at.turned for at in self.at)
        if self.chooses and self.chooses[3] < turned:  # (as many of a small key's columns are turned as of a head's, the first ones; the rest pass as they are)
            raise ValueError(f"positions are chosen by keys {self.chooses[3]} wide, where {turned} columns are turned by the position: more than a key has")
        self.experts, self.chosen, self.mixing, self.shared = by_grids.mixture_said(a) or (0, 0, 0, False)
        if self.experts and self.mixing >= lib.mixings_known():
            raise ValueError(f"a mixture of {self.experts} experts, {self.chosen} to a position, weighted the way numbered {self.mixing}: this build does not compute that")
        # ... or has a dense step with the experts beside it: the experts are then read and weighted that step's own way
        self.beside = self.shifts.layers[0].beside is not None
        curves.of_layers(a, layers, self.beside, self.shared)  # (the C side reads them by a value, with nothing said of their length)
        if self.beside and any(f"{n}.route" in self.in_runs for n in range(layers)):  # (the reference multiplies such rows out; no file has had them)
            raise ValueError("the router of a dense step beside a mixture of experts is kept in runs of small whole numbers: this core sums it against 8-bit rows")
        feed = "0.e0." if self.experts and not self.beside else "0."  # where a feed-forward step's products are named: an expert's, or the layer's
        self.inner = self.shapes[feed + "gate.w"][0]
        self.vocab = vocab = self.shapes["embed.w"][0]
        self.kinds = [of.kind for of in self.shifts.layers]  # what mixes each layer's positions
        if max(self.kinds) >= lib.kinds_known():
            raise ValueError("its layers mix their positions in a way this build does not compute (the file's 'kinds')")
        # Where layers keep a matrix: heads of keys, heads of values, a key's width and a value's (the same in every
        # such layer), and how many positions each column is summed over (itself the last)
        keeping = [n for n, kind in enumerate(self.kinds) if kind == by_grids.MATRIX]
        sizes, self.heads_out = by_grids.kept_sizes(a) if keeping else ((0, 0, 0, 0), 0)  # (and the order the heads of values go to the last product in)
        self.matrices = (*sizes, self.shapes[f"{keeping[0]}.taps.w"][1] if keeping else 0)
        key_heads, value_heads, key_wide, wide, _ = self.matrices
        if keeping and (value_heads % key_heads or any(self.shapes[f"{n}.taps.w"] != (2 * key_heads * key_wide + value_heads * wide, self.matrices[4]) for n in keeping)):
            raise ValueError(f"layers that keep a matrix: {value_heads} heads of values to {key_heads} of keys, or columns summed over positions that are not the queries', keys' and values'")
        # two rows against two positions at a time only where every product's weights could be laid out for it
        inners = [self.shapes[feed + "down.w"][1]] + ([self.shapes["0.shared.down.w"][1]] if self.shared else []) + ([self.shapes["0.e0.down.w"][1]] if self.beside else [])
        # what a position's mixing gives, by kind of layer
        mixings = sorted({self.at[n].across for n in range(layers) if n not in keeping}) + [value_heads * wide] * bool(keeping)
        several = [self.stream_width, self.shapes["hc0.down.w"][0]] if self.streams > 1 else []  # what mixing several streams sums over
        self.paired = not self.mix and not self.in_runs and all(cols % self.run == 0 and cols % 8 == 0 for cols in (width, *mixings, *inners, *several))
        keep = self._keeper("always")
        gated = any(of.lets or of.kind == by_grids.MATRIX for of in self.shifts.layers)
        # what a shared expert's score counts for, what a gate lets through, and what several streams are weighted by
        self.sigmoid = keep(curves.given(a, "sigmoid"), np.int32) if self.shared or gated or self.streams > 1 else None
        fading = (keep(curves.given(a, "soft"), np.int32), keep(curves.given(a, "keep"), np.int32)) if keeping else (None, None)  # what a head's fading is read by
        self.made = (Layer * layers)()
        self.kept["always"].append(self.made)
        self.kept_layers = self.made
        self.mixed = None  # of several streams: how they are mixed at each place, two to a layer (that layer's piece to keep) and one before the scores (theirs)
        if self.streams > 1:
            self.mixed = (Mixing * (2 * layers + 1))()
            self.kept["always"].append(self.mixed)
        self.names = way_names(lib)
        self.done = np.zeros(len(self.names), dtype=np.int64)  # products counted by the way they were done
        one, several = (threads, threads) if isinstance(threads, int) else threads
        self.model = Model(
            layers, width, vocab, by_grids.positions_said(a, self.shapes["cos"][0], chooses=True), ctypes.addressof(self.made),
            None, None, Product(),
            keep(a["G_last"][0], np.int32) if self.streams == 1 else None, self.shifts.bare_last, self.shifts.by_last,
            keep(curves.given(a, "exp"), np.int32), several, one, 400000, pool,
            (from_ or way.from_) if way else 0, BLOCK, self.run, self.mix, keep(signs, np.int8) if self.mix else None, 1, int(self.paired), None, self.done.ctypes.data,
            below[1] if self.below else None, self.below.from_ if self.below else 0, self.sigmoid, *self.matrices, self.heads_out, *fading)
        # the tables its layers' heads are turned by, by what follows "cos" and "sin" in their names (one, in most models)
        self.turnings = {table: (keep(cos, np.int16), keep(sin, np.int16)) for table, (cos, sin) in turned_by.items()}
        self.model.streams, self.model.back = self.streams, self.shifts.back
        self.model.most, self.model.wide_rows, self.model.as_left = 2 ** (self.shifts.bits - 1) - 1, self.shifts.bits > 24, self.shifts.rows
        if self.shifts.each_last is not None:
            self.model.each_last = keep(np.array(self.shifts.each_last), np.int32)
        if "floor_last" in a.keys():
            self.model.floor_last = (c_int64 * 2)(*(int(n) for n in a["floor_last"][0]))
        # How the model gives its scores out. The core's passes give the scores its steps end in, and the best
        # token by them; a model that bends them has its table here, for whoever gives scores out or draws.
        self.bends = by_chance.bending(a["cap"] if "cap" in a.keys() else None)
        if self.bends is not by_chance.AS_THEY_ARE:
            self.model.cap, self.model.cap_count = keep(self.bends.table, np.int32), len(self.bends.table)
        if self.chooses:
            self.model.budget, self.model.group, self.model.small_queries, self.model.small_wide = self.chooses
        if tables:
            theirs = tables[0].model
            if int(theirs.width) != width:
                raise ValueError(f"a layer {width} wide for guessing, of a model {int(theirs.width)} wide")
            for name in SAME_PRODUCTS:
                if getattr(self.model, name) != getattr(theirs, name):
                    raise ValueError(f"its record says {name.rstrip('_')} {getattr(self.model, name)}, and its model's {getattr(theirs, name)}: "
                                     "the model's weights are laid out for the model's, and would not be read as they lie")
        self.model.mixing = ctypes.addressof(self.mixed) if self.mixed is not None else None
        for piece in ([*range(layers), "table", "scores", *(["entering"] if self.enters else [])] if pieces is None else pieces):
            self.hold(piece)
        # one job of its own over the whole model, for whoever reads with it directly; the pool's engine makes its own
        self.own = Job(self, room)
        self.keys, self.values, self.state = self.own.keys, self.own.values, self.own.state
        self.scores = np.zeros(vocab, dtype=np.int32)
        # numbers noted for a position in each layer, for setting every step against the reference (``noted_of`` in forward.c)
        keys, values = key_heads * key_wide, value_heads * wide
        # (a layer that looks back: what it reads, its queries, those turned, what attention gives it, and its gate where it has one)
        mixing = [width + 2 * keys + 4 * values + 2 * value_heads if of.kind == by_grids.MATRIX else width + (4 if of.lets else 3) * at.across
                  for of, at in zip(self.shifts.layers, self.at)]
        feeding = 6 * width + self.inner + self.experts if self.beside else 2 * width + self.experts if self.experts else width + self.inner
        self.noted = [mixed + 2 * self.stream_width + feeding for mixed in mixing]

    def _of_tables(self, name):
        """An array of the token table's or of what the scores are taken against, by name: the model's, where this is a
        layer that reads them there (``tables``)."""
        return (self.tables[1] if self.tables else self.a)[name]

    def _keeper(self, piece):
        kept = self.kept.setdefault(piece, [])

        def keep(value, dtype):
            value = np.ascontiguousarray(value, dtype=dtype)
            if not value.flags.aligned:  # (the C side reads each number where one of its size may start: such a copy does)
                value = value.copy()
            kept.append(value)
            return value.ctypes.data

        return keep

    def _pairs(self, w):
        """Whether these weights are also laid out in pairs of rows (only where a 32-bit lane can gather runs already multiplied back)."""
        outs, cols = w
        return not self.mix and cols % self.run == 0 and cols % 8 == 0

    def _product(self, keep, name, w, by, bias, laid, kept_anyway=False):
        """``laid``: what the way made of these weights, or None: this product is done by the own sums.
        ``kept_anyway``: the weights as they come are in memory for another reason (they are the token table),
        so the product has them too, at no cost."""
        if w.size and int(w.min()) < -127:  # some instructions take a value's sign onto the weight: -128 has no other sign
            raise ValueError(f"{name}: a weight of -128. The files integer_spec.py writes keep weights within 127 either way, and this engine counts on it")
        by_grids.refuse_part_of_a_block(name, w.shape[1], self.mix)
        self.reaches[name] = w.shape[1] * 127 * by_runs.value_most(self.mix)
        self.checked.without_room(name, self.reaches[name], by, bias, by_grids.room_after(name, self.streams), *by_grids.shared_after(name, self.streams))
        self.goes[name] = self.way.name if laid else "own"
        array, dtype = laid or (None, None)
        pair = None
        own = not (laid and self.laid_only)  # the own sums may be asked for this product: they read it as it comes, and in pairs of rows
        if own and self._pairs(w.shape):  # rows 2r and 2r + 1 laid eight columns of one, then eight of the other (an odd last row with nothing beside it)
            even = np.concatenate([w, np.zeros((w.shape[0] % 2, w.shape[1]), dtype=w.dtype)])
            pair = keep(even.reshape(-1, 2, w.shape[1] // 8, 8).transpose(0, 2, 1, 3), np.int8)
        return Product(keep(w, np.int8) if own or kept_anyway else None, keep(by, np.int32), None if bias is None else keep(bias, np.int64),
                       w.shape[0], w.shape[1], pair, self.handle if laid else None, keep(array, dtype) if laid else None)

    def _in_runs(self, piece, name):
        """A matrix kept in runs of small whole numbers, as the C side takes it; its arrays are the piece's to keep.
        Those the file has as the C side takes them are the file's own pages, mapped (``lying``): nothing is
        copied, and what the piece takes of memory can be dropped by the system and read again, where memory of
        the process's own would be swapped out and, let go, not all given back. They are read through once here,
        so that a piece held is in memory as ever: what is timed after it does not wait for the disk."""
        keep, a = self._keeper(piece), self.a
        if self._lying is not None:
            self.lies, self._lying = self._lying(), None

        def lying(what, dtype):
            if f"{name}.{what}" not in self.shapes:
                return None
            there = self.lies.get(f"{name}.{what}", dtype) if self.lies is not None else None
            if there is None:
                return np.ascontiguousarray(a[f"{name}.{what}"], dtype=dtype)
            read_through(there)
            return there

        kinds = {"small": np.uint8, "run.scale": np.int8, "run.less": np.uint8, "block.scale": np.int32, "block.less": np.int32}
        parts = {what: lying(what, dtype) for what, dtype in kinds.items()}
        gone_through = ("block.scale", "run.scale", "run.less", "block.less")
        together, where = self.checked.held_to_limits(name, self.in_runs[name], self.shapes[name + ".w"][1], *(parts[what] for what in gone_through))
        self.reaches[name] = by_runs.VALUE_MOST * together
        if where is None:
            at = {what: None if parts[what] is None else keep(parts[what], dtype) for what, dtype in kinds.items()}
        else:  # the arrays gone through are kept as they are, and the C side reads them where they were gone through
            at = {"small": None if parts["small"] is None else keep(parts["small"], kinds["small"]), **dict(zip(gone_through, where, strict=True))}
            self.kept[piece].extend(parts[what] for what, there in zip(gone_through, where, strict=True) if there is not None)
        made = Runs(self.in_runs[name], *(at[what] for what in kinds))
        self.kept[piece].append(made)
        return made

    def _product_in_runs(self, piece, name, called, by, bias, runs=None, by_the_way=False):
        """A product of such a matrix (``runs``: as another piece already keeps it). ``by_the_way``: in a call of
        many positions it goes the model's way, which takes such weights as they are kept; else, and in a call of
        few, it is done by this program's own sums."""
        keep = self._keeper(piece)
        self.goes[called] = self.way.name if by_the_way else "own"
        outs, cols = self.shapes[name + ".w"]
        runs = runs or self._in_runs(piece, name)
        # (a matrix another piece keeps, under another name there: no more than any matrix of so many columns)
        self.reaches[called] = self.reaches.get(name, cols * by_runs.WIDE * by_runs.VALUE_MOST)
        self.checked.without_room(called, self.reaches[called], by, bias, by_grids.room_after(called, self.streams), *by_grids.shared_after(called, self.streams))
        return Product(None, keep(by, np.int32), None if bias is None else keep(bias, np.int64), outs, cols, None, self.handle if by_the_way else None, None, ctypes.addressof(runs))

    def hold(self, piece):
        """Bring a piece into memory, laid out for the C side. Nothing happens if it is held already. Of a piece
        that cannot be (no such piece, no memory for it, something it reads elsewhere not there) nothing stays."""
        if piece in self.kept:
            return
        try:
            self._lay(piece)
        except BaseException:
            self.let_go(piece)
            raise

    def _lay(self, piece):
        a, f, way, keep = self.a, self.f, self.way, self._keeper(piece)

        def products(*each, of=piece):
            """Products that take the same values (one, or two done in one hand-out): all go the way, or none of them.
            Each by its name and what is added to its rows' own grids to give their shifts. ``of``: what their
            numbers are named under (the layer, one of its experts, or a place where several streams are mixed)."""
            weights = [None if f"{of}.{short}" in self.in_runs else a[f"{of}.{short}.w"] for short, _ in each]
            # what the way takes of each: weights kept in runs as they are (a way for those), 8-bit weights laid out for it (any other)
            laid = [(way.runs if w is None else way.lay(w, self.run)) if way else None for w in weights]
            if not all(laid):
                laid = [None] * len(each)
            made = []
            for (short, more), w, mine in zip(each, weights, laid):
                name = f"{of}.{short}"
                # (``more`` None: the sums as they are, for whoever puts them on their grid itself)
                by = np.asarray(a[name + ".f"]).astype(np.int64) + more if more is not None else np.zeros(len(a[name + ".f"]), dtype=np.int64)
                bias = a[name + ".b"] if short in BIASED and name + ".b" in self.shapes else None
                made.append(self._product_in_runs(piece, name, name, by, bias, by_the_way=bool(mine)) if w is None else self._product(keep, name, w, by, bias, mine))
            return made

        def mixing(place):
            """How several streams are mixed at a place: two products of the streams normalised (the last place has
            nothing going back), one of the first's sums past the curve, each stream's gains, and the shifts."""
            of, under = self.shifts.mixings[place], f"hc{place}"
            down, *back = products(("down", of.products["down"]), *([("back", of.products["back"])] if "back" in of.products else []), of=under)
            # (what stands under the root of each stream's normalisation, in a file that says it: nothing, in one written before it was kept)
            floor = (c_int64 * 2)(*(int(n) for n in a["hc.floor"][place])) if "hc.floor" in a.keys() else (c_int64 * 2)()
            self.mixed[place] = Mixing(down, products(("up", of.products["up"]), of=under)[0], back[0] if back else Product(),
                                       keep(a["hc.G"][place], np.int32), of.bare, of.by, of.to_table, of.read, floor)

        if piece == "entering":
            # What enters a layer for guessing: the two matrices, the gains of what each sums, what stands under each
            # root, and every token's shift onto the grid its row is read on, which is the model's and not this layer's.
            if self.enters is None:
                raise ValueError("nothing enters a model as a layer for guessing: its file says none of it")
            of = self.enters
            self.entering = Entering(
                products(("token", of.products["token"]), of="enter")[0], products(("stream", of.products["stream"]), of="enter")[0],
                keep(a["enter.token.G"], np.int32), keep(a["enter.stream.G"], np.int32), (c_int32 * 2)(*of.bare), (c_int32 * 2)(*of.by),
                ((c_int64 * 2) * 3)(*((c_int64 * 2)(*(int(n) for n in row)) for row in a["enter.floor"])),
                keep(by_grids.of_tokens(self._of_tables("embed.f"), of.first), np.int32))
            self.kept[piece].append(self.entering)
        elif piece == "table":
            if self.tables:
                theirs = self.tables[0].model
                if not theirs.embed and not theirs.embed_runs:
                    raise ValueError("the model this layer is of does not hold its token table, which the layer reads there")
                self.model.embed, self.model.embed_runs = theirs.embed, theirs.embed_runs
            elif "embed" in self.in_runs:
                self.model.embed_runs = ctypes.addressof(self._in_runs(piece, "embed"))
            else:
                self.model.embed = keep(a["embed.w"], np.int8)
            self.model.embed_in = keep(by_grids.of_tokens(self._of_tables("embed.f"), self.shifts.first), np.int32)
        elif piece == "scores":
            if self.tied:
                self.hold("table")
            if self.streams > 1:
                mixing(2 * self.layers)
            name = "embed" if self.tied else "head"
            head_f = np.asarray(self._of_tables(name + ".f")).astype(np.int64)
            if self.tables:  # the model's product, its weights where the model keeps them, by this layer's own shifts
                theirs = self.tables[0]
                if not theirs.model.scores.outs:
                    raise ValueError("the model this layer is of does not hold what its scores are taken against, which the layer reads there")
                scores = Product.from_buffer_copy(theirs.model.scores)
                self.checked.without_room("scores", theirs.reaches["scores"], head_f + self.shifts.scores)
                scores.by = keep(head_f + self.shifts.scores, np.int32)
                self.model.scores, self.goes["scores"] = scores, theirs.goes["scores"]
                return
            if name in self.in_runs:
                table = next(value for value in self.kept["table"] if isinstance(value, Runs)) if self.tied else None  # the same numbers, not another copy of them
                self.model.scores = self._product_in_runs(piece, name, "scores", head_f + self.shifts.scores, None, table, by_the_way=bool(way and way.runs and way.scores))
                return
            head = self.kept["table"][0] if self.tied else a["head.w"]  # the same numbers, not another copy of them
            self.model.scores = self._product(keep, "scores", head, head_f + self.shifts.scores, None,
                                              way.lay(head, self.run) if way and way.scores else None, kept_anyway=self.tied)
        else:
            n = piece
            of, more = self.shifts.layers[n], self.shifts.layers[n].products
            mixture = beside = None
            if self.beside:
                # Beside a dense step: the router's rows as they are, with its gains and the experts'; every expert's gate, up
                # and down on the experts' own grids (the down's sums as they are, each row's shift kept beside them, as the
                # dense step's); and the gains of what each half makes.
                ours = of.beside
                experts = (Product * (3 * self.experts))()
                for expert in range(self.experts):
                    experts[3 * expert], experts[3 * expert + 1] = products(("gate", ours.products["gate"]), ("up", ours.products["up"]), of=f"{n}.e{expert}")
                    experts[3 * expert + 2] = products(("down", None), of=f"{n}.e{expert}")[0]
                down_by = np.stack([by_grids.of_rows(f"{n}.e{expert}.down", a[f"{n}.e{expert}.down.f"], ours.products["down"], self.reaches[f"{n}.e{expert}.down"],
                                                     by_grids.HALVED_MOST, refuse=self.checked.without_room) for expert in range(self.experts)])
                self.goes[f"{n}.route"] = "own"

                def under(which):
                    return (c_int64 * 2)(*(int(number) for number in a["floor_" + which][n]))

                beside = Beside(keep(a["G_route"][n], np.int32), keep(np.array(ours.asked), np.int32), keep(a["G_experts"][n], np.int32), keep(np.array(ours.read), np.int32),
                                under("route"), under("experts"), keep(a[f"{n}.route.w"], np.int8),
                                keep(by_grids.of_rows(f"{n}.route", a[f"{n}.route.f"], ours.route, self.shapes[f"{n}.route.w"][1] * by_grids.ASKED_MOST * 127, refuse=self.checked.without_room), np.int32),
                                ctypes.addressof(experts), keep(down_by, np.int32), keep(a[f"{n}.experts.curve"], np.int16), self.experts, self.chosen, ours.fine, ours.joined,
                                by_grids.expert_most(ours.reach), keep(a["G_beside_dense"][n], np.int32), keep(np.array(ours.dense), np.int32),
                                keep(a["G_beside_experts"][n], np.int32), keep(np.array(ours.experts), np.int32), under("beside_dense"), under("beside_experts"))
                self.kept[piece] += [experts, beside]
            if self.experts and not self.beside:  # a router, and every expert's gate, up and down: on the layer's own grids, the down's sums finer than the stream
                mixed = of.mixture
                experts = (Product * (3 * self.experts))()
                for expert in range(self.experts):
                    experts[3 * expert], experts[3 * expert + 1] = products(("gate", mixed.products["gate"]), ("up", mixed.products["up"]), of=f"{n}.e{expert}")
                    experts[3 * expert + 2] = products(("down", mixed.products["down"]), of=f"{n}.e{expert}")[0]
                mixture = Mixture(products(("route", mixed.route))[0], ctypes.addressof(experts), self.experts, self.chosen, mixed.fine, self.mixing)
                mixture.joined, mixture.most = mixed.joined, by_grids.expert_most(mixed.reach)
                self.kept[piece] += [experts, mixture]
                if self.shared:  # the expert every position goes through, on grids of its own, and the row its score is summed against
                    own = mixed.shared
                    shared = (Product * 3)()
                    shared[0], shared[1] = products(("gate", own.products["gate"]), ("up", own.products["up"]), of=f"{n}.shared")
                    shared[2] = products(("down", own.products["down"]), of=f"{n}.shared")[0]
                    mixture.shared, mixture.share = ctypes.addressof(shared), products(("share", own.share))[0]
                    mixture.shared_curve, mixture.by_shared_inner = keep(a[f"{n}.shared.curve"], np.int16), own.by_inner
                    mixture.sigmoid = self.sigmoid
                    self.kept[piece].append(shared)
                feed = [Product()] * 3
            else:
                feed = [*products(("gate", more["gate"]), ("up", more["up"])), *products(("down", None if self.shifts.inner else more["down"]))]
            if of.kind == by_grids.GATED:  # the query and its gate take the same values in one hand-out
                asked, let = products(("q", more["q"]), ("let", more["let"]))
                rest = products(("k", more["k"]), ("v", more["v"]))
                own = (of.kind, let, keep(a[f"{n}.q.gain"], np.int32), keep(a[f"{n}.k.gain"], np.int32), of.by_gain_q, of.by_gain_k, of.by_let)
                if self.chooses:  # its small queries and small key take the same values, in one hand-out
                    own = (*own, None, *products(("q", more["choose.q"]), ("k", more["choose.k"]), of=f"{n}.choose"),
                           keep(a[f"{n}.choose.q.gain"], np.int32), keep(a[f"{n}.choose.k.gain"], np.int32), of.by_gain_cq, of.by_gain_ck, of.by_choose)
            elif of.kind == by_grids.MATRIX:  # six products of the same values, two to a hand-out; the rest is of the layer's own record
                key_heads, value_heads, key_wide, wide, _ = self.matrices
                keys, values, own = key_heads * key_wide, value_heads * wide, of.matrix
                asked, key = products(("q", more["q"]), ("k", more["k"]))
                value, gate = products(("v", more["v"]), ("z", more["z"]))
                rest = [key, value]
                by_taps = by_grids.of_rows(f"{n}.taps", a[f"{n}.taps.f"], np.repeat(own.by_taps, (keys, keys, values)), self.shapes[f"{n}.taps.w"][1] * by_runs.VALUE_MOST * 127, refuse=self.checked.without_room)
                matrix = Matrix(gate, *products(("write", more["write"]), ("fade", more["fade"])), keep(a[f"{n}.taps.w"], np.int8), keep(by_taps, np.int32),
                                (c_int32 * 3)(*own.to_table), own.by_value, own.finer_read, keep(a[f"{n}.fade.A"], np.int32), keep(a[f"{n}.read.gain"], np.int32),
                                (c_int64 * 2)(*(int(number) for number in a[f"{n}.read.floor"])), own.gate_to_table, own.by_given, int(own.gate_alone))
                self.kept[piece].append(matrix)
                own = (of.kind, Product(), None, None, 0, 0, 0, ctypes.addressof(matrix))
            elif of.kind in by_grids.NORMED_AS:  # (a layer whose values are its keys' sums has no product for them; one with a gate sums it beside the query)
                asked, let = products(("q", more["q"]), ("let", more["let"])) if of.lets else (products(("q", more["q"]))[0], Product())
                rest = [products(("k", more["k"]))[0], Product()] if self.at[n].v_from_k else products(("k", more["k"]), ("v", more["v"]))
                own = (of.kind, let, keep(a[f"{n}.q.gain"], np.int32), keep(a[f"{n}.k.gain"], np.int32), of.by_gain_q, of.by_gain_k, of.by_let)
            else:
                asked, own = products(("q", more["q"]))[0], ()
                rest = products(("k", more["k"]), ("v", more["v"]))
            self.made[n] = Layer(
                asked, *rest,
                *products(("o", more["o"])), *feed,
                *((keep(a["G_attn"][n], np.int32), keep(a["G_mlp"][n], np.int32)) if self.streams == 1 else (None, None)),  # (several streams are mixed where one is normalised)
                of.bare_attn, of.by_attn, of.bare_mlp, of.by_mlp, of.by_scores, of.by_mixed, of.by_inner,
                of.stream_in, of.stream_mid, keep(a[f"{n}.curve"], np.int16), of.fine,
                ctypes.addressof(mixture) if mixture is not None else None, *own)
            at, made = self.at[n], self.made[n]
            made.heads, made.kv_heads, made.head, made.turned, made.window, made.v_from_k = at.heads, at.kv_heads, at.head, at.turned, at.window, int(at.v_from_k)
            made.cos, made.sin = self.turnings[at.table]
            if beside is not None:
                made.beside = ctypes.addressof(beside)
            if of.kind in by_grids.NORMED_AS:
                made.by_value = of.by_value
                for short in "qkv" if of.values_normed else "qk":
                    setattr(made, "floor_" + short, (c_int64 * 2)(*(int(number) for number in a[f"{n}.{short}.floor"])))
            if self.shifts.normed_back:  # what each step makes is normalised before it is added
                for which in ("attn", "mlp"):
                    setattr(made, "gain_back_" + which, keep(a["G_back_" + which][n], np.int32))
                    setattr(made, "each_back_" + which, keep(np.array(getattr(of, "each_back_" + which)), np.int32))
                    setattr(made, "floor_back_" + which, (c_int64 * 2)(*(int(number) for number in a["floor_back_" + which][n])))
            if self.shifts.inner:  # the last product's sums come as they are; each row's shift is kept beside, for a position's own halvings to be taken off
                made.down_by = keep(by_grids.of_rows(f"{n}.down", a[f"{n}.down.f"], more["down"], self.reaches[f"{n}.down"], by_grids.HALVED_MOST,
                                                         by_grids.room_after(f"{n}.down", self.streams), refuse=self.checked.without_room), np.int32)
            for which in ("attn", "mlp"):  # what the stream's readings have besides, in a file that says so
                if getattr(of, "each_" + which) is not None:
                    setattr(made, "each_" + which, keep(np.array(getattr(of, "each_" + which)), np.int32))
                if "floor_" + which in a.keys():
                    setattr(made, "floor_" + which, (c_int64 * 2)(*(int(number) for number in a["floor_" + which][n])))
            if self.streams > 1:
                mixing(2 * n)
                mixing(2 * n + 1)
            if self.table_before is not None and n == self.table_before[0]:  # what is read from a table before this layer: its products, gains, weights over positions
                own, under = self.shifts.table, f"{n}.table"
                kinds = ("key", "asked", "again")
                by_taps = by_grids.of_rows(under + ".taps", a[under + ".taps.f"], own.by_taps, self.shapes[under + ".taps.w"][1] * by_runs.VALUE_MOST * 127, refuse=self.checked.without_room)
                self.made_table = Table(
                    n, self.table_wide, int(a["table"][4]), int(a["table"][1]), *products(("key", own.products["key"]), ("value", own.products["value"]), of=under),
                    *(keep(a[f"{under}.{kind}.G"], np.int32) for kind in kinds), (c_int32 * 3)(*(own.bare[kind] for kind in kinds)), (c_int32 * 3)(*(own.by[kind] for kind in kinds)),
                    int(a[under + ".root"][0]), own.told, own.added, keep(a[under + ".taps.w"], np.int8), keep(by_taps, np.int32), own.to_table, (c_int32 * 2)(*own.to_stream),
                    ((c_int64 * 2) * 3)(*((c_int64 * 2)(*(int(n) for n in row)) for row in (a[under + ".floor"] if under + ".floor" in a.keys() else np.zeros((3, 2))))))
                self.kept[piece].append(self.made_table)
                self.model.table = ctypes.addressof(self.made_table)
            if not self.lib.layer_goes_together(ctypes.addressof(self.model), n):
                raise ValueError(f"layer {n}: its matrices are not of the sizes its steps take them to be of: the file is not a model's")

    def let_go(self, piece):
        """Take a piece out of memory. The caller sees to it that nothing still reads through it (the scores read
        the table, where they are taken against it)."""
        if piece not in self.kept:
            return
        if piece == "entering":
            self.entering = None
        elif piece == "table":
            self.model.embed = self.model.embed_in = self.model.embed_runs = None
        elif piece == "scores":
            self.model.scores = Product()
        else:
            self.made[piece] = Layer()
        for place in self._mixed_at(piece):
            self.mixed[place] = Mixing()
        if self.table_before is not None and piece == self.table_before[0]:
            self.model.table, self.made_table = None, None
        del self.kept[piece]
        if set(self.kept) <= {"always"}:
            self.lib.scratch_release()  # nothing of the model is in memory: nor what its passes worked in

    def _mixed_at(self, piece):
        """The places where several streams are mixed that are a piece's to keep: a layer's two, and the scores' one."""
        if self.streams == 1 or piece in ("table", "entering"):
            return ()
        return (2 * self.layers,) if piece == "scores" else (2 * piece, 2 * piece + 1)

    def held(self, piece):
        """Bytes a piece takes here, as it is laid out now (0 if it is not held)."""
        theirs = {id(value) for value in self.kept.get("table", ())} if piece == "scores" else set()  # the table's numbers are the table's
        return sum(value.nbytes for value in self.kept.get(piece, ()) if isinstance(value, np.ndarray) and id(value) not in theirs)

    def room_for(self, piece):
        """Bytes a piece would take if held, worked out from the sizes of its arrays alone."""
        way = self.way

        def in_runs(name):
            """The bytes of a matrix kept in runs of small whole numbers: its arrays as they are."""
            return sum(int(np.prod(self.shapes[f"{name}.{part}"])) * (4 if part.startswith("block") else 1) for part in by_runs.PARTS[1:] if f"{name}.{part}" in self.shapes)

        def product(shape, bias, laid, theirs=False, name=None):
            """``theirs``: its weights as they come are another piece's (the token table's), so they are not counted here.
            ``name``: of a matrix kept in runs of small whole numbers."""
            outs, cols = shape
            if name is not None:
                return (0 if theirs else in_runs(name)) + 4 * outs + (8 * outs if bias else 0)
            own = not (laid and self.laid_only)  # kept as they come too, and in pairs of rows where the own sums take those
            return ((outs * cols if own and not theirs else 0) + 4 * outs + (8 * outs if bias else 0)
                    + ((outs + outs % 2) * cols if own and self._pairs(shape) else 0) + laid)

        def layout(shape):
            return way.room(*shape) if way else 0

        def together(of, group):
            """Products that take the same values, by their names under ``of``: laid out for the way all of them, or none."""
            shapes = [self.shapes[f"{of}.{short}.w"] for short in group]
            laid = [0 if f"{of}.{short}" in self.in_runs else layout(shape) for short, shape in zip(group, shapes)]
            if not all(laid):
                laid = [0] * len(group)
            return sum(product(shape, short in BIASED and f"{of}.{short}.b" in self.shapes, mine, name=f"{of}.{short}" if f"{of}.{short}" in self.in_runs else None)
                       for short, shape, mine in zip(group, shapes, laid))

        # where several streams are mixed: each stream's gains, and the products
        mixed = sum(4 * self.stream_width + together(f"hc{place}", ("down", "back") if place < 2 * self.layers else ("down",)) + together(f"hc{place}", ("up",))
                    for place in self._mixed_at(piece))
        if piece == "table":  # (a layer for guessing that reads its model's: each token's shift, by the layer's own first grid)
            return (0 if self.tables else in_runs("embed") if "embed" in self.in_runs else self.vocab * self.width) + 4 * self.vocab
        if piece == "entering":  # the two matrices, the gains of a token's row and of the streams, every token's shift
            return together("enter", ("token",)) + together("enter", ("stream",)) + 4 * (self.width + self.stream_width) + 4 * self.vocab
        if piece == "scores":
            name = "embed" if self.tied else "head"
            if self.tables:  # (the weights are the model's: each score's shift)
                return mixed + 4 * self.vocab
            head = self.shapes[name + ".w"]
            if name in self.in_runs:
                return mixed + product(head, False, 0, theirs=self.tied, name=name)
            return mixed + product(head, False, layout(head) if way and way.scores else 0, theirs=self.tied)
        total = mixed + (4 * self.width * 2 if self.streams == 1 else 0) + 2 * self.shapes[f"{piece}.curve"][0]
        if self.table_before is not None and piece == self.table_before[0]:  # three sets of gains, the weights over positions and their shifts, the two products
            columns, taps = self.shapes[f"{piece}.table.taps.w"]
            total += 3 * 4 * self.stream_width + columns * taps + 4 * columns + together(f"{piece}.table", ("key", "value"))
        # each expert's products, or the layer's own; beside a dense step both, with the router's rows and shifts, each row's shift of
        # every expert's last product, the experts' curve, and four sets of gains and of shifts, a column each
        feeds = [f"{piece}.e{expert}" for expert in range(self.experts)] + ([str(piece)] if self.beside or not self.experts else [])
        if self.beside:
            total += self.experts * (self.width + 4) + 4 * self.experts * self.width + 2 * self.shapes[f"{piece}.experts.curve"][0] + 8 * 4 * self.width
        if self.shared:
            feeds.append(f"{piece}.shared")
            total += 2 * self.shapes[f"{piece}.shared.curve"][0]
        kind = self.kinds[piece]
        mixing = ((("q", "k"), ("v", "z"), ("write", "fade"), ("o",)) if kind == by_grids.MATRIX else
                  (("q", "let") if self.shifts.layers[piece].lets else ("q",), ("k",) if self.at[piece].v_from_k else ("k", "v"), ("o",)))
        if self.shifts.normed_back:  # two sets of gains and of shifts, a column each
            total += 4 * 4 * self.width
        # where a reading's gains have a scale each, a shift to each column; and each row's shift of the last product, where its sums come as they are
        total += 4 * self.width * (sum(getattr(self.shifts.layers[piece], "each_" + which) is not None for which in ("attn", "mlp")) + bool(self.shifts.inner))
        if kind in (by_grids.GATED, *by_grids.NORMED_AS):  # the gains a head's query and key take
            total += 4 * 2 * self.at[piece].head
        if kind == by_grids.MATRIX:  # each column's weights over positions and its shift, each head's own number in its fading, the gains of what is read
            columns, taps = self.shapes[f"{piece}.taps.w"]
            total += columns * taps + 4 * columns + 4 * self.matrices[1] + 4 * self.matrices[3]
        groups = [(str(piece), group) for group in mixing] + [(of, group) for of in feeds for group in (("gate", "up"), ("down",))]
        if kind == by_grids.GATED and self.chooses:  # what positions are chosen by: the small queries' and the small key's gains, and their products
            total += 4 * 2 * self.chooses[3]
            groups.append((f"{piece}.choose", ("q", "k")))
        if self.experts and not self.beside:
            groups += [(str(piece), (short,)) for short in (("route", "share") if self.shared else ("route",))]
        return total + sum(together(of, group) for of, group in groups)
