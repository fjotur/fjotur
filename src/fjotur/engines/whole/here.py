"""What the whole-number engine can do on this machine, as plain data.

For whoever takes stock of a machine before any model is opened: which of the processor's instructions the C
side would be built for, which ways of taking sums of products that leaves it, and what a card offers. Every
answer that is a no carries why, in a few words. Nothing here opens a model. Nothing is compiled unless asked
(``build``): without it, what only a build can tell is said to be unknown, and why.

It asks the compiler and the built library themselves, so that it cannot say other than what the engine will
do: the instructions are the ones the compiler names under the flags the engine is built with, and the ways
are the ones the library lists.

What the machine is apart from the engine (its processor's name, how many cores, how much memory) is not said
here. How many threads suit it is timed, with a model loaded: ``forward.threads_measured``.
"""

from __future__ import annotations

import os
import platform
import subprocess
import tempfile

from . import built, forward

# what the C side asks the compiler about, by a short name -> the compiler's own name for it
FEATURES = {"neon": "__ARM_NEON", "dotprod": "__ARM_FEATURE_DOTPROD", "i8mm": "__ARM_FEATURE_MATMUL_INT8", "sme": "__ARM_FEATURE_SME",
            "avx2": "__AVX2__", "avx_vnni": "__AVXVNNI__"}
AS_USED = 1024  # the run of columns the models that are used have: a way is asked whether it takes that
NEEDS_BUILDING = "known once the C side is built here (asked without building)"


def _compiler(compiling, run):
    """The compiler the engine would be built with here, what it says this processor has, and why it did not say
    (where it did not). The compiler is found or not; what it says of the processor is a second question, and a
    compiler that will not answer it may still build the C side."""
    try:
        compiler, native, _, _ = compiling()
    except RuntimeError as error:
        return {"found": False, "why_not": str(error)}, None, f"no C compiler: {error}"
    named = " ".join(compiler)
    try:
        with tempfile.TemporaryDirectory() as scratch:  # ziglang's compiler leaves an a.o where it is asked even its version
            version = run(compiler + ["--version"], capture_output=True, text=True, errors="replace", timeout=60, cwd=scratch)
    except (OSError, subprocess.TimeoutExpired) as error:
        why = f"the compiler ({named}) could not be run: {error}"
        return {"found": False, "why_not": why}, None, why
    told = {"found": True, "command": named, "version": ((version.stdout or version.stderr or "").strip().splitlines() or [""])[0]}
    # It is asked with a source file of nothing, a real one: the system's own name for nothing is a file's name to
    # some compilers (on Windows, one took it for a file in the folder it was run in).
    with tempfile.TemporaryDirectory() as scratch:
        nothing = os.path.join(scratch, "nothing.c")
        open(nothing, "w").close()
        try:
            said = run(compiler + ["-dM", "-E", nothing] + native, capture_output=True, text=True, errors="replace", timeout=60, cwd=scratch)  # and here
        except (OSError, subprocess.TimeoutExpired) as error:
            return told, None, f"the compiler ({named}) could not be asked what this processor has: {error}"
    if said.returncode:
        last = ((said.stderr or "").strip().splitlines() or ["no word of why"])[-1]
        return told, None, f"the compiler ({named}) would not say what this processor has: {last}"
    defined = {line.split()[1] for line in said.stdout.splitlines() if line.startswith("#define ") and len(line.split()) > 1}
    return told, {name: macro in defined for name, macro in FEATURES.items()}, ""


def _no_programs_from(folder: str, asked=getattr(os, "statvfs", None), elsewhere: str = "") -> str:
    """Where ``folder``, in which the C side is built and kept, may hold no programs (mounted ``noexec``, as Docker's
    ``--tmpfs`` does unless told otherwise): that, and what to do. ``elsewhere``: what a user sets to have it kept in
    another folder (``built.to_keep_it_elsewhere``). Nothing where it may, or the system does not say."""
    flag = getattr(os, "ST_NOEXEC", None)
    try:
        if flag is None or asked is None or not asked(folder).f_flag & flag:
            return ""
    except OSError:
        return ""
    return (f" ({folder} is mounted so that nothing in it may run: mount it to allow that, in Docker with "
            f"`--tmpfs {folder}:exec,mode=0700,uid={getattr(os, 'getuid', lambda: 0)()}` (the folder has to be this user's alone)"
            + (f", or {elsewhere} that does" if elsewhere else "") + ")")


def processor(build: bool = False, compiling=forward.compiling, run=subprocess.run, building=forward.build) -> dict:
    """What the processor's core can do here. ``build``: build the C side (a few seconds the first time) and ask
    it which ways it has; without it the ways are not known, and it says so. The rest are how it is done, given
    so that it can be asked of a machine that is not this one's kind (in a test)."""
    compiler, features, why = _compiler(compiling, run)
    own = {"name": "own", "label": "this program's own sums, a row at a time", "usable": True, "why_not": None}
    found = {"system": platform.system(), "machine": platform.machine(), "compiler": compiler,
             "features": features, "features_why_not": why or None, "built": False,
             "matrix_unit_bits": None, "matrix_unit_bits_why_not": NEEDS_BUILDING, "ways": [own]}
    cannot, lib = NEEDS_BUILDING, None
    if not compiler["found"]:  # nothing of the processor's core can be had here
        cannot = why
    elif build:  # whatever the compiler said or did not say of the processor: the build is what tells
        try:
            lib = building()
        except (OSError, subprocess.CalledProcessError, RuntimeError) as error:
            cannot = f"the C side could not be built here: {error}" + _no_programs_from(str(built.where()), elsewhere=built.to_keep_it_elsewhere())
    if lib is None:
        if cannot != NEEDS_BUILDING:
            own.update(usable=False, why_not=cannot)
        found["matrix_unit_bits_why_not"] = cannot
        found["ways"] += [{"name": way.name, "label": way.label, "usable": None, "why_not": cannot} for way in forward.WAYS]
        return found
    found["built"] = True
    bits = int(lib.matrix_unit_bits())
    found["matrix_unit_bits"], found["matrix_unit_bits_why_not"] = (bits, None) if bits else (None, "this processor has no matrix unit the C side is built for")
    # a way is asked whether it takes the runs its weights are summed against: those of the models that are used, or
    # (a way that is for weights kept in runs) the runs such weights go with
    has = forward.way_names(lib)
    takes = ({way.name for way, _ in forward.ways_here(lib, AS_USED) if not way.runs} |
             {way.name for way, _ in forward.ways_here(lib, forward.by_runs.VALUES_RUN) if way.runs})
    for way in forward.WAYS:
        why_not = None
        if way.name not in has:
            why_not = f"the C side built here has no such way: it needs {way.needs}"
        elif way.name not in takes:
            why_not = f"this processor's is not what it needs: {way.needs}"
        found["ways"].append({"name": way.name, "label": way.label, "usable": why_not is None, "why_not": why_not})
    return found


def cards(torch=..., memory: bool = True, products=None, kernels=None) -> dict:
    """What a card offers the card's core here, as PyTorch sees it. ``memory``: ask each card how much of its own
    memory is free, which makes this process open the card (and hold a few hundred MiB of it until the process
    ends): ask from a process that does not stay, or not at all. ``torch``: PyTorch, where it is already at hand.
    ``products``, ``kernels``: how the card maker's product of bytes (given the card) and the one-step kernels (given
    PyTorch) are looked for; if not said, by the maker (``makers``)."""
    if torch is ...:
        try:
            import torch
        except ImportError as error:
            return {"torch": None, "cuda": None, "cards": [], "why_not": f"PyTorch is not installed in this environment ({error})"}
    from .. import makers

    told = {"torch": str(torch.__version__), "cuda": getattr(torch.version, "cuda", None), "cards": [], "why_not": None}
    try:
        maker = makers.for_device("cuda", torch)
    except NotImplementedError as error:
        told["why_not"] = str(error)
        return told
    if not maker.available():
        told["why_not"] = ("this PyTorch is built for no card" if maker.built_for() is None else "PyTorch finds no card it can use here")
        return told
    if products is None:
        products = lambda device: maker.byte_products(device, checked=memory)  # noqa: E731 (held to known sums where the card is opened anyway)
    made, why_kernels = maker.kernels_from_text() if kernels is None else kernels(torch)
    told["left_out"] = []
    for number in range(maker.count()):
        if maker.integrated(number):  # (its memory is the processor's: lent with the processor's units, not as a card)
            told["left_out"].append({"device": f"cuda:{number}", "name": maker.device_name(number),
                                     "why": "the processor's own graphics, sharing the machine's memory"})
            continue
        product, why = products(f"cuda:{number}")
        card = {"device": f"cuda:{number}", "name": maker.device_name(number), "capability": maker.capability(number),
                "memory_bytes": None, "memory_free_bytes": None,
                "byte_product": {"usable": product is not None, "why_not": None if product is not None else why},
                "one_step_kernels": {"usable": made, "why_not": None if made else why_kernels}}
        if memory:
            free, total = maker.memory(number)
            card["memory_bytes"], card["memory_free_bytes"] = int(total), int(free)
        told["cards"].append(card)
    return told
