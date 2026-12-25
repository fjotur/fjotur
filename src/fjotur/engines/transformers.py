"""The engine that has the transformers library compute a model, as its makers published it.

For setting a model's original weights beside our own file of it: every step from tokens to scores is the library's,
with nothing written here again, so nothing here can compute a family wrongly. What the library cannot load as the
model's own configuration names it is refused when it is opened, in words; nothing near it is loaded instead.

The library computes a model whole, so this engine holds whole models only and says so (``whole_model_only``): a
part of one is refused. One device computes everything (``cpu``, ``mps``, ``cuda``), one thing at a time, in the
number type given when the engine is made. Weights stored in fewer bits are refused: this is for the weights as
published.

What a text leaves behind is kept as the library keeps it. Where every layer keeps every position a job can be taken
back any number of tokens; where one does not (a window, a state as it stands), all of it or nothing.

Scores in 16 bits are often equal. Among equals the token of the lowest number is taken, on every device alike
(``argmax`` on a graphics card does not say which of equals it gives).
"""

from __future__ import annotations

import copy
import gc
import json
import math
import pathlib
from collections.abc import Callable, Collection, Iterator, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any

from ..contract import Allowed, Array, ChunkRef, JobState, Output, Part, Sampling
from ..engine import CannotTakeBack, EngineError, NoRoom, allowed_fit, by_a_temperature_alone, last_fits, taken_back_fits, tokens_fit

OLDEST = (5, 24)  # of the library, with which this has been run
_BYTES = {"float32": 4, "float16": 2, "bfloat16": 2}


def on_this_machine(weights: str) -> pathlib.Path:
    """The directory holding a model's files in the Hugging Face cache of this machine. Nothing is fetched: these are
    the largest files there are, and a device is asked about a model before anyone has settled on running it there."""
    from huggingface_hub import snapshot_download

    try:
        return pathlib.Path(snapshot_download(weights, local_files_only=True, allow_patterns=["*.json", "*.safetensors"]))
    except Exception as error:
        raise EngineError(f"{weights} is not on this machine ({type(error).__name__}): fetch its files first (hf download {weights})") from None


@dataclass
class _Published:
    """One model as its files say it is, before anything of it is in memory."""

    folder: pathlib.Path
    made_by: Any  # the library's class the configuration names
    nbytes: int  # in the number type this engine computes in
    scored: int
    positions: int | None


@dataclass
class _Job:
    memory: Any = None  # the library's own; None before anything is read
    read: int = 0


@dataclass
class _Loaded:
    model: Any
    every_position: bool  # every layer keeps every position it reads
    nbytes: int
    jobs: dict[str, _Job] = field(default_factory=dict)


class TransformersEngine:
    whole_model_only = True  # (``agent.DeviceAgent.whole_model_only``)
    chooses_within = True

    def __init__(self, device: str, dtype: str, locate: Callable[[str], pathlib.Path] = on_this_machine) -> None:
        """``locate`` turns the name of a set of weights into the directory its files are in."""
        import torch
        import transformers

        if tuple(int(part) for part in transformers.__version__.split(".")[:2]) < OLDEST:
            raise EngineError(f"transformers {transformers.__version__} is installed; this engine needs {'.'.join(map(str, OLDEST))} or later")
        if dtype not in _BYTES:
            raise EngineError(f"number type {dtype!r} is not one of {sorted(_BYTES)}")
        self._device, self._dtype_name, self._locate = torch.device(device), dtype, locate
        self._dtype = getattr(torch, dtype)
        probe = torch.ones(2, 2, device=self._device, dtype=self._dtype)  # fails here, not in the middle of a pass
        (probe @ probe).cpu()
        self._worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="transformers-engine")
        self._published: dict[str, _Published] = {}
        self._held: dict[ChunkRef, _Loaded] = {}

    def close(self) -> None:
        self._worker.shutdown()

    def _on_worker(self, fn, *args):
        return self._worker.submit(fn, *args).result()

    def _loaded(self, ref: ChunkRef) -> _Loaded:
        try:
            return self._held[ref]
        except KeyError:
            raise EngineError(f"chunk is not loaded: {ref}") from None

    def place(self, lanes: Mapping[str, Collection[ChunkRef]], running: Mapping[tuple[ChunkRef, str], str] | None = None,
              rooms: Mapping[str, int] | None = None) -> None:
        """Nothing computes at the same time here, whatever the lanes; and a job's memory grows as it reads."""

    # -- loading

    def _source(self, ref: ChunkRef) -> _Published:
        if ref.part != Part.whole():
            raise EngineError(f"{ref.weights}: this engine runs the whole model only, not a part of it")
        if ref.quantization:
            raise EngineError(f"{ref.weights}: this engine holds weights as published, not {ref.quantization!r}")
        if ref.version != "base":
            raise EngineError(f"{ref.weights}: version {ref.version} is not held here, only the published one")
        if ref.compute_dtype not in ("", self._dtype_name):
            raise EngineError(f"{ref.weights}: asked for in {ref.compute_dtype}, this engine computes in {self._dtype_name}")
        if ref.weights not in self._published:
            self._published[ref.weights] = self._open(ref.weights)
        return self._published[ref.weights]

    def _open(self, weights: str) -> _Published:
        """Read the configuration and the lists of tensors; no weights."""
        import transformers
        from safetensors import safe_open

        folder = self._locate(weights)
        try:
            said = json.loads((folder / "config.json").read_text(encoding="utf-8"))
        except OSError as error:
            raise EngineError(f"{weights}: no configuration file ({error})") from None
        if said.get("quantization_config") or said.get("quantization"):
            raise EngineError(f"{weights}: stored in fewer bits; this engine computes weights as published")
        named = said.get("architectures") or []
        made_by = getattr(transformers, named[0], None) if len(named) == 1 else None
        if made_by is None:
            raise EngineError(f"{weights}: its configuration names {', '.join(named) or 'no class'}, which transformers "
                              f"{transformers.__version__} does not have; nothing is loaded in its place")
        config = made_by.config_class.from_pretrained(folder)
        text, elements = config.get_text_config(), 0
        index = folder / "model.safetensors.index.json"
        parts = sorted(set(json.loads(index.read_text(encoding="utf-8"))["weight_map"].values())) if index.exists() else ["model.safetensors"]
        absent = [name for name in parts if not (folder / name).exists()]
        if absent:
            raise EngineError(f"{weights}: {len(absent)} of its {len(parts)} weight files are not on this machine, the first {absent[0]}")
        for path in (folder / name for name in parts):
            with safe_open(path, "pt") as opened:
                elements += sum(math.prod(opened.get_slice(name).get_shape()) for name in opened.keys())
        return _Published(folder, made_by, elements * _BYTES[self._dtype_name], int(text.vocab_size),
                          getattr(text, "max_position_embeddings", None))

    def load(self, ref: ChunkRef) -> int:
        return self._on_worker(self._load, ref)

    def _load(self, ref: ChunkRef) -> int:
        if ref in self._held:
            raise EngineError(f"chunk is already loaded: {ref}")
        source = self._source(ref)
        model, told = source.made_by.from_pretrained(source.folder, dtype=self._dtype, local_files_only=True, output_loading_info=True)
        # The library fills what it did not find with made-up numbers and goes on, with a warning: refused here.
        wrong = {what: sorted(map(str, told.get(what) or ())) for what in ("missing_keys", "mismatched_keys", "unexpected_keys", "error_msgs")}
        wrong = {what: names for what, names in wrong.items() if names}
        if wrong:
            raise EngineError(f"{ref.weights}: its files and the library's {source.made_by.__name__} do not match: "
                              + "; ".join(f"{len(names)} {what.replace('_', ' ')}, the first {names[0]}" for what, names in wrong.items()))
        model = model.eval().to(self._device)
        rows = model.get_output_embeddings().weight.shape[0]
        if rows != source.scored:
            raise EngineError(f"{ref.weights}: scores {rows} tokens where its configuration says {source.scored}")
        nbytes = sum(t.numel() * t.element_size() for t in {id(t): t for t in (*model.parameters(), *model.buffers())}.values())
        self._held[ref] = held = _Loaded(model, False, nbytes)
        try:
            held.every_position = _keeps_every_position(self._pass(held, None, [0], 1)[1])
        except Exception:
            del self._held[ref]
            raise
        return nbytes

    def unload(self, ref: ChunkRef) -> None:
        self._on_worker(self._unload, ref)

    def _unload(self, ref: ChunkRef) -> None:
        import torch

        self._loaded(ref)
        del self._held[ref]
        gc.collect()
        if self._device.type == "cuda":
            torch.cuda.empty_cache()
        elif self._device.type == "mps":
            torch.mps.empty_cache()

    def numerics(self, ref: ChunkRef) -> tuple[str, str]:
        return f"transformers/{self._device.type}", self._dtype_name

    def used_bytes(self) -> int:
        return sum(held.nbytes for held in list(self._held.values()))

    def room_bytes(self) -> int | None:
        return None  # the memory the owner lends is all there is to go by

    def room_by_length(self) -> dict[str, dict[int, int]] | None:
        return None

    def job_holds_by_layer(self, ref: ChunkRef) -> dict[int, tuple[int, ...]] | None:
        return None  # not said by the layer here: what was measured of the layers is the measure

    def bytes_together(self, refs: Collection[ChunkRef]) -> int:
        return sum(self._held[ref].nbytes if ref in self._held else self._on_worker(self._source, ref).nbytes for ref in set(refs))

    # -- computing

    def _pass(self, held: _Loaded, memory, tokens: Sequence[int], last: int):
        """The library's own pass: the scores at the last positions, and what it remembers now."""
        import torch

        with torch.inference_mode():
            out = held.model(input_ids=torch.tensor([list(tokens)], device=self._device), cache=memory,
                             use_cache=True, logits_to_keep=last)
            return out.logits[0, -last:].float(), out.cache

    def run(self, ref: ChunkRef, job: str, *, tokens: Sequence[int] | None = None, hidden: Array | None = None, rewind: int = 0,
            last: int = 1, sampling: Sampling = Sampling(), with_scores: bool = False, lane: str | None = None,
            allowed: Allowed | None = None) -> Output:
        by_a_temperature_alone(sampling)
        return self._on_worker(self._run, ref, job, tokens, hidden, rewind, last, sampling, with_scores, allowed)

    def _run(self, ref, job, tokens, hidden, rewind, last, sampling, with_scores, allowed) -> Output:
        import numpy as np
        import torch

        held = self._loaded(ref)
        if tokens is None or hidden is not None:
            raise EngineError("this engine runs the whole model: it reads tokens, not a hidden state")
        last_fits(last, len(tokens))
        among = self._among(ref, allowed, last)  # (refused here, where they do not fit: before anything of the job is touched)
        tokens = list(tokens)
        tokens_fit(tokens, int(held.model.get_input_embeddings().weight.shape[0]))  # (and these: a card takes a row past the table's end its own way)
        most, read = self._source(ref).positions, held.jobs.get(job, _Job()).read
        taken_back_fits(rewind, read, job)
        if most is not None and read - rewind + len(tokens) > most:
            raise EngineError(f"{job}: {read - rewind + len(tokens)} positions, and this model reads {most} at most")
        self._rewind(ref, job, rewind)
        kept = held.jobs.setdefault(job, _Job())
        try:
            scores, memory = self._pass(held, kept.memory, tokens, last)
            if not bool((torch.isfinite(scores) | torch.isneginf(scores)).all()) or bool(torch.isneginf(scores).all(-1).any()):
                raise EngineError(f"the scores are not numbers in {self._dtype_name}: a step of this model goes past what the type holds")
        except Exception as error:
            held.jobs.pop(job, None)  # what it remembers may be half of this pass
            if _no_memory(error):
                raise NoRoom(f"{job}: this device has not the memory for a text this long: to remember {kept.read + len(tokens)} "
                             f"positions (it stood at {kept.read} tokens read, and is read again from its start)") from None
            raise
        kept.memory, kept.read = memory, kept.read + len(tokens)
        rows = scores.cpu().numpy()
        if sampling.temperature > 0:
            chosen = _drawn(rows, sampling, kept.read - last, among)
        else:
            chosen = [_best(row, some) for row, some in zip(rows, among or [None] * last)]
        unmasked = None
        if among is not None:  # what the model would have chosen, and how far the set went against it (scores in 2^-12)
            unmasked = tuple(None if some is None else (_best(row), int(_whole(row.max())), int(_whole(row[token])))
                             for row, some, token in zip(rows, among, chosen))
        return Output(tokens=tuple(chosen), read=kept.read, unmasked=unmasked,
                      scores=Array(rows.shape, "float32", np.ascontiguousarray(rows).tobytes()) if with_scores else None)

    def _among(self, ref: ChunkRef, allowed: Allowed | None, last: int) -> list | None:
        """For each of a pass's last positions the tokens it may be chosen among, or None for any."""
        from .whole.chance import allowed_tokens

        if allowed is None:
            return None
        allowed_fit(allowed, last, True)
        try:
            sets = [allowed_tokens(mask.data, self._source(ref).scored) for mask in allowed.masks]
        except ValueError as error:
            raise EngineError(str(error)) from None
        return [None if which is None else sets[which] for which in allowed.at]

    def generate(self, ref: ChunkRef, job: str, tokens: Sequence[int], max_tokens: int, sampling: Sampling = Sampling(),
                 stop: Collection[int] = (), shared: bool = False, lane: str | None = None) -> Iterator[int]:
        """The token written last has not been read back yet."""
        for _ in range(max_tokens):
            token = self.run(ref, job, tokens=tokens, sampling=sampling).tokens[0]
            yield token
            if token in stop:
                return
            tokens = [token]

    # -- what a model remembers

    def rewind(self, ref: ChunkRef, job: str, tokens: int) -> None:
        self._on_worker(self._rewind, ref, job, tokens)

    def _rewind(self, ref: ChunkRef, job: str, count: int) -> None:
        held = self._loaded(ref)
        kept = held.jobs.setdefault(job, _Job())
        taken_back_fits(count, kept.read, job)
        if not count:
            return
        if count == kept.read:
            held.jobs[job] = _Job()
            return
        if not held.every_position:
            raise CannotTakeBack(f"cannot take back {count} of the {kept.read} tokens {job} has read: a layer of it does not keep "
                                 "every position (all of them can be taken back)")
        for layer in kept.memory.layers:
            layer.keys, layer.values = layer.keys[..., :-count, :], layer.values[..., :-count, :]
        kept.read -= count

    def given_back(self, ref: ChunkRef) -> int | None:
        return None if self._loaded(ref).every_position else 0

    def goes_back(self, ref: ChunkRef) -> int | None:
        return None if self._loaded(ref).every_position else 0

    def keeps_last(self, ref: ChunkRef) -> dict[int, int]:
        return {}  # (a layer with a window is not said here: such a job is taken back whole or not at all)

    def positions(self, ref: ChunkRef) -> int | None:
        """What the model's makers say it reads. Answers without loading anything."""
        return self._on_worker(self._source, ref).positions

    def reads_in_pieces(self, ref: ChunkRef) -> bool:
        return False  # floating point: the shape of a pass can change the last bits of a score

    def scored_tokens(self, ref: ChunkRef) -> int | None:
        return self._on_worker(self._source, ref).scored

    def table_before(self, ref: ChunkRef) -> int | None:
        return None  # (what the library reads by a token it reads itself: the model is never cut here)

    def computes_table(self, ref: ChunkRef) -> bool:
        return False

    def tokens_read(self, ref: ChunkRef, job: str) -> int:
        # On the worker, behind the passes accepted before this was asked.
        return self._on_worker(lambda: self._loaded(ref).jobs.get(job, _Job()).read)

    def export_state(self, ref: ChunkRef, job: str) -> JobState:
        raise EngineError("what the library remembers of a job stays on this device: it is kept in the library's own form")

    def import_state(self, ref: ChunkRef, job: str, state: JobState) -> None:
        raise EngineError("this engine takes over no job from another device: it keeps them in the library's own form")

    def fork(self, ref: ChunkRef, job: str, as_job: str, upto: int | None = None) -> None:
        self._on_worker(self._fork, ref, job, as_job, upto)

    def _fork(self, ref: ChunkRef, job: str, as_job: str, upto: int | None) -> None:
        held = self._loaded(ref)
        if job == as_job:
            raise EngineError(f"{job} cannot be forked into itself")
        if job not in held.jobs:
            raise EngineError(f"nothing remembered for {job}")
        kept = held.jobs[job]
        if upto is not None and not 0 <= upto <= kept.read:
            raise EngineError(f"{job} has read {kept.read} tokens: it cannot be forked as it stood after {upto}")
        held.jobs[as_job] = copy.deepcopy(kept)
        try:
            self._rewind(ref, as_job, 0 if upto is None else kept.read - upto)
        except Exception:
            del held.jobs[as_job]  # (no job is left that has read more than was asked)
            raise

    def drop(self, ref: ChunkRef, job: str) -> None:
        self._on_worker(lambda: self._loaded(ref).jobs.pop(job, None))

    def take_back_bytes(self, ref: ChunkRef, job: str) -> int:
        return 0

    def job_bytes(self, ref: ChunkRef, job: str) -> int:
        kept = self._loaded(ref).jobs.get(job)
        return 0 if kept is None or kept.memory is None else sum(t.numel() * t.element_size() for t in _tensors(kept.memory.layers))


def _keeps_every_position(memory) -> bool:
    """Whether each layer of what the library remembers is the kind that grows by every position read, and nothing
    else: a kind derived from it (a window) is not."""
    from transformers.cache_utils import DynamicLayer

    return all(type(layer) is DynamicLayer for layer in memory.layers)


def _tensors(found) -> Iterator:
    """Every tensor the library keeps in its layers, however a kind of layer names them."""
    import torch

    if isinstance(found, torch.Tensor):
        yield found
    elif isinstance(found, Mapping):
        for one in found.values():
            yield from _tensors(one)
    elif isinstance(found, (list, tuple)):
        for one in found:
            yield from _tensors(one)
    elif type(found).__module__.startswith("transformers."):
        yield from _tensors(vars(found))


def _no_memory(error: Exception) -> bool:
    """Whether the device had no memory for it: an Apple GPU says so in its words only, with an error of no kind of its own."""
    import torch

    return isinstance(error, torch.OutOfMemoryError) or (
        isinstance(error, RuntimeError) and any(said in str(error) for said in ("MPS backend out of memory", "Invalid buffer size")))


def _whole(scores):
    """Scores in steps of 2^-12, as the whole-number engine has them: one that rules a token out is the lowest there is."""
    import numpy as np

    from .whole.chance import LOGIT

    return np.clip(np.rint(np.asarray(scores, dtype=np.float64) * (1 << LOGIT)), -(2**31), 2**31 - 1).astype(np.int32)


def _best(row, some=None) -> int:
    """The token of the highest score, the lowest number among equals; among ``some`` where given."""
    return int(row.argmax()) if some is None else int(some[row[some].argmax()])


def _drawn(rows, sampling: Sampling, first: int, among) -> list[int]:
    """Drawn as the whole-number engine draws, from the scores rounded to 2^-12: the same scores and seed give the same token."""
    from .whole.chance import chosen, temperature_of

    return chosen(_whole(rows), temperature_of(sampling.temperature), sampling.seed, range(first, first + len(rows)), allowed=among)
