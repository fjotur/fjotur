"""The PyTorch engine.

Covers models stored the way Qwen2 is: unquantized safetensors holding a
token table, a list of layers (rotary attention with grouped keys and
values, a gated feed-forward part, two norms), a final norm and an output
layer. The configuration file must say so; anything else is refused when it
is opened, not guessed at.

The passes are computed here from the stored tensors, not by a model class
of some library. That is what lets a chunk hold some layers and not others,
read only those from disk, answer how large it would be without reading
anything, and keep what each layer remembers in the layout a job's state has
when it crosses between devices.

One thread does everything, one thing at a time. ``place``, lanes and shared
passes are accepted and change nothing: jobs take turns.

Which device computes (``cpu``, ``mps``, ``cuda``) and in which number type
are given when the engine is made. A chunk asked for in another number type
is refused.
"""

from __future__ import annotations

import gc
import json
import math
import pathlib
from collections.abc import Callable, Collection, Iterator, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from typing import Any

from ..contract import Array, ChunkRef, JobState, LayerState, Output, Sampling, Update, version_after
from ..engine import EngineError, by_a_temperature_alone, last_fits, read_fits, taken_back_fits, tokens_fit
from .layout import pieces, same_weights

STEP = 256  # what a layer remembers grows by this many tokens at a time
_BYTES = {"float32": 4, "float16": 2, "bfloat16": 2}
_LAYER_TENSORS = (
    "input_layernorm.weight", "post_attention_layernorm.weight",
    "self_attn.q_proj.weight", "self_attn.q_proj.bias", "self_attn.k_proj.weight", "self_attn.k_proj.bias",
    "self_attn.v_proj.weight", "self_attn.v_proj.bias", "self_attn.o_proj.weight",
    "mlp.gate_proj.weight", "mlp.up_proj.weight", "mlp.down_proj.weight",
)


def from_hub(weights: str) -> pathlib.Path:
    """The directory holding a model's files, fetched from the hub if it is
    not on this machine yet. Only the configuration and the safetensors
    files are asked for, and no stored login is sent."""
    from huggingface_hub import snapshot_download

    return pathlib.Path(snapshot_download(weights, allow_patterns=["config.json", "*.safetensors"], token=False))


@dataclass
class _Model:
    """One set of weights on disk, and the pieces of it that are in memory."""

    files: dict[str, pathlib.Path]  # tensor name -> the file it is in
    sizes: dict[str, int]  # tensor name -> number of elements
    layers: int
    heads: int
    kv_heads: int
    width: int
    eps: float
    theta: float
    tied: bool
    held: dict = field(default_factory=dict)  # piece -> {short name: tensor}
    changed: set = field(default_factory=set)  # pieces that training has moved away from what the files hold
    users: dict = field(default_factory=dict)  # piece -> number of loaded chunks using it

    def names(self, piece) -> dict[str, str]:
        """Short name -> name in the files, for the tensors of one piece."""
        if piece == "table":
            return {"table": "model.embed_tokens.weight"}
        if piece == "scores":
            return {"norm": "model.norm.weight"} | ({} if self.tied else {"head": "lm_head.weight"})
        return {short: f"model.layers.{piece}.{short}" for short in _LAYER_TENSORS}

    def elements(self, piece) -> int:
        return sum(self.sizes[name] for name in self.names(piece).values())


@dataclass
class _Chunk:
    source: _Model
    pieces: list
    numbers: list[int]  # its layers
    reads_tokens: bool
    gives_scores: bool
    jobs: dict[str, list] = field(default_factory=dict)  # job -> per layer [keys, values], room for more than read
    read: dict[str, int] = field(default_factory=dict)  # job -> tokens read so far
    steps: dict[str, "_Step"] = field(default_factory=dict)  # job -> its one-token step, made when first needed
    turns: dict[int, tuple] = field(default_factory=dict)  # room -> cosines and sines for every position in it


@dataclass
class _Step:
    """One token read by a job, with everything of a fixed size: see ``_one_token``."""

    given: object  # where what comes in goes: the token, or the hidden state of one position
    at: object  # and its position
    seen: object  # which of the room's positions it may look at
    room: int  # how many positions attention looks over: the least whole number of STEPs that holds what is read
    memory: list  # the tensors it reads and writes: made again if the job's memory is not these any more
    run: Callable[[], object]  # computes the scores from the above


class _Plain:
    """The step computed as it is written, every time."""

    def __init__(self, compute: Callable[[], object]) -> None:
        self._compute = compute

    def __call__(self):
        return self._compute()


class _Recorded:
    """The step recorded once and played back: on a graphics card each of its small operations costs more to
    start than to compute (measured on one: 13 ms a token started one by one, under 5 played back), and played
    back they are started together. What is played back is what was recorded, on the same memory, which is why
    the step has everything of a fixed size."""

    def __init__(self, compute: Callable[[], object]) -> None:
        import torch

        for _ in range(2):  # whatever the first runs set up is not part of the recording
            compute()
        # Nothing else may be given back to the card while it records: an older recording collected in the middle
        # spoils this one (seen with the whole-number engine, in a process that had recorded another model). So
        # what can be collected is collected first, and nothing is while it records.
        gc.collect()
        torch.cuda.synchronize()
        self._graph = torch.cuda.CUDAGraph()
        collecting = gc.isenabled()
        gc.disable()
        try:
            with torch.cuda.graph(self._graph):
                self._scores = compute()
        finally:
            if collecting:
                gc.enable()

    def __call__(self):
        self._graph.replay()
        return self._scores


def _stepper_for(device) -> Callable[[Callable[[], object]], Callable[[], object]]:
    """How a one-token step is carried out on this kind of device."""
    return _Recorded if device.type == "cuda" else _Plain


class TorchEngine:
    def __init__(self, device: str, dtype: str, locate: Callable[[str], pathlib.Path] = from_hub,
                 stepper: Callable[[Callable[[], object]], Callable[[], object]] | None = None) -> None:
        """``locate`` turns the name of a set of weights into the directory
        its files are in. ``stepper`` says how a one-token step is carried out
        (``_Plain``, ``_Recorded``); without one, the way that suits the device."""
        import torch

        if dtype not in _BYTES:
            raise EngineError(f"number type {dtype!r} is not one of {sorted(_BYTES)}")
        self._device, self._dtype_name, self._locate = torch.device(device), dtype, locate
        self._dtype = getattr(torch, dtype)
        # Fail here, not in the middle of a pass, if this device cannot compute in this type.
        probe = torch.ones(2, 2, device=self._device, dtype=self._dtype)
        (probe @ probe).cpu()
        self._stepper = stepper or _stepper_for(self._device)
        self._worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="torch-engine")
        self._chunks: dict[ChunkRef, _Chunk] = {}
        self._models: dict[tuple, _Model] = {}  # opened; in memory only what ``held`` says

    def close(self) -> None:
        self._worker.shutdown()

    def _on_worker(self, fn, *args):
        return self._worker.submit(fn, *args).result()

    def _chunk(self, ref: ChunkRef) -> _Chunk:
        try:
            return self._chunks[ref]
        except KeyError:
            raise EngineError(f"chunk is not loaded: {ref}") from None

    def place(
        self, lanes: Mapping[str, Collection[ChunkRef]], running: Mapping[tuple[ChunkRef, str], str] | None = None,
        rooms: Mapping[str, int] | None = None,  # (a job's memory grows here as it reads: nothing to set aside)
    ) -> None:
        """Nothing computes at the same time here, whatever the lanes."""

    # -- loading

    def _source(self, ref: ChunkRef) -> _Model:
        if ref.quantization:
            raise EngineError(f"{ref.weights}: this engine holds unquantized weights, not {ref.quantization!r}")
        if ref.compute_dtype not in ("", self._dtype_name):
            raise EngineError(f"{ref.weights}: asked for in {ref.compute_dtype}, this engine computes in {self._dtype_name}")
        key = same_weights(ref)
        if key not in self._models:
            if ref.version != "base":
                # The files hold the base version only. Opening them under another name would
                # pass the base weights off as trained ones.
                raise EngineError(f"{ref.weights}: version {ref.version} is not held here; a trained version "
                                  "exists only in the memory of a device that made or followed it")
            self._models[key] = self._open(ref.weights)
        return self._models[key]

    def _open(self, weights: str) -> _Model:
        """Read the configuration and the lists of tensors; no weights."""
        from safetensors import safe_open

        directory = self._locate(weights)
        try:
            config = json.loads((directory / "config.json").read_text(encoding="utf-8"))
        except OSError as error:
            raise EngineError(f"{weights}: no configuration file ({error})") from None
        if config.get("model_type") != "qwen2" or config.get("hidden_act") != "silu" or "quantization" in config:
            raise EngineError(f"{weights}: not an unquantized model laid out as Qwen2 is")
        if config.get("use_sliding_window") or config.get("rope_scaling"):
            raise EngineError(f"{weights}: uses a sliding window or scaled positions, which this engine does not compute")
        files, sizes = {}, {}
        for path in sorted(directory.glob("*.safetensors")):
            with safe_open(path, "pt") as opened:
                for name in opened.keys():
                    files[name] = path
                    sizes[name] = math.prod(opened.get_slice(name).get_shape())
        model = _Model(
            files, sizes, config["num_hidden_layers"], config["num_attention_heads"], config["num_key_value_heads"],
            config["hidden_size"], config["rms_norm_eps"], config["rope_theta"], bool(config.get("tie_word_embeddings")),
        )
        wanted = [name for piece in [*range(model.layers), "table", "scores"] for name in model.names(piece).values()]
        missing = [name for name in wanted if name not in files]
        if missing:
            raise EngineError(f"{weights}: tensors missing from its files, the first being {missing[0]}")
        return model

    def _nbytes(self, source: _Model, piece) -> int:
        """Size in memory, in the number type this engine computes in (not the one on disk)."""
        return source.elements(piece) * _BYTES[self._dtype_name]

    def load(self, ref: ChunkRef) -> int:
        return self._on_worker(self._load, ref)

    def _load(self, ref: ChunkRef) -> int:
        from safetensors import safe_open

        if ref in self._chunks:
            raise EngineError(f"chunk is already loaded: {ref}")
        source = self._source(ref)
        needed = pieces(ref, source.layers, source.tied)
        added = 0
        opened: dict[pathlib.Path, Any] = {}
        try:
            for piece in needed:
                if not source.users.get(piece):
                    if piece in source.changed:
                        raise EngineError(f"{ref.weights}: the trained weights of piece {piece} have left memory")
                    tensors = {}
                    for short, name in source.names(piece).items():
                        path = source.files[name]
                        if path not in opened:
                            opened[path] = safe_open(path, "pt").__enter__()
                        tensors[short] = opened[path].get_tensor(name).to(self._device, self._dtype)
                    source.held[piece] = tensors
                    added += self._nbytes(source, piece)
                source.users[piece] = source.users.get(piece, 0) + 1
        finally:
            for handle in opened.values():
                handle.__exit__(None, None, None)
        numbers = [piece for piece in needed if isinstance(piece, int)]
        self._chunks[ref] = _Chunk(source, needed, numbers, ref.part.reads_tokens, ref.part.gives_scores)
        return added

    def numerics(self, ref: ChunkRef) -> tuple[str, str]:
        return f"torch/{self._device.type}", self._dtype_name

    # -- training

    def train_step(self, ref: ChunkRef, examples: Sequence[tuple]) -> Update:
        return self._on_worker(self._train_step, ref, examples)

    def evaluate(self, ref: ChunkRef, examples: Sequence[tuple]) -> tuple[float, int]:
        return self._on_worker(self._evaluate, ref, examples)

    def apply(self, ref: ChunkRef, updates: Sequence[Update], rate: float, expect: str | None = None) -> str:
        return self._on_worker(self._apply, ref, updates, rate, expect)

    def _trained(self, chunk: _Chunk) -> dict:
        """The tensors an update of this chunk covers, by name: its layers,
        and the final norm (and output layer) if it gives scores. Never the
        token table, which is as large as many layers together."""
        source = chunk.source
        named = {f"{number}.{short}": tensor for number in chunk.numbers for short, tensor in source.held[number].items()}
        if chunk.gives_scores:
            named |= {f"scores.{short}": tensor for short, tensor in source.held["scores"].items()}
        return named

    def _loss(self, chunk: _Chunk, named: dict, examples: Sequence[tuple]):
        """The summed loss over the examples and the positions it was taken
        over, computed with ``named`` in place of the chunk's own tensors.
        Each example is read from the start, by itself, keeping nothing."""
        import torch
        import torch.nn.functional as F

        if not chunk.gives_scores:
            raise EngineError("a loss can only be taken on a chunk that gives scores")
        source, total, positions = chunk.source, 0.0, 0
        if not examples:
            raise EngineError("no examples")
        for inputs, targets in examples:
            if isinstance(inputs, Array) == chunk.reads_tokens:
                raise EngineError("this chunk reads " + ("tokens" if chunk.reads_tokens else "a hidden state"))
            targets = list(targets)
            tokens_fit(targets, int((source.held["table"]["table"] if source.tied else named["scores.head"]).shape[0]))  # (the rows a loss is read at)
            if chunk.reads_tokens:
                inputs = list(inputs)
                tokens_fit(inputs, int(source.held["table"]["table"].shape[0]))
                h = source.held["table"]["table"][torch.tensor(inputs, device=self._device)][None]
            else:
                h = self._from_array(inputs)
            length = h.shape[1]
            if len(targets) != length or not length:
                raise EngineError(f"an example of {length} positions came with {len(targets)} tokens to follow them")
            turn = _turns(source, 0, length, self._device, self._dtype)
            seen = torch.arange(length, device=self._device)
            mask = seen[None, :] <= seen[:, None] if length > 1 else None
            for number in chunk.numbers:
                weights = {short: named[f"{number}.{short}"] for short in source.held[number]}
                h = _layer(source, weights, h, [None, None], 0, turn, mask)
            x = _norm(h, named["scores.norm"], source.eps)
            out = source.held["table"]["table"] if source.tied else named["scores.head"]
            logits = (x @ out.T)[0].float()
            total = total + F.cross_entropy(logits, torch.tensor(targets, device=self._device), reduction="sum")
            positions += length
        return total, positions

    def _train_step(self, ref: ChunkRef, examples: Sequence[tuple]) -> Update:
        import torch

        chunk = self._chunk(ref)
        if self._dtype_name != "float32":
            raise EngineError(f"updates are computed in 32 bits; this engine computes in {self._dtype_name}")
        leaves = {name: tensor.detach().clone().requires_grad_(True) for name, tensor in self._trained(chunk).items()}
        total, positions = self._loss(chunk, leaves, examples)
        mean = total / positions
        mean.backward()
        arrays = {
            name: Array(tuple(leaf.shape), "float32", leaf.grad.detach().float().cpu().numpy().tobytes())
            for name, leaf in leaves.items()
        }
        loss = float(mean.detach())
        del leaves, total, mean
        self._release()
        return Update(ref.weights, ref.part, ref.version, arrays, positions, loss, ref.quantization, ref.compute_dtype)

    def _evaluate(self, ref: ChunkRef, examples: Sequence[tuple]) -> tuple[float, int]:
        import torch

        chunk = self._chunk(ref)
        with torch.no_grad():
            total, positions = self._loss(chunk, self._trained(chunk), examples)
        return float(total) / positions, positions

    def _apply(self, ref: ChunkRef, updates: Sequence[Update], rate: float, expect: str | None) -> str:
        import torch

        chunk = self._chunk(ref)
        source = chunk.source
        if self._dtype_name != "float32":
            # In a narrower type a small step can round to nothing, and the chunk would carry
            # the new version's name with the old weights.
            raise EngineError(f"updates are applied in 32 bits; this engine computes in {self._dtype_name}")
        if not updates or not all(update.of(ref) for update in updates):
            raise EngineError("an update is applied to the chunk and version it was computed on")
        if any(other.jobs for other in self._chunks.values() if other.source is source):
            raise EngineError(f"{ref.weights} remembers jobs here, read with the weights it has now")
        new = version_after(ref.version, rate, updates)
        if expect is not None and expect != new:
            raise EngineError(f"these updates lead to version {new}, not to {expect}")
        named, weight = self._trained(chunk), sum(update.positions for update in updates)
        for update in updates:
            if set(update.arrays) != set(named) or any(
                tuple(update.arrays[name].shape) != tuple(tensor.shape) or update.arrays[name].dtype != "float32"
                for name, tensor in named.items()
            ):
                raise EngineError("an update does not cover this chunk's tensors as they are here")
        with torch.no_grad():
            for name, tensor in named.items():
                for update in updates:
                    step = torch.frombuffer(bytearray(update.arrays[name].data), dtype=torch.float32).view(tensor.shape)
                    tensor -= (rate * update.positions / weight) * step.to(self._device)
        source.changed |= set(chunk.pieces) - {"table"}
        # Every chunk of these weights shares the tensors that moved: all of them are the new version.
        self._models[same_weights(replace(ref, version=new))] = self._models.pop(same_weights(ref))
        for held in [r for r, c in self._chunks.items() if c.source is source]:
            self._chunks[replace(held, version=new)] = self._chunks.pop(held)
        return new

    def bytes_together(self, refs) -> int:
        def total() -> int:
            wanted: dict[tuple, tuple[_Model, set]] = {}
            for ref in refs:
                source = self._source(ref)
                wanted.setdefault(same_weights(ref), (source, set()))[1].update(pieces(ref, source.layers, source.tied))
            return sum(self._nbytes(source, piece) for source, needed in wanted.values() for piece in needed)

        return self._on_worker(total)

    def unload(self, ref: ChunkRef) -> None:
        self._on_worker(self._unload, ref)

    def _unload(self, ref: ChunkRef) -> None:
        chunk = self._chunk(ref)
        del self._chunks[ref]
        source = chunk.source
        for piece in chunk.pieces:
            source.users[piece] -= 1
            if not source.users[piece]:
                del source.users[piece], source.held[piece]
        del chunk
        self._release()

    def _release(self) -> None:
        import torch

        gc.collect()
        if self._device.type == "mps":
            torch.mps.empty_cache()
        elif self._device.type == "cuda":
            torch.cuda.empty_cache()

    def room_bytes(self) -> int | None:
        return None  # not told here: what the owner lends is the measure

    def room_by_length(self) -> dict | None:
        return None  # not told here

    def job_holds_by_layer(self, ref: ChunkRef) -> dict | None:
        return None  # not said by the layer here: what was measured of the layers is the measure

    def used_bytes(self) -> int:
        def total() -> int:
            return sum(self._nbytes(source, piece) for source in self._models.values() for piece in source.users)

        return self._on_worker(total)

    # -- one pass

    def run(
        self,
        ref: ChunkRef,
        job: str,
        *,
        tokens: Sequence[int] | None = None,
        hidden: Array | None = None,
        rewind: int = 0,
        last: int = 1,
        sampling: Sampling = Sampling(),
        with_scores: bool = False,
        lane: str | None = None,
        allowed=None,
    ) -> Output:
        if allowed is not None:
            raise EngineError("this engine does not choose among allowed tokens: what it writes keeps to no form")
        if ref.part.gives_scores:  # (a part that hands its stream on chooses nothing, whatever is asked of the choice)
            by_a_temperature_alone(sampling)
        return self._on_worker(self._run, ref, job, tokens, hidden, rewind, last, sampling, with_scores)

    def _state(self, chunk: _Chunk, job: str) -> list:
        if job not in chunk.jobs:
            chunk.jobs[job] = [[None, None] for _ in chunk.numbers]
            chunk.read[job] = 0
        return chunk.jobs[job]

    def _step(self, chunk: _Chunk, job: str, now: int) -> _Step:
        """The job's one-token step, with room for ``now`` tokens: the one it has, or a new one if what the
        job remembers has moved since (it grew, or was brought from elsewhere)."""
        import torch

        source, state = chunk.source, chunk.jobs[job]
        for memory in state:
            _room(memory, now, source, self._device, self._dtype)
        held = [tensor for memory in state for tensor in memory]
        # Attention looks over as much room as what is read needs, not as much as there happens to be: a job that
        # took tokens back, or was handed over, then computes exactly what one that never held more does.
        room = -(-now // STEP) * STEP
        step = chunk.steps.get(job)
        if step is not None and step.room == room and len(step.memory) == len(held) and all(a is b for a, b in zip(step.memory, held)):
            return step
        if room not in chunk.turns:
            chunk.turns[room] = _turns(source, 0, room, self._device, self._dtype)
        if chunk.reads_tokens:
            given = torch.zeros(1, dtype=torch.long, device=self._device)
        else:
            given = torch.zeros(1, 1, source.width, device=self._device, dtype=self._dtype)
        at = torch.zeros(1, dtype=torch.long, device=self._device)
        seen = torch.zeros(1, 1, 1, 1, room, dtype=torch.bool, device=self._device)
        layers = [source.held[number] for number in chunk.numbers]
        table = source.held["table"]["table"] if chunk.reads_tokens else None
        scores = None
        if chunk.gives_scores:
            scores = (source.held["scores"]["norm"], source.held["table"]["table"] if source.tied else source.held["scores"]["head"])

        def compute():
            return _one_position(source, layers, table, scores, state, room, chunk.turns[room], given, at, seen)

        at.fill_(now - 1)  # making it may run it: on the place the token is about to take, not on one that is read
        try:
            run = self._stepper(compute)
        except Exception as error:
            raise EngineError(f"could not set up the one-position step on {self._device}: {error}") from error
        chunk.steps[job] = step = _Step(given, at, seen, room, held, run)
        return step

    def _rewind(self, ref: ChunkRef, job: str, count: int) -> None:
        chunk = self._chunk(ref)
        self._state(chunk, job)
        taken_back_fits(count, chunk.read[job], job)
        chunk.read[job] -= count  # what lies beyond is written over by the next pass

    def _run(self, ref, job, tokens, hidden, rewind, last, sampling, with_scores) -> Output:
        import torch

        chunk = self._chunk(ref)
        if (tokens is None) == (hidden is None):
            raise EngineError("pass either tokens or a hidden state")
        if (tokens is not None) != chunk.reads_tokens:
            raise EngineError("this chunk reads " + ("tokens" if chunk.reads_tokens else "a hidden state"))
        if tokens is not None:  # (refused before anything of the job is touched: a card takes a row past the table's end its own way)
            tokens = list(tokens)
            tokens_fit(tokens, int(chunk.source.held["table"]["table"].shape[0]))
            length = len(tokens)
        else:  # (likewise: what is not one job's stream of this model's width is not computed on)
            wide = int(chunk.source.width)
            if not isinstance(hidden, Array) or len(hidden.shape) != 3 or hidden.shape[0] != 1 or hidden.shape[2] != wide or hidden.dtype != self._dtype_name:
                raise EngineError(f"a hidden state of {getattr(hidden, 'shape', None)} in {getattr(hidden, 'dtype', None)}, "
                                  f"where this chunk reads (1, positions, {wide}) in {self._dtype_name}")
            length = hidden.shape[1]
        if length < 1:  # (said before anything is taken back: of no positions there is nothing to compute)
            raise EngineError("a pass needs at least one position")
        if chunk.gives_scores:
            last_fits(last, length)
        self._rewind(ref, job, rewind)
        state, source, before = self._state(chunk, job), chunk.source, chunk.read[job]
        with torch.inference_mode():
            if chunk.numbers and (len(tokens) == 1 if tokens is not None else hidden.shape[1] == 1):
                # One position: a token being written. It goes through the step of a fixed size, which a
                # graphics card plays back, whatever part of the model this chunk is, so that a model cut
                # between layers still computes what the whole one does. Several positions go the way below.
                if chunk.gives_scores and last != 1:
                    raise EngineError(f"asked for the last {last} positions of a pass over 1")
                step = self._step(chunk, job, before + 1)
                if tokens is not None:
                    step.given.fill_(int(tokens[0]))
                else:
                    step.given.copy_(self._from_array(hidden))
                step.at.fill_(before)
                step.seen.zero_()
                step.seen[..., : before + 1] = True
                result = step.run()
                chunk.read[job] = before + 1
                if not chunk.gives_scores:
                    return Output(hidden=self._to_array(result), read=chunk.read[job])
                logits = result.cpu()
            else:
                if tokens is not None:
                    h = source.held["table"]["table"][torch.tensor(list(tokens), device=self._device)][None]
                else:
                    h = self._from_array(hidden)
                length = h.shape[1]
                if chunk.gives_scores and not 1 <= last <= length:
                    raise EngineError(f"asked for the last {last} positions of a pass over {length}")
                if chunk.numbers:
                    turn = _turns(source, before, length, self._device, self._dtype)
                    mask = None
                    if length > 1:  # position i of this pass sees everything up to itself
                        seen = torch.arange(before + length, device=self._device)
                        mask = seen[None, :] <= (before + torch.arange(length, device=self._device))[:, None]
                    for number, memory in zip(chunk.numbers, state):
                        h = _layer(source, source.held[number], h, memory, before, turn, mask)
                chunk.read[job] = before + length
                if not chunk.gives_scores:
                    return Output(hidden=self._to_array(h), read=chunk.read[job])
                x = _norm(h, source.held["scores"]["norm"], source.eps)
                out = source.held["table"]["table"] if source.tied else source.held["scores"]["head"]
                # Scores for every position, then the ones asked for: computing only
                # the last positions gives slightly different numbers.
                logits = (x @ out.T)[0, -last:].float().cpu()
        if sampling.temperature > 0:
            first = chunk.read[job] - last
            chosen = [_draw(logits[i], sampling, first + i) for i in range(last)]
        else:
            chosen = logits.argmax(dim=-1).tolist()
        scores = Array(tuple(logits.shape), "float32", logits.numpy().tobytes()) if with_scores else None
        return Output(tokens=tuple(int(t) for t in chosen), scores=scores, read=chunk.read[job])

    def generate(
        self, ref: ChunkRef, job: str, tokens: Sequence[int], max_tokens: int, sampling: Sampling = Sampling(),
        stop=(), shared: bool = False, lane: str | None = None,
    ) -> Iterator[int]:
        """The token written last has not been read back yet: a caller that
        continues the job elsewhere passes it on along with the state."""
        if max_tokens < 1:
            return
        token = self.run(ref, job, tokens=list(tokens), sampling=sampling).tokens[0]
        yield token
        for _ in range(max_tokens - 1):
            if token in stop:
                return
            token = self.run(ref, job, tokens=[token], sampling=sampling).tokens[0]
            yield token

    # -- what a chunk remembers

    def rewind(self, ref: ChunkRef, job: str, tokens: int) -> None:
        self._on_worker(self._rewind, ref, job, tokens)

    def given_back(self, ref: ChunkRef) -> int | None:
        return None  # every position's memory is its own

    def goes_back(self, ref: ChunkRef) -> int | None:
        return None  # likewise

    def keeps_last(self, ref: ChunkRef) -> dict[int, int]:
        return {}  # every layer keeps every position

    def positions(self, ref: ChunkRef) -> int | None:
        return None  # what a job remembers grows as it reads: no table of positions fixes how far

    def reads_in_pieces(self, ref: ChunkRef) -> bool:
        return False  # floating point: the shape of a pass can change the last bits of a score

    def scored_tokens(self, ref: ChunkRef) -> int | None:
        return None  # (it chooses among no allowed tokens: nobody makes it a set)

    def table_before(self, ref: ChunkRef) -> int | None:
        return None  # no model this engine computes reads a table by its tokens

    def computes_table(self, ref: ChunkRef) -> bool:
        return False

    def tokens_read(self, ref: ChunkRef, job: str) -> int:
        # On the worker, behind the passes accepted before this was asked.
        return self._on_worker(lambda: self._chunk(ref).read.get(job, 0))

    def export_state(self, ref: ChunkRef, job: str) -> JobState:
        def export() -> JobState:
            chunk = self._chunk(ref)
            if job not in chunk.jobs:
                raise EngineError(f"nothing remembered for {job}")
            read, layers = chunk.read[job], {}
            for number, (keys, values) in zip(chunk.numbers, chunk.jobs[job]):
                if keys is None:  # a job known only by name, nothing read yet
                    keys = values = self._empty(chunk.source)
                layers[number] = LayerState(self._to_array(keys[..., :read, :]), self._to_array(values[..., :read, :]))
            return JobState(read, layers, ref.weights, ref.quantization, ref.compute_dtype, ref.version)

        return self._on_worker(export)

    def _empty(self, source: _Model):
        import torch

        return torch.zeros(1, source.kv_heads, 0, source.width // source.heads, device=self._device, dtype=self._dtype)

    def import_state(self, ref: ChunkRef, job: str, state: JobState) -> None:
        def take() -> None:
            chunk = self._chunk(ref)
            if not state.same_model_as(ref):
                raise EngineError(f"state for {job} comes from a different model chunk")
            read_fits(state.tokens_read, job)
            missing = [n for n in chunk.numbers if n not in state.layers]
            if missing:
                raise EngineError(f"state for {job} lacks layers {missing}")
            if any(state.layers[n].keys.shape[2] != state.tokens_read for n in chunk.numbers):
                raise EngineError(f"state for {job} does not hold {state.tokens_read} tokens in every layer")
            wrong = {a.dtype for n in chunk.numbers for a in (state.layers[n].keys, state.layers[n].values)}
            if wrong - {self._dtype_name}:
                raise EngineError(f"state for {job} is in {sorted(wrong)}, this engine computes in {self._dtype_name}")
            chunk.jobs[job] = [
                [self._from_array(state.layers[n].keys), self._from_array(state.layers[n].values)] for n in chunk.numbers
            ]
            chunk.read[job] = state.tokens_read

        self._on_worker(take)

    def fork(self, ref: ChunkRef, job: str, as_job: str, upto: int | None = None) -> None:
        if job == as_job:
            raise EngineError(f"{job} cannot be forked into itself")
        state = self.export_state(ref, job)  # what it remembers, copied here: nothing crosses to another device
        if upto is not None and not 0 <= upto <= state.tokens_read:
            raise EngineError(f"{job} has read {state.tokens_read} tokens: it cannot be forked as it stood after {upto}")
        self.import_state(ref, as_job, state)
        if upto is not None and upto < state.tokens_read:
            try:
                self.rewind(ref, as_job, state.tokens_read - upto)
            except Exception:
                self.drop(ref, as_job)  # (it could not be taken back that far: no job is left that has read more than was asked)
                raise

    def drop(self, ref: ChunkRef, job: str) -> None:
        def forget() -> None:
            chunk = self._chunk(ref)
            chunk.jobs.pop(job, None)
            chunk.read.pop(job, None)
            chunk.steps.pop(job, None)

        self._on_worker(forget)

    def take_back_bytes(self, ref: ChunkRef, job: str) -> int:
        return 0  # every position's memory is its own: giving one back is forgetting it

    def job_bytes(self, ref: ChunkRef, job: str) -> int:
        # Sizes are known without computing, so this does not queue behind a pass.
        memory = list(self._chunk(ref).jobs.get(job, ()))
        return sum(t.numel() * _BYTES[self._dtype_name] for pair in memory for t in pair if t is not None)

    def active_memory(self) -> int:
        """Bytes the device holds for this process right now, for checking that unloading frees memory."""
        import torch

        if self._device.type == "mps":
            return self._on_worker(torch.mps.current_allocated_memory)
        if self._device.type == "cuda":
            return self._on_worker(torch.cuda.memory_allocated, self._device)
        raise EngineError("memory in use is only known for a graphics device")

    # -- arrays in and out

    def _to_array(self, values) -> Array:
        """A tensor as bytes. numpy has no 16-bit brain float, so that type
        crosses as its raw bits under its own name."""
        import torch

        values = values.contiguous().cpu()
        if values.dtype == torch.bfloat16:
            return Array(tuple(values.shape), "bfloat16", values.view(torch.int16).numpy().tobytes())
        return Array(tuple(values.shape), str(values.dtype).removeprefix("torch."), values.numpy().tobytes())

    def _from_array(self, array: Array):
        import numpy as np
        import torch

        if array.dtype != self._dtype_name:
            raise EngineError(f"got an array in {array.dtype}; this engine computes in {self._dtype_name}")
        if array.dtype == "bfloat16":
            raw = torch.from_numpy(np.frombuffer(array.data, dtype=np.int16).reshape(array.shape).copy())
            return raw.view(torch.bfloat16).to(self._device)
        plain = np.frombuffer(array.data, dtype=array.dtype).reshape(array.shape).copy()
        return torch.from_numpy(plain).to(self._device)


# -- the computation


def _norm(x, weight, eps: float):
    """Scale each position to unit mean square. The squares are taken in 32
    bits whatever the engine computes in: values in the hundreds, which this
    family of models has, square to more than a 16-bit float can hold."""
    import torch

    wide = x.float()
    return (wide * torch.rsqrt(wide.pow(2).mean(-1, keepdim=True) + eps)).to(x.dtype) * weight


def _turns(source: _Model, first: int, length: int, device, dtype):
    """Cosines and sines that turn pairs of numbers by an angle that grows
    with the position in the text: how the layers know where a token stands."""
    import torch

    width = source.width // source.heads
    rates = 1.0 / (source.theta ** (torch.arange(0, width, 2, dtype=torch.float32) / width))
    angles = torch.arange(first, first + length, dtype=torch.float32)[:, None] * rates[None, :]
    return angles.cos().to(device, dtype), angles.sin().to(device, dtype)


def _turned(x, turn):
    import torch

    cos, sin = turn
    half = x.shape[-1] // 2
    a, b = x[..., :half], x[..., half:]
    return torch.cat([a * cos - b * sin, a * sin + b * cos], dim=-1)


def _layer(source: _Model, w: dict, h, memory: list, before: int, turn, mask):
    """One layer over the new positions, adding their keys and values to what
    the layer remembers. ``memory`` is [keys, values], each of shape (1, key
    heads, room, width), holding ``before`` tokens; keys are kept already
    turned to their positions."""
    import torch
    import torch.nn.functional as F

    length, heads, kv = h.shape[1], source.heads, source.kv_heads
    x = _norm(h, w["input_layernorm.weight"], source.eps)
    q = F.linear(x, w["self_attn.q_proj.weight"], w["self_attn.q_proj.bias"]).view(1, length, heads, -1).transpose(1, 2)
    k = F.linear(x, w["self_attn.k_proj.weight"], w["self_attn.k_proj.bias"]).view(1, length, kv, -1).transpose(1, 2)
    v = F.linear(x, w["self_attn.v_proj.weight"], w["self_attn.v_proj.bias"]).view(1, length, kv, -1).transpose(1, 2)
    q, k = _turned(q, turn), _turned(k, turn)

    now = before + length
    _room(memory, now, source, k.device, k.dtype)
    memory[0][:, :, before:now] = k
    memory[1][:, :, before:now] = v
    keys, values = memory[0][:, :, :now], memory[1][:, :, :now]

    each = heads // kv  # every key head serves this many query heads
    keys = keys[:, :, None].expand(1, kv, each, now, -1).reshape(1, heads, now, -1)
    values = values[:, :, None].expand(1, kv, each, now, -1).reshape(1, heads, now, -1)
    attended = F.scaled_dot_product_attention(q, keys, values, attn_mask=mask)
    h = h + F.linear(attended.transpose(1, 2).reshape(1, length, -1), w["self_attn.o_proj.weight"])

    x = _norm(h, w["post_attention_layernorm.weight"], source.eps)
    gated = F.silu(F.linear(x, w["mlp.gate_proj.weight"])) * F.linear(x, w["mlp.up_proj.weight"])
    return h + F.linear(gated, w["mlp.down_proj.weight"])


def _room(memory: list, now: int, source: _Model, device, dtype) -> None:
    """Make what a layer remembers (keys, values) hold ``now`` tokens: in steps, keeping what is there."""
    import torch

    for slot in (0, 1):
        held = memory[slot]
        if held is None or now > held.shape[2] or held.shape[2] % STEP:  # state brought from elsewhere comes without room to spare
            room = -(-max(now, 0 if held is None else held.shape[2]) // STEP) * STEP
            grown = torch.zeros(1, source.kv_heads, room, source.width // source.heads, device=device, dtype=dtype)
            if held is not None:
                grown[:, :, : held.shape[2]] = held
            memory[slot] = grown


def _one_position(source: _Model, layers: list, table, scores, state: list, room: int, turns: tuple, given, at, seen):
    """One position through a chunk's layers, with nothing whose size depends on how much has been read: what
    comes in (a token if the chunk has the ``table``, else a hidden state) and its position are tensors, its
    keys and values are written into each layer's room at that position, and attention looks at the first
    ``room`` positions with ``seen`` saying which of them count. The same computation as ``_layer`` over one
    position, except that attention adds up the unseen positions too, as nothing; what comes out differs from that
    path's in the last places of the number type, and can differ in those places with ``room`` as well (measured
    on a processor: 250 against 256), which is why ``room`` follows from how much is read and from nothing else. Gives the next token's scores in 32 bits, (1, vocabulary), if the chunk has the weights for
    them (``scores``: the last norm and the table they are taken against), else the hidden state."""
    import torch.nn.functional as F

    heads, kv = source.heads, source.kv_heads
    each = heads // kv  # every key head serves this many query heads
    turn = (turns[0].index_select(0, at), turns[1].index_select(0, at))
    h = given if table is None else table.index_select(0, given)[None]
    for w, (keys, values) in zip(layers, state):
        x = _norm(h, w["input_layernorm.weight"], source.eps)
        q = F.linear(x, w["self_attn.q_proj.weight"], w["self_attn.q_proj.bias"]).view(1, 1, heads, -1).transpose(1, 2)
        k = F.linear(x, w["self_attn.k_proj.weight"], w["self_attn.k_proj.bias"]).view(1, 1, kv, -1).transpose(1, 2)
        v = F.linear(x, w["self_attn.v_proj.weight"], w["self_attn.v_proj.bias"]).view(1, 1, kv, -1).transpose(1, 2)
        q, k = _turned(q, turn), _turned(k, turn)
        keys.index_copy_(2, at, k)
        values.index_copy_(2, at, v)
        attended = F.scaled_dot_product_attention(q.view(1, kv, each, 1, -1), keys[:, :, None, :room], values[:, :, None, :room], attn_mask=seen)
        h = h + F.linear(attended.reshape(1, heads, 1, -1).transpose(1, 2).reshape(1, 1, -1), w["self_attn.o_proj.weight"])
        x = _norm(h, w["post_attention_layernorm.weight"], source.eps)
        gated = F.silu(F.linear(x, w["mlp.gate_proj.weight"])) * F.linear(x, w["mlp.up_proj.weight"])
        h = h + F.linear(gated, w["mlp.down_proj.weight"])
    if scores is None:
        return h
    last_norm, out = scores
    return (_norm(h, last_norm, source.eps) @ out.T)[0, -1:].float()


def _draw(logits, sampling: Sampling, position: int) -> int:
    """Choose from scores by chance that depends only on the seed and the
    position in the text. Drawn on the processor from 32-bit scores, so the
    device that computed them does not matter."""
    import torch

    chance = torch.Generator().manual_seed((sampling.seed * 1_000_003 + position) % (2**63))
    return int(torch.multinomial(torch.softmax(logits / sampling.temperature, dim=-1), 1, generator=chance))
