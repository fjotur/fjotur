"""The models this version of the app knows, each pinned: the original's repository at one commit with every file's
size and sha256, and the whole-number model's file. Nothing here resolves "the latest": the catalog is the version.

What each role on a machine needs of a model (``needs``) and where it is kept on this machine (``Shelf``) are said here
too, so the host, the front and the units agree on paths without each making them up.
"""

from __future__ import annotations

import hashlib
import json
import pathlib
from dataclasses import dataclass, field
from importlib import resources
from typing import Callable, Mapping, Sequence

from .fetch import Pinned, Source

FRONT, WHOLE, WEIGHTS = "front", "whole", "weights"  # the roles: the front reads text in and out; a whole-number unit; an mlx or torch unit
# What a whole-number unit may have beside the model: the model's own layer for guessing at the tokens to come. A unit
# serves the model as well without it, only with fewer drafts.
GUESSING = "guessing"
ROLES = (FRONT, WHOLE, WEIGHTS, GUESSING)
DOCS = (".gitattributes", "LICENSE", "README.md")
CODING = ("no", "recommended")  # what an entry may say of writing code with the model (``Model.coding``)


@dataclass(frozen=True)
class Origin:
    """Where pinned files come from: a repository at one commit."""

    repo: str
    revision: str


@dataclass(frozen=True)
class ReadWith:
    """Which weights read the texts as the original when a file was set against it: the model's own files, or those
    a GGUF file made of it keeps (then what the file was found near is that GGUF, under the original's steps). And
    the files, by name and size, not where they lay."""

    weights: str  # as the measuring program says it: "the original's own files", "a GGUF file's"
    files: tuple[tuple[str, int], ...]

    def as_entry(self) -> dict:
        return {"weights": self.weights, "files": dict(self.files)}

    @classmethod
    def of_entry(cls, entry: dict) -> "ReadWith":
        return cls(str(entry["weights"]), tuple(sorted((str(name), int(size)) for name, size in entry["files"].items())))


@dataclass(frozen=True)
class Measured:
    """How near a whole-number file was found to the model it was made of: both read the same texts, in the model's
    own chat format, and were set side by side at every position (``reference/integer_quality_positions.py``). It is
    of one file, by its sha256: another file of the same model, or the same file made again otherwise, has none
    until it is measured itself. ``answers``: the positions where the model would be writing its last answer."""

    sha256: str  # of the whole-number file that was read
    texts: int
    texts_sha256: str  # of the texts as tokens: which texts, worded how
    positions: int
    same: int  # positions at which both gave the same best next token
    apart: float  # how far the two distributions were apart, in nats, on average (the original's against the file's)
    answer_positions: int
    answer_same: int
    original: ReadWith | None = None  # which weights read the texts as the original; None: the report does not say

    def as_entry(self) -> dict:
        return {"texts": self.texts, "texts_sha256": self.texts_sha256, "positions": self.positions, "same": self.same, "apart": self.apart,
                "answer_positions": self.answer_positions, "answer_same": self.answer_same,
                **({"original": self.original.as_entry()} if self.original is not None else {})}

    @classmethod
    def of_entry(cls, sha256: str, entry: dict) -> "Measured":
        return cls(sha256, int(entry["texts"]), entry["texts_sha256"], int(entry["positions"]), int(entry["same"]), float(entry["apart"]),
                   int(entry["answer_positions"]), int(entry["answer_same"]),
                   ReadWith.of_entry(entry["original"]) if entry.get("original") else None)


@dataclass(frozen=True)
class Model:
    name: str
    layers: int
    original: Origin
    files: tuple[Pinned, ...]  # the original's files, but its documents
    whole: Pinned | None = None  # the whole-number model's file
    whole_from: Origin | None = None  # where that file can be downloaded; None: only had from a machine that has it
    measured: Measured | None = None  # how near that file was found to the original; None: it has not been measured
    # How its conversations are written as tokens where its text files' own template does not say (the front's
    # ``--chat-format``: "qwen4"); None: by that template. Its text files may then be another model's of the same
    # vocabulary (``original``: Qwen4's are Qwen3.6's, with no weights among them).
    chat_format: str | None = None
    guessing: Pinned | None = None  # the model's layer for guessing, in whole numbers, kept beside its whole-number file
    guessing_from: Origin | None = None
    # Positions one request may fill (the prompt, any thinking and the answer) in a pool made to serve it (``fjotur pool
    # create``) or changed to it (``Actions._set_models``); None: the front's default, 2,048, which a few turns fill and a
    # coding tool cannot start with. Never more than the whole-number file has positions for: it would not be laid out.
    context: int | None = None
    # What was found of writing code with it from a coding tool: "no" (it connects, and could not write code) or
    # "recommended" (the one to take for it; at most one in a catalog). None: not tried, or not enough to say.
    coding: str | None = None
    # How much of the whole-number file is held in memory, in bytes, where part of it is read from the disk as it is asked
    # for (a table by tokens, ``engines.whole.table``): no unit holds that part, so none need lend for it. None: all of it.
    in_memory: int | None = None
    # The model to use in its place, where this one is retired: a pool that serves it goes on as before (its files are
    # downloaded to a machine that joins, too), and no one chooses it anew. None: offered as any other.
    instead: str | None = None
    fingerprint: str = field(default="", compare=False)

    def is_weights(self, file: Pinned) -> bool:
        return file.path.endswith(".safetensors") or file.path.endswith(".safetensors.index.json")

    def held(self, file: Pinned) -> int:
        """How many bytes of memory ``file`` takes where it is run."""
        return self.in_memory if self.in_memory is not None and file == self.whole else file.size

    def weights_digest(self) -> str | None:
        """Which weights this version runs for the model, as one string: ``whole:`` and the sha256 of its whole-number
        file where it has one, else ``files:`` and a sha256 over the original's weight files (their paths and sha256s,
        in order of path). The two are told apart by their prefix. None where it pins no weights at all."""
        if self.whole is not None:
            return "whole:" + self.whole.sha256
        weights = sorted((f.path, f.sha256) for f in self.files if self.is_weights(f))
        if not weights:
            return None
        return "files:" + hashlib.sha256(json.dumps(weights, separators=(",", ":")).encode()).hexdigest()


def _fingerprint(entry: dict) -> str:
    """What the entry pins, as a short hash. Where the whole-number file can be downloaded from is left out: the file is
    the same file wherever it comes from (its path, size and sha256 say which), so giving it a source does not make
    machines on an app without that source disagree with the pool. The layer for guessing is left out whole: what it
    guesses is checked by the model before anything is kept, so the text is the same with it, with another, or
    without, and an app that pins one agrees with an app that does not. How long a request may be in a new pool
    (``context``) is left out as well: it is what the pool is set to, not what the model is. So is what is said of
    writing code with it (``coding``), and of its speed (``slow_without_card``): advice, which a later version may give
    otherwise. So is that it is ``retired``: a pool
    with machines on versions before and after goes on serving it. So is what was measured
    of the whole-number file (``measured``), and how much of it is held in memory (``in_memory``): they are said of the
    file, and the file is the same file before and after."""
    import hashlib

    entry = {k: v for k, v in entry.items() if k not in ("guessing", "context", "coding", "slow_without_card", "retired")}
    whole = entry.get("whole")
    if whole:
        entry = {**entry, "whole": {k: v for k, v in whole.items() if k not in ("repo", "revision", "measured", "in_memory")}}
    return hashlib.sha256(json.dumps(entry, sort_keys=True).encode()).hexdigest()[:16]


def _in_memory(name: str, whole: dict) -> int | None:
    if whole.get("in_memory") is None:
        return None
    if not 0 < int(whole["in_memory"]) <= int(whole["size"]):
        raise ValueError(f"{name}: {whole['in_memory']} bytes held in memory of a file of {whole['size']}")
    return int(whole["in_memory"])


def _coding(name: str, entry: dict) -> str | None:
    said = entry.get("coding")
    if said is not None and said not in CODING:
        raise ValueError(f"{name}: coding is one of {', '.join(CODING)}, or not said; not {said!r}")
    return said


def parse(text: str) -> dict[str, Model]:
    models = {}
    for name, entry in json.loads(text)["models"].items():
        original = entry["original"]
        whole, guessing = entry.get("whole"), entry.get("guessing")
        if guessing and not whole:
            raise ValueError(f"{name}: a layer for guessing is kept beside a whole-number file, and none is pinned")
        models[name] = Model(
            name=name,
            layers=int(entry["layers"]),
            original=Origin(original["repo"], original["revision"]),
            files=tuple(Pinned(path, int(f["size"]), f["sha256"]) for path, f in sorted(original["files"].items())),
            whole=Pinned(whole["path"], int(whole["size"]), whole["sha256"]) if whole else None,
            whole_from=Origin(whole["repo"], whole["revision"]) if whole and whole.get("repo") else None,
            measured=Measured.of_entry(whole["sha256"], whole["measured"]) if whole and whole.get("measured") else None,
            chat_format=entry.get("chat_format"),
            guessing=Pinned(guessing["path"], int(guessing["size"]), guessing["sha256"]) if guessing else None,
            guessing_from=Origin(guessing["repo"], guessing["revision"]) if guessing and guessing.get("repo") else None,
            in_memory=_in_memory(name, whole) if whole else None,
            context=int(entry["context"]) if entry.get("context") is not None else None,
            coding=_coding(name, entry),
            instead=entry["retired"]["instead"] if entry.get("retired") is not None else None,
            fingerprint=_fingerprint(entry),
        )
    for name, model in models.items():
        if model.instead is not None and (model.instead not in models or models[model.instead].instead is not None):
            raise ValueError(f"{name}: retired for {model.instead}, which is not a model offered in this catalog")
    recommended = [name for name, model in models.items() if model.coding == "recommended"]
    if len(recommended) > 1:
        raise ValueError(f"one model at most is recommended for writing code, not {', '.join(recommended)}")
    return models


def offered(models: Mapping[str, Model]) -> list[str]:
    """The names a new choice may be of: all but the retired."""
    return sorted(name for name, model in models.items() if model.instead is None)


def retired_words(name: str, instead: str) -> str:
    return f"{name} is no longer offered to a pool that does not serve it already: use {instead}"


def shipped() -> dict[str, Model]:
    """The catalog that comes with this version of the app."""
    return parse(resources.files(__package__).joinpath("catalog.json").read_text(encoding="utf-8"))


class Shelf:
    """Where this machine keeps models: the original's files under ``original/<repo with / as -->/<revision>/``, the
    whole-number models together in ``whole/`` (named as the whole-number engine looks for them), or in the folder
    ``whole`` names (a machine that kept them elsewhere before the app kept them)."""

    def __init__(self, root: pathlib.Path, whole: pathlib.Path | None = None):
        self.root, self._whole = root, whole

    def original(self, model: Model) -> pathlib.Path:
        return self.root / "original" / model.original.repo.replace("/", "--") / model.original.revision

    def whole_folder(self) -> pathlib.Path:
        return self._whole or self.root / "whole"

    def whole(self, model: Model) -> pathlib.Path:
        return self.whole_folder() / (model.name.replace("/", "--") + ".npz")

    def guessing(self, model: Model) -> pathlib.Path:
        """Beside the whole-number file, where the whole-number engine looks for it."""
        return self.whole(model).with_suffix(".guessing.npz")


@dataclass(frozen=True)
class Wanted:
    file: Pinned
    into: pathlib.Path
    sources: tuple[Source, ...]


def needs(model: Model, role: str, shelf: Shelf, sources_of: Callable[[Origin], Sequence[Source]]) -> list[Wanted]:
    """The files ``role`` needs of ``model`` on this machine, where each goes, and where each can come from."""
    if role == WHOLE:
        if model.whole is None:
            raise ValueError(f"{model.name} has no whole-number model in this catalog")
        return [Wanted(model.whole, shelf.whole(model), tuple(sources_of(model.whole_from)) if model.whole_from else ())]
    if role == GUESSING:
        if model.guessing is None:
            raise ValueError(f"{model.name} has no layer for guessing in this catalog")
        return [Wanted(model.guessing, shelf.guessing(model), tuple(sources_of(model.guessing_from)) if model.guessing_from else ())]
    if role not in (FRONT, WEIGHTS):
        raise ValueError(f"no role {role!r}: one of {', '.join(ROLES)}")
    if role == WEIGHTS and not any(model.is_weights(f) for f in model.files):
        raise ValueError(f"{model.name} has no weights in this catalog but its whole-number model's: run it whole")
    folder, sources = shelf.original(model), tuple(sources_of(model.original))
    return [Wanted(f, folder / f.path, sources) for f in model.files if role == WEIGHTS or not model.is_weights(f)]
