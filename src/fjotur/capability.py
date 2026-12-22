"""The capability description: what has been measured (or given) about devices,
models and the links between them, kept in one place and in one file format.

Plain data. Measurement writes it, and whoever assembles a placement reads it
and hands placement and dispatch the facts they take as arguments; neither of
those knows this module. Nothing here measures, opens a file or reads a clock.

Every entry says where it came from: when it was taken, whether the machine
was steady at the time, and whether it was measured at all or just given by
hand. An entry given by hand, or taken on a disturbed machine, is still
usable; it is for the reader to say so when it relies on one.

What is in it is what has both a writer and a reader today: layer timings and
model sizes (both per device: a device holds a model in its own number type),
each device's numerics on a model (its engine and precision, and how the
tolerance test went if it took it), concurrency curves, links, and the costs
of guessing ahead. How
much memory a device has free is not in it: that is live, and is asked of the
device when a placement is made.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field

from .contract import ChunkRef, Part
from .dispatch import GuessCosts
from .place import Concurrency, DeviceFacts, Link, ModelFacts
from .tolerance import Measured, Profile

VERSION = 6  # 6: what a job holds of each layer where a device tells it; 5: each layer's size; 4: each device's build
READS = (3, 4, 5, 6)  # (nothing of a 3 is kept for a process that comes; a 4's models are counted at their layers' average)


class UnknownFormat(Exception):
    """The text is not a capability description this code can read."""


@dataclass(frozen=True)
class Source:
    """Where an entry came from.

    steady: what the machine-state check said; ``None`` if none was run.
    given: set by hand rather than measured.
    """

    when: str
    steady: bool | None = None
    given: bool = False

    def caveat(self) -> str:
        """What a reader should say about relying on this entry; empty if nothing."""
        if self.given:
            return "given by hand, not measured"
        if self.steady is False:
            return "measured on a disturbed machine"
        if self.steady is None:
            return "measured without checking the machine"
        return ""


@dataclass(frozen=True)
class Timing:
    """One device on one model: what a token costs in a layer, per pass, and to score; and how many times slower a
    pass is after the device has been idle so long (``measure.LayerTiming.after_wait``)."""

    ms_per_layer: float
    ms_per_pass: float = 0.0
    ms_to_score: float = 0.0
    after_wait: tuple = ()
    read_ms_per_position: float | None = None  # ``measure.LayerTiming.read_ms_per_position``: None where not measured
    read_ms_per_pass: float = 0.0
    read_not_timed: str | None = None  # ``measure.LayerTiming.read_not_timed``: why, where reading was not measured


def model_key(ref: ChunkRef | ModelFacts) -> tuple[str, str, str, str]:
    """What makes two sets of weights the same model for timing purposes."""
    return (ref.weights, ref.quantization, ref.compute_dtype, ref.version)


@dataclass
class Capabilities:
    timings: dict = field(default_factory=dict)  # (device, model key) -> (Timing, Source)
    models: dict = field(default_factory=dict)  # (device, model key) -> (ModelFacts, Source): its sizes as held there
    curves: dict = field(default_factory=dict)  # (device, chunk, batch) -> (Concurrency, Source)
    links: dict = field(default_factory=dict)  # frozenset of two device names -> (Link, Source)
    guesses: dict = field(default_factory=dict)  # (device, main model key, guesser model key) -> (GuessCosts, Source)
    profiles: dict = field(default_factory=dict)  # (device, model key) -> (Profile, Source): its numerics there
    builds: dict = field(default_factory=dict)  # device -> the fingerprint of the process all the above was measured on

    # -- writing

    def put_timing(self, device: str, model: ModelFacts, timing: Timing, source: Source) -> None:
        self.timings[(device, model_key(model))] = (timing, source)
        self.models[(device, model_key(model))] = (model, source)

    def put_profile(self, device: str, model: ChunkRef | ModelFacts, profile: Profile, source: Source) -> None:
        self.profiles[(device, model_key(model))] = (profile, source)

    def put_curve(self, curve: Concurrency, source: Source) -> None:
        if not curve.device or curve.chunk is None:
            raise ValueError("a curve is kept under the device and chunk it was measured on; this one names neither")
        self.curves[(curve.device, curve.chunk, curve.batch)] = (curve, source)

    def put_link(self, a: str, b: str, link: Link, source: Source) -> None:
        self.links[frozenset((a, b))] = (link, source)

    def put_guess(self, device: str, main: ChunkRef, guesser: ChunkRef, costs: GuessCosts, source: Source) -> None:
        self.guesses[(device, model_key(main), model_key(guesser))] = (costs, source)

    def forget(self, device: str) -> None:
        """Drop everything recorded about a device: what was measured belongs
        to the machine that was measured, not to its name."""
        for kept in (self.timings, self.models, self.curves, self.guesses, self.profiles):
            for key in [key for key in kept if key[0] == device]:
                del kept[key]
        for pair in [pair for pair in self.links if device in pair]:
            del self.links[pair]
        self.builds.pop(device, None)

    # -- reading

    def devices_timed_on(self, model: ChunkRef) -> list[str]:
        return [device for device, key in self.timings if key == model_key(model)]

    def device_facts(self, device: str, model: ChunkRef, free_bytes: int, holds_bytes: int | None = None) -> DeviceFacts:
        timing, _ = self.timings[(device, model_key(model))]
        held, _ = self.models[(device, model_key(model))]
        return DeviceFacts(device, free_bytes, timing.ms_per_layer, timing.ms_per_pass, timing.ms_to_score, held, holds_bytes,
                           after_wait=timing.after_wait, read_ms_per_position=timing.read_ms_per_position,
                           read_ms_per_pass=timing.read_ms_per_pass)


# -- the file format


def _ref(ref: ChunkRef) -> list:
    part = ref.part
    return [ref.weights, [part.first_layer, part.last_layer, part.reads_tokens, part.gives_scores],
            ref.quantization, ref.compute_dtype, ref.version]


def _unref(value: list) -> ChunkRef:
    weights, part, quantization, dtype, version = value
    return ChunkRef(weights, Part(*part), quantization, dtype, version)


def _source(source: Source) -> dict:
    return {"when": source.when, "steady": source.steady, "given": source.given}


def dumps(cap: Capabilities) -> str:
    """The description as text. Entries are written in a fixed order, so the
    same description always gives the same text."""
    model_fields = ("weights", "layers", "layer_bytes", "table_bytes", "head_bytes", "tied", "state_bytes",
                    "hidden_bytes", "quantization", "compute_dtype", "version", "job_bytes", "takes_back")
    out = {
        "format": VERSION,
        "models": [
            {"device": device, **{name: getattr(model, name) for name in model_fields},
             **({"positions": model.positions} if model.positions is not None else {}),  # (said only where something fixes it)
             **({"given_back": model.given_back} if model.given_back is not None else {}),  # (likewise: where it is not any number)
             **({"goes_back": model.goes_back} if model.goes_back else {}),  # (where a job at rest goes back some, not any and not none)
             **({"pieces": True} if model.pieces else {}),
             **({"table_before": model.table_before} if model.table_before is not None else {}),
             **({"computes_table": True} if model.computes_table else {}),
             **({"scored": model.scored} if model.scored is not None else {}),
             **({"layer_sizes": list(model.layer_sizes)} if model.layer_sizes else {}),
             **({"holds_by_layer": {str(length): list(each) for length, each in model.holds_by_layer}}
                if model.holds_by_layer else {}),
             **({"drafts": True, "draft_state_bytes": model.draft_state_bytes, "draft_job_bytes": model.draft_job_bytes}
                if model.drafts else {}),
             "source": _source(source)}
            for (device, _), (model, source) in sorted(cap.models.items())
        ],
        "timings": [
            {"device": device, "model": list(key), "ms_per_layer": t.ms_per_layer, "ms_per_pass": t.ms_per_pass,
             "ms_to_score": t.ms_to_score, **({"after_wait": [list(point) for point in t.after_wait]} if t.after_wait else {}),
             **({"read_ms_per_position": t.read_ms_per_position, "read_ms_per_pass": t.read_ms_per_pass}
                if t.read_ms_per_position is not None else {}),
             **({"read_not_timed": t.read_not_timed} if t.read_not_timed else {}),
             "source": _source(source)}
            for (device, key), (t, source) in sorted(cap.timings.items())
        ],
        "curves": [
            {"device": device, "chunk": _ref(chunk), "batch": batch,
             "ms_per_token": {str(n): ms for n, ms in sorted(curve.ms_per_token.items())}, "source": _source(source),
             **({} if curve.cut_at_ms is None else {"cut_at_ms": curve.cut_at_ms})}
            for (device, chunk, batch), (curve, source) in sorted(cap.curves.items(), key=lambda item: repr(item[0]))
        ],
        "links": [
            {"between": sorted(pair), "gbps": link.gbps, "round_trip_ms": link.round_trip_ms, "source": _source(source)}
            for pair, (link, source) in sorted(cap.links.items(), key=lambda item: sorted(item[0]))
        ],
        "guesses": [
            {"device": device, "main": list(main), "guesser": list(guesser), "write_ms": costs.write_ms,
             "pass_ms": {str(k): ms for k, ms in sorted(costs.pass_ms.items())}, "guess_ms": costs.guess_ms,
             "accept": costs.accept, "trip_ms": costs.trip_ms, "source": _source(source)}
            for (device, main, guesser), (costs, source) in sorted(cap.guesses.items())
        ],
        "profiles": [
            {"device": device, "model": list(key), "engine": p.engine, "precision": p.precision, "suite": p.suite,
             "reference": p.reference, "measured": p.measured and asdict(p.measured),
             "yardstick": p.yardstick and asdict(p.yardstick), "source": _source(source)}
            for (device, key), (p, source) in sorted(cap.profiles.items())
        ],
        "builds": dict(sorted(cap.builds.items())),
    }
    return json.dumps(out, indent=1, ensure_ascii=False) + "\n"


def loads(text: str) -> Capabilities:
    """Read a description back. Text of a format this code does not know is
    refused, not guessed at."""
    try:
        data = json.loads(text)
        if not isinstance(data, dict) or data.get("format") not in READS:
            found = data.get("format") if isinstance(data, dict) else None
            raise UnknownFormat(f"capability description of format {found!r}; this code reads formats {', '.join(map(str, READS))}")
        cap = Capabilities()
        for entry in data["models"]:
            source, device = Source(**entry.pop("source")), entry.pop("device")
            holds = tuple(sorted((int(length), tuple(each)) for length, each in entry.get("holds_by_layer", {}).items()))
            model = ModelFacts(**{**entry, "layer_sizes": tuple(entry.get("layer_sizes", ())), "holds_by_layer": holds})
            cap.models[(device, model_key(model))] = (model, source)
        for entry in data["timings"]:
            timing = Timing(entry["ms_per_layer"], entry["ms_per_pass"], entry["ms_to_score"],
                            tuple((float(gap), float(times)) for gap, times in entry.get("after_wait", ())),
                            entry.get("read_ms_per_position"), entry.get("read_ms_per_pass", 0.0), entry.get("read_not_timed"))
            cap.timings[(entry["device"], tuple(entry["model"]))] = (timing, Source(**entry["source"]))
        for entry in data["curves"]:
            chunk = _unref(entry["chunk"])
            curve = Concurrency(entry["batch"], {int(n): ms for n, ms in entry["ms_per_token"].items()},
                                entry["device"], chunk, entry.get("cut_at_ms"))
            cap.curves[(entry["device"], chunk, entry["batch"])] = (curve, Source(**entry["source"]))
        for entry in data["links"]:
            a, b = entry["between"]
            cap.links[frozenset((a, b))] = (Link(entry["gbps"], entry["round_trip_ms"]), Source(**entry["source"]))
        for entry in data["guesses"]:
            costs = GuessCosts(entry["write_ms"], {int(k): ms for k, ms in entry["pass_ms"].items()},
                               entry["guess_ms"], entry["accept"], entry["trip_ms"])
            key = (entry["device"], tuple(entry["main"]), tuple(entry["guesser"]))
            cap.guesses[key] = (costs, Source(**entry["source"]))
        for entry in data["profiles"]:
            measured, yardstick = (entry[name] and Measured(**entry[name]) for name in ("measured", "yardstick"))
            profile = Profile(entry["engine"], entry["precision"], entry["suite"], entry["reference"], measured, yardstick)
            cap.profiles[(entry["device"], tuple(entry["model"]))] = (profile, Source(**entry["source"]))
        cap.builds = {str(device): str(built) for device, built in (data.get("builds") or {}).items()}
        return cap
    except UnknownFormat:
        raise
    except (KeyError, TypeError, ValueError) as error:
        raise UnknownFormat(f"not a capability description: {error!r}") from None
