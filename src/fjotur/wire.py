"""How the contract's data crosses a connection.

A message is a frame: a JSON description, then the raw bytes of every array
it mentions, back to back. Arrays are never turned into text.

Everything read from a connection is checked before memory is set aside for
it: frame sizes against a cap, array number types against a short list, and
each array's byte count against its shape.
"""

from __future__ import annotations

import json
import struct
from collections.abc import Callable
from math import prod

from .contract import (Allowed, Array, ChosenState, ChunkRef, JobState, LayerState, MatrixState, Output, Part, Sampling, Settlement, Slot,
                       TableState, Update)

_HEAD = struct.Struct(">IQ")  # length of the description, length of the raw bytes
MAX_DESCRIPTION = 4 * 2**20
# The versions of this protocol this program speaks, oldest to newest (as Kafka's ApiVersions and TLS 1.3's
# supported_versions do). Two sides that meet talk in the newest version both speak; with none in common, the one
# that is behind is told to update. Rules for changing it (docs/protocol.md): a receiver ignores fields it does not
# know; a new request, a new argument of one, or a field whose meaning changes makes a new version, and the request
# gets an entry in SINCE; a release goes on speaking the version before its newest (OLDEST at most one behind).
OLDEST = 1
NEWEST = 1
VERSION = NEWEST  # what a hello says it speaks at most (older code read only this)
# The version a request first came in. Requests not listed have been there since 1.
SINCE: dict[str, int] = {}


class NoCommonVersion(Exception):
    """Two sides speak no version of the protocol in common: which one is behind, and what to update, is said."""


def speaks(hello: dict) -> tuple[int, int]:
    """The versions a hello says its sender speaks, oldest to newest. One that says only ``wire`` speaks that one; one
    that says nothing is taken to speak the first (it came before versions were said)."""
    newest = hello.get("wire", 1)
    oldest = hello.get("wire_oldest", newest)
    if not all(isinstance(v, int) and not isinstance(v, bool) and v >= 1 for v in (oldest, newest)) or oldest > newest:
        raise WireError(f"says it speaks versions {oldest!r} to {newest!r} of the protocol, which is not a range")
    return oldest, newest


def agree(theirs: tuple[int, int], ours: tuple[int, int] = (OLDEST, NEWEST), who: str = "the other side",
          us: str = "this machine") -> int:
    """The newest version both speak; ``NoCommonVersion`` if none, saying by name which side has to update (the
    message may be read on either side, so neither is called "here")."""
    said = f"{who} speaks versions {theirs[0]}–{theirs[1]} of the protocol and {us} {ours[0]}–{ours[1]}"
    if theirs[1] < ours[0]:
        raise NoCommonVersion(f"{said}: update the app on {who}")
    if theirs[0] > ours[1]:
        raise NoCommonVersion(f"{said}: update the app on {us}")
    return min(theirs[1], ours[1])


def hello_versions() -> dict:
    """What a hello says of the versions its sender speaks."""
    return {"wire": NEWEST, "wire_oldest": OLDEST}
ITEM_BYTES = {"float16": 2, "bfloat16": 2, "float32": 4, "int16": 2, "int32": 4, "int64": 8, "uint32": 4, "uint8": 1, "bool": 1}


class WireError(Exception):
    """What arrived is not a well-formed message."""


def _pack(value, blobs: list[bytes]):
    """A JSON-ready version of ``value``; array bytes are appended to ``blobs``."""
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, (bytes, bytearray)):  # a file's bytes, carried as they are
        start = sum(map(len, blobs))
        blobs.append(bytes(value))
        return {"$": "bytes", "at": start, "n": len(value)}
    if isinstance(value, Array):
        start = sum(map(len, blobs))
        blobs.append(value.data)
        return {"$": "array", "shape": list(value.shape), "dtype": value.dtype, "at": start, "n": len(value.data)}
    if isinstance(value, Part):
        return {"$": "part", "v": [value.first_layer, value.last_layer, value.reads_tokens, value.gives_scores]}
    if isinstance(value, ChunkRef):
        return {
            "$": "ref",
            "weights": value.weights,
            "part": _pack(value.part, blobs),
            "v": [value.quantization, value.compute_dtype, value.version],
        }
    if isinstance(value, Sampling):
        # Beyond a temperature only where asked for: a device of an earlier release reads the two as before, and
        # refuses the rest as a malformed message rather than drawing without it.
        beyond = [value.top_k, value.top_p, value.presence, value.frequency, value.counted_from] if value.narrowed else []
        return {"$": "sampling", "v": [value.temperature, value.seed, *beyond]}
    if isinstance(value, Output):
        return {
            "$": "output",
            "hidden": _pack(value.hidden, blobs),
            "tokens": list(value.tokens),
            "scores": _pack(value.scores, blobs),
            "read": value.read,
            # Only where the pass chose among allowed tokens: for each of its last positions, what it would have chosen
            # without them and that token's score, and the chosen one's score; null where nothing was held back.
            **({"unmasked": [None if u is None else list(u) for u in value.unmasked]} if value.unmasked is not None else {}),
            # Only where the last chunk drafted: the guesses, how sure it is of each, and the position they follow.
            **({"drafts": [list(value.drafts), list(value.sure), value.drafted_after]} if value.drafted_after is not None else {}),
        }
    if isinstance(value, Allowed):
        return {"$": "allowed", "masks": [_pack(mask, blobs) for mask in value.masks], "at": list(value.at)}
    if isinstance(value, LayerState):
        return {"$": "layer", "k": _pack(value.keys, blobs), "v": _pack(value.values, blobs)}
    if isinstance(value, MatrixState):
        return {"$": "matrix", "v": [_pack(array, blobs) for array in (value.matrix, value.share, value.coarseness, value.last)],
                "layout": value.layout}
    if isinstance(value, JobState):
        return {
            "$": "state",
            "read": value.tokens_read,
            "layers": [[number, _pack(layer, blobs)] for number, layer in value.layers.items()],
            "v": [value.weights, value.quantization, value.compute_dtype, value.version],
            # Only where there is one: only a model with a table step has it, and only a program that loads one sends it.
            **({"tables": [[number, {"tail": _pack(t.tail, blobs), "last": _pack(t.last, blobs)}] for number, t in value.tables.items()]}
               if value.tables else {}),
            # Likewise only where a layer chooses the positions it looks at: what it chooses them by.
            **({"chosen": [[number, {"keys": _pack(c.keys, blobs), "filling": _pack(c.filling, blobs)}] for number, c in value.chosen.items()]}
               if value.chosen else {}),
            # And only where a penalty is counted: where the answer begins and what was read from there.
            **({"written": [value.written[0], list(value.written[1])]} if value.written is not None else {}),
        }
    if isinstance(value, Slot):
        return {
            "$": "slot",
            "v": [value.name, value.max_concurrency, value.memory_bytes, value.batch],
            "chunks": [_pack(ref, blobs) for ref in sorted(value.chunks, key=repr)],
            "writable": [_pack(ref, blobs) for ref in sorted(value.writable, key=repr)],
            # a hint an older device may ignore: it then keeps its own default, as before it was said
            **({"room": value.room} if value.room is not None else {}),
        }
    if isinstance(value, Update):
        return {
            "$": "update",
            "v": [value.weights, value.base, value.positions, value.loss, value.quantization, value.compute_dtype],
            "part": _pack(value.part, blobs),
            "arrays": [[name, _pack(array, blobs)] for name, array in sorted(value.arrays.items())],
        }
    if isinstance(value, Settlement):
        return {"$": "settled", "v": [
            value.chunk_id, value.job, value.kind, value.started, value.finished, value.outcome, value.tokens,
            value.read, value.first_token, value.seq,
        ]}
    if isinstance(value, dict):
        if all(isinstance(key, str) and key != "$" for key in value):
            return {key: _pack(item, blobs) for key, item in value.items()}
        return {"$": "map", "items": [[_pack(key, blobs), _pack(item, blobs)] for key, item in value.items()]}
    if isinstance(value, (list, tuple, set, frozenset)):
        return [_pack(item, blobs) for item in value]
    raise WireError(f"cannot send a {type(value).__name__}")


def _unpack(value, payload: bytes):
    if isinstance(value, list):
        return [_unpack(item, payload) for item in value]
    if not isinstance(value, dict):
        return value
    kind = value.get("$")
    if kind is None:
        return {key: _unpack(item, payload) for key, item in value.items()}
    if kind == "array":
        shape, dtype, start, count = tuple(value["shape"]), value["dtype"], value["at"], value["n"]
        if not isinstance(dtype, str) or dtype not in ITEM_BYTES:
            raise WireError(f"array number type not accepted: {dtype!r}")
        if any(type(number) is not int or number < 0 for number in (*shape, start, count)):
            raise WireError("array sizes must be whole numbers, zero or more")
        if count != prod(shape) * ITEM_BYTES[dtype]:
            raise WireError("array byte count does not match its shape")
        if start + count > len(payload):
            raise WireError("array lies outside the message")
        return Array(shape, dtype, bytes(payload[start : start + count]))
    if kind == "bytes":
        start, count = value["at"], value["n"]
        if any(type(number) is not int or number < 0 for number in (start, count)) or start + count > len(payload):
            raise WireError("bytes lie outside the message")
        return bytes(payload[start : start + count])
    if kind == "part":
        return Part(*value["v"])
    if kind == "ref":
        return ChunkRef(value["weights"], _unpack(value["part"], payload), *value["v"])
    if kind == "sampling":
        return Sampling(*value["v"])
    if kind == "output":
        unmasked = value.get("unmasked")
        if unmasked is not None and (not isinstance(unmasked, list) or not all(
                u is None or (isinstance(u, list) and len(u) == 3 and all(type(n) is int for n in u)) for u in unmasked)):
            raise WireError("unmasked is a list, each null or [the best token, its score, the chosen token's score]")
        drafted = value.get("drafts")
        if drafted is not None and not (
                isinstance(drafted, list) and len(drafted) == 3 and all(isinstance(d, list) and all(type(n) is int for n in d) for d in drafted[:2])
                and len(drafted[0]) == len(drafted[1]) and type(drafted[2]) is int and drafted[2] >= 0):
            raise WireError("drafts are [the guessed tokens, how sure of each, the position they follow]")
        return Output(
            _unpack(value["hidden"], payload), tuple(value["tokens"]), _unpack(value["scores"], payload), value["read"],
            None if unmasked is None else tuple(None if u is None else tuple(u) for u in unmasked),
            *((tuple(drafted[0]), tuple(drafted[1]), drafted[2]) if drafted is not None else ()),
        )
    if kind == "allowed":
        masks = [_unpack(mask, payload) for mask in value.get("masks", [])]
        at = value.get("at")
        if not all(isinstance(mask, Array) for mask in masks) or not isinstance(at, list) or not all(
                i is None or (type(i) is int and 0 <= i < len(masks)) for i in at):
            raise WireError("allowed is masks (arrays) and at: for each last position, which mask or null")
        return Allowed(tuple(masks), tuple(at))
    if kind == "layer":
        return LayerState(_unpack(value["k"], payload), _unpack(value["v"], payload))
    if kind == "matrix":
        arrays = [_unpack(array, payload) for array in value["v"]]
        if len(arrays) != 4 or not all(isinstance(array, Array) for array in arrays):
            raise WireError("a matrix layer's state is four arrays: matrix, share, coarseness, last")
        layout = value.get("layout", "")
        if not isinstance(layout, str):
            raise WireError("a matrix layer's layout is said in words")
        return MatrixState(*arrays, layout)
    if kind == "state":
        layers = {int(number): _unpack(layer, payload) for number, layer in value["layers"]}
        tables = {}
        for number, table in value.get("tables", []):
            tail, last = _unpack(table["tail"], payload), _unpack(table["last"], payload)
            if not isinstance(tail, Array) or not isinstance(last, Array):
                raise WireError("a table step's state is two arrays: tail and last")
            tables[int(number)] = TableState(tail, last)
        chosen = {}
        for number, kept in value.get("chosen", []):
            keys, filling = _unpack(kept["keys"], payload), _unpack(kept["filling"], payload)
            if not isinstance(keys, Array) or not isinstance(filling, Array):
                raise WireError("what a layer chooses its positions by is two arrays: keys and filling")
            chosen[int(number)] = ChosenState(keys, filling)
        written = value.get("written")
        if written is not None:
            if (not isinstance(written, list) or len(written) != 2 or type(written[0]) is not int or written[0] < 0
                    or not isinstance(written[1], list) or not all(type(t) is int and t >= 0 for t in written[1])):
                raise WireError("what a penalty counts is [where the answer begins, the tokens read from there]")
            written = (written[0], tuple(written[1]))
        if type(value["read"]) is not int or value["read"] < 0:
            raise WireError("how many tokens a job has read is a whole number, zero or more")
        return JobState(value["read"], layers, *value["v"], tables=tables, chosen=chosen, written=written)
    if kind == "slot":
        name, seats, memory, batch = value["v"]
        if type(batch) is not bool:
            raise WireError("a slot's batch setting must be true or false")
        writable = frozenset(_unpack(ref, payload) for ref in value.get("writable", []))
        room = value.get("room")
        if room is not None and (type(room) is not int or room < 1):
            raise WireError("a slot's room is a whole number of positions, more than 0")
        return Slot(name, seats, memory, frozenset(_unpack(ref, payload) for ref in value["chunks"]), batch, writable, room)
    if kind == "update":
        weights, base, positions, loss, quantization, compute_dtype = value["v"]
        arrays = {str(name): _unpack(array, payload) for name, array in value["arrays"]}
        if not all(isinstance(array, Array) for array in arrays.values()):
            raise WireError("an update holds arrays")
        return Update(weights, _unpack(value["part"], payload), base, arrays, int(positions), float(loss),
                      quantization, compute_dtype)
    if kind == "settled":
        return Settlement(*value["v"])
    if kind == "map":
        return {_unpack(key, payload): _unpack(item, payload) for key, item in value["items"]}
    raise WireError(f"unknown kind of value: {kind!r}")


def _not_a_number(name: str):
    raise ValueError(f"{name} is not a number this format carries")


def encode(message) -> bytes:
    """One frame holding ``message``."""
    blobs: list[bytes] = []
    try:
        description = json.dumps(_pack(message, blobs), separators=(",", ":"), allow_nan=False).encode()
    except ValueError as error:  # not a number, or without end: JSON has no way to write those
        raise WireError(f"cannot send this: {error}") from None
    payload = b"".join(blobs)
    return _HEAD.pack(len(description), len(payload)) + description + payload


def read_frame(read_exactly: Callable[[int], bytes], max_payload: int, max_description: int = MAX_DESCRIPTION):
    """Read one frame through ``read_exactly(n)``, which returns exactly n
    bytes or raises. Sizes are checked before anything is read into memory."""
    described, carried = _HEAD.unpack(read_exactly(_HEAD.size))
    if described > max_description:
        raise WireError(f"message description of {described} bytes is over the limit")
    if carried > max_payload:
        raise WireError(f"message of {carried} bytes is over the limit of {max_payload}")
    described_bytes = read_exactly(described)
    payload = read_exactly(carried) if carried else b""
    try:
        return _unpack(json.loads(described_bytes, parse_constant=_not_a_number), payload)
    except (KeyError, TypeError, ValueError, IndexError, RecursionError, ArithmeticError) as error:
        # A description that parses but is not shaped like our values (a field
        # missing, the wrong count of fields, nesting too deep, a number past
        # every number where a whole one is read) is malformed too.
        raise WireError(f"message description is not valid: {error!r}") from None


def decode(frame: bytes, max_payload: int = 2**40):
    """The message in one frame held in memory."""
    position = 0

    def take(n: int) -> bytes:
        nonlocal position
        if position + n > len(frame):
            raise WireError("message is cut short")
        position += n
        return frame[position - n : position]

    return read_frame(take, max_payload)
