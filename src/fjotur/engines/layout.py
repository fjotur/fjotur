"""How a chunk maps onto the pieces of a model, for engines that hold a model
as token table, a list of layers, a final norm and an output layer.

A piece is a layer number, or "table" (the token table) or "scores" (the
final norm and the output layer). Nothing here knows an engine.
"""

from __future__ import annotations

from ..contract import ChunkRef
from ..engine import EngineError


def same_weights(ref: ChunkRef) -> tuple:
    """What two chunks agree on when they are cut from the same model."""
    return (ref.weights, ref.quantization, ref.compute_dtype, ref.version)


def pieces(ref: ChunkRef, total_layers: int, tied: bool) -> list:
    """The pieces a chunk needs in memory. ``tied`` says the output layer is
    the token table used the other way round, so giving scores needs the
    table too."""
    part = ref.part
    last = total_layers if part.last_layer is None else part.last_layer
    if not 0 <= part.first_layer <= last <= total_layers:
        raise EngineError(f"{ref.weights} has {total_layers} layers; cannot hold {part.first_layer} to {last}")
    if part.reads_tokens and part.first_layer != 0:
        raise EngineError("a chunk that reads tokens must start at the first layer")
    if part.gives_scores and last != total_layers:
        raise EngineError("a chunk that gives scores must end at the last layer")
    needed: list = list(range(part.first_layer, last))
    if part.reads_tokens or (part.gives_scores and tied):
        needed.append("table")
    if part.gives_scores:
        needed.append("scores")
    return needed
