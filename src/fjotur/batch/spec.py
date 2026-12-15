"""What a piece of work is, as a value that can be compared: a spec, put in one canonical form and hashed (docs/
web-api.md, Batches). Two plans with the same spec do the same thing; an approval names the spec's hash in full.

The canonical form: JSON with keys sorted, no spaces, text as it is (UTF-8, not escaped), numbers as Python writes
integers and as ``repr`` writes floats (no NaN or infinity), inside an envelope that says what it is and which version
of this form it is in. The hash is SHA-256 over the envelope's bytes, kept whole; a screen shows its first 8 digits.
"""

from __future__ import annotations

import hashlib
import json
import math

SCHEMA_VERSION = 1
DOMAIN = "fjotur/spec"


class BadSpec(ValueError):
    """The spec cannot be put in canonical form (a value JSON does not hold, or a number that is not finite)."""


def _check(value) -> None:
    if isinstance(value, float) and not math.isfinite(value):
        raise BadSpec("a spec's numbers are finite")
    if isinstance(value, dict):
        for key, inner in value.items():
            if not isinstance(key, str):
                raise BadSpec("a spec's keys are text")
            _check(inner)
    elif isinstance(value, list):
        for inner in value:
            _check(inner)
    elif not (value is None or isinstance(value, (str, int, float, bool))):
        raise BadSpec(f"a spec holds JSON values only, not {type(value).__name__}")


def canonical(spec: dict) -> bytes:
    """The spec's canonical bytes, in its envelope."""
    _check(spec)
    envelope = {"domain": DOMAIN, "schema_version": SCHEMA_VERSION, "spec": spec}
    return json.dumps(envelope, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode()


def spec_hash(spec: dict) -> str:
    """The spec's hash: the full SHA-256 of its canonical bytes, in hex."""
    return hashlib.sha256(canonical(spec)).hexdigest()


def short(digest: str) -> str:
    """What a screen shows of a hash."""
    return digest[:8]
