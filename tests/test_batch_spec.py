"""What a piece of work is, as a value that can be compared."""

import pytest

from fjotur.batch.spec import BadSpec, canonical, short, spec_hash


def test_the_same_work_in_any_key_order_has_the_same_hash_and_any_change_another():
    one = {"kind": "ask", "method": {"model": "m", "instruction": "抽出"}, "items": [{"id": 0}]}
    two = {"items": [{"id": 0}], "method": {"instruction": "抽出", "model": "m"}, "kind": "ask"}
    assert canonical(one) == canonical(two) and spec_hash(one) == spec_hash(two) and len(spec_hash(one)) == 64
    assert spec_hash({**one, "kind": "command"}) != spec_hash(one)
    assert "抽出".encode() in canonical(one) and short(spec_hash(one)) == spec_hash(one)[:8]
    assert b'"domain":"fjotur/spec"' in canonical(one) and b'"schema_version":1' in canonical(one)


@pytest.mark.parametrize("bad", [{"x": float("nan")}, {"x": float("inf")}, {"x": {1, 2}}, {1: "key"}])
def test_what_json_does_not_hold_exactly_is_refused(bad):
    with pytest.raises(BadSpec):
        canonical(bad)
