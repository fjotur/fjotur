import json

import pytest

from fjotur.tool_calls import FunctionTags, ToolCallTags, arguments_as_objects

TOOLS = [{"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object", "properties": {
    "city": {"type": "string"}, "days": {"type": "integer"}, "units": {"type": "object"}, "code": {"type": "string"}}}}}]


def test_function_tags_are_read_back_by_the_types_the_schema_gives():
    text = ("<tool_call>\n<function=get_weather>\n<parameter=city>\nNew York\n</parameter>\n<parameter=days>\n3\n</parameter>\n"
            "<parameter=units>\n{\"t\": \"C\"}\n</parameter>\n<parameter=code>\n123\n</parameter>\n</function>\n</tool_call>")
    [call] = FunctionTags().read(text, TOOLS)
    assert call["function"]["name"] == "get_weather"
    assert json.loads(call["function"]["arguments"]) == {"city": "New York", "days": 3, "units": {"t": "C"}, "code": "123"}


def test_a_value_spanning_lines_and_several_calls_and_what_is_not_a_call():
    text = ("<tool_call>\n<function=note>\n<parameter=text>\nfirst line\nsecond line\n</parameter>\n</function>\n</tool_call>\n"
            "<tool_call>\n<function=ping>\n</function>\n</tool_call>")
    first, second = FunctionTags().read(text)
    assert json.loads(first["function"]["arguments"]) == {"text": "first line\nsecond line"}
    assert second["function"] == {"name": "ping", "arguments": "{}"}
    assert FunctionTags().read("<tool_call>\n<function=x>\n</function>\n</tool_call> and then some words") is None
    assert FunctionTags().read('<tool_call>\n{"name": "x", "arguments": {}}\n</tool_call>') is None  # the other way: not this one's


def test_which_way_a_model_calls_is_found_from_its_template_not_its_name():
    marks = {"<tool_call>": [1], "</tool_call>": [2]}
    encode = lambda text: marks.get(text, [9, 9])  # noqa: E731
    decode = lambda tokens: {1: "<tool_call>", 2: "</tool_call>"}.get(tokens[0], "?")  # noqa: E731
    assert FunctionTags.found(encode, decode, template="... <function=example> ...") is not None
    assert FunctionTags.found(encode, decode, template='... {"name": <function-name>} ...') is None
    assert ToolCallTags.found(encode, decode) is not None


def read_of(schema, value):
    tools = [{"type": "function", "function": {"name": "f", "parameters": {"type": "object", "properties": {"a": schema}}}}]
    [call] = FunctionTags().read(f"<tool_call>\n<function=f>\n<parameter=a>\n{value}\n</parameter>\n</function>\n</tool_call>", tools)
    return json.loads(call["function"]["arguments"])["a"]


@pytest.mark.parametrize("schema", [{"type": ["string", "null"]}, {"type": ["null", "string"]}, {"anyOf": [{"type": "string"}, {"type": "null"}]},
                                    {"oneOf": [{"type": "null"}, {"type": "string"}]}, {"type": "string", "nullable": True}, {"enum": ["10001", "true", None]},
                                    {"anyOf": [{"enum": ["10001", "true"]}, {"type": "null"}]}])
def test_a_string_that_may_be_left_out_is_still_a_string_however_its_schema_says_so(schema):
    assert read_of(schema, "10001") == "10001" and read_of(schema, "true") == "true"
    assert read_of(schema, "null") is None


def test_a_value_is_read_by_the_first_type_its_schema_names_and_as_json_where_it_names_none():
    assert read_of({"anyOf": [{"type": "integer"}, {"type": "null"}]}, "7") == 7
    assert read_of({"anyOf": [{"type": "integer"}, {"type": "null"}]}, "null") is None
    assert read_of({"type": ["integer", "string"]}, "7") == 7 and read_of({"type": ["integer", "string"]}, "seven") == "seven"
    assert read_of({"enum": [1, 2]}, "1") == 1 and read_of({}, "7") == 7 and read_of(True, "7") == 7
    for said in ({"anyOf": 5}, {"oneOf": "string"}, {"anyOf": {"type": "string"}}, {"anyOf": [5, None]}, {"type": 5}, {"type": [5]}, {"enum": 5}):
        assert read_of(said, "7") == 7  # (no schema anything goes by: as where it says nothing)
    assert read_of({"anyOf": 5, "oneOf": [{"type": "string"}]}, "7") == "7"
    assert read_of({"type": "string"}, "null") == "null" and read_of({"enum": ["null", "x"]}, "null") == "null"


def test_true_and_none_as_a_template_that_writes_python_s_words_has_them():
    assert read_of({"type": "boolean"}, "True") is True and read_of({"anyOf": [{"type": "boolean"}, {"type": "null"}]}, "False") is False
    assert read_of({"type": ["integer", "null"]}, "None") is None
    assert read_of({"type": "string"}, "True") == "True" and read_of({"type": ["string", "null"]}, "None") == "None" and read_of({}, "True") == "True"


@pytest.mark.parametrize("nothing", [{}, {"arguments": None}, {"arguments": ""}, {"arguments": " \n"}])
def test_an_earlier_call_that_was_given_nothing_has_no_arguments(nothing):
    [shown] = arguments_as_objects([{"role": "assistant", "content": None, "tool_calls": [{"function": {"name": "f", **nothing}}]}])
    assert shown["tool_calls"][0]["function"] == {"name": "f", "arguments": {}}


@pytest.mark.parametrize("schema, required", [(True, []), (5, []), ({"enum": 5}, []), ({"type": "string"}, 5)])
def test_a_schema_no_value_can_be_held_to_makes_no_grammar_and_the_call_is_still_read(schema, required):
    tools = [{"type": "function", "function": {"name": "f", "parameters": {"properties": {"a": schema}, "required": required}}}]
    with pytest.raises(ValueError, match="held to"):
        FunctionTags().grammar(tools)
    assert FunctionTags().read("<tool_call>\n<function=f>\n<parameter=a>\nx\n</parameter>\n</function>\n</tool_call>", tools)
