import json

from fjotur.tool_calls import FunctionTags, ToolCallTags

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
