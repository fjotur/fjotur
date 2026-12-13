from fjotur.engines.chat import byte_level


def test_byte_level_pieces_are_read_back_into_the_bytes_they_spell():
    # "Ġ" is the space, "Ċ" the new line; "æĹ¥" the three bytes of "日"; one special token spells its text
    spelled, special = byte_level(["ĠHello", "Ċ<", "æĹ", "¥", "<tool_call>", None], frozenset({4, 9}))
    assert spelled == [b" Hello", b"\n<", "日".encode()[:2], "日".encode()[2:], b"<tool_call>", None]
    assert special == {4}
    assert byte_level(["▁Hello"], frozenset()) is None  # a sentencepiece tokenizer's: not read here
