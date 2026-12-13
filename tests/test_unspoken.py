from types import SimpleNamespace as Token

from fjotur.engines.chat import unspoken


def test_a_mark_its_template_never_writes_spells_nothing_and_every_mark_it_writes_or_does_not_call_special_is_kept():
    added = {1: Token(content="<|im_start|>", special=True), 2: Token(content="<|im_end|>", special=True),
             3: Token(content="<tts_pad>", special=True), 4: Token(content="<|audio_start|>", special=True),
             5: Token(content="<think>", special=False), 6: Token(content="<tool_call>", special=False)}
    template = "{% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{% endfor %}"
    assert unspoken(added, template) == {3, 4}
    assert unspoken(added, "") == {1, 2, 3, 4}  # no template: no mark is a conversation's
