import json

import pytest

from fjotur.engines.chat import end_tokens_of, generation_of


def test_a_model_with_no_generation_settings_ends_at_its_tokenizers_end_alone():
    assert end_tokens_of(7, {}) == {7}
    assert end_tokens_of(7, {"temperature": 0.7}) == {7}


def test_every_end_the_generation_settings_name_ends_the_writing():
    assert end_tokens_of(151645, {"eos_token_id": [151645, 151643]}) == {151645, 151643}  # Qwen: end of turn, end of text
    assert end_tokens_of(1, {"eos_token_id": [1, 106, 50]}) == {1, 106, 50}  # Gemma 4: end of text, end of turn, where a tool answers
    assert end_tokens_of(154820, {"eos_token_id": [154820, 154827, 154829]}) == {154820, 154827, 154829}  # GLM
    assert end_tokens_of(2, {"eos_token_id": 9}) == {2, 9}  # one token, not in a list


@pytest.mark.parametrize("named", ["<eos>", [1, "2"], [1.5], [-1], True, [True]])
def test_ends_that_are_not_token_numbers_are_refused(named):
    with pytest.raises(ValueError, match="not token numbers"):
        end_tokens_of(1, {"eos_token_id": named})


def test_the_settings_are_read_from_the_models_folder_and_a_folder_without_them_has_none(tmp_path):
    pytest.importorskip("transformers")
    assert generation_of(str(tmp_path)) == {}
    (tmp_path / "generation_config.json").write_text(json.dumps({"eos_token_id": [1, 106, 50], "top_k": 64}))
    assert end_tokens_of(1, generation_of(str(tmp_path))) == {1, 106, 50}
    (tmp_path / "generation_config.json").write_text("[1, 106]")
    with pytest.raises(ValueError, match="not an object"):
        generation_of(str(tmp_path))


def test_a_model_that_ships_no_generation_settings_ends_where_its_config_says_too(tmp_path):
    pytest.importorskip("transformers")
    (tmp_path / "config.json").write_text(json.dumps({"eos_token_id": None, "text_config": {"eos_token_id": 248044}}))
    assert end_tokens_of(248046, generation_of(str(tmp_path))) == {248046, 248044}  # Qwen3.5
    (tmp_path / "config.json").write_text(json.dumps({"eos_token_id": [5, 6], "text_config": {"eos_token_id": 7}}))
    assert generation_of(str(tmp_path)) == {"eos_token_id": [5, 6]}
    (tmp_path / "generation_config.json").write_text(json.dumps({"temperature": 0.7}))
    assert generation_of(str(tmp_path)) == {"temperature": 0.7}  # what it ships is what is meant
