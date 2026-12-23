"""What a model that only reads would write, found with another model's drafts (``written_as_checked``), and how
an answer is judged: ``reference/integer_quality_answers.py``."""
import json
import pathlib
import sys

import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / "reference"))
import integer_quality_answers as answers  # noqa: E402
from fjotur.tool_calls import FunctionTags  # noqa: E402

END = 0


def checking(tokens):
    """The checking model's best next token: a toy that ends now and then."""
    return (sum(tokens) * 7 + len(tokens) * 3) % 11


def alone(prompt, most, chooses=checking, settled=None):
    """What a model writes by itself, a token at a time (no further than where ``settled`` holds of it)."""
    wrote = []
    while len(wrote) < most and (not wrote or wrote[-1] != END) and not (settled is not None and wrote and settled(wrote)):
        wrote.append(chooses(prompt + wrote))
    return wrote


def drafts_of(chooses):
    def drafted(tokens, count):
        return alone(list(tokens), count, chooses)
    return drafted


def chosen_after(texts, froms):
    return [[checking(tokens[:place]) for place in range(start, len(tokens) + 1)] for tokens, start in zip(texts, froms)]


PROMPTS = [[3, 1, 4], [1, 5, 9, 2], [6], [5, 3, 5, 8, 9], [7, 9, 3, 2, 3, 8, 4]]
OTHERS = {
    "the same model": checking,
    "one that differs at every fifth place": lambda tokens: checking(tokens) if len(tokens) % 5 else (checking(tokens) + 1) % 11,
    "one that differs at once": lambda tokens: (checking(tokens) + 1) % 11,
    "one that ends at once": lambda tokens: END,
    "one that never ends": lambda tokens: 1 + checking(tokens) % 10,
}


@pytest.mark.parametrize("other", OTHERS)
@pytest.mark.parametrize("window", [1, 3, 32])
@pytest.mark.parametrize("most", [1, 7, 40])
def test_what_a_reading_model_would_write_is_what_it_writes_alone(other, window, most):
    expected = [alone(prompt, most) for prompt in PROMPTS]
    assert any(END in each for each in expected) or most == 1  # (the toy does end some answers, so both ways of stopping are met)
    for first in (None, [alone(prompt, most, OTHERS[other]) for prompt in PROMPTS]):  # the other model's own whole answers as the first drafts, or not
        found = answers.written_as_checked(PROMPTS, drafts_of(OTHERS[other]), chosen_after, most, {END}, window, first=first)
        assert found["answers"] == expected and found["open"] == []
        assert all(len(each) <= most and END not in each[:-1] for each in found["answers"])


@pytest.mark.parametrize("other", OTHERS)
@pytest.mark.parametrize("window", [1, 3, 32])
def test_an_answer_is_written_no_further_than_where_it_has_said_enough(other, window):
    """With ``settled``: what the checking model writes alone, cut at the first place where it holds; whether the
    first drafts are the other model's answers cut the same way or written on past it."""
    said = lambda answer: len(answer) >= 2 and (answer[-1] + answer[-2]) % 4 == 0  # noqa: E731
    expected = [alone(prompt, 40, settled=said) for prompt in PROMPTS]
    cut = [each for each in expected if len(each) < 40 and each[-1] != END]
    assert cut and all(said(each) and not any(said(each[:n]) for n in range(1, len(each))) for each in cut)  # some answers stop there, at the first such place
    assert any(each[-1] == END and not said(each) for each in expected)  # and some end before it holds
    firsts = (None, [alone(prompt, 40, OTHERS[other], said) for prompt in PROMPTS], [alone(prompt, 40, OTHERS[other]) for prompt in PROMPTS])
    for first in firsts:
        found = answers.written_as_checked(PROMPTS, drafts_of(OTHERS[other]), chosen_after, 40, {END}, window, first=first, settled=said)
        assert found["answers"] == expected and found["open"] == []


def test_the_letter_an_answer_chooses():
    for text, while_written, when_whole in [
        ("C", None, "C"), ("C\n", "C", "C"), ("C.", "C", "C"), ("**C**", "C", "C"), ("**C", None, "C"), ("**C. Cassiopeia**\n\nIt is", "C", "C"),
        ("(B)", "B", "B"), ("[B]", "B", "B"), ("# D\n", "D", "D"), (" A) the first", "A", "A"), ("B: because", "B", "B"), ("D - none of these", "D", "D"),
        ("Cassiopeia", None, None), ("**Cassiopeia**", None, None), ("A star is born", None, None), ("A", None, "A"), ("Based on the passage", None, None),
        ("B is right", None, None), ("E.", None, None), ("c.", None, None), ("", None, None),
        ("The correct answer is **C**.", "C", "C"), ("The answer is C", None, "C"), ("The answer is C because", "C", "C"), ("the correct option is (B).", "B", "B"),
        ("Based on this, the answer is: **D. Cepheus**", "D", "D"), ("Looking at each.\n\nAnswer: A\n", "A", "A"), ("**Answer: B**", "B", "B"),
        ("The best choice is option C.", "C", "C"), ("Option A is wrong. Option B is wrong. So the answer is D.", "D", "D"),
        ("The answer is a matter of taste", None, None), ("The answer is Cassiopeia.", None, None), ("Option A is wrong", None, None),
        ("The answer is B. Not the answer is C.", "B", "B"), ("\ufffd\ufffd B.", None, None),
        ("The eighth is 96 - 105 = **-9**.\n\n**B**", None, "B"), ("So f(4) = 2.\n\nB", None, "B"), ("It is the second.\n(B).\n", None, "B"),
        ("It is the second.\n(B).", None, "B"), ("The grade is\nA+", None, None), ("It is\nCassiopeia", None, None), ("Not\nB\nbut the third", None, None),
        ("The answer is C.\n\n**B**", "C", "C"), ("One of these.\n\n**B** or **C**", None, None),
    ]:
        assert (answers.letter_of(text, False), answers.letter_of(text, True)) == (while_written, when_whole), text
        assert answers.letter_of(text, False, last_line=False) == while_written, text
    assert answers.letter_of("So f(4) = 2.\n\nB", True, last_line=False) is None and answers.letter_of("The answer is C", True, last_line=False) == "C"


def test_tokens_are_read_as_what_they_spell_where_that_is_plain():
    pieces = ["**", "C", None, " answer", "."]
    assert answers.text_of(pieces, [0, 1, 0, 4]) == "**C**." and answers.text_of(pieces, [2, 3, 9]) == "\ufffd answer\ufffd" and answers.text_of(pieces, []) == ""
    tasks = {"format": "none", "ends": [1], "tasks": {"one": {"tokens": [1, 2]}}}
    assert answers.digest_of(tasks) == answers.digest_of({**tasks, "pieces": pieces}) != answers.digest_of({**tasks, "ends": [2]})


def test_texts_are_read_together_as_far_as_their_tokens_allow():
    assert answers.together([5, 5, 5, 5, 5], 10) == [[0, 1], [2, 3], [4]] and answers.together([5, 12, 3, 3], 10) == [[0], [1], [2, 3]]
    assert answers.together([4, 4], 100) == [[0, 1]] and answers.together([], 10) == []


def test_every_pass_is_noted_and_the_work_goes_on_from_what_was_kept():
    other, kept = OTHERS["one that differs at every fifth place"], []
    whole = answers.written_as_checked(PROMPTS, drafts_of(other), chosen_after, 40, {END}, 3, noted=lambda state: kept.append(json.dumps(state)))
    assert len(kept) == len(whole["passes"]) > 2
    passes = []

    def counted(texts, froms):
        passes.append(len(texts))
        return chosen_after(texts, froms)

    again = answers.written_as_checked(PROMPTS, drafts_of(other), counted, 40, {END}, 3, begun=json.loads(kept[1]))
    assert again["answers"] == whole["answers"] and len(passes) == len(whole["passes"]) - 2
    assert passes == sorted(passes, reverse=True) and passes[-1] < len(PROMPTS)  # a text that is done is in no later pass


def test_a_draft_that_stands_whole_earns_the_token_after_it():
    found = answers.written_as_checked([[3, 1, 4]], drafts_of(checking), chosen_after, 40, {END}, 2)
    wrote = alone([3, 1, 4], 40)
    assert [len(each["0"]["draft"]) for each in found["passes"][:-1]] == [2] * (len(found["passes"]) - 1)
    assert len(found["passes"]) == -(-len(wrote) // 3)  # three tokens a pass: the two drafted and the one after


def test_a_reading_that_gives_too_few_choices_is_refused():
    with pytest.raises(ValueError, match="one after it"):
        answers.written_as_checked([[3]], drafts_of(checking), lambda texts, froms: [[1]], 9, {END}, 4)


def test_answers_are_judged_by_what_the_task_asked_for():
    calls, tasks = FunctionTags(), answers.TASKS
    lines = tasks["call: lines of a file"]
    call = "<tool_call>\n<function=read_file>\n<parameter=path>\nsrc/app.py\n</parameter>\n<parameter=start_line>\n10\n</parameter>\n<parameter=end_line>\n{end}\n</parameter>\n</function>\n</tool_call>"
    assert answers.judged(lines, call.format(end=40), calls) == {"right": True, "formed": True}
    assert answers.judged(lines, "Let me look.\n\n" + call.format(end=40), calls) == {"right": True, "formed": True}
    assert answers.judged(lines, call.format(end=41), calls) == {"right": False, "formed": True}
    assert answers.judged(lines, call.format(end=40) * 2, calls) == {"right": False, "formed": True}  # one call was asked for
    assert answers.judged(lines, "I will read src/app.py, lines 10 to 40.", calls) == {"right": False, "formed": False}
    assert answers.judged(lines, call.format(end=40).replace("</function>\n", ""), calls) == {"right": False, "formed": False}
    note = "<tool_call>\n<function=write_file>\n<parameter=path>\nnotes/todo.txt\n</parameter>\n<parameter=content>\nbuy milk\n\n</parameter>\n</function>\n</tool_call>"
    assert answers.judged(tasks["call: write a note"], note, calls)["right"]  # (the blanks around a string are not told apart)

    sums = tasks["json: three sums"]
    assert answers.judged(sums, ' {"max": 30, "min": 5, "sum": 55}\n', calls) == {"right": True, "formed": True}
    assert answers.judged(sums, '```json\n{"min": 5, "max": 30, "sum": 55}\n```', calls) == {"right": True, "formed": False}
    assert answers.judged(sums, '{"min": 5, "max": 30, "sum": 54}', calls) == {"right": False, "formed": True}
    assert answers.judged(sums, 'Here it is: {"min": 5, "max": 30, "sum": 55}', calls) == {"right": False, "formed": False}

    train, word, fraction, mountain = (tasks[name] for name in ("answer: a train", "answer: reversed", "answer: two fractions", "answer: 最高的山"))
    assert answers.judged(train, "205 - 12 = 193.\nAnswer: 193 minutes", calls) == {"right": True, "formed": True}
    assert answers.judged(train, "Answer: 205\nNo: minus the stop.\n**Answer: 193**", calls)["right"]  # the last such line counts
    assert not answers.judged(train, "Answer: 3 hours 13 minutes", calls)["right"]
    assert answers.judged(train, "It moved for 193 minutes.", calls) == {"right": False, "formed": False}
    assert answers.judged(word, "Answer: `Gnimaelg`.", calls)["right"] and not answers.judged(word, "Answer: gnimaleg", calls)["right"]
    assert answers.judged(fraction, "Answer: 5/8", calls)["right"] and not answers.judged(fraction, "Answer: 7/12", calls)["right"]
    assert answers.judged(mountain, "台灣最高的山是玉山。\nAnswer:玉山", calls)["right"]
    assert not answers.judged(tasks["answer: 鉛筆"], "Answer: 288/3", calls)["right"]


def test_two_models_on_the_same_tasks_are_set_side_by_side():
    found = answers.paired([True, True, True, False, False, True], [True, False, False, True, False, False])
    assert found == {"tasks": 6, "first": 4, "second": 2, "both": 1, "only_first": 3, "only_second": 1, "chance": 0.625}
    assert answers.two_sided(0, 0) == 1.0 and answers.two_sided(5, 5) == 1.0
    assert answers.two_sided(0, 6) == pytest.approx(2 / 64) and answers.two_sided(9, 1) == pytest.approx(2 * 11 / 1024)


def test_two_files_own_answers_are_judged_side_by_side():
    """Two whole-number files of one model, each with its own answers to the same tasks and questions: every answer
    judged as the task asks, the two set side by side; the tokens that end an answer are no part of its text."""
    call = "<tool_call>\n<function=read_file>\n<parameter=path>\nsrc/app.py\n</parameter>\n<parameter=start_line>\n10\n</parameter>\n<parameter=end_line>\n{end}\n</parameter>\n</function>\n</tool_call>"
    texts = {10: call.format(end=40), 11: call.format(end=41), 12: "Answer: 5/8", 13: "Answer: 7/12", 14: "It is 5/8.\nAnswer: 5/8"}
    fraction = next(name for name, task in answers.TASKS.items() if answers.judged(task, texts[12], FunctionTags())["right"] and not answers.judged(task, texts[13], FunctionTags())["right"])
    pieces = ["**", "B", "C", ".", "The answer is "]
    tasks = {"ends": [99], "tasks": {}, "pieces": pieces, "questions": {"tokens": [[1], [2], [3]], "answers": ["B", "C", "C"]}}
    first = {"names": ["call: lines of a file", fraction], "answers": [[10, 99], [12, 99]], "questions": [[1, 3], [0, 2, 0, 3], [4, 1, 3]]}
    second = {"names": ["call: lines of a file", fraction], "answers": [[11, 99], [14]], "questions": [[1, 3], [4, 1, 3], [4]]}
    found = answers.of_two_files(tasks, lambda tokens: "".join(texts[token] for token in tokens), FunctionTags(), first, second)
    assert found["all"]["right"] == {"tasks": 2, "first": 2, "second": 1, "both": 1, "only_first": 1, "only_second": 0, "chance": 1.0}
    assert found["call"]["right"]["only_first"] == 1 and found["answer"]["right"]["both"] == 1 and found["all"]["the same answer token for token"] == 0
    assert found["all"]["ended"] == {"first": 2, "second": 1} and found["tasks"][fraction]["same_for"] == 0 and found["tasks"]["call: lines of a file"]["second"]["formed"]
    assert found["each question's letters"] == {"first": ["B", "C", "B"], "second": ["B", "B", None]}
    assert {key: found["questions"][key] for key in ("tasks", "first", "second", "both", "the same letter", "the same answer token for token")} == {
        "tasks": 3, "first": 2, "second": 1, "both": 1, "the same letter": 1, "the same answer token for token": 1}
    assert found["questions"]["a letter at all"] == {"first": 3, "second": 2}
    assert "questions" not in answers.of_two_files(tasks, lambda tokens: "".join(texts[token] for token in tokens), FunctionTags(), {key: value for key, value in first.items() if key != "questions"}, second)
    with pytest.raises(SystemExit, match="other tasks"):
        answers.of_two_files(tasks, str, FunctionTags(), first, {**second, "names": second["names"][::-1]})


def test_only_what_comes_after_the_thinking_is_judged_and_how_much_each_thought_is_said():
    name, task = next((name, task) for name, task in answers.TASKS.items() if task["kind"] == "answer")
    texts = {1: "I think. ", 2: "</think>", 3: f"Answer: {task['expect']}", END: ""}
    tasks = {"ends": [END], "thinks_until": 2, "tasks": {name: {"tokens": []}}}
    first = {"names": [name], "answers": [[1, 3, 1, 2, 3, END]], "seconds": [6.0]}
    second = {"names": [name], "answers": [[1, 3, 1, 1]], "seconds": [4.0]}  # the answer said, but only in thinking that never ended
    found = answers.of_two_files(tasks, lambda tokens: "".join(texts[token] for token in tokens), FunctionTags(), first, second)
    of = found["tasks"][name]
    assert (of["first"]["right"], of["first"]["thought"], of["first"]["tokens"]) == (True, 4, 6)
    assert (of["second"]["right"], of["second"]["thought"], of["second"]["text"]) == (False, 4, "")
    assert found["all"]["thought"] == {"first": {"in all": 4, "median": 4}, "second": {"in all": 4, "median": 4}}
    assert found["all"]["seconds"]["first"] == {"in all": 6.0, "median": 6.0}
    assert answers.after_thinking({}, [1, 2, 3]) == (0, [1, 2, 3])  # not asked to think: all of it is the answer


def test_a_question_thought_about_is_answered_by_the_letter_after_the_thinking():
    pieces = ["B", "C", "</think>", "The answer is ", "."]
    tasks = {"ends": [99], "thinks_until": 2, "tasks": {}, "pieces": pieces, "questions": {"tokens": [[1], [2]], "answers": ["C", "B"]}}
    first = {"names": [], "answers": [], "questions": [[3, 0, 4, 2, 1, 99], [2, 0, 99]]}  # B thought of, C answered
    second = {"names": [], "answers": [], "questions": [[3, 1, 4, 3, 1], [0, 2, 0, 99]]}  # C said, but in thinking that never ended
    found = answers.of_two_files(tasks, str, FunctionTags(), first, second)
    assert found["each question's letters"] == {"first": ["C", "B"], "second": [None, "B"]}
    assert found["questions"]["thought"]["first"]["in all"] == 5 and found["questions"]["thinking that never ended"] == {"first": 0, "second": 1}


def test_a_model_that_begins_its_thinking_itself_may_leave_it_out():
    """Where the prompt has not begun the thinking, an answer without it is an answer, not thinking that never ends."""
    tasks = {"ends": [99], "thinks_from": 1, "thinks_until": 2}
    assert answers.after_thinking(tasks, [1, 7, 2, 8, 99]) == (3, [8, 99])
    assert answers.after_thinking(tasks, [8, 99]) == (0, [8, 99])
    assert answers.after_thinking(tasks, [1, 7, 7]) == (3, [])  # begun and never ended
    assert answers.after_thinking(tasks, [8, 8]) == (2, [])  # (cut off: nothing says what it was)
    assert answers.after_thinking({"ends": [99], "thinks_until": 2}, [8, 99]) == (2, [])  # the prompt had begun it


def test_where_the_thinking_lies_is_read_from_the_models_own_format():
    class Marks:
        opens = 5

        def __init__(self, begun, until):
            self.begun, self.until = begun, until

        def thinks(self, prompt):
            return self.begun

        def answer_after(self):
            return self.until

    class Codec:
        def __init__(self, format):
            self.format = format

        def encode(self, prompt, thinking):
            return [0]

    assert answers.marks_of(Codec(Marks(True, frozenset({6})))) == {"thinks_until": 6}
    assert answers.marks_of(Codec(Marks(False, frozenset({6})))) == {"thinks_until": 6, "thinks_from": 5}
    for without in (None, Marks(True, None)):
        with pytest.raises(SystemExit, match="could not be told"):
            answers.marks_of(Codec(without))


def test_answers_are_kept_one_by_one_and_the_writing_goes_on_after_the_last_kept(tmp_path):
    asked, clock = [], iter(range(100))

    def write(prompt):
        if len(asked) == 2:
            raise KeyboardInterrupt
        asked.append(prompt)
        return [prompt]

    kept = tmp_path / "so_far.json"
    with pytest.raises(KeyboardInterrupt):
        answers.one_by_one(kept, [5, 6, 7], write, clock=lambda: next(clock))
    assert answers.one_by_one(kept, [5, 6, 7], lambda prompt: [prompt * 10], clock=lambda: next(clock)) == {"answers": [[5], [6], [70]], "seconds": [1, 1, 1]}


def test_every_task_has_an_answer_a_program_can_tell():
    kinds = [task["kind"] for task in answers.TASKS.values()]
    assert {kind: kinds.count(kind) for kind in set(kinds)} == {"call": 16, "json": 10, "answer": 24}
    names = {tool["function"]["name"]: tool["function"]["parameters"] for tool in answers.TOOLS}
    for name, task in answers.TASKS.items():
        if task["kind"] == "call":
            expect = task["expect"]
            assert set(names[expect["name"]]["required"]) <= set(expect["arguments"]) <= set(names[expect["name"]]["properties"]), name
        elif task["kind"] == "json":
            assert task["messages"][0]["role"] == "system" and json.loads(json.dumps(task["expect"])) == task["expect"], name
        else:
            assert "Answer: " in task["messages"][-1]["content"] and isinstance(task["expect"], str), name
