from fjotur.starts import Starts, shared


class Clock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        self.now += 1.0
        return self.now


def test_the_longest_beginning_a_prompt_shares_is_found_and_the_last_token_is_always_read():
    starts = Starts(Clock(), least=4)
    starts.keep("a", "me", "line", [1, 2, 3, 4, 5, 6], rewinds=True, held=100)
    starts.keep("b", "me", "line", [1, 2, 3, 4, 5, 6, 7, 8, 9], rewinds=True, held=150)
    found = starts.find("me", "line", [1, 2, 3, 4, 5, 6, 7, 8, 0, 0])
    assert found.kept.key == "b" and found.upto == 8  # b shares 8, then takes it back to 8
    whole = starts.find("me", "line", [1, 2, 3, 4, 5, 6, 7, 8, 9])
    assert whole.upto == 8  # the whole prompt is kept, but its last token is read again for the scores
    assert starts.find("me", "line", [1, 2, 3, 9]) is None  # shares 3, fewer than the least worth forking


def test_a_beginning_that_cannot_be_taken_back_is_used_only_where_all_of_it_is_shared():
    starts = Starts(Clock(), least=2)
    starts.keep("m", "me", "line", [1, 2, 3, 4], rewinds=False, held=10)
    assert starts.find("me", "line", [1, 2, 3, 9, 9]) is None  # shares 3 of 4: it cannot be cut back to 3
    assert starts.find("me", "line", [1, 2, 3, 4, 7]).upto == 4
    assert starts.find("me", "line", [1, 2, 3, 4]) is None  # all of it, but the last token must be read again


def test_another_callers_or_another_lines_beginning_is_never_started_from():
    starts = Starts(Clock(), least=2)
    starts.keep("a", "me", "line", [1, 2, 3, 4], rewinds=True, held=10)
    assert starts.find("you", "line", [1, 2, 3, 4, 5]) is None
    assert starts.find("me", "other line", [1, 2, 3, 4, 5]) is None
    assert starts.find("me", "line", [1, 2, 3, 4, 5]) is not None


def test_a_line_keeps_at_most_so_many_and_gives_way_to_a_job_the_least_lately_used_first():
    starts = Starts(Clock(), least=1, most_on_a_line=2)
    starts.keep("a", "me", "line", [1, 2], rewinds=True, held=100)
    starts.keep("b", "me", "line", [3, 4], rewinds=True, held=100)
    starts.find("me", "line", [1, 2, 9])  # a was used last
    let_go = starts.keep("c", "me", "line", [5, 6], rewinds=True, held=100)
    assert [k.key for k in let_go] == ["b"]
    assert [k.key for k in starts.give_way("line", 150)] == ["a", "c"] and len(starts) == 0
    starts.keep("d", "me", "line", [1], rewinds=True, held=50)
    starts.keep("e", "me", "elsewhere", [1], rewinds=True, held=50)
    assert [k.key for k in starts.forget_line("line")] == ["d"] and starts.held("elsewhere") == 50


def test_shared_counts_the_tokens_two_sequences_begin_with_alike():
    assert shared([1, 2, 3], [1, 2, 4]) == 2 and shared([], [1]) == 0 and shared([1, 2], [1, 2, 3]) == 2


def test_a_turn_kept_lets_go_of_the_turn_before_it_whose_whole_beginning_it_holds():
    starts = Starts(Clock(), least=1)
    starts.keep("one", "me", "line", [1, 2, 3], rewinds=True, held=10)
    starts.keep("other", "you", "line", [1, 2, 3], rewinds=True, held=10)  # another caller's: not this one's to let go
    let_go = starts.keep("two", "me", "line", [1, 2, 3, 4, 5], rewinds=True, held=10)
    assert [k.key for k in let_go] == ["one"] and "other" in starts and "two" in starts
    assert starts.keep("branch", "me", "line", [1, 2, 9], rewinds=True, held=10) == []  # an edited history: both stay
