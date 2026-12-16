from fjotur.starts import Starts, shared


class Clock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        self.now += 1.0
        return self.now


def test_the_longest_beginning_a_prompt_shares_is_found_and_the_last_token_is_always_read():
    starts = Starts(Clock(), least=4)
    starts.keep("a", "me", "line", [1, 2, 3, 4, 5, 6], back=None, held=100)
    starts.keep("b", "me", "line", [1, 2, 3, 4, 5, 6, 7, 8, 9], back=None, held=150)
    found = starts.find("me", "line", [1, 2, 3, 4, 5, 6, 7, 8, 0, 0])
    assert found.kept.key == "b" and found.upto == 8  # b shares 8, then takes it back to 8
    whole = starts.find("me", "line", [1, 2, 3, 4, 5, 6, 7, 8, 9])
    assert whole.upto == 8  # the whole prompt is kept, but its last token is read again for the scores
    assert starts.find("me", "line", [1, 2, 3, 9]) is None  # shares 3, fewer than the least worth forking


def test_a_beginning_that_cannot_be_taken_back_is_used_only_where_all_of_it_is_shared():
    starts = Starts(Clock(), least=2)
    starts.keep("m", "me", "line", [1, 2, 3, 4], back=0, held=10)
    assert starts.find("me", "line", [1, 2, 3, 9, 9]) is None  # shares 3 of 4: it cannot be cut back to 3
    assert starts.find("me", "line", [1, 2, 3, 4, 7]).upto == 4
    assert starts.find("me", "line", [1, 2, 3, 4]) is None  # all of it, but the last token must be read again


def test_a_beginning_taken_back_only_so_many_tokens_is_used_where_all_but_so_many_are_shared():
    starts = Starts(Clock(), least=2)
    starts.keep("r", "me", "line", [1, 2, 3, 4, 5, 6], back=2, held=10)
    assert starts.find("me", "line", [1, 2, 3, 4, 5, 6, 7]).upto == 6  # all of it
    assert starts.find("me", "line", [1, 2, 3, 4, 5, 9, 9]).upto == 5
    assert starts.find("me", "line", [1, 2, 3, 4, 9, 9]).upto == 4  # cut back the two it goes back
    assert starts.find("me", "line", [1, 2, 3, 9, 9, 9]) is None  # three: one more than it goes back
    assert starts.find("me", "line", [1, 2, 3, 4, 5, 6]).upto == 5  # all of it, its last token read again: one back
    starts.keep("none", "me", "line", [1, 2, 3, 4, 5, 6], back=0, held=10)
    assert starts.find("me", "line", [1, 2, 3, 4, 5, 6]).kept.key == "r"  # (the one that goes back none cannot give its last)


def test_only_a_beginning_taken_back_any_number_takes_the_place_of_those_it_begins_with():
    starts = Starts(Clock(), least=2, most_on_a_line=8)
    starts.keep("read", "me", "line", [1, 2, 3], back=2, held=10)
    assert starts.keep("answered", "me", "line", [1, 2, 3, 4, 5, 6, 7, 8], back=2, held=10) == []  # it does not reach back to 3
    assert starts.find("me", "line", [1, 2, 9, 9]).kept.key == "read"
    assert [k.key for k in starts.keep("any", "me", "line", [1, 2, 3, 4], back=None, held=10)] == ["read"]


def test_another_callers_or_another_lines_beginning_is_never_started_from():
    starts = Starts(Clock(), least=2)
    starts.keep("a", "me", "line", [1, 2, 3, 4], back=None, held=10)
    assert starts.find("you", "line", [1, 2, 3, 4, 5]) is None
    assert starts.find("me", "other line", [1, 2, 3, 4, 5]) is None
    assert starts.find("me", "line", [1, 2, 3, 4, 5]) is not None


def test_a_line_keeps_at_most_so_many_and_gives_way_to_a_job_the_least_lately_used_first():
    starts = Starts(Clock(), least=1, most_on_a_line=2)
    starts.keep("a", "me", "line", [1, 2], back=None, held=100)
    starts.keep("b", "me", "line", [3, 4], back=None, held=100)
    starts.find("me", "line", [1, 2, 9])  # a was used last
    let_go = starts.keep("c", "me", "line", [5, 6], back=None, held=100)
    assert [k.key for k in let_go] == ["b"]
    assert [k.key for k in starts.give_way("line", 150)] == ["a", "c"] and len(starts) == 0
    starts.keep("d", "me", "line", [1], back=None, held=50)
    starts.keep("e", "me", "elsewhere", [1], back=None, held=50)
    assert [k.key for k in starts.forget_line("line")] == ["d"] and starts.held("elsewhere") == 50


def test_shared_counts_the_tokens_two_sequences_begin_with_alike():
    assert shared([1, 2, 3], [1, 2, 4]) == 2 and shared([], [1]) == 0 and shared([1, 2], [1, 2, 3]) == 2


def test_a_turn_kept_lets_go_of_the_turn_before_it_whose_whole_beginning_it_holds():
    starts = Starts(Clock(), least=1)
    starts.keep("one", "me", "line", [1, 2, 3], back=None, held=10)
    starts.keep("other", "you", "line", [1, 2, 3], back=None, held=10)  # another caller's: not this one's to let go
    let_go = starts.keep("two", "me", "line", [1, 2, 3, 4, 5], back=None, held=10)
    assert [k.key for k in let_go] == ["one"] and "other" in starts and "two" in starts
    assert starts.keep("branch", "me", "line", [1, 2, 9], back=None, held=10) == []  # an edited history: both stay


def test_what_several_conversations_begin_with_is_not_let_go_by_a_job_that_began_from_it():
    starts = Starts(Clock(), least=2, most_common=1)
    starts.keep("b@common", "me", "line", [1, 2, 3], back=0, held=0, job="b", common=True)
    starts.keep("b@read", "me", "line", [1, 2, 3, 4, 5], back=0, held=0, job="b")
    let_go = starts.keep("b2@read", "me", "line", [1, 2, 3, 4, 5, 6, 7], back=0, held=0, job="b2", replaces="b")
    assert [kept.key for kept in let_go] == ["b@read"]  # the turn before; what a new conversation begins with stays
    assert starts.find("me", "line", [1, 2, 3, 9, 9]).kept.key == "b@common"


def test_where_a_prompt_parts_from_what_is_kept_is_said_whether_or_not_it_can_start_there():
    starts = Starts(Clock(), least=2)
    starts.keep("a@read", "me", "line", [1, 2, 3, 4, 5], back=0, held=0, job="a")
    starts.keep("other", "you", "line", [1, 2, 3, 9, 9, 9], back=0, held=0)
    starts.keep("far", "me", "elsewhere", [1, 2, 3, 9, 9, 9], back=0, held=0)
    assert starts.find("me", "line", [1, 2, 3, 9, 9, 9]) is None  # it goes back none, and not all of it is shared
    assert starts.shares("me", "line", [1, 2, 3, 9, 9, 9]) == 3  # the caller's own, on this line
    assert starts.shares("me", "line", [1, 2, 3]) == 2  # a prompt's last token is always read
    assert starts.shares("me", "line", [1, 2, 3, 4, 5, 8]) == 0  # it begins with all of that prompt: its next turn
    starts.keep("a", "me", "line", [1, 2, 3, 4, 5, 6, 7, 7, 7], back=0, held=0, prompt=6)  # the job, with what it wrote
    assert starts.shares("me", "line", [1, 2, 3, 4, 5, 6, 7, 8, 8]) == 0  # parts from it in what was written: a next turn
    assert starts.shares("me", "line", [1, 2, 3, 4, 9, 9]) == 4  # parts from it within its prompt
    assert starts.shares("nobody", "line", [1, 2, 3]) == 0


def test_what_is_kept_in_common_is_counted_by_itself_and_takes_no_conversations_place():
    starts = Starts(Clock(), least=2, most_on_a_line=2, most_common=1)
    starts.keep("b@common", "me", "line", [1, 2, 3], back=0, held=0, job="b", common=True)
    starts.keep("b", "me", "line", [1, 2, 3, 4], back=0, held=0)
    assert starts.keep("c", "me", "line", [7, 8, 9], back=0, held=0) == []  # two conversations and one in common
    assert [kept.key for kept in starts.keep("d", "me", "line", [7, 7, 7], back=0, held=0)] == ["b"]
    let_go = starts.keep("d@common", "me", "line", [7, 7], back=0, held=0, job="d", common=True)
    assert [kept.key for kept in let_go] == ["b@common"] and "c" in starts and "d" in starts  # one in common at the most


def test_two_alike_kept_in_common_by_conversations_that_began_at_once_are_kept_as_one():
    starts = Starts(Clock(), least=2, most_common=4)
    starts.keep("b@common", "me", "line", [1, 2, 3], back=0, held=0, job="b", common=True)
    starts.keep("b@read", "me", "line", [1, 2, 3], back=0, held=0, job="b")
    let_go = starts.keep("c@common", "me", "line", [1, 2, 3], back=0, held=0, job="c", common=True)
    assert [kept.key for kept in let_go] == ["b@common"] and "b@read" in starts  # not what is not kept in common
    assert starts.keep("d@common", "you", "line", [1, 2, 3], back=0, held=0, job="d", common=True) == []  # nor another's
