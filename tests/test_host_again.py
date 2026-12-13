from fjotur.host import again


def test_the_host_is_started_again_until_it_ends_for_another_reason():
    ends = iter([again.AGAIN, again.AGAIN, 0])
    started = []

    def start():
        started.append(1)
        return next(ends)

    assert again.again_and_again(start) == 0 and len(started) == 3


def test_what_the_host_ended_with_is_what_its_parent_ends_with():
    assert again.again_and_again(lambda: 3) == 3
