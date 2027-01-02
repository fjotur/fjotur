import socket

import pytest

from fjotur import meet


def test_a_port_another_program_holds_is_said_with_where_to_look(monkeypatch):
    held = socket.create_server(("127.0.0.1", 0))
    port = held.getsockname()[1]
    try:
        monkeypatch.setenv(meet.COORDINATOR_VARIABLE, "c")
        monkeypatch.setenv(meet.SECRET_VARIABLE, "s")
        with pytest.raises(SystemExit) as stopped:
            meet.main(["--port", str(port)])
        said = str(stopped.value)
        assert f"port {port} is already taken on 127.0.0.1" in said and "tailscale serve --tcp" in said
    finally:
        held.close()


def test_every_address_is_said_as_one_of_this_machines():
    assert "on one of this machine's addresses" in meet.port_taken("0.0.0.0", 47311)


def test_a_port_let_go_of_a_moment_ago_is_free_and_one_a_program_listens_on_is_not():
    """A pool taken off a machine and made there again at once: the system still held the port for its last connections."""
    from fjotur.host.__main__ import _own_addresses, _port_free

    listener = socket.create_server(("0.0.0.0", 0))
    port = listener.getsockname()[1]
    try:
        assert not _port_free(port)
        asking = socket.create_connection(("127.0.0.1", port))
        answering, _ = listener.accept()
        answering.close()  # this side ends first: its end of it stays with the system for a while
        assert asking.recv(1) == b""
        asking.close()
    finally:
        listener.close()
    assert _port_free(port)
    with socket.create_server(("0.0.0.0", port)):  # as the meeting point listens
        assert not _port_free(port)
    assert "127.0.0.1" in _own_addresses()
    for address in _own_addresses():  # on one address alone, which macOS would let another program listen beside
        with socket.create_server((address, 0)) as one:
            assert not _port_free(one.getsockname()[1]), address


def test_on_windows_only_a_port_nobody_has_is_free():
    from fjotur.host.__main__ import _port_free

    with socket.create_server(("127.0.0.1", 0)) as held:
        assert not _port_free(held.getsockname()[1], system="Windows", addresses=lambda: pytest.fail("not looked for"))
