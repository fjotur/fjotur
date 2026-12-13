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
