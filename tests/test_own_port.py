"""The page and the LLM entry have their ports to themselves: another program binding the same port is refused while
they listen, on every system (on Windows only because they bind with SO_EXCLUSIVEADDRUSE)."""

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from fjotur.own_port import OwnPortServer


@pytest.mark.parametrize("second", [OwnPortServer, ThreadingHTTPServer])
def test_a_port_a_server_listens_on_cannot_be_bound_by_another(second):
    first = OwnPortServer(("127.0.0.1", 0), BaseHTTPRequestHandler)
    try:
        with pytest.raises(OSError):
            second(("127.0.0.1", first.server_address[1]), BaseHTTPRequestHandler)
    finally:
        first.server_close()


def test_a_port_is_free_again_once_its_server_is_closed():
    first = OwnPortServer(("127.0.0.1", 0), BaseHTTPRequestHandler)
    port = first.server_address[1]
    first.server_close()
    again = OwnPortServer(("127.0.0.1", port), BaseHTTPRequestHandler)
    again.server_close()


def test_a_client_that_goes_away_leaves_no_trace_and_a_fault_does(capsys):
    from http.server import BaseHTTPRequestHandler

    from fjotur.own_port import OwnPortServer

    server = OwnPortServer(("127.0.0.1", 0), BaseHTTPRequestHandler)
    try:
        for error, said in ((ConnectionResetError(54, "gone"), False), (BrokenPipeError(32, "gone"), False), (TimeoutError(), False), (KeyError("fault"), True)):
            try:
                raise error
            except type(error):
                server.handle_error(None, ("127.0.0.1", 1))
            assert ("Traceback" in capsys.readouterr().err) is said, error
    finally:
        server.server_close()
