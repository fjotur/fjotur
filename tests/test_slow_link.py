import pathlib
import socket
import sys
import threading
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "reference"))

from slow_link import SlowLink, _Pump  # noqa: E402


def _echo_server():
    server = socket.create_server(("127.0.0.1", 0))

    def serve():
        while True:
            try:
                conn, _ = server.accept()
            except OSError:
                return

            def loop(c=conn):
                while True:
                    data = c.recv(65536)
                    if not data:
                        c.close()
                        return
                    c.sendall(data)

            threading.Thread(target=loop, daemon=True).start()

    threading.Thread(target=serve, daemon=True).start()
    return server


def _receive(sock, count):
    got = 0
    while got < count:
        data = sock.recv(65536)
        assert data
        got += len(data)


def test_due_adds_delay_and_time_on_the_wire():
    pump = _Pump(None, None, delay_s=0.01, bits_per_s=8e6, clock=None, sleep=None)
    # 1 MB at 8 Mb/s takes a second on the wire; the next chunk waits behind it.
    assert abs(pump.due(1_000_000, now=0.0) - 1.01) < 1e-9
    assert abs(pump.due(1_000_000, now=0.5) - 2.01) < 1e-9
    # After the wire has gone quiet, only the delay is left for a tiny chunk.
    assert abs(pump.due(0, now=10.0) - 10.01) < 1e-9


def test_unlimited_rate_is_only_the_delay():
    pump = _Pump(None, None, delay_s=0.02, bits_per_s=None, clock=None, sleep=None)
    assert abs(pump.due(10_000_000, now=1.0) - 1.02) < 1e-9


def test_round_trip_is_close_to_what_was_asked():
    echo = _echo_server()
    link = SlowLink(0, echo.getsockname(), round_trip_ms=40)
    try:
        sock = socket.create_connection(("127.0.0.1", link.port))
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        times = []
        for _ in range(10):
            began = time.perf_counter()
            sock.sendall(b"x" * 64)
            _receive(sock, 64)
            times.append(time.perf_counter() - began)
        # The system's sleep overshoots by several milliseconds on a sleep this
        # long; the relay must not pass that on. Judged by the fastest of ten: on a
        # shared machine under load some trips are late for reasons not the relay's
        # (its threads wake late), but a relay that passed the overshoot on would
        # make every trip late, the fastest too.
        assert 0.0395 < min(times) < 0.0455, sorted(times)
        sock.close()
    finally:
        link.close()
        echo.close()


def test_rate_limit_holds_up_a_large_transfer():
    echo = _echo_server()
    # 400 kB up at 16 Mb/s is 0.2 s; back down unlimited.
    link = SlowLink(0, echo.getsockname(), round_trip_ms=0, up_mbps=16)
    try:
        sock = socket.create_connection(("127.0.0.1", link.port))
        began = time.perf_counter()
        sender = threading.Thread(target=sock.sendall, args=(b"y" * 400_000,))
        sender.start()
        _receive(sock, 400_000)
        took = time.perf_counter() - began
        sender.join()
        assert 0.18 < took < 0.4
        sock.close()
    finally:
        link.close()
        echo.close()


def test_the_link_can_be_changed_while_a_connection_is_open():
    echo = _echo_server()
    link = SlowLink(0, echo.getsockname(), round_trip_ms=0)
    try:
        sock = socket.create_connection(("127.0.0.1", link.port))
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)

        def once():
            began = time.perf_counter()
            sock.sendall(b"z" * 64)
            _receive(sock, 64)
            return time.perf_counter() - began

        assert min(once() for _ in range(3)) < 0.01
        link.set(60)
        assert 0.058 < min(once() for _ in range(3)) < 0.08
        sock.close()
    finally:
        link.close()
        echo.close()


def test_closed_connections_give_their_descriptors_back():
    echo = _echo_server()
    link = SlowLink(0, echo.getsockname(), round_trip_ms=0)
    try:
        for _ in range(50):
            sock = socket.create_connection(("127.0.0.1", link.port))
            sock.sendall(b"q")
            _receive(sock, 1)
            sock.close()
        deadline = time.time() + 2
        while link.sockets and time.time() < deadline:
            time.sleep(0.01)
        assert link.sockets == []
    finally:
        link.close()
        echo.close()
