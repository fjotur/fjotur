"""One encrypted connection between two machines of the pool, whatever is sent over it.

Both ends hold the same secret (TLS 1.2 with a pre-shared key, a key agreed afresh per connection); frames go both
ways in the wire format. Nothing here knows about models or programs: a device agent's protocol (``transport``) and
the program units' (``job.units``) are both carried on it.
"""

from __future__ import annotations

import hashlib
import os
import select
import socket
import ssl
import sys
from typing import Protocol

from . import wire


class TransportError(Exception):
    """The connection failed or the other end did not follow the protocol.
    Whether the request was carried out is not known."""


class Keys(Protocol):
    """Which secret each identity must hold: one for the whole pool, or one per machine (``members``)."""

    def secret_for(self, identity: str) -> bytes | None: ...  # None: no one by that identity is let in


MAX_MESSAGE_DEFAULT = 2**20  # enough for a question and its answer


def _derive(secret: bytes) -> bytes:
    return hashlib.sha256(secret).digest()


def _psk_context(server: bool) -> ssl.SSLContext:
    if not hasattr(ssl.SSLContext, "set_psk_server_callback"):
        raise RuntimeError("this Python cannot do pre-shared-key TLS (needs Python 3.13 or later)")
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER if server else ssl.PROTOCOL_TLS_CLIENT)
    context.maximum_version = ssl.TLSVersion.TLSv1_2  # the pre-shared-key callbacks are for TLS 1.2
    context.set_ciphers("kECDHEPSK")  # key agreed afresh per connection, authenticated by the shared key
    return context


def server_context_for(keys: Keys, holder: dict) -> ssl.SSLContext:
    """A context for one incoming connection that takes each identity's own secret; ``holder["identity"]`` says,
    once the handshake is done, which identity it was. An identity no one is let in by is answered with a key no
    one holds, so its handshake fails like a wrong secret's."""
    context = _psk_context(server=True)

    def key_for(identity: str) -> bytes:
        holder["identity"] = identity
        secret = keys.secret_for(identity)
        return _derive(secret) if secret else os.urandom(32)

    context.set_psk_server_callback(key_for)
    return context


def _context(secret: bytes, *, server: bool, identity: str = "") -> ssl.SSLContext:
    if not secret:
        raise ValueError("a shared secret is required; there is no default")
    if not hasattr(ssl.SSLContext, "set_psk_server_callback"):
        raise RuntimeError("this Python cannot do pre-shared-key TLS (needs Python 3.13 or later)")
    key = _derive(secret)
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER if server else ssl.PROTOCOL_TLS_CLIENT)
    context.maximum_version = ssl.TLSVersion.TLSv1_2  # the pre-shared-key callbacks are for TLS 1.2
    context.set_ciphers("kECDHEPSK")  # key agreed afresh per connection, authenticated by the shared key
    if server:
        context.set_psk_server_callback(lambda _identity: key)
    else:
        context.check_hostname = False
        context.verify_mode = ssl.CERT_NONE  # the key authenticates both ends; there are no certificates
        context.set_psk_client_callback(lambda _hint: (identity or "caller", key))
    return context


class _Link:
    """One encrypted connection, with frames in both directions."""

    def __init__(self, sock: ssl.SSLSocket, max_message: int) -> None:
        self.sock, self.max_message = sock, max_message
        self.sent = self.received = 0

    def _exactly(self, count: int) -> bytes:
        chunks, left = [], count
        while left:
            chunk = self.sock.recv(min(left, 1 << 20))
            if not chunk:
                raise TransportError("the other end closed the connection")
            chunks.append(chunk)
            left -= len(chunk)
        self.received += count
        return b"".join(chunks)

    def send(self, message) -> None:
        frame = wire.encode(message)
        self.sock.sendall(frame)
        self.sent += len(frame)

    def receive(self):
        return wire.read_frame(self._exactly, self.max_message)

    def other_end_gone(self) -> bool:
        """Has the other end closed, or sent something while we were the one
        talking? Either way it is no longer following along. Does not wait."""
        if self.sock.fileno() < 0:
            return True  # closed here already
        if not self.sock.pending() and not select.select([self.sock], [], [], 0)[0]:
            return False
        timeout = self.sock.gettimeout()
        try:
            self.sock.settimeout(0.05)
            self.sock.recv(1)
            return True
        except (ssl.SSLWantReadError, TimeoutError):
            return False  # bytes of the encryption layer only; nothing was said
        except (OSError, ssl.SSLError):
            return True
        finally:
            self.sock.settimeout(timeout)

    def close(self) -> None:
        try:
            self.sock.close()
        except OSError:
            pass

    def abort(self) -> None:
        """End it so that a thread waiting on it elsewhere wakes: see ``_wake``."""
        _wake(self.sock)


def _wake_by_shutting_down(sock) -> None:
    """Shut down and not closed: closing a connection another thread waits on left that thread waiting
    (measured on macOS over the encrypted connection: its full patience, every time, when the close came
    right after the shutdown). The thread that wakes closes it."""
    try:
        sock.shutdown(socket.SHUT_RDWR)
    except OSError:
        pass


def _wake_by_closing(sock) -> None:
    """On Windows a shutdown tells the other end and leaves a thread that is reading here waiting until
    the other end answers, which a device that froze never does; closing wakes it at once (measured: still
    waiting after 3 s, against woken within a millisecond)."""
    _wake_by_shutting_down(sock)  # the other end is still told
    try:
        sock.close()
    except OSError:
        pass


# How a thread waiting on a connection is woken from another thread differs by system; chosen once, here.
_wake = _wake_by_closing if sys.platform == "win32" else _wake_by_shutting_down
