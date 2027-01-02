"""An HTTP server that has its port to itself.

The library's HTTP server binds with ``SO_REUSEADDR``. On macOS and Linux that only lets a server start again on a
port whose last connections are still closing. On Windows it lets a second program bind a port that another is
listening on, and requests then go to either one. A second Fjotur host on the same machine, or any other program, would
take some of the page's or the LLM entry's requests without either one saying anything. So on Windows the port is
bound with ``SO_EXCLUSIVEADDRUSE``: while this server listens, no one else can bind it, and if someone already has,
binding here fails.
"""

from __future__ import annotations

import socket
import sys
from http.server import ThreadingHTTPServer


class OwnPortServer(ThreadingHTTPServer):
    allow_reuse_address = sys.platform != "win32"

    def server_bind(self) -> None:
        if sys.platform == "win32":
            self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        super().server_bind()

    def handle_error(self, request, client_address) -> None:
        """A client that went away while it was answered (a closed tab, a program stopped) is nothing gone wrong here:
        the library wrote a whole trace of it into the log. Anything else is said as it was."""
        if not isinstance(sys.exc_info()[1], (ConnectionError, TimeoutError)):
            super().handle_error(request, client_address)
