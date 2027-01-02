"""How files are fetched from the sites outside: over HTTPS, with the site's certificate checked against the roots the
system trusts.

On Windows the system itself does that check (``truststore``). A new Windows holds few of the roots it trusts and fetches
another the first time one of its own programs meets it; Python's check only reads those already there, so on a machine
nobody has browsed from yet it refused sites that are in order. No check is left out: a certificate Windows does not
trust, or one for another name, is refused as before."""

from __future__ import annotations

import functools
import os
import ssl
import sys
import urllib.request
from typing import Callable, Mapping


def opener(system: str = sys.platform, environ: Mapping[str, str] = os.environ) -> Callable:
    """What opens a URL, called as ``urllib.request.urlopen`` is. Where the owner names certificates of their own
    (``SSL_CERT_FILE``, ``SSL_CERT_DIR``), Python's own check goes on being used, which reads them."""
    if system != "win32" or environ.get("SSL_CERT_FILE") or environ.get("SSL_CERT_DIR"):
        return urllib.request.urlopen
    import truststore

    return functools.partial(urllib.request.urlopen, context=truststore.SSLContext(ssl.PROTOCOL_TLS_CLIENT))
