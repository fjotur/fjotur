"""Fjotur: your own computers, pooled. Splitting model inference into chunks that different devices can run."""

import os as _os
import sys as _sys

from . import names as _names

# Every process Fjotur.app starts on macOS (the host, its units, its jobs) finds the other machines by their
# ``.local`` names through the app (``names``); elsewhere this does nothing.
_names.install(_os.environ, _sys.platform)
