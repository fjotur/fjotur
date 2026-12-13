"""Hugging Face as a source of pinned files: ``<base>/<repo>/resolve/<revision>/<path>``, asked from an offset with HTTP
Range. Public files only: no token is sent, so a model that needs a login is refused by the site, and said so."""

from __future__ import annotations

import urllib.error
import urllib.request
from typing import Callable, Iterator

from .fetch import CHUNK, FetchError

BASE = "https://huggingface.co"
TIMEOUT_S = 60.0


class HuggingFace:
    def __init__(self, repo: str, revision: str, *, base: str = BASE, opener: Callable = urllib.request.urlopen, timeout: float = TIMEOUT_S):
        self.repo, self.revision, self._base, self._open, self._timeout = repo, revision, base.rstrip("/"), opener, timeout
        self.name = f"{self._base}/{repo}@{revision[:12]}"

    def url(self, path: str) -> str:
        return f"{self._base}/{self.repo}/resolve/{self.revision}/{path}"

    def read(self, path: str, offset: int) -> Iterator[bytes]:
        request = urllib.request.Request(self.url(path), headers={"User-Agent": "fjotur"})
        if offset:
            request.add_header("Range", f"bytes={offset}-")
        try:
            response = self._open(request, timeout=self._timeout)
        except urllib.error.HTTPError as e:
            if e.code in (401, 403):
                raise FetchError(f"{self.repo} asks for a login to download {path} (HTTP {e.code}); only public models are downloaded") from e
            if e.code == 404:
                raise FetchError(f"{self.repo} has no {path} at {self.revision[:12]}") from e
            if e.code == 416:  # asked past the end: nothing more to give
                return
            raise OSError(f"HTTP {e.code} for {path}") from e
        with response:
            skip = offset if offset and getattr(response, "status", 200) == 200 else 0  # a server that ignored the range
            while chunk := response.read(CHUNK):
                if skip:
                    dropped = min(skip, len(chunk))
                    chunk, skip = chunk[dropped:], skip - dropped
                    if not chunk:
                        continue
                yield chunk
