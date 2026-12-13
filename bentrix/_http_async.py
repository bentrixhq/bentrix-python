"""**The asynchronous transport's HTTP**: one request, one connection, ``Connection: close``, over ``asyncio`` streams and the standard library only -
so the package keeps no dependency. HTTP/1.1 written by hand, as the blocking client's urllib and the Rust client's sockets already do between them:
the request line and headers out, the status line and headers back, then a body read as the response says (``Content-Length``, chunked, or until the
server closes), whole (``read``) or a line at a time (``readline``, for an event stream).

What a response *means* is not decided here - that is ``_wire.py``'s, one copy for both transports. An address behind a proxy (``HTTP_PROXY``) is not
honoured as urllib honours it: loopback never is proxied, and for a remote address the README says so.
"""

from __future__ import annotations

import asyncio
import urllib.parse
from typing import Any, Dict, Tuple

from ._errors import BentrixError

_LIMIT = 1 << 20  # the longest line (a status line, a header, an event) read


class Body:
    """A response's body, read as the response says it is framed."""

    def __init__(self, reader: asyncio.StreamReader, headers: Dict[str, str]) -> None:
        self._reader = reader
        self._buf = b""
        encoding = headers.get("transfer-encoding", "").lower()
        if "chunked" in encoding:
            self._mode, self._left = "chunked", 0
        elif "content-length" in headers:
            try:
                self._mode, self._left = "length", int(headers["content-length"])
            except ValueError:
                raise BentrixError("the response's Content-Length is not a number") from None
        else:
            self._mode, self._left = "close", 0
        self._done = self._mode == "length" and self._left == 0

    async def _more(self) -> bool:
        """Read more of the body into the buffer; ``False`` at its end."""
        if self._done:
            return False
        if self._mode == "close":
            data = await self._reader.read(65536)
            if not data:
                self._done = True
                return False
            self._buf += data
            return True
        if self._mode == "length":
            data = await self._reader.read(min(65536, self._left))
            if not data:
                raise BentrixError("the connection closed before the whole body arrived")
            self._buf += data
            self._left -= len(data)
            self._done = self._left == 0
            return True
        if self._left == 0:  # chunked: the size line of the next chunk
            size_line = await self._reader.readline()
            if not size_line:
                raise BentrixError("the connection closed inside a chunked body")
            try:
                size = int(size_line.split(b";", 1)[0].strip() or b"0", 16)
            except ValueError:
                raise BentrixError("a chunk size is not a hexadecimal number") from None
            if size == 0:
                while (await self._reader.readline()).strip():  # the trailers, up to the blank line
                    pass
                self._done = True
                return False
            self._left = size
        data = await self._reader.read(min(65536, self._left))
        if not data:
            raise BentrixError("the connection closed inside a chunk")
        self._buf += data
        self._left -= len(data)
        if self._left == 0:
            await self._reader.readexactly(2)  # the CRLF after a chunk
        return True

    async def read(self) -> bytes:
        """The rest of the body."""
        while await self._more():
            pass
        out, self._buf = self._buf, b""
        return out

    async def readline(self) -> bytes:
        """The next line of the body, its line end included; ``b""`` at the end."""
        while b"\n" not in self._buf:
            if not await self._more():
                break
        at = self._buf.find(b"\n")
        end = len(self._buf) if at < 0 else at + 1
        line, self._buf = self._buf[:end], self._buf[end:]
        return line


class Exchange:
    """One request sent and its response's head read: ``status``, ``headers`` (names in lower case) and ``body``. ``close()`` ends the connection."""

    def __init__(self, status: int, headers: Dict[str, str], body: Body, writer: asyncio.StreamWriter) -> None:
        self.status = status
        self.headers = headers
        self.body = body
        self._writer = writer

    def close(self) -> None:
        self._writer.close()


def _split(url: str) -> Tuple[str, str, int, str, bool]:
    parts = urllib.parse.urlsplit(url)
    if parts.scheme not in ("http", "https") or not parts.hostname:
        raise BentrixError(f"{url!r} is not an http or https address")
    secure = parts.scheme == "https"
    port = parts.port or (443 if secure else 80)
    path = (parts.path or "/") + (f"?{parts.query}" if parts.query else "")
    host = parts.hostname
    authority = host if parts.port is None else f"{host}:{parts.port}"
    return host, authority, port, path, secure


async def post(url: str, headers: Dict[str, str], body: bytes) -> Exchange:
    """**Send one POST** and read the response's status line and headers. The caller reads the body and closes the exchange; a call cancelled
    in between leaves nothing open (the ``finally`` of the caller closes it)."""
    host, authority, port, path, secure = _split(url)
    ssl_context: Any = None
    if secure:
        import ssl  # only for an https address: loopback, the usual one, never needs it

        ssl_context = ssl.create_default_context()
    reader, writer = await asyncio.open_connection(host, port, ssl=ssl_context, limit=_LIMIT)
    try:
        head = [f"POST {path} HTTP/1.1", f"Host: {authority}"]
        head += [f"{k}: {v}" for k, v in headers.items()]
        head += [f"Content-Length: {len(body)}", "Connection: close", "", ""]
        writer.write("\r\n".join(head).encode("utf-8") + body)
        await writer.drain()
        status_line = await reader.readline()
        parts = status_line.decode("latin-1").split(" ", 2)
        if len(parts) < 2 or not parts[0].startswith("HTTP/") or not parts[1].isdigit():
            raise BentrixError(f"{url} answered something that is not HTTP")
        status = int(parts[1])
        received: Dict[str, str] = {}
        while True:
            line = (await reader.readline()).decode("latin-1").rstrip("\r\n")
            if line == "":
                break
            name, _, value = line.partition(":")
            received[name.strip().lower()] = value.strip()
        return Exchange(status, received, Body(reader, received), writer)
    except BaseException:
        writer.close()
        raise
