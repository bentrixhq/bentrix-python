"""The hand-written half of the Bentrix SDK: the connection and everything that does not change
when a capability is added.

It speaks MCP revision 2026-07-28 over Streamable HTTP with the standard library only: every request is
its own POST carrying the protocol version, the client's identity and its (empty) capabilities in
``_meta``; there is no session and no ``initialize``. The typed surface -- one method per operation,
one reader per resource, one iterator per event, one dataclass per document -- is ``_generated.py``,
written from the capability catalogue; it subclasses :class:`Client` and passes its compiled-in
``CATALOGUE_VERSION`` to it.

Why not the official ``mcp`` package: its client is asynchronous and built around a session, and pulls
an HTTP stack and a validation library; this surface is one synchronous POST per call and a script
should be able to ``pip install`` it with nothing else. (Whether the package speaks 2026-07-28 yet is
UNVERIFIED here; the wire below is the revision's own text.)

The client declares NO optional capability (no elicitation, no tasks), so the server answers with the
tools-only fallbacks: a question for the person is asked in Bentrix's own window, and a long operation
returns a ``{"job": handle}`` that :class:`Job` polls.
"""

from __future__ import annotations

import itertools
import socket
import time
import urllib.error
import urllib.parse
import urllib.request
import warnings
from typing import Any, Callable, Dict, Generic, Iterator, Optional, TypeVar

from . import _wire
from ._errors import (  # noqa: F401 - the names `from bentrix._runtime import ...` has always found here
    BentrixError,
    Error,
    IncompatibleCatalogue,
    InputRequired,
    JobFailed,
    Rewound,
    RpcError,
    ToolError,
)
from ._wire import (  # noqa: F401
    BUSY,
    BUSY_RETRIES,
    BUSY_WAIT_MAX_S,
    CLIENT_NAME,
    CLIENT_VERSION,
    LONG_POLL_MARGIN_S,
    PROTOCOL_VERSION,
    busy_wait_s,
    expand_template,
    plain,
)

T = TypeVar("T")

# The names this module held before the wire was split out, kept for the tests and any program that reached for them.
_header_value = _wire.header_value
_request_timeout = _wire.request_timeout
_parse_version = _wire.parse_version

__all__ = [
    "BentrixError", "RpcError", "ToolError", "InputRequired", "IncompatibleCatalogue", "JobFailed",
    "Client", "Job", "plain", "identity", "deprecated", "expand_template",
]


#: **This computer is dialled directly.** ``urllib`` takes a proxy from the environment (``HTTP_PROXY``) or, on Windows, from the system's settings,
#: and asks it for 127.0.0.1 too: the token - and the pairing's secret - went to the proxy, and the call failed there.
_direct = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def dial(req: urllib.request.Request, timeout: float) -> Any:
    """Send ``req``: straight to an address of this computer, and as ``urllib`` finds its way to any other."""
    opener = _direct.open if _wire.is_loopback(req.full_url) else urllib.request.urlopen
    return opener(req, timeout=timeout)


def _ran_out(e: BaseException) -> bool:
    """Whether ``e`` is a call that ran out of time: the socket's own error (``socket.timeout`` before Python 3.10), or urllib's around it."""
    return isinstance(e, (TimeoutError, socket.timeout)) or isinstance(getattr(e, "reason", None), (TimeoutError, socket.timeout))


def identity(x: T) -> T:
    return x


def deprecated(name: str, since: str) -> None:
    warnings.warn(
        f"{name} is deprecated since catalogue {since}; see its description for what replaces it",
        DeprecationWarning,
        stacklevel=3,
    )


class Job(Generic[T]):
    """A long operation. ``wait()`` returns the typed result; the person may have to act in Bentrix's
    own window first (the job then reports ``awaiting_person``)."""

    def __init__(self, client: "Client", handle: Optional[str], parse: Callable[[Any], T], result: Any = None) -> None:
        self._c = client
        self.handle = handle
        self._parse = parse
        self._result = result
        self._done = handle is None

    def status(self) -> Dict[str, Any]:
        if self.handle is None:
            return {"status": "completed"}
        return self._c.call("job_get", {"job": self.handle})

    def cancel(self) -> None:
        if self.handle is not None:
            self._c.call("job_cancel", {"job": self.handle})

    def wait(self, timeout: Optional[float] = None, poll: float = 0.5) -> T:
        deadline = None if timeout is None else time.monotonic() + timeout
        while not self._done:
            st = self.status()
            self._done, done = _wire.job_step(self.handle, st, self._parse)
            if self._done:
                self._result = done
            else:
                if deadline is not None and time.monotonic() >= deadline:
                    raise _wire.job_timeout(self.handle, st)
                time.sleep(poll)
        return self._result

    def result(self, timeout: Optional[float] = None) -> T:
        """The job's result, waiting at most ``timeout`` seconds (``None``: as long as it takes) - ``concurrent.futures.Future.result``'s word for :meth:`wait`."""
        return self.wait(timeout)


class Client:
    """One Bentrix endpoint. Subclassed by the generated ``Bentrix``."""

    def __init__(
        self,
        url: str,
        token: str,
        *,
        catalogue_version: str,
        timeout: float = 60.0,
        check_version: bool = True,
    ) -> None:
        self.url = url
        self._token = token
        self._timeout = timeout
        self.catalogue_version = catalogue_version
        self._ids = itertools.count(1)
        self._server_catalogue: Optional[str] = None
        if check_version:
            self.verify_catalogue()

    def __repr__(self) -> str:  # the token is a bearer credential
        return f"<{type(self).__name__} {self.url} catalogue {self.catalogue_version}>"

    def close(self) -> None:
        """Nothing is held open between calls; kept so a client can be used in ``with``."""

    def __enter__(self) -> "Client":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    # --- the wire --------------------------------------------------------------------------------

    def _rpc(self, method: str, params: Dict[str, Any], name: Optional[str] = None, timeout: Optional[float] = None) -> Dict[str, Any]:
        """One request, sent again while Bentrix answers *busy* (``BUSY``): it ran nothing, so an order
        is never sent twice by this."""
        attempt = 0
        while True:
            try:
                return self._rpc_once(method, params, name, timeout)
            except RpcError as e:
                wait = _wire.busy_wait(e, attempt)
                if wait is None:
                    raise
                time.sleep(wait)
                attempt += 1

    def _rpc_once(self, method: str, params: Dict[str, Any], name: Optional[str] = None, timeout: Optional[float] = None) -> Dict[str, Any]:
        rid = next(self._ids)
        headers, body = _wire.build_request(method, params, name, self._token, rid)
        req = urllib.request.Request(self.url, data=body, headers=headers, method="POST")
        allowance = timeout or self._timeout
        try:
            try:
                resp = dial(req, allowance)
            except urllib.error.HTTPError as e:
                raw = e.read()
                raise _wire.error_from(raw, e.code) from None
            with resp:
                if _wire.is_event_stream(resp.headers.get("Content-Type", "")):
                    message = self._read_sse(resp, rid)
                else:
                    message = _wire.message_of_body(resp.read())
        except OSError as e:
            if _ran_out(e):
                raise _wire.timed_out(f"{method} {name}" if name else method, allowance) from None
            raise
        return _wire.result_of(message)

    @staticmethod
    def _read_sse(resp: Any, rid: int) -> Dict[str, Any]:
        """The final response on a request-scoped stream; notifications before it are ignored."""
        decoder = _wire.SseDecoder(rid)
        while True:
            line = resp.readline()
            if not line:
                raise decoder.end()
            message = decoder.feed(line)
            if message is not None:
                return message

    # --- tools -----------------------------------------------------------------------------------

    def call(self, name: str, required: Dict[str, Any], optional: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """Call a tool; ``None`` arguments are left out so the server's own default applies."""
        args = _wire.tool_args(required, optional)
        res = self._rpc("tools/call", {"name": name, "arguments": args}, name=name, timeout=_wire.request_timeout(self._timeout, args))
        return _wire.tool_value(name, res)

    def call_job(
        self,
        name: str,
        required: Dict[str, Any],
        optional: Optional[Dict[str, Any]],
        parse: Callable[[Any], T],
    ) -> "Job[T]":
        raw = self.call(name, required, optional)
        handle = _wire.job_handle(raw)
        if handle is not None:
            return Job(self, handle, parse)
        return Job(self, None, parse, result=parse(raw))

    # --- resources -------------------------------------------------------------------------------

    def read_resource(
        self, template: str, required: Dict[str, Any], optional: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        return self._read_uri(expand_template(template, required, optional))

    def _read_uri(self, uri: str) -> Dict[str, Any]:
        return _wire.resource_json(uri, self._rpc("resources/read", {"uri": uri}, name=uri))

    def read_pages(
        self,
        template: str,
        required: Dict[str, Any],
        optional: Optional[Dict[str, Any]],
        parse: Callable[[Any], T],
    ) -> Iterator[T]:
        """Every page of a cursor-paged resource: ``next`` is the URI of the following page."""
        uri: Optional[str] = expand_template(template, required, optional)
        while uri:
            page = self._read_uri(uri)
            yield parse(page)
            uri = _wire.next_uri(page)

    def watch(
        self,
        template: str,
        required: Dict[str, Any],
        optional: Optional[Dict[str, Any]],
        parse: Callable[[Any], T],
        after: Optional[str],
        timeout_ms: int,
    ) -> Iterator[T]:
        """Items of a stream, forever: ``wait_for`` long-polls and a page is ``{items, next}``.

        A call answered ``busy`` or ``expired`` is asked again (five times, half a second apart) rather
        than ending the stream; a page saying ``rewound`` ends it with :class:`Rewound`, carrying the
        cursor to read on from, so nothing is handed twice unsaid (the strict audit of 2026-11-04, S3)."""
        timeout_ms = _wire.watch_wait(timeout_ms)
        uri = expand_template(template, required, optional)
        cursor = after
        while True:
            attempt = 0
            while True:
                try:
                    page = self.call("wait_for", {"uri": uri, "timeout_ms": timeout_ms}, {"after": cursor})
                    break
                except ToolError as e:
                    pause = _wire.passing_pause(e, attempt)
                    if pause is None:
                        raise
                    time.sleep(pause)
                    attempt += 1
            read = _wire.watch_page(page, uri, cursor)
            for item in read.items:
                yield parse(item)
            cursor = read.cursor
            if read.rewound is not None:
                raise read.rewound

    # --- the catalogue contract ------------------------------------------------------------------

    def server_catalogue_version(self) -> str:
        """The catalogue version the server reports: ``server/discover``'s ``_meta``, else the
        ``agent_whoami`` tool."""
        if self._server_catalogue is None:
            version = _wire.catalogue_version_of(self._rpc("server/discover", {}))
            if version is None:
                version = self.call("agent_whoami", {}).get("catalogue_version")
            if not isinstance(version, str):
                raise IncompatibleCatalogue("the server does not report its catalogue version")
            self._server_catalogue = version
        return self._server_catalogue

    def verify_catalogue(self) -> None:
        """Refuse a server on another major line; warn about one that is a minor ahead."""
        warning = _wire.catalogue_check(self.server_catalogue_version(), self.catalogue_version)
        if warning is not None:
            warnings.warn(warning, RuntimeWarning, stacklevel=3)
