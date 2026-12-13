"""**The asynchronous client**: the second transport under the one wire (``_wire.py``) - ``asyncio`` streams (``_http_async.py``) where the blocking client
(``_runtime.py``) has ``urllib``, ``asyncio.sleep`` where it has ``time.sleep``, async generators where it has generators. It decides nothing about what a
request is or what an answer means: every retry, every page, every job state is the wire's, so the two cannot answer differently.

**Nothing is held between calls** (as in the blocking client): each call is its own connection, so there is no pool, no session and no background task, and
``aclose`` and ``async with`` release nothing - they exist for symmetry and for the day a connection is kept. An ``AsyncClient`` belongs to the event loop it
was first used on.

**Cancellation.** Cancelling the task that awaits a call (``task.cancel()``, ``asyncio.timeout``, ``asyncio.wait_for``) raises ``CancelledError`` at the await and
closes the call's connection; nothing here swallows it. **A cancelled or timed-out call is never sent again, and may have been carried out**: when the request
left the socket Bentrix may have run it, an order may be in the book, and the client cannot know and does not guess - read the book. The one automatic resend is the
one the blocking client has: an answer that says *busy*, which by the server's word ran nothing. Every call is bounded by the client's ``timeout`` (seconds) and runs
out as the builtin ``TimeoutError``, on every supported Python. Cancelling the task that awaits a job does not cancel the job; ``await job.cancel()`` does.

**Several calls at once.** ``asyncio.gather`` over one client is safe; at most ``MAX_IN_FLIGHT`` requests of one client are in flight and the next waits (Bentrix answers
*busy* to a flood, and a wait here is cheaper than ten resends).
"""

from __future__ import annotations

import asyncio
import itertools
import warnings
from typing import Any, AsyncIterator, Callable, Dict, Generic, Optional, TypeVar

from . import _http_async, _wire
from ._errors import IncompatibleCatalogue, RpcError, ToolError

T = TypeVar("T")

#: At most this many requests of one client are in flight; the next waits.
MAX_IN_FLIGHT = 8

__all__ = ["AsyncClient", "AsyncJob", "MAX_IN_FLIGHT"]


class AsyncJob(Generic[T]):
    """A long operation. ``await wait()`` returns the typed result; the person may have to act in Bentrix's own window first (the job then reports
    ``awaiting_person``)."""

    def __init__(self, client: "AsyncClient", handle: Optional[str], parse: Callable[[Any], T], result: Any = None) -> None:
        self._c = client
        self.handle = handle
        self._parse = parse
        self._result = result
        self._done = handle is None

    async def status(self) -> Dict[str, Any]:
        if self.handle is None:
            return {"status": "completed"}
        return await self._c.call("job_get", {"job": self.handle})

    async def cancel(self) -> None:
        if self.handle is not None:
            await self._c.call("job_cancel", {"job": self.handle})

    async def wait(self, timeout: Optional[float] = None, poll: float = 0.5) -> T:
        loop = asyncio.get_running_loop()
        deadline = None if timeout is None else loop.time() + timeout
        while not self._done:
            st = await self.status()
            self._done, done = _wire.job_step(self.handle, st, self._parse)
            if self._done:
                self._result = done
            else:
                if deadline is not None and loop.time() >= deadline:
                    raise _wire.job_timeout(self.handle, st)
                await asyncio.sleep(poll)
        return self._result

    async def result(self, timeout: Optional[float] = None) -> T:
        """The job's result, waiting at most ``timeout`` seconds (``None``: as long as it takes) - :meth:`wait` under the standard library's word."""
        return await self.wait(timeout)


class AsyncClient:
    """One Bentrix endpoint, asynchronously. Subclassed by the generated ``AsyncBentrix``."""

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
        self._check_version = check_version
        self._ids = itertools.count(1)
        self._server_catalogue: Optional[str] = None
        self._slots: Optional[asyncio.Semaphore] = None  # made on the loop of the first call

    def __repr__(self) -> str:  # the token is a bearer credential
        return f"<{type(self).__name__} {self.url} catalogue {self.catalogue_version}>"

    async def aclose(self) -> None:
        """Nothing is held open between calls; kept so a client can be used in ``async with``."""

    async def __aenter__(self) -> "AsyncClient":
        return self

    async def __aexit__(self, *exc: Any) -> None:
        await self.aclose()

    # --- the wire ----------------------------------------------------------------------------------

    async def _rpc(self, method: str, params: Dict[str, Any], name: Optional[str] = None, timeout: Optional[float] = None) -> Dict[str, Any]:
        """One request, sent again while Bentrix answers *busy*: it ran nothing, so an order is never sent twice by this. A call cancelled or
        timed out is never sent again."""
        attempt = 0
        while True:
            try:
                return await self._rpc_once(method, params, name, timeout)
            except RpcError as e:
                wait = _wire.busy_wait(e, attempt)
                if wait is None:
                    raise
                await asyncio.sleep(wait)
                attempt += 1

    async def _rpc_once(self, method: str, params: Dict[str, Any], name: Optional[str], timeout: Optional[float]) -> Dict[str, Any]:
        if self._slots is None:
            self._slots = asyncio.Semaphore(MAX_IN_FLIGHT)
        allowance = timeout or self._timeout
        async with self._slots:
            try:
                return await asyncio.wait_for(self._exchange(method, params, name), allowance)
            except asyncio.TimeoutError:
                # 3.9 and 3.10 raise their own class from wait_for; the builtin is what every Python's caller catches.
                what = f"{method} {name}" if name else method
                raise TimeoutError(f"{what} did not answer in {allowance:g} s; it may have been carried out - read the book") from None

    async def _exchange(self, method: str, params: Dict[str, Any], name: Optional[str]) -> Dict[str, Any]:
        rid = next(self._ids)
        headers, body = _wire.build_request(method, params, name, self._token, rid)
        exchange = await _http_async.post(self.url, headers, body)
        try:
            if exchange.status >= 400:
                raise _wire.error_from(await exchange.body.read(), exchange.status)
            if _wire.is_event_stream(exchange.headers.get("content-type", "")):
                decoder = _wire.SseDecoder(rid)
                while True:
                    line = await exchange.body.readline()
                    if not line:
                        raise decoder.end()
                    message = decoder.feed(line)
                    if message is not None:
                        break
            else:
                message = _wire.message_of_body(await exchange.body.read())
        finally:
            exchange.close()
        return _wire.result_of(message)

    # --- tools -------------------------------------------------------------------------------------

    async def call(self, name: str, required: Dict[str, Any], optional: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """Call a tool; ``None`` arguments are left out so the server's own default applies."""
        args = _wire.tool_args(required, optional)
        res = await self._rpc("tools/call", {"name": name, "arguments": args}, name=name, timeout=_wire.request_timeout(self._timeout, args))
        return _wire.tool_value(name, res)

    async def call_job(
        self,
        name: str,
        required: Dict[str, Any],
        optional: Optional[Dict[str, Any]],
        parse: Callable[[Any], T],
    ) -> "AsyncJob[T]":
        raw = await self.call(name, required, optional)
        handle = _wire.job_handle(raw)
        if handle is not None:
            return AsyncJob(self, handle, parse)
        return AsyncJob(self, None, parse, result=parse(raw))

    # --- resources ---------------------------------------------------------------------------------

    async def read_resource(
        self, template: str, required: Dict[str, Any], optional: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        return await self._read_uri(_wire.expand_template(template, required, optional, arm=False))

    async def _read_uri(self, uri: str) -> Dict[str, Any]:
        return _wire.resource_json(uri, await self._rpc("resources/read", {"uri": uri}, name=uri))

    async def read_pages(
        self,
        template: str,
        required: Dict[str, Any],
        optional: Optional[Dict[str, Any]],
        parse: Callable[[Any], T],
    ) -> AsyncIterator[T]:
        """Every page of a cursor-paged resource: ``next`` is the URI of the following page. Leaving the loop early closes the generator."""
        uri: Optional[str] = _wire.expand_template(template, required, optional, arm=False)
        while uri:
            page = await self._read_uri(uri)
            yield parse(page)
            uri = _wire.next_uri(page)

    async def watch(
        self,
        template: str,
        required: Dict[str, Any],
        optional: Optional[Dict[str, Any]],
        parse: Callable[[Any], T],
        after: Optional[str],
        timeout_ms: int,
    ) -> AsyncIterator[T]:
        """Items of a stream, forever: ``wait_for`` long-polls and a page is ``{items, next}``. A call answered ``busy`` or ``expired`` is asked
        again rather than ending the stream; a page saying ``rewound`` ends it with ``Rewound``. The cursor moves only when a page has arrived whole,
        so a stream stopped anywhere can be opened again from ``after=`` with nothing lost and nothing twice."""
        uri = _wire.expand_template(template, required, optional, arm=False)
        cursor = after
        while True:
            attempt = 0
            while True:
                try:
                    page = await self.call("wait_for", {"uri": uri, "timeout_ms": timeout_ms}, {"after": cursor})
                    break
                except ToolError as e:
                    pause = _wire.passing_pause(e, attempt)
                    if pause is None:
                        raise
                    await asyncio.sleep(pause)
                    attempt += 1
            read = _wire.watch_page(page, uri, cursor)
            for item in read.items:
                yield parse(item)
            cursor = read.cursor
            if read.rewound is not None:
                raise read.rewound

    # --- the catalogue contract --------------------------------------------------------------------

    async def server_catalogue_version(self) -> str:
        """The catalogue version the server reports: ``server/discover``'s ``_meta``, else the ``agent_whoami`` tool."""
        if self._server_catalogue is None:
            version = _wire.catalogue_version_of(await self._rpc("server/discover", {}))
            if version is None:
                version = (await self.call("agent_whoami", {})).get("catalogue_version")
            if not isinstance(version, str):
                raise IncompatibleCatalogue("the server does not report its catalogue version")
            self._server_catalogue = version
        return self._server_catalogue

    async def verify_catalogue(self) -> None:
        """Refuse a server on another major line; warn about one that is a minor ahead."""
        warning = _wire.catalogue_check(await self.server_catalogue_version(), self.catalogue_version)
        if warning is not None:
            warnings.warn(warning, RuntimeWarning, stacklevel=3)
