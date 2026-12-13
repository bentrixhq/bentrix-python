"""**Bentrix, asynchronously** - ``bentrix.connect_async`` and ``bentrix.AsyncBentrix``: the application open on this computer, over ``asyncio``.

    import asyncio, bentrix

    async def main():
        async with bentrix.connect_async() as bx:           # finds the running Bentrix, pairs, connects
            bench = await bx.bench()
            answer = await bench.buy(0.1, sl=2300.0)
            for p in await bench.positions():
                print(p.ticket, p.profit)
            async for fired in bx.tools.alerts.log():        # a stream: one item as each alert fires
                print(fired)

    asyncio.run(main())

It is the blocking object's twin, member for member, with only this different: what is a property there (``bench.positions``) is a method here
(``await bench.positions()``), what is iterated there (``for x in ...``) is iterated with ``async for``, and ``with`` is ``async with``. There is no
``open_async``: the engine in this process is computation, not waiting, and an asynchronous face on it would only hide a blocked event loop (a program that
wants both uses ``asyncio.to_thread`` itself).

**A cancelled or timed-out call is never sent again, and may have been carried out**: read the book (``await bench.positions()``) before sending an order again.
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any, Awaitable, Callable, Dict, Generator, List, Optional, Union

from ._bench_async import AsyncBench
from ._discovery import current_agents_dir, default_name, is_remote_key, key_of, open_link, pair_async, read_endpoint, read_secret
from ._errors import Error, ToolError  # noqa: F401
from ._generated_async import AsyncTools

__all__ = ["AsyncBentrix", "AsyncBench", "connect_async"]


def _every_bench(state: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Every workbench of a ``get_state``: a laboratory's, then a REAL account's (paper among them)."""
    return [b for area in ("laboratories", "accounts") for home in state.get(area, []) for b in home.get("benches", [])]


class AsyncBentrix:
    """**Bentrix through the asynchronous connection** (module doc) - ``await bentrix.connect_async()`` answers one."""

    def __init__(self, client: AsyncTools, raise_refusals: bool = False) -> None:
        self._client = client
        self.raise_refusals = raise_refusals

    def __repr__(self) -> str:
        return f"<AsyncBentrix {self._client.url}>"

    # the door
    async def call(self, tool: str, args: Optional[Dict[str, Any]] = None, optional: Optional[Dict[str, Any]] = None, /, **kw: Any) -> Any:
        """One tool by name, its arguments as keywords or as one dict; its answer, or its refusal raised as ``bentrix.Error``. An ``AsyncBench`` is taken
        wherever a tool takes a workbench's address."""
        given = {**(args or {}), **{k: v for k, v in (optional or {}).items() if v is not None}, **kw}
        for v in given.values():
            if isinstance(v, AsyncBench):
                # Armed on its first use, as its own members arm it. **A refusal to arm is not the tool's**: a sealed part is still what ``bench_unseal`` is called on.
                try:
                    await v._arm_()
                except Error:
                    pass
        wire = {k: (v.uri if isinstance(v, AsyncBench) else v) for k, v in given.items() if v is not None}
        return await self._client.call(tool, wire)

    async def read(self, uri: str) -> Any:
        """One resource by its URI, as ``resources/read`` answers it."""
        return await self._client.call("resource_read", {"uri": uri})

    @property
    def tools(self) -> AsyncTools:
        """The generated typed methods by domain: ``await bx.tools.trade.order_market(...)``; a stream is ``async for x in bx.tools.alerts.log()``."""
        return self._client

    # the workspace
    async def laboratories(self) -> List[Dict[str, Any]]:
        return (await self.call("get_state")).get("laboratories", [])

    async def benches(self) -> List[AsyncBench]:
        """Every workbench, in the rail's order: the laboratories', then a REAL account's (paper among them)."""
        return [AsyncBench(self, b["uri"], b.get("name")) for b in _every_bench(await self.call("get_state"))]

    async def bench(self, name: Optional[str] = None) -> AsyncBench:
        """**A workbench**: the one named (its name or its address), else the selected one, else the first."""
        state = await self.call("get_state")
        every = _every_bench(state)
        if name is not None:
            for b in every:
                if name in (b.get("uri"), b.get("name")):
                    return AsyncBench(self, b["uri"], b.get("name"))
            raise Error(f"no workbench is named {name!r}; there are {', '.join(repr(b.get('name')) for b in every) or 'none'}")
        selected = state.get("selected")
        for b in every:
            if selected and b.get("uri") == selected:
                return AsyncBench(self, b["uri"], b.get("name"))
        if not every:
            raise Error("the workspace holds no workbench")
        return AsyncBench(self, every[0]["uri"], every[0].get("name"))

    async def aclose(self) -> None:
        """Nothing is held open between calls; kept so a connection can be used in ``async with``."""
        await self._client.aclose()

    def __getattr__(self, name: str) -> Any:
        """The generated client's own names (``workspace``, ``trade`` and the other domains, ``call_job``, ``watch``, ``read_resource``)."""
        if name.startswith("_"):
            raise AttributeError(name)
        client = self.__dict__.get("_client")
        if client is not None and hasattr(client, name):
            return getattr(client, name)
        raise AttributeError(f"'AsyncBentrix' object has no attribute {name!r}")

    async def __aenter__(self) -> "AsyncBentrix":
        return self

    async def __aexit__(self, *exc: Any) -> None:
        await self.aclose()


class _Connecting:
    """What ``connect_async`` answers: awaited it is the connection (``bx = await bentrix.connect_async()``), entered it is the connection too
    (``async with bentrix.connect_async() as bx``), the shape ``aiosqlite.connect`` and ``websockets.connect`` have."""

    def __init__(self, make: Callable[[], Awaitable[AsyncBentrix]]) -> None:
        self._make = make
        self._bx: Optional[AsyncBentrix] = None

    def __await__(self) -> Generator[Any, None, AsyncBentrix]:
        return self._make().__await__()

    async def __aenter__(self) -> AsyncBentrix:
        self._bx = await self._make()
        return self._bx

    async def __aexit__(self, *exc: Any) -> None:
        if self._bx is not None:
            await self._bx.aclose()


def connect_async(
    url: Optional[str] = None,
    token: Optional[str] = None,
    *,
    agents_folder: Optional[Union[str, Path]] = None,
    name: Optional[str] = None,
    timeout: float = 60.0,
    raise_refusals: bool = False,
    check_version: bool = True,
    key: Optional[str] = None,
) -> _Connecting:
    """**Open a connection, asynchronously**, with exactly ``connect``'s arguments (and ``timeout``, seconds, each call's allowance).

    * ``connect_async(url, token)`` uses exactly what it is given and reads no file.
    * ``connect_async()`` finds the running application through ``endpoint.json`` in Bentrix's agents folder, pairs with it using ``local.secret`` under ``name``
      (default: ``BENTRIX_AGENT_NAME``, else this script's name) and connects with the token it gets. It raises ``NotRunning`` when there is no live
      application and ``PairingRefused`` when the application says no.
    * ``connect_async(url)`` pairs with that endpoint; ``connect_async(token=...)`` finds the endpoint only.
    * ``connect_async(key="bxk_...")`` (or ``BENTRIX_AGENT_KEY``) presents a key made on this computer: the key is the bearer, nothing is paired.

    Awaited, or entered with ``async with``, it answers the ``AsyncBentrix``."""
    folder = Path(agents_folder) if agents_folder is not None else None

    async def make() -> AsyncBentrix:
        nonlocal url, token
        loop = asyncio.get_running_loop()
        paired = default_name() if name is None else name
        if url is None and token is None and is_remote_key(key_of(key)):
            url, token = await loop.run_in_executor(None, open_link, key_of(key))
        if token is None and key_of(key) is not None:
            token = key_of(key)
        if token is None and url is None:
            where = folder or await loop.run_in_executor(None, current_agents_dir)
            doc = await loop.run_in_executor(None, read_endpoint, where)
            url = doc["url"]
            token = await pair_async(url, await loop.run_in_executor(None, read_secret, where), paired)
        elif token is None:
            where = folder or await loop.run_in_executor(None, current_agents_dir)
            token = await pair_async(str(url), await loop.run_in_executor(None, read_secret, where), paired)
        elif url is None:
            where = folder or await loop.run_in_executor(None, current_agents_dir)
            url = (await loop.run_in_executor(None, read_endpoint, where))["url"]
        client = AsyncTools(str(url), str(token), timeout=timeout, check_version=check_version)
        if check_version:
            await client.verify_catalogue()
        return AsyncBentrix(client, raise_refusals=raise_refusals)

    return _Connecting(make)
