# Bentrix SDK for Python

The Python client of [Bentrix](https://bentrix.net) — charts, a replay laboratory and trading through your own MetaTrader — for a program or an agent.

It finds the Bentrix running on this computer through the agents folder Bentrix writes at every start, pairs with it under the name you give — the name you see in ☰ › Settings › **Agents**, where the pairing's permissions are set — and calls every tool of Bentrix's capability catalogue over MCP. Nothing is typed: no address, no key.

The client is generated from the catalogue of the Bentrix release it came with, and checks when it connects that the running Bentrix serves the same major version.

## What you need

Python 3.9 or later, and Bentrix open on the same computer.

## Install

```bash
pip install bentrix
python -c "import bentrix; print(bentrix.CATALOGUE_VERSION)"
```

Or from a clone of this repository: `pip install .`

The client needs nothing else. The engine's modules below — `bentrix.data`, `bentrix.gym`, `bentrix.forecast`, `bentrix.vector` and `bentrix.live` — need NumPy, and the Gym's spaces Gymnasium:

```bash
pip install "bentrix[engine]"    # NumPy
pip install "bentrix[gym]"       # NumPy and Gymnasium
```

## Connect

```python
import bentrix

b = bentrix.connect(name="my-agent")     # finds the running Bentrix and pairs; the name shows in Settings › Agents
state = b.workspace.get_state(depth="benches")
bench = state["laboratories"][0]["benches"][0]["uri"]
home, owner, _, name = bench.removeprefix("bentrix://").split("/")
book = b.trade.book(home, owner, name)
print(len(book["positions"]), "positions open")
```

Every tool is a method grouped by its domain (`b.workspace`, `b.chart`, `b.study`, `b.trade` …). A refusal raises `bentrix.ToolError` with Bentrix's own sentence; *busy* is waited out and the call sent again.

`bentrix.connect(key="bxk_...")` and `bentrix.connect_async(key=...)` - or `BENTRIX_AGENT_KEY` in the environment - present a key made on this computer (Settings › Agents › Add an agent, or one made on your account page): the key is the bearer, nothing is paired and `local.secret` is not read. Keep a key in your own secret store, never in a repository; it is the whole of the agent's access, and Settings › Agents lists it, narrows it and revokes it.

A key made on **another** computer (`bxr_...`, from that computer's Settings › Agents › Add an agent) goes through the engine library, `libbentrix`, which Bentrix's installer puts in its folder (`BENTRIX_FFI` names the file and `BENTRIX_FFI_DIR` its folder, if it is elsewhere): the library opens a sealed link to that computer and this client talks to it through a door on this one, so no application needs to run here. The same `key` argument and `BENTRIX_AGENT_KEY` carry it; the link ends with the process.

## Asynchronously

```python
import asyncio, bentrix

async def main():
    async with bentrix.connect_async(name="my-agent") as b:       # finds the running Bentrix, pairs, connects
        bench = await b.bench()
        answer = await bench.buy(0.1, sl=2300.0)
        for p in await bench.positions():                          # a property of the blocking Bench is a method here
            print(p.ticket, p.profit)
        async for fired in b.tools.alerts.log():                   # a stream: one item as each alert fires
            print(fired)

asyncio.run(main())
```

`connect_async` takes `connect`'s arguments and a `timeout` (seconds); every method of the blocking client is here under the same name, with the same parameters and the same words, `await`ed (a stream or a paged resource is iterated with `async for`). It needs no package beyond Python's own `asyncio`. Notes:

- A call that is **cancelled or runs out of time is never sent again, and may have been carried out**: read the book (`await bench.positions()`) before sending an order again. A timeout raises the builtin `TimeoutError`.
- At most eight requests of one client are in flight; the ninth waits. One workbench carries its acts **in the order they were called** (`gather(bench.buy(...), bench.step("H1"))` runs the pair in call order); two workbenches run side by side.
- `HTTP_PROXY` is not honoured by the asynchronous client (loopback never is proxied). There is no asynchronous `open`: the engine in your process is computation, not waiting; use `asyncio.to_thread` for it.

## Changes

**0.3.906** - a workbench's `step` answers one thing, and the client is also asynchronous. Almost nothing breaks: the old spellings work and warn (`DeprecationWarning`) for this one MINOR.

Breaks:

- The application's catalogue is on a new major line (5; it was 4), and a client refuses an application on another major line (`connect` checks it): install the SDK that matches the application. In the new line a few arguments of `marketwatch_set_view`, `settings_set` and `settings_get` that served a market view Bentrix no longer offers were removed; the methods this SDK generates follow, and the application refuses a removed argument.

Still works for one MINOR:

- `bench.step("H1")` is the candle that closed (`Optional[Candle]`). The two other answers it gave by a flag are members of their own: `bench.step_ticks(5)` (`int`, where the clock stands) for `step(ticks=5)`, and `bench.step_all("H1")` (`dict[str, Candle]`, `{}` where the clock moves no further) for `step("H1", all=True)` (which answered `None` there). The asynchronous workbench has both.
- `job.result(timeout)` is `job.wait(timeout)` under the standard library's word (`Future.result`); `wait` stays, and the asynchronous job has `await job.result(timeout)`.

Unchanged: a workbench's records (`Position`, `Order`, `Account`, `Deal`, `Event`, `Quote`, `Tick`, `Candle`) keep their fields and stay dicts whose keys read as attributes; they are now generated into `bentrix.records` (and still importable from `bentrix.core`), and the enumerated words (`Side`, `OrderKind`, ...) are `Literal` types for a type checker.

New: `connect_async` and `AsyncBench` (above); `bentrix.to_frame(records)` and `bars.to_frame()` as pandas data frames (pandas is imported when you ask for one); the package carries `py.typed`; `connect(key=)` and `connect_async(key=)` (or `BENTRIX_AGENT_KEY`): a key is the bearer and nothing is paired, and a key for another computer (`bxr_...`) is carried by the engine library's link; `connect()` follows the account's agents folder when a signed-in Bentrix points at it (`current_agents_dir()`); `bentrix.Scenario`, `Curriculum` and `Space` build a scenario from code.

## The engine in your own process

`bentrix.local`, `bentrix.backtest`, `bentrix.data` and `bentrix.gym` without a running Bentrix (the module `bentrix._native`) run Bentrix's engine inside your program, with no window. The engine is Bentrix's own library, `libbentrix`, which Bentrix's installer puts in its folder (`%LOCALAPPDATA%\Programs\BENTRIX\libbentrix.dll` on Windows) and the binding finds there; `BENTRIX_FFI` (the file) or `BENTRIX_FFI_DIR` (its folder) names another. It runs for a computer signed in to Bentrix with Plus or Pro; with Free, connect to the running application as above.

## Documentation

Every method, its arguments, the permission it needs and what it answers: **https://bentrix.net/en/docs/sdk/python/**

## Licence

MIT — see [LICENSE](https://github.com/bentrixhq/bentrix-python/blob/main/LICENSE). It covers this source code only: Bentrix's engine library (`libbentrix`) and the Bentrix application are Bentrix's own, under their own terms.
