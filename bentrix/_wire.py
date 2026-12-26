"""**The wire**: what a request is, what a response means, and what to do next - as plain functions of bytes and values, with no I/O and no sleep.

Both transports (``_runtime.py``'s blocking one over ``urllib``, ``_runtime_async.py``'s over ``asyncio`` streams) are fed by this module and nothing
else decides what an answer means, so a retry rule cannot drift between them: where the next step is a wait, a function here *returns the wait* and
each transport obeys it with its own sleep. A census (``tests/test_wire.py``) refuses an import of anything that does I/O or sleeps, in this file.

The pieces: the request (``build_request``), the response (``message_of_body``, ``SseDecoder``, ``result_of``, ``error_from``), a tool's answer
(``tool_value``), a resource's (``resource_json``, ``next_uri``), what a *busy* answer asks (``busy_wait``), a stream's page (``watch_page``,
``passing_pause``), a job's state (``job_step``), and the catalogue contract (``catalogue_check``).
"""

from __future__ import annotations

import base64
import dataclasses
import ipaddress
import json
import urllib.parse
from typing import Any, Callable, Dict, List, Optional, Tuple, TypeVar

from ._errors import (
    BentrixError,
    IncompatibleCatalogue,
    InputRequired,
    JobFailed,
    Rewound,
    RpcError,
    ToolError,
)

T = TypeVar("T")

PROTOCOL_VERSION = "2026-07-28"
CLIENT_NAME = "bentrix-python-sdk"
CLIENT_VERSION = "0.4.2542"

#: **Busy, try again**: the JSON-RPC code Bentrix answers when it refused a request BEFORE doing
#: anything with it - one program's 20 calls a second spent, too many connections or streams, a task
#: it could not read in time. Nothing ran, so the same request is sent again after the wait the
#: answer names (``retryAfterMs``), at most ``BUSY_RETRIES`` times, each wait at most
#: ``BUSY_WAIT_MAX_S``; then the refusal is raised.
BUSY = -40001
BUSY_RETRIES = 10
BUSY_WAIT_MAX_S = 5.0

# A stream's call answered with one of these is asked again, after a pause; the next answer decides.
PASSING = ("busy", "expired")
PASSING_TRIES = 5
PASSING_PAUSE_S = 0.5

# **A call that asks the server to wait is given that long, and 15 s more** (found 2026-11-02, LiveEnv
# on a live paper workbench): `wait_for` with `timeout_ms` beyond the client's own timeout ended as a
# socket timeout here before the server could answer.
LONG_POLL_MARGIN_S = 15.0


def busy_wait_s(data: Any) -> float:
    """The wait a *busy* answer names (``retryAfterMs``), in seconds: a second when it names none,
    and never more than ``BUSY_WAIT_MAX_S``."""
    ms = data.get("retryAfterMs") if isinstance(data, dict) else None
    ms = ms if isinstance(ms, (int, float)) and ms > 0 else 1000
    return min(ms / 1000.0, BUSY_WAIT_MAX_S)


def busy_wait(error: RpcError, attempt: int) -> Optional[float]:
    """**What to do after a refused request**: the seconds to wait before sending it again when it was answered *busy* (it ran nothing, so
    an order is never sent twice by this) and ``attempt`` (counted from 0) has not used the ``BUSY_RETRIES``; ``None`` - raise it."""
    if error.code != BUSY or attempt >= BUSY_RETRIES:
        return None
    return busy_wait_s(error.data)


def request_timeout(base: float, args: Dict[str, Any]) -> float:
    """A call's allowance: the client's, or - when it asks the server to wait (``timeout_ms``) - that long and ``LONG_POLL_MARGIN_S`` more."""
    wait = args.get("timeout_ms")
    return max(base, wait / 1000.0 + LONG_POLL_MARGIN_S) if isinstance(wait, (int, float)) and not isinstance(wait, bool) else base


def watch_wait(timeout_ms: Any) -> int:
    """How long one wait of a stream lasts, in milliseconds. A wait of zero is refused in words: the stream is read forever, so a wait that returns
    at once would ask the server again at once without end."""
    if not isinstance(timeout_ms, (int, float)) or isinstance(timeout_ms, bool) or timeout_ms < 1:
        raise ValueError("a stream's wait of zero would ask Bentrix again at once and never rest: give timeout_ms of at least 1")
    return int(timeout_ms)


def is_loopback(url: str) -> bool:
    """Whether an address is this computer's own, which no proxy is asked for."""
    host = urllib.parse.urlsplit(url).hostname or ""
    try:
        return host.lower() == "localhost" or ipaddress.ip_address(host).is_loopback
    except ValueError:  # a name, not an address
        return False


def timed_out(what: str, allowance: float) -> TimeoutError:
    """**A call that ran out of time**: said once, the same words for both transports - the request may have been carried out."""
    return TimeoutError(f"{what} did not answer in {allowance:g} s; it may have been carried out - read the book")


def plain(value: Any) -> Any:
    """Turn a typed value into the JSON the wire carries."""
    to_dict = getattr(value, "to_dict", None)
    if callable(to_dict):
        return to_dict()
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {f.name: plain(getattr(value, f.name)) for f in dataclasses.fields(value)}
    if isinstance(value, (list, tuple)):
        return [plain(v) for v in value]
    if isinstance(value, dict):
        return {k: plain(v) for k, v in value.items()}
    return value


def tool_args(required: Dict[str, Any], optional: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """A tool's arguments as the wire carries them: ``None`` left out so the server's own default applies."""
    return {k: plain(v) for k, v in {**required, **(optional or {})}.items() if v is not None}


def header_value(v: str) -> str:
    """A header value, or the standard Base64 sentinel when plain ASCII cannot carry it."""
    safe = (
        all(0x20 <= ord(c) <= 0x7E for c in v)
        and v == v.strip()
        and not (v.startswith("=?base64?") and v.endswith("?="))
    )
    if safe:
        return v
    return "=?base64?" + base64.b64encode(v.encode("utf-8")).decode("ascii") + "?="


def build_request(method: str, params: Dict[str, Any], name: Optional[str], token: str, rid: int) -> Tuple[Dict[str, str], bytes]:
    """**One request**: its headers and its JSON-RPC body, the protocol version, the client's identity and its (empty) capabilities in ``_meta``."""
    params = dict(params)
    params["_meta"] = {
        "io.modelcontextprotocol/protocolVersion": PROTOCOL_VERSION,
        "io.modelcontextprotocol/clientInfo": {"name": CLIENT_NAME, "version": CLIENT_VERSION},
        "io.modelcontextprotocol/clientCapabilities": {},
    }
    body = json.dumps({"jsonrpc": "2.0", "id": rid, "method": method, "params": params}).encode("utf-8")
    headers = {
        "Content-Type": "application/json",
        "Accept": "application/json, text/event-stream",
        "MCP-Protocol-Version": PROTOCOL_VERSION,
        "Mcp-Method": method,
        "Authorization": f"Bearer {token}",
    }
    if name is not None:
        headers["Mcp-Name"] = header_value(name)
    return headers, body


def error_from(raw: bytes, status: int) -> BentrixError:
    """The error an HTTP error status carries: the JSON-RPC error in its body, or one made of the status."""
    try:
        err = json.loads(raw.decode("utf-8")).get("error")
    except (ValueError, AttributeError):
        err = None
    if isinstance(err, dict):
        return RpcError(err.get("code", status), err.get("message", ""), err.get("data"))
    return RpcError(status, f"HTTP {status} with no JSON-RPC error body")


def is_event_stream(content_type: str) -> bool:
    return content_type.startswith("text/event-stream")


def message_of_body(body: bytes) -> Dict[str, Any]:
    """A response that is one JSON body."""
    return json.loads(body.decode("utf-8"))


class SseDecoder:
    """**The final response on a request-scoped event stream**, fed one line at a time (the lines as the transport reads them, with their line ends):
    notifications before it are ignored. ``feed`` answers the response message once a complete event holds it, else ``None``; ``end`` says the
    stream ended without one."""

    def __init__(self, rid: int) -> None:
        self._rid = rid
        self._data: List[str] = []

    def feed(self, line: bytes) -> Optional[Dict[str, Any]]:
        text = line.decode("utf-8").rstrip("\r\n")
        if text == "":
            if self._data:
                try:
                    msg = json.loads("\n".join(self._data))
                except ValueError:
                    msg = None
                self._data = []
                if isinstance(msg, dict) and msg.get("id") == self._rid and ("result" in msg or "error" in msg):
                    return msg
        elif text.startswith(":"):
            return None  # a keep-alive comment
        elif text.startswith("data:"):
            self._data.append(text[5:].lstrip(" "))
        return None

    def end(self) -> BentrixError:
        return BentrixError("the stream ended without a response")


def result_of(message: Dict[str, Any]) -> Dict[str, Any]:
    """A response message's result; its error raised."""
    if "error" in message:
        err = message["error"]
        raise RpcError(err.get("code", 0), err.get("message", ""), err.get("data"))
    return message["result"]


def tool_value(name: str, res: Dict[str, Any]) -> Dict[str, Any]:
    """**What a tool's answer means**: the question it cannot answer, the refusal in the product's own words, or the structured content (else the text read as JSON)."""
    if res.get("resultType") == "input_required":
        raise InputRequired(f"{name} needs input this client cannot give; answer it in Bentrix's window")
    text = "".join(c.get("text", "") for c in res.get("content", []) if c.get("type") == "text")
    if res.get("isError"):
        raise ToolError(name, text or "the tool failed", (res.get("_meta") or {}).get("bentrix/machine"))
    structured = res.get("structuredContent")
    if structured is None and text:
        try:
            structured = json.loads(text)
        except ValueError:
            structured = None
    return structured if structured is not None else {}


def job_handle(raw: Dict[str, Any]) -> Optional[str]:
    """The handle a long operation's answer names, or ``None`` when the answer is the result itself."""
    handle = raw.get("job") if set(raw) == {"job"} else None
    return handle if isinstance(handle, str) else None


def resource_json(uri: str, res: Dict[str, Any]) -> Dict[str, Any]:
    """A resource read's content: its one text, read as JSON."""
    contents = res.get("contents") or []
    if not contents or "text" not in contents[0]:
        raise BentrixError(f"{uri} answered no text content")
    return json.loads(contents[0]["text"])


def next_uri(page: Dict[str, Any]) -> Optional[str]:
    """The URI of the page after this one (``next``), or ``None`` at the last."""
    uri = page.get("next")
    if uri is not None and "://" not in uri:
        raise BentrixError(f"`next` should be a URI, got {uri!r}")
    return uri


def passing_pause(error: ToolError, attempt: int) -> Optional[float]:
    """**A stream's call answered ``busy`` or ``expired``** is asked again, ``PASSING_TRIES`` times, ``PASSING_PAUSE_S`` apart rather than ending the
    stream: the seconds to pause, or ``None`` - raise it."""
    if error.machine not in PASSING or attempt >= PASSING_TRIES - 1:
        return None
    return PASSING_PAUSE_S


class WatchPage:
    """One page of a stream, read: its items, the cursor to read on from, and ``Rewound`` when the page says the clock went back (to be raised after
    the items are handed over)."""

    def __init__(self, items: List[Any], cursor: Optional[str], rewound: Optional[Rewound]) -> None:
        self.items = items
        self.cursor = cursor
        self.rewound = rewound


def watch_page(page: Dict[str, Any], uri: str, cursor: Optional[str]) -> WatchPage:
    """**A stream's page** (``{items, next, rewound}``): the cursor moves only to the page's ``next`` - after the page has arrived whole, so a stream
    stopped anywhere can be opened again from ``after=`` with nothing lost and nothing twice - and ``rewound`` ends the stream with ``Rewound``."""
    moved = page["next"] if page.get("next") is not None else cursor
    return WatchPage(list(page.get("items", [])), moved, Rewound(uri, moved) if page.get("rewound") else None)


def job_step(handle: Optional[str], status: Dict[str, Any], parse: Callable[[Any], T]) -> Tuple[bool, Optional[T]]:
    """**A job's state**: ``(True, result)`` when it completed, ``(False, None)`` while it runs or waits for the person (to be asked again), its
    failure or cancellation raised."""
    state = status.get("status")
    if state == "completed":
        return True, parse(status.get("result") or {})
    if state in ("failed", "cancelled"):
        raise JobFailed(f"job {handle} {state}: {status.get('message', '')}")
    return False, None


def job_timeout(handle: Optional[str], status: Dict[str, Any]) -> TimeoutError:
    return TimeoutError(f"job {handle} is still {status.get('status')}")


def parse_version(text: str) -> Tuple[int, int, int]:
    parts = text.split(".")
    if len(parts) != 3 or not all(p.isdigit() for p in parts):
        raise ValueError(f"{text!r} is not a version major.minor.patch")
    return int(parts[0]), int(parts[1]), int(parts[2])


def catalogue_version_of(discover: Dict[str, Any]) -> Optional[str]:
    """The catalogue version ``server/discover`` reports in its ``_meta`` (``None`` when it does not: ``agent_whoami`` is asked then)."""
    version = (discover.get("_meta") or {}).get("bentrix/catalogue")
    return version if isinstance(version, str) else None


def catalogue_check(server: Any, mine: str) -> Optional[str]:
    """**The catalogue contract**: ``IncompatibleCatalogue`` for a server that reports no version or one on another major line than ``mine``; the
    sentence to warn with for one that is a minor ahead, else ``None``."""
    if not isinstance(server, str):
        raise IncompatibleCatalogue("the server does not report its catalogue version")
    try:
        s, m = parse_version(server), parse_version(mine)
    except ValueError as e:
        raise IncompatibleCatalogue(str(e)) from None
    if s[0] != m[0]:
        raise IncompatibleCatalogue(
            f"this SDK was generated from catalogue {mine}; the server's is {server}. "
            "Their major lines differ: install the SDK that matches the application."
        )
    if s[1] > m[1]:
        return (
            f"the server's catalogue {server} is newer than this SDK's {mine}; "
            "new capabilities are not in this SDK until it is updated"
        )
    return None


def _scalar(v: Any) -> str:
    if isinstance(v, bool):
        return "true" if v else "false"
    return str(v)


def from_address(values: Dict[str, Any], arm: bool = True) -> None:
    """**A workbench's address stands for its three parts**: given as ``bench`` - or, the first
    of the three passed by position, as ``home`` - a ``bentrix://<home>/<owner>/bench/<name>`` address (or a
    ``bentrix.Bench``, by its ``uri``) fills ``home``, ``owner`` and ``bench``. Parts given as before are left as
    they are. A workbench object is armed first (its own ``_arm``) unless ``arm`` is false - an asynchronous
    one is armed by its own transport, which can wait."""
    for key in ("bench", "home"):
        given = values.get(key)
        armer = getattr(given, "_arm", None) if arm else None
        if callable(armer):
            # A workbench handed itself is armed on its first use, as its own methods arm it; a refusal to arm (a sealed
            # part) is the resource's to answer, never raised here in its place.
            try:
                armer()
            except BentrixError:
                pass
        v = getattr(given, "uri", given)
        if isinstance(v, str) and v.startswith("bentrix://"):
            parts = v[len("bentrix://"):].split("/")
            if len(parts) >= 4 and parts[2] == "bench":
                values.update(home=parts[0], owner=parts[1], bench=parts[3])
            return


def expand_template(template: str, required: Dict[str, Any], optional: Optional[Dict[str, Any]] = None, arm: bool = True) -> str:
    """Expand the RFC 6570 subset the catalogue uses: ``{name}`` and ``{?a,b}`` / ``{&a,b}``.

    A ``None`` optional is left out. A path variable that is missing is an error here, not a bad URI
    on the server.
    """
    values = {k: v for k, v in required.items() if v is not None}
    values.update({k: v for k, v in (optional or {}).items() if v is not None})
    from_address(values, arm)
    out = []
    i = 0
    while i < len(template):
        if template[i] != "{":
            out.append(template[i])
            i += 1
            continue
        j = template.index("}", i)
        expr = template[i + 1 : j]
        i = j + 1
        if expr[:1] in ("?", "&"):
            pairs = [
                f"{n}={urllib.parse.quote(_scalar(values[n]), safe='')}" for n in expr[1:].split(",") if n in values
            ]
            if pairs:
                out.append(expr[0] + "&".join(pairs))
        else:
            if expr not in values:
                raise ValueError(f"the URI template {template!r} needs {expr!r}")
            out.append(urllib.parse.quote(_scalar(values[expr]), safe=""))
    return "".join(out)
