"""**The errors the SDK raises**, in a module of their own: the wire (``_wire.py``, which holds no I/O) and both transports raise them,
and ``_runtime.py`` re-exports every name so ``from bentrix._runtime import Error`` keeps working."""

from __future__ import annotations

from typing import Any, Optional


class Error(RuntimeError):
    """**Every error Bentrix's SDK raises** (``bentrix.Error``): the tree's root - a tool's refusal (``ToolError``), a
    request refused (``RpcError``), a connection not made (``NotRunning``, ``PairingRefused``), and the rest. A
    ``RuntimeError``, as the engine's own refusals are."""


# The root's earlier name, kept so a program written against it still catches everything.
BentrixError = Error


class RpcError(BentrixError):
    """A JSON-RPC error: the request itself was refused (unknown tool, bad arguments, no scope...)."""

    def __init__(self, code: int, message: str, data: Any = None) -> None:
        super().__init__(f"[{code}] {message}")
        self.code = code
        self.message = message
        self.data = data


class ToolError(BentrixError):
    """A tool ran and answered ``isError``: the product's own sentence, verbatim. ``machine`` is the
    server's word for the kind (``busy``, ``expired``, ``insufficient_scope``...) when it gave one."""

    def __init__(self, tool: str, message: str, machine: Optional[str] = None) -> None:
        super().__init__(f"{tool}: {message}")
        self.tool = tool
        self.message = message
        self.machine = machine


class Rewound(BentrixError):
    """**A stream's clock went back behind the cursor** (a laboratory's rewind): what came after it
    will come again. ``watch`` ends with this rather than handing those items a second time as if new;
    ``cursor`` is where to read on from (``after=``)."""

    def __init__(self, uri: str, cursor: Optional[str]) -> None:
        super().__init__(f"{uri}: the workbench's clock went back; read on from {cursor}")
        self.uri = uri
        self.cursor = cursor


class InputRequired(BentrixError):
    """The server asked for input this client cannot give (it declared no elicitation)."""


class IncompatibleCatalogue(BentrixError):
    """The server's catalogue is on another major line than the one this SDK was generated from."""


class JobFailed(BentrixError):
    """A job ended failed or cancelled."""
