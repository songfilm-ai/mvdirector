# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Zero-dependency MCP (Model Context Protocol) server over stdio and Streamable HTTP."""

from __future__ import annotations

import contextlib
import hmac
import ipaddress
import json
import logging
import socket
import sys
import threading
import time
import uuid
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib import resources
from pathlib import Path
from typing import Any, TextIO
from urllib.parse import urlparse

from mvdirector import __version__
from mvdirector.comfy.provider import ComfyEndpointProvider
from mvdirector.errors import ConfigError, MVDError
from mvdirector.mcp.jobs import JobManager
from mvdirector.mcp.tools import ToolSpec, WorkspaceGuard, build_tool_registry

log = logging.getLogger(__name__)

SUPPORTED_PROTOCOL_VERSIONS = ("2025-06-18", "2025-03-26", "2024-11-05")
DEFAULT_PROTOCOL_VERSION = "2025-03-26"
SKILL_RESOURCE_URI = "mvdirector://skill"
BOOTSTRAP_RESOURCE_URI = "mvdirector://bootstrap"
MAX_HTTP_BODY_BYTES = 1_048_576  # 1 MiB
MAX_CONCURRENT_HTTP_REQUESTS = 64
# Total time a client gets to deliver its request line, headers and body. The socket timeout only
# bounds each recv(), so without this a client trickling one byte every few seconds held one of the
# MAX_CONCURRENT_HTTP_REQUESTS slots forever, and 64 such clients locked everyone else out.
REQUEST_READ_DEADLINE_SECONDS = 15.0
_SINGLE_VALUE_HEADERS = ("host", "origin", "authorization", "content-length")

_SERVER_INSTRUCTIONS = (
    "mvdirector MCP server: plan, generate, quality-check, review, and assemble music videos. "
    "GPU-heavy stages (mvd_generate, mvd_upscale, mvd_assemble, reference/plate/prop/previz "
    "generation) run asynchronously by default and return a job_id; poll progress with "
    "mvd_task_status and cancel cooperatively with mvd_task_stop. Read resource "
    "'mvdirector://skill' for the recommended end-to-end directing workflow, or "
    "'mvdirector://bootstrap' for inspecting ComfyUI VRAM/nodes and bootstrapping workflows."
)


def is_loopback_host(host: str) -> bool:
    """Return True if ``host`` names a loopback interface (localhost, 127.0.0.0/8, ::1)."""
    cleaned = host.strip().lower()
    if cleaned.startswith("[") and cleaned.endswith("]"):
        cleaned = cleaned[1:-1]
    if cleaned == "localhost":
        return True
    try:
        return ipaddress.ip_address(cleaned).is_loopback
    except ValueError:
        return False


def _reject_json_constant(token: str) -> Any:
    raise ValueError(f"Non-standard JSON constant not allowed: {token!r}")


def _loads_strict_json(raw: str) -> Any:
    """Decode one JSON message, turning stack exhaustion into an ordinary parse error.

    `json.loads` recurses per nesting level, so a body of `[[[[...` well under the 1 MiB cap
    raises `RecursionError` — not a `ValueError` — and escapes every parse handler here: over
    HTTP it killed the worker thread mid-response, and over stdio it tore down the serve loop.
    """
    try:
        return json.loads(raw, parse_constant=_reject_json_constant)
    except RecursionError:
        raise ValueError("JSON nesting is too deep.") from None


def _host_without_port(host_header: str) -> str:
    """Extract the host part from an HTTP Host header, returning ``''`` if malformed."""
    value = host_header.strip()
    if not value or any(ch.isspace() or ch in ",/@" for ch in value):
        return ""
    if value.startswith("["):
        end = value.find("]")
        if end == -1:
            return ""
        host = value[1:end]
        rest = value[end + 1 :]
        if not rest:
            return host
        if not rest.startswith(":"):
            return ""
        port_str = rest[1:]
        if not (port_str.isascii() and port_str.isdigit()) or not (1 <= int(port_str) <= 65535):
            return ""
        return host
    if ":" in value:
        host, port_str = value.rsplit(":", 1)
        if (
            ":" in host
            or not (port_str.isascii() and port_str.isdigit())
            or not (1 <= int(port_str) <= 65535)
        ):
            return ""
        return host
    return value


def _is_loopback_origin(origin: str) -> bool:
    value = origin.strip()
    if not value or any(ch.isspace() or ord(ch) < 32 or ord(ch) == 127 for ch in value):
        return False
    parsed = urlparse(value)
    if (
        parsed.scheme not in ("http", "https")
        or not parsed.hostname
        or parsed.username is not None
        or parsed.password is not None
        or parsed.path
        or parsed.params
        or parsed.query
        or parsed.fragment
    ):
        return False
    try:
        port = parsed.port
    except ValueError:
        return False
    if port is not None and not (1 <= port <= 65535):
        return False
    return is_loopback_host(parsed.hostname)


def _rpc_error(req_id: Any, code: int, message: str) -> dict[str, Any]:
    return {
        "jsonrpc": "2.0",
        "id": req_id,
        "error": {"code": code, "message": message},
    }


def _rpc_result(req_id: Any, result: dict[str, Any]) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": req_id, "result": result}


def load_skill_markdown() -> str:
    """Load the bundled Agent Skill guide shipped inside the package."""
    return (resources.files("mvdirector.mcp") / "SKILL.md").read_text(encoding="utf-8")


def load_bootstrap_markdown() -> str:
    """Load the bundled agent self-bootstrapping onboarding guide shipped inside the package."""
    return (resources.files("mvdirector.mcp") / "BOOTSTRAP.md").read_text(encoding="utf-8")


class MCPServer:
    """Protocol-level MCP JSON-RPC 2.0 server wrapping ``mvdirector.api``."""

    def __init__(
        self,
        *,
        default_project: Path | None = None,
        allowed_roots: list[Path] | tuple[Path, ...] | None = None,
        comfy_provider: ComfyEndpointProvider | None = None,
        jobs: JobManager | None = None,
    ) -> None:
        self.guard = WorkspaceGuard(default_project=default_project, allowed_roots=allowed_roots)
        self.jobs = jobs or JobManager()
        self._tools: dict[str, ToolSpec] = build_tool_registry(
            guard=self.guard,
            jobs=self.jobs,
            comfy_provider=comfy_provider,
        )

    @property
    def tool_names(self) -> list[str]:
        return list(self._tools)

    def handle_message(self, message: Any) -> dict[str, Any] | None:
        """Process one decoded JSON-RPC 2.0 message; return None for notifications."""
        if not isinstance(message, dict) or message.get("jsonrpc") != "2.0":
            return _rpc_error(None, -32600, "Invalid JSON-RPC 2.0 request.")

        method = message.get("method")
        has_id = "id" in message
        req_id = message.get("id")
        if has_id and (isinstance(req_id, bool) or not isinstance(req_id, (str, int, type(None)))):
            return _rpc_error(None, -32600, "Invalid 'id': must be a string, integer, or null.")
        if not isinstance(method, str) or not method:
            return _rpc_error(req_id if has_id else None, -32600, "Missing or invalid 'method'.")

        params = message.get("params")
        if params is None:
            params = {}
        elif not isinstance(params, dict):
            if not has_id:
                return None
            return _rpc_error(req_id, -32602, "'params' must be a JSON object.")

        if not has_id:
            # Notifications never receive a JSON-RPC response.
            return None

        if method == "initialize":
            requested = params.get("protocolVersion")
            version = (
                requested
                if isinstance(requested, str) and requested in SUPPORTED_PROTOCOL_VERSIONS
                else DEFAULT_PROTOCOL_VERSION
            )
            return _rpc_result(
                req_id,
                {
                    "protocolVersion": version,
                    "capabilities": {
                        "tools": {"listChanged": False},
                        "resources": {"subscribe": False, "listChanged": False},
                    },
                    "serverInfo": {"name": "mvdirector", "version": __version__},
                    "instructions": _SERVER_INSTRUCTIONS,
                },
            )

        if method == "ping":
            return _rpc_result(req_id, {})

        if method == "tools/list":
            return _rpc_result(
                req_id,
                {"tools": [spec.descriptor() for spec in self._tools.values()]},
            )

        if method == "tools/call":
            return self._handle_tool_call(req_id, params)

        if method == "resources/list":
            return _rpc_result(
                req_id,
                {
                    "resources": [
                        {
                            "uri": SKILL_RESOURCE_URI,
                            "name": "mvdirector Agent Skill",
                            "description": (
                                "End-to-end guide for directing music videos via mvdirector MCP."
                            ),
                            "mimeType": "text/markdown",
                        },
                        {
                            "uri": BOOTSTRAP_RESOURCE_URI,
                            "name": "mvdirector Bootstrap Guide",
                            "description": (
                                "Self-bootstrapping ComfyUI VRAM/node inspection, workflow "
                                "stack selection, bindings generation, and canary smoke-test guide."
                            ),
                            "mimeType": "text/markdown",
                        },
                    ]
                },
            )

        if method == "resources/read":
            uri = params.get("uri")
            if uri == SKILL_RESOURCE_URI:
                return _rpc_result(
                    req_id,
                    {
                        "contents": [
                            {
                                "uri": SKILL_RESOURCE_URI,
                                "mimeType": "text/markdown",
                                "text": load_skill_markdown(),
                            }
                        ]
                    },
                )
            if uri == BOOTSTRAP_RESOURCE_URI:
                return _rpc_result(
                    req_id,
                    {
                        "contents": [
                            {
                                "uri": BOOTSTRAP_RESOURCE_URI,
                                "mimeType": "text/markdown",
                                "text": load_bootstrap_markdown(),
                            }
                        ]
                    },
                )
            return _rpc_error(req_id, -32602, f"Unknown resource URI: {uri!r}")

        return _rpc_error(req_id, -32601, f"Method not found: {method!r}")

    def _handle_tool_call(self, req_id: Any, params: dict[str, Any]) -> dict[str, Any]:
        name = params.get("name")
        if not isinstance(name, str) or name not in self._tools:
            return _rpc_error(req_id, -32602, f"Unknown tool: {name!r}")
        arguments = params.get("arguments")
        if arguments is None:
            arguments = {}
        elif not isinstance(arguments, dict):
            return _rpc_error(req_id, -32602, "'arguments' must be a JSON object.")

        spec = self._tools[name]
        allowed_keys = set(spec.input_schema.get("properties", {}))
        unknown = sorted(set(arguments) - allowed_keys)
        if unknown:
            return _rpc_error(
                req_id, -32602, f"Unknown argument(s) for '{name}': {', '.join(unknown)}."
            )
        try:
            payload = spec.handler(arguments)
            serialized = json.dumps(payload, indent=2, allow_nan=False)
        except MVDError as exc:
            error_body = {"error": str(exc), "error_type": type(exc).__name__}
            return _rpc_result(
                req_id,
                {
                    "content": [
                        {"type": "text", "text": json.dumps(error_body, indent=2, allow_nan=False)}
                    ],
                    "isError": True,
                },
            )
        except Exception:
            log.exception("Unhandled exception in MCP tool %s", name)
            error_body = {"error": "Internal server error.", "error_type": "InternalError"}
            return _rpc_result(
                req_id,
                {
                    "content": [
                        {"type": "text", "text": json.dumps(error_body, indent=2, allow_nan=False)}
                    ],
                    "isError": True,
                },
            )

        return _rpc_result(
            req_id,
            {
                "content": [{"type": "text", "text": serialized}],
                "isError": False,
            },
        )


def serve_stdio(
    server: MCPServer,
    *,
    stdin: TextIO | None = None,
    stdout: TextIO | None = None,
    max_line_bytes: int = MAX_HTTP_BODY_BYTES,
) -> None:
    """Serve newline-delimited JSON-RPC 2.0 messages over stdio until EOF."""
    in_stream = stdin or sys.stdin
    out_stream = stdout or sys.stdout
    limit = max(1024, max_line_bytes)
    # Read raw bytes when the stream has a binary buffer (real stdin) and decode each line
    # ourselves. Through the text layer, one invalid UTF-8 byte raised UnicodeDecodeError out of
    # readline() and killed the server, ending the client's session; now it is a parse error for
    # that line, like the HTTP transport. Reading bytes also makes the size cap count bytes.
    raw_readline = getattr(getattr(in_stream, "buffer", None), "readline", None)
    binary = callable(raw_readline)
    readline: Any = raw_readline if binary else in_stream.readline
    newline: Any = b"\n" if binary else "\n"
    while True:
        raw_line = readline(limit + 1)
        if not raw_line:
            break
        oversized = len(raw_line) > limit and not (
            len(raw_line) == limit + 1 and raw_line.endswith(newline)
        )
        response: dict[str, Any] | None
        if oversized:
            # Drain the rest of the oversized frame so the next newline-delimited message parses.
            if not raw_line.endswith(newline):
                while True:
                    discard = readline(limit)
                    if not discard or discard.endswith(newline):
                        break
            response = _rpc_error(None, -32700, f"Message exceeds {limit} bytes.")
        else:
            try:
                line = raw_line.decode("utf-8") if binary else raw_line
            except UnicodeDecodeError as exc:
                response = _rpc_error(None, -32700, f"Parse error: {exc}")
            else:
                line = line.strip()
                if not line:
                    continue
                try:
                    message = _loads_strict_json(line)
                except ValueError as exc:
                    response = _rpc_error(None, -32700, f"Parse error: {exc}")
                else:
                    response = server.handle_message(message)
        if response is not None:
            out_stream.write(json.dumps(response, separators=(",", ":"), allow_nan=False) + "\n")
            out_stream.flush()


def _json_response(
    status: int,
    payload: dict[str, Any] | None,
    *,
    headers: dict[str, str] | None = None,
) -> tuple[int, dict[str, str], bytes]:
    body = (
        json.dumps(payload, separators=(",", ":"), allow_nan=False).encode("utf-8")
        if payload is not None
        else b""
    )
    out_headers: dict[str, str] = {"Cache-Control": "no-store"}
    if payload is not None:
        out_headers["Content-Type"] = "application/json; charset=utf-8"
    if headers:
        out_headers.update(headers)
    return int(status), out_headers, body


def precheck_http_request(
    method: str,
    raw_path: str,
    headers: dict[str, str],
    *,
    token: str | None = None,
    loopback_only: bool = True,
) -> tuple[int, dict[str, str], bytes] | None:
    """Routing, Host/Origin and bearer-token checks that need only the request headers.

    Returns the rejection response, or None when the request may proceed. The HTTP handler runs
    this before reading a POST body, so an unauthenticated client cannot make the server buffer
    a body at all.
    """
    path = urlparse(raw_path).path
    norm_headers = {k.lower(): v for k, v in headers.items()}

    if method == "GET" and path == "/health":
        return None

    if path != "/mcp":
        return _json_response(HTTPStatus.NOT_FOUND, {"error": "Not found."})

    # 1. Block DNS rebinding when bound to loopback.
    if loopback_only:
        host_header = norm_headers.get("host")
        if host_header is not None and not is_loopback_host(_host_without_port(host_header)):
            return _json_response(
                HTTPStatus.FORBIDDEN,
                {"error": "Non-loopback Host header rejected."},
            )

    # 2. Block cross-origin browser requests (CSRF).
    origin = norm_headers.get("origin")
    if origin is not None and not _is_loopback_origin(origin):
        return _json_response(
            HTTPStatus.FORBIDDEN,
            {"error": "Cross-origin requests are not allowed."},
        )

    # 3. Verify bearer token when configured.
    if token:
        # RFC 7235 §2.1: the auth scheme is case-insensitive ("bearer" == "Bearer"), and
        # surrounding whitespace is not part of the credentials. The token itself is still
        # compared exactly, in constant time.
        scheme, _, credentials = norm_headers.get("authorization", "").strip().partition(" ")
        supplied = credentials.strip() if scheme.lower() == "bearer" else ""
        if not supplied or not hmac.compare_digest(supplied.encode("utf-8"), token.encode("utf-8")):
            return _json_response(
                HTTPStatus.UNAUTHORIZED,
                {"error": "Missing or invalid Bearer token."},
                headers={"WWW-Authenticate": "Bearer"},
            )

    return None


def handle_http_request(
    mcp_server: MCPServer,
    method: str,
    raw_path: str,
    headers: dict[str, str],
    body: bytes = b"",
    *,
    token: str | None = None,
    loopback_only: bool = True,
) -> tuple[int, dict[str, str], bytes]:
    """Process one Streamable HTTP MCP request and return ``(status, headers, body)``."""
    rejection = precheck_http_request(
        method, raw_path, headers, token=token, loopback_only=loopback_only
    )
    if rejection is not None:
        return rejection
    if method == "GET" and urlparse(raw_path).path == "/health":
        return _json_response(HTTPStatus.OK, {"status": "ok"})

    if method == "GET":
        return _json_response(
            HTTPStatus.METHOD_NOT_ALLOWED,
            {"error": "Use POST /mcp for JSON-RPC requests."},
            headers={"Allow": "POST, DELETE"},
        )

    if method == "DELETE":
        return _json_response(HTTPStatus.OK, {"closed": True})

    if method != "POST":
        return _json_response(
            HTTPStatus.METHOD_NOT_ALLOWED,
            {"error": f"Method {method!r} not allowed."},
            headers={"Allow": "POST, DELETE"},
        )

    if len(body) > MAX_HTTP_BODY_BYTES:
        return _json_response(
            HTTPStatus.REQUEST_ENTITY_TOO_LARGE,
            {"error": f"Request body exceeds {MAX_HTTP_BODY_BYTES} bytes."},
        )

    try:
        message = _loads_strict_json(body.decode("utf-8"))
    except (UnicodeDecodeError, ValueError) as exc:
        return _json_response(HTTPStatus.OK, _rpc_error(None, -32700, f"Parse error: {exc}"))

    response = mcp_server.handle_message(message)
    if response is None:
        return _json_response(HTTPStatus.ACCEPTED, None)

    extra_headers: dict[str, str] = {}
    if isinstance(message, dict) and message.get("method") == "initialize":
        # Always mint a server-generated session id (never reflect untrusted client headers).
        extra_headers["Mcp-Session-Id"] = uuid.uuid4().hex
    return _json_response(HTTPStatus.OK, response, headers=extra_headers)


class _MCPHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True
    request_queue_size = MAX_CONCURRENT_HTTP_REQUESTS

    def __init__(
        self,
        server_address: tuple[str, int],
        mcp_server: MCPServer,
        *,
        token: str | None,
        loopback_only: bool,
        max_concurrent_requests: int = MAX_CONCURRENT_HTTP_REQUESTS,
        read_deadline: float = REQUEST_READ_DEADLINE_SECONDS,
    ) -> None:
        self.mcp_server = mcp_server
        self.token = token
        self.loopback_only = loopback_only
        self._request_slots = threading.BoundedSemaphore(max(1, max_concurrent_requests))
        # One watchdog thread enforces REQUEST_READ_DEADLINE_SECONDS for every connection still
        # delivering its request (a timer thread per connection measurably slowed bursts).
        self.read_deadline = max(0.05, float(read_deadline))
        self._pending_reads: dict[int, tuple[float, Any, str]] = {}
        self._pending_lock = threading.Lock()
        self._watchdog_stop = threading.Event()
        super().__init__(server_address, _MCPHTTPRequestHandler)
        self._watchdog = threading.Thread(
            target=self._watch_slow_reads, name="mvd-mcp-read-watchdog", daemon=True
        )
        self._watchdog.start()

    def begin_read(self, key: int, connection: Any, peer: str) -> None:
        deadline = time.monotonic() + self.read_deadline
        with self._pending_lock:
            self._pending_reads[key] = (deadline, connection, peer)

    def end_read(self, key: int) -> bool:
        """Stop watching ``key``; False when the watchdog already shut its socket down."""
        with self._pending_lock:
            return self._pending_reads.pop(key, None) is not None

    def read_expired(self, key: int) -> bool:
        """True once the watchdog has shut down ``key``'s socket (it is no longer watched)."""
        with self._pending_lock:
            return key not in self._pending_reads

    def handle_error(self, request: Any, client_address: Any) -> None:
        exc = sys.exc_info()[1]
        if isinstance(exc, (BrokenPipeError, ConnectionResetError, ConnectionAbortedError)):
            # A client hanging up (or a slow one the read deadline closed) is not a server fault.
            log.debug("mcp-http %s - client disconnected: %s", client_address[0], exc)
            return
        super().handle_error(request, client_address)

    def _watch_slow_reads(self) -> None:
        interval = min(0.5, self.read_deadline / 4)
        while not self._watchdog_stop.wait(interval):
            now = time.monotonic()
            with self._pending_lock:
                expired = [key for key, entry in self._pending_reads.items() if entry[0] <= now]
                victims = [self._pending_reads.pop(key) for key in expired]
            for _deadline, connection, peer in victims:
                log.warning(
                    "mcp-http %s - request not received within %.0fs; closing connection",
                    peer,
                    self.read_deadline,
                )
                with contextlib.suppress(OSError):
                    connection.shutdown(socket.SHUT_RDWR)

    def server_close(self) -> None:
        self._watchdog_stop.set()
        super().server_close()

    def process_request(self, request: Any, client_address: Any) -> None:
        if not self._request_slots.acquire(blocking=False):
            body = b'{"error":"Too many concurrent requests."}'
            response = (
                b"HTTP/1.1 503 Service Unavailable\r\n"
                b"Content-Type: application/json; charset=utf-8\r\n"
                b"Cache-Control: no-store\r\n"
                + f"Content-Length: {len(body)}\r\n".encode("ascii")
                + b"Connection: close\r\n\r\n"
                + body
            )
            try:
                with contextlib.suppress(OSError):
                    # Best-effort 503 reply; drain any already-sent request bytes so closing the
                    # socket emits a clean TCP FIN rather than a kernel RST that drops the body.
                    request.settimeout(0.02)
                    with contextlib.suppress(OSError):
                        request.recv(8192)
                    request.settimeout(0.5)
                    request.sendall(response)
                    with contextlib.suppress(OSError):
                        request.shutdown(socket.SHUT_WR)
                    request.setblocking(False)
                    for _ in range(8):
                        try:
                            if not request.recv(8192):
                                break
                        except OSError:
                            break
            finally:
                self.close_request(request)
            return
        try:
            super().process_request(request, client_address)
        except BaseException:
            self._request_slots.release()
            raise

    def process_request_thread(self, request: Any, client_address: Any) -> None:
        try:
            super().process_request_thread(request, client_address)
        finally:
            self._request_slots.release()


class _MCPHTTPRequestHandler(BaseHTTPRequestHandler):
    server: _MCPHTTPServer
    timeout = 30

    def setup(self) -> None:
        super().setup()
        # HTTP/1.0 handler: one request per connection, so one deadline covers the read phase.
        self.server.begin_read(id(self), self.connection, self.client_address[0])

    def _finish_reading(self) -> bool:
        """Stop the read deadline; False when it already fired and the socket is shut down."""
        return self.server.end_read(id(self))

    def finish(self) -> None:
        self.server.end_read(id(self))
        with contextlib.suppress(OSError):
            super().finish()

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        log.info("mcp-http %s - %s", self.address_string(), format % args)

    def _write_response(
        self, status: int, headers: dict[str, str], body: bytes, *, send_body: bool = True
    ) -> None:
        self.send_response(status)
        self.send_header("Content-Length", str(len(body)))
        for key, value in headers.items():
            self.send_header(key, value)
        self.end_headers()
        if send_body and body:
            self.wfile.write(body)

    def _reject_duplicate_headers(self, *, send_body: bool = True) -> bool:
        for name in _SINGLE_VALUE_HEADERS:
            values = self.headers.get_all(name)
            if values and len(values) > 1:
                status, headers, body = _json_response(
                    HTTPStatus.BAD_REQUEST,
                    {"error": f"Duplicate '{name}' header is not allowed."},
                )
                self._write_response(status, headers, body, send_body=send_body)
                return True
        return False

    def _dispatch(self, method: str, body: bytes = b"") -> None:
        if not self._finish_reading():
            return
        send_body = method != "HEAD"
        if self._reject_duplicate_headers(send_body=send_body):
            return
        req_headers = {k: v for k, v in self.headers.items()}
        status, headers, resp_body = handle_http_request(
            self.server.mcp_server,
            method,
            self.path,
            req_headers,
            body,
            token=self.server.token,
            loopback_only=self.server.loopback_only,
        )
        self._write_response(status, headers, resp_body, send_body=send_body)

    def do_GET(self) -> None:  # noqa: N802
        self._dispatch("GET")

    def do_HEAD(self) -> None:  # noqa: N802
        self._dispatch("HEAD")

    def do_PUT(self) -> None:  # noqa: N802
        self._dispatch("PUT")

    def do_PATCH(self) -> None:  # noqa: N802
        self._dispatch("PATCH")

    def do_OPTIONS(self) -> None:  # noqa: N802
        self._dispatch("OPTIONS")

    def do_DELETE(self) -> None:  # noqa: N802
        self._dispatch("DELETE")

    def do_POST(self) -> None:  # noqa: N802
        if self.server.read_expired(id(self)):
            return  # the deadline fired mid-headers; what was parsed is truncated
        if self._reject_duplicate_headers():
            return
        if self.headers.get("Transfer-Encoding") is not None:
            status, headers, body = _json_response(
                HTTPStatus.BAD_REQUEST,
                {"error": "Transfer-Encoding is not supported; send Content-Length."},
            )
            self._write_response(status, headers, body)
            return
        raw_len = self.headers.get("Content-Length")
        if raw_len is None:
            status, headers, body = _json_response(
                HTTPStatus.BAD_REQUEST, {"error": "Missing Content-Length header."}
            )
            self._write_response(status, headers, body)
            return
        cleaned_len = raw_len.strip()
        if not cleaned_len or not cleaned_len.isascii() or not cleaned_len.isdigit():
            status, headers, body = _json_response(
                HTTPStatus.BAD_REQUEST, {"error": "Invalid Content-Length header."}
            )
            self._write_response(status, headers, body)
            return
        length = int(cleaned_len)
        if length > MAX_HTTP_BODY_BYTES:
            status, headers, body = _json_response(
                HTTPStatus.REQUEST_ENTITY_TOO_LARGE,
                {"error": f"Request body exceeds {MAX_HTTP_BODY_BYTES} bytes."},
            )
            self._write_response(status, headers, body)
            return
        rejection = precheck_http_request(
            "POST",
            self.path,
            {k: v for k, v in self.headers.items()},
            token=self.server.token,
            loopback_only=self.server.loopback_only,
        )
        if rejection is not None:
            # Reject unauthenticated / cross-origin callers without buffering their body. The
            # body is still read and discarded (bounded by MAX_HTTP_BODY_BYTES and the read
            # deadline, which stays armed) so closing the socket is a clean FIN: closing with
            # unread data makes Linux send RST, which can drop the 401 before the client reads it.
            self._write_response(*rejection)
            with contextlib.suppress(OSError):
                self.wfile.flush()
                remaining = length
                while remaining > 0:
                    chunk = self.rfile.read(min(remaining, 65536))
                    if not chunk:
                        break
                    remaining -= len(chunk)
            self._finish_reading()
            return
        body = self.rfile.read(length)
        if len(body) < length:
            return  # client went away or the read deadline shut the socket
        self._dispatch("POST", body)


def build_http_server(
    server: MCPServer,
    *,
    host: str = "127.0.0.1",
    port: int = 8765,
    token: str | None = None,
    allow_unauthenticated: bool = False,
) -> ThreadingHTTPServer:
    """Build a Streamable HTTP MCP server with loopback/token/Origin/Host security guards."""
    clean_token: str | None = None
    if token is not None:
        clean_token = token.strip()
        if not clean_token:
            raise ConfigError("Bearer token must not be empty or whitespace.")
        if any(ord(ch) < 32 or ord(ch) == 127 for ch in clean_token):
            raise ConfigError("Bearer token must not contain control characters.")
    loopback = is_loopback_host(host)
    if not loopback and not clean_token and not allow_unauthenticated:
        raise ConfigError(
            f"Refusing to bind MCP HTTP server to non-loopback host '{host}' without a bearer "
            "token. Set --token / MVD_MCP_TOKEN, or pass --allow-unauthenticated on a trusted "
            "private network."
        )
    return _MCPHTTPServer(
        (host, port),
        server,
        token=clean_token,
        loopback_only=loopback,
    )


def serve_http(
    server: MCPServer,
    *,
    host: str = "127.0.0.1",
    port: int = 8765,
    token: str | None = None,
    allow_unauthenticated: bool = False,
) -> None:
    """Start the Streamable HTTP MCP server and block until interrupted."""
    httpd = build_http_server(
        server,
        host=host,
        port=port,
        token=token,
        allow_unauthenticated=allow_unauthenticated,
    )
    bound_host, bound_port = httpd.server_address[:2]
    log.info("mvdirector MCP Streamable HTTP listening on http://%s:%s/mcp", bound_host, bound_port)
    try:
        with contextlib.suppress(KeyboardInterrupt):
            httpd.serve_forever()
    finally:
        httpd.server_close()
