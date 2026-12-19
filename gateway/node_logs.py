"""
Container logs of the cluster's nodes
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Read-only. Lists the Docker containers of every node and returns the tail of
one container's log (`docker logs`): the Gateway's own, the model ranks that
TensorFold or vLLM run on each Spark, and the media node's containers, without
an SSH session per box.

Every node, this one included, is read over SSH with the Gateway's key (the
one the orchestrator already uses to reach the workers and the head's host),
so one code path covers them all. Nodes come from LOG_NODES
("head=192.168.200.12,worker=192.168.200.13,media=192.168.1.86"); unset, they
are the head and the workers of the Spark cluster.

Nothing here can change a container: only `docker ps -a`, `docker container
inspect` and `docker logs` run, with every value shell-quoted and checked
against a pattern first.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import shlex
from datetime import datetime
from typing import Any

from gateway.config import RAY_HEAD_HOST, SPARK_SSH_KEY, SPARK_SSH_USER, SPARK_WORKER_HOSTS

logger = logging.getLogger("gateway.logs")

NODE_NAME_PATTERN = r"^[a-z0-9][a-z0-9_-]{0,31}$"
# Docker's own rule for container names, capped.
CONTAINER_NAME_PATTERN = r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$"
# RFC 3339 in UTC, as this module returns them (`ts` of a line).
SINCE_PATTERN = r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(\.\d{1,9})?Z$"

# Always used with fullmatch: `$` alone would also accept a trailing newline.
_NODE_NAME_RE = re.compile(NODE_NAME_PATTERN)
_CONTAINER_NAME_RE = re.compile(CONTAINER_NAME_PATTERN)
_SINCE_RE = re.compile(SINCE_PATTERN)
_HOST_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9.:-]*")
_TIMESTAMP_RE = re.compile(r"(\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2})(?:\.(\d{1,9}))?Z")
# Colors and cursor moves (ComfyUI, uvicorn, tqdm).
_ANSI_RE = re.compile(r"\x1b\[[0-9;?]*[ -/]*[@-~]|\x1b[@-Z\\-_]")
_CONTROL_RE = re.compile(r"[\x00-\x08\x0b-\x1f\x7f]")

MAX_TAIL = 5000
DEFAULT_TAIL = 300
# A line longer than this is cut on the node, so a base64 dump never crosses SSH whole.
MAX_LINE_BYTES = 4000
SSH_TIMEOUT_S = float(os.getenv("LOG_SSH_TIMEOUT_S", "30"))
# Each docker command on the node gets less than the local timeout, so a hung dockerd never leaves
# it running there after ssh is killed here (no pty: the remote side gets no SIGHUP).
_REMOTE_TIMEOUT_S = max(1, int(SSH_TIMEOUT_S) - 5)
_INSPECT_TIMEOUT_S = 10
# `timeout` exits with this when it had to stop the command.
_TIMED_OUT_RC = 124
# SSH sessions at once per node: a client hammering the routes can't flood sshd (MaxStartups) or
# compete with the model for the CPU; the rest wait their turn.
_MAX_SSH_PER_HOST = 3
_ssh_slots: dict[str, asyncio.Semaphore] = {}
# Both gateways' images: blackwell-gateway-gateway (head), blackwell-gateway:latest (media).
GATEWAY_IMAGE_PREFIX = "blackwell-gateway"
# `docker container inspect` exits with this when the container doesn't exist.
_NO_SUCH_CONTAINER_RC = 44

# Health checks, status polls and clients probing what kind of server answers: about 99% of a
# gateway's log (2 lines a second). With `hide_probes` they are dropped on the node, from the
# last PROBE_SCAN_LINES lines, so `tail` counts the lines worth reading. POSIX ERE for grep -E;
# matches the gateway's access log (`GET /v1/models → 200`) and uvicorn's / TensorFold's
# (`"GET /health HTTP/1.1" 200`).
PROBE_PATTERN = (
    r'(^|["[:space:]])(GET|HEAD) /(health|v1/health|metrics|v1/models|v1/profiles(/active)?'
    r'|status/[A-Za-z0-9_-]+|v1/stats|server_info|get_server_info|api/tags|api/v0/models|api/version)'
    r'([[:space:]?"]|$)'
)
# ~3.5 s on a long log: ~4 days of the head's gateway (2 probe lines a second), ~7 weeks of the
# media node's adapter, whose last real line can be weeks old. A poll with `since` only reads what
# came after it.
PROBE_SCAN_LINES = 1_000_000


class LogsError(Exception):
    """A failure to report to the client with `status`."""

    status = 502


class UnknownNode(LogsError):
    status = 404


class UnknownContainer(LogsError):
    status = 404


class InvalidRequest(LogsError):
    status = 422


def _default_nodes() -> str:
    nodes = [f"head={RAY_HEAD_HOST}"]
    for index, host in enumerate(SPARK_WORKER_HOSTS):
        nodes.append(f"worker{'' if index == 0 else index + 1}={host}")
    return ",".join(nodes)


def parse_nodes(raw: str) -> dict[str, str]:
    """`name=host` pairs, comma separated. Malformed entries are skipped (and logged)."""
    nodes: dict[str, str] = {}
    for item in raw.split(","):
        if not item.strip():
            continue
        name, sep, host = (part.strip() for part in item.partition("="))
        if not sep or not _NODE_NAME_RE.fullmatch(name) or not _HOST_RE.fullmatch(host):
            logger.warning("LOG_NODES: ignoring %r (expected name=host)", item.strip())
            continue
        nodes[name] = host
    return nodes


LOG_NODES: dict[str, str] = parse_nodes(os.getenv("LOG_NODES", "").strip() or _default_nodes())


async def _ssh(host: str, command: str) -> tuple[int, bytes, bytes]:
    """Runs `command` on `host` with the Gateway's key: (exit code, stdout, stderr)."""
    slots = _ssh_slots.setdefault(host, asyncio.Semaphore(_MAX_SSH_PER_HOST))
    async with slots:
        return await _ssh_unbounded(host, command)


async def _ssh_unbounded(host: str, command: str) -> tuple[int, bytes, bytes]:
    proc = await asyncio.create_subprocess_exec(
        "ssh",
        "-i", SPARK_SSH_KEY,
        "-o", "BatchMode=yes",
        "-o", "StrictHostKeyChecking=accept-new",
        "-o", "ConnectTimeout=10",
        f"{SPARK_SSH_USER}@{host}",
        command,
        stdin=asyncio.subprocess.DEVNULL,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    try:
        stdout, stderr = await asyncio.wait_for(proc.communicate(), SSH_TIMEOUT_S)
    except asyncio.TimeoutError:
        raise LogsError(f"{host}: no answer in {SSH_TIMEOUT_S:.0f} s") from None
    finally:
        # A timeout or a client that hung up must not leave the ssh process behind.
        if proc.returncode is None:
            proc.kill()
            await proc.wait()
    return proc.returncode or 0, stdout, stderr


def _ssh_error(host: str, rc: int, stderr: bytes) -> str:
    message = stderr.decode(errors="replace").strip().splitlines()
    return f"{host}: {message[-1] if message else f'exit code {rc}'}"


def _node_host(node: str) -> str:
    host = LOG_NODES.get(node)
    if host is None:
        raise UnknownNode(f"Unknown node '{node}'")
    return host


def _container_summary(raw: dict[str, Any]) -> dict[str, Any]:
    image = str(raw.get("Image") or "")
    return {
        "name": str(raw.get("Names") or "").split(",")[0],
        "image": image,
        "state": str(raw.get("State") or ""),
        "status": str(raw.get("Status") or ""),
        "created_at": str(raw.get("CreatedAt") or ""),
        "role": "gateway" if image.startswith(GATEWAY_IMAGE_PREFIX) else "container",
    }


def _sort_key(container: dict[str, Any]) -> tuple:
    return (container["role"] != "gateway", container["state"] != "running", container["name"])


async def _node_sources(node: str, host: str) -> dict[str, Any]:
    result: dict[str, Any] = {"name": node, "host": host, "online": False, "error": None, "containers": []}
    try:
        rc, stdout, stderr = await _ssh(
            host, f"timeout {_REMOTE_TIMEOUT_S} docker ps -a --format " + shlex.quote("{{json .}}")
        )
    except LogsError as error:
        result["error"] = str(error)
        return result
    if rc != 0:
        result["error"] = _ssh_error(host, rc, stderr)
        return result
    containers = []
    for line in stdout.decode(errors="replace").splitlines():
        try:
            raw = json.loads(line)
        except ValueError:
            continue
        if isinstance(raw, dict):
            summary = _container_summary(raw)
            if summary["name"]:
                containers.append(summary)
    result["online"] = True
    result["containers"] = sorted(containers, key=_sort_key)
    return result


async def list_sources() -> list[dict[str, Any]]:
    """Every node with its containers (running or not). A node that can't be reached is
    reported with its error instead of failing the whole list."""
    return list(await asyncio.gather(*(_node_sources(node, host) for node, host in LOG_NODES.items())))


def normalize_timestamp(value: str) -> str | None:
    """Docker's RFC3339Nano drops trailing zeros; padded to 9 digits, timestamps sort as text."""
    match = _TIMESTAMP_RE.fullmatch(value)
    if not match:
        return None
    try:
        datetime.strptime(match.group(1), "%Y-%m-%dT%H:%M:%S")
    except ValueError:
        # the right shape but no such instant (2026-99-99T99:99:99Z): clients can't parse it
        return None
    return f"{match.group(1)}.{(match.group(2) or '').ljust(9, '0')}Z"


def clean_text(text: str) -> str:
    """A log line as a person reads it: no colors, and of a progress bar redrawn with
    carriage returns, only its last state."""
    text = _ANSI_RE.sub("", text)
    if "\r" in text:
        frames = [frame for frame in text.split("\r") if frame.strip()]
        text = frames[-1] if frames else ""
    return _CONTROL_RE.sub("", text).rstrip()


def parse_line(raw: str) -> dict[str, Any]:
    """`<timestamp> <text>`, as `docker logs --timestamps` prints each entry."""
    stamp, _, text = raw.partition(" ")
    timestamp = normalize_timestamp(stamp)
    if timestamp is None:
        return {"ts": None, "text": clean_text(raw)}
    return {"ts": timestamp, "text": clean_text(text)}


async def read_logs(
    node: str,
    container: str,
    tail: int = DEFAULT_TAIL,
    since: str | None = None,
    hide_probes: bool = False,
) -> dict[str, Any]:
    """The last `tail` lines of `container` on `node`, oldest first. With `since` (a `ts`
    this module returned), only the lines after it: what a client following the log asks.
    With `hide_probes`, the last `tail` lines that aren't health checks or status polls."""
    host = _node_host(node)
    if not _CONTAINER_NAME_RE.fullmatch(container):
        raise UnknownContainer(f"Unknown container '{container}'")
    tail = max(1, min(int(tail), MAX_TAIL))
    since_ts = None
    if since:
        since_ts = normalize_timestamp(since) if _SINCE_RE.fullmatch(since) else None
        if since_ts is None:
            raise InvalidRequest("`since` must be an RFC 3339 timestamp in UTC")

    name = shlex.quote(container)
    logs = [
        "timeout", str(_REMOTE_TIMEOUT_S),
        "docker", "logs", "--timestamps", "--tail", str(PROBE_SCAN_LINES if hide_probes else tail),
    ]
    if since_ts:
        logs += ["--since", since_ts]
    pipeline = f"{shlex.join(logs)} {name} 2>&1"
    if hide_probes:
        pipeline += f" | grep -avE {shlex.quote(PROBE_PATTERN)} | tail -n {tail}"
    command = (
        f"timeout {_INSPECT_TIMEOUT_S} docker container inspect --format '{{{{.Id}}}}' {name} >/dev/null 2>&1; "
        f"rc=$?; if [ $rc -eq {_TIMED_OUT_RC} ]; then echo 'docker did not answer' >&2; exit {_TIMED_OUT_RC}; "
        f"elif [ $rc -ne 0 ]; then exit {_NO_SUCH_CONTAINER_RC}; fi; "
        f"{pipeline} | cut -c1-{MAX_LINE_BYTES}"
    )
    rc, stdout, stderr = await _ssh(host, command)
    if rc == _NO_SUCH_CONTAINER_RC:
        raise UnknownContainer(f"No container '{container}' on {node}")
    if rc != 0:
        raise LogsError(_ssh_error(host, rc, stderr))

    # Only "\n" ends an entry (docker stamps each one). splitlines() would also split on "\r",
    # "\x1c", "\u2028"…, turning text a container printed into a line with a timestamp of its choosing.
    lines = [parse_line(raw) for raw in stdout.decode(errors="replace").split("\n") if raw.strip()]
    if since_ts:
        # `docker logs --since` includes the entry at that very instant: the client has it.
        lines = [line for line in lines if line["ts"] is None or line["ts"] > since_ts]
    return {
        "node": node,
        "container": container,
        "tail": tail,
        "since": since_ts,
        "hide_probes": hide_probes,
        "lines": lines,
    }
