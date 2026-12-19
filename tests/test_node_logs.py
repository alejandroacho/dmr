"""
Tests for gateway/node_logs.py and the /admin/logs endpoints.
SSH is mocked: every test replaces `node_logs._ssh`.
"""

from __future__ import annotations

import asyncio
import json
import logging

import pytest
from httpx import ASGITransport, AsyncClient

from gateway import node_logs


NODES = {"head": "192.168.200.12", "worker": "192.168.200.13", "media": "192.168.1.86"}


@pytest.fixture(autouse=True)
def nodes(monkeypatch):
    monkeypatch.setattr(node_logs, "LOG_NODES", dict(NODES))


class FakeSSH:
    """Records the commands and answers per host."""

    def __init__(self, answers):
        self.answers = answers
        self.calls: list[tuple[str, str]] = []

    async def __call__(self, host, command):
        self.calls.append((host, command))
        answer = self.answers[host]
        if isinstance(answer, Exception):
            raise answer
        return answer


def _ps(*containers):
    return "\n".join(json.dumps(c) for c in containers).encode()


# ──────────────────────────────────────────────────────
#  Configuration and parsing
# ──────────────────────────────────────────────────────

class TestParsing:

    def test_parse_nodes(self):
        assert node_logs.parse_nodes("head=192.168.200.12, media=192.168.1.86,") == {
            "head": "192.168.200.12",
            "media": "192.168.1.86",
        }

    def test_parse_nodes_skips_malformed_entries(self):
        assert node_logs.parse_nodes("head,BAD=1.2.3.4,x=-oProxyCommand=sh,ok=gx10-45d8") == {"ok": "gx10-45d8"}

    def test_default_nodes_are_the_spark_cluster(self):
        nodes = node_logs.parse_nodes(node_logs._default_nodes())
        assert nodes["head"] == node_logs.RAY_HEAD_HOST
        assert nodes["worker"] == node_logs.SPARK_WORKER_HOSTS[0]

    def test_timestamps_are_padded_to_nanoseconds(self):
        assert node_logs.normalize_timestamp("2026-12-17T23:12:53.6669368Z") == "2026-12-17T23:12:53.666936800Z"
        assert node_logs.normalize_timestamp("2026-12-17T23:12:53Z") == "2026-12-17T23:12:53.000000000Z"
        assert node_logs.normalize_timestamp("yesterday") is None
        # the right shape, but no such instant: browsers can't format it
        assert node_logs.normalize_timestamp("2026-99-99T99:99:99Z") is None
        assert node_logs.normalize_timestamp("2026-02-30T10:00:00Z") is None
        assert node_logs.normalize_timestamp("2026-12-17T23:12:53Z\n") is None

    def test_clean_text_strips_colors_and_keeps_the_last_progress_frame(self):
        assert node_logs.clean_text("\x1b[32m[INFO]\x1b[0m got prompt") == "[INFO] got prompt"
        assert node_logs.clean_text(" 10%|#   | 1/10\r 50%|#####   | 5/10\r") == " 50%|#####   | 5/10"
        assert node_logs.clean_text("tab\tkept\x07") == "tab\tkept"

    def test_parse_line(self):
        assert node_logs.parse_line("2026-12-17T23:12:53.1Z INFO: up") == {
            "ts": "2026-12-17T23:12:53.100000000Z",
            "text": "INFO: up",
        }
        assert node_logs.parse_line("no timestamp here") == {"ts": None, "text": "no timestamp here"}


# ──────────────────────────────────────────────────────
#  Sources
# ──────────────────────────────────────────────────────

class TestListSources:

    @pytest.mark.asyncio
    async def test_lists_every_node_and_reports_the_unreachable_one(self, monkeypatch):
        fake = FakeSSH({
            "192.168.200.12": (0, _ps(
                {"Names": "vllm_node", "Image": "vllm-node-b12x", "State": "running", "Status": "Up 8 weeks"},
                {"Names": "old", "Image": "x", "State": "exited", "Status": "Exited (0) 2 days ago"},
                {"Names": "dsv41-1017-exl3-tf", "Image": "tensorfold-dsv41:exl3", "State": "running", "Status": "Up 2 weeks"},
                {"Names": "blackwell-gateway", "Image": "blackwell-gateway-gateway", "State": "running",
                 "Status": "Up 2 weeks (healthy)"},
            ) + b"\nnot json", b""),
            "192.168.200.13": (255, b"", b"ssh: connect to host 192.168.200.13 port 22: No route to host\n"),
            "192.168.1.86": node_logs.LogsError("192.168.1.86: no answer in 30 s"),
        })
        monkeypatch.setattr(node_logs, "_ssh", fake)

        nodes = await node_logs.list_sources()

        assert [n["name"] for n in nodes] == ["head", "worker", "media"]
        head, worker, media = nodes
        assert head["online"] is True and head["error"] is None
        # the gateway first, then running containers, then the rest
        assert [c["name"] for c in head["containers"]] == ["blackwell-gateway", "dsv41-1017-exl3-tf", "vllm_node", "old"]
        assert head["containers"][0]["role"] == "gateway"
        assert head["containers"][1]["role"] == "container"
        assert worker["online"] is False
        assert worker["error"] == "192.168.200.13: ssh: connect to host 192.168.200.13 port 22: No route to host"
        assert media["online"] is False and "no answer" in media["error"]
        expected = f"timeout {node_logs._REMOTE_TIMEOUT_S} docker ps -a --format '{{{{json .}}}}'"
        assert all(command == expected for _, command in fake.calls)


# ──────────────────────────────────────────────────────
#  Reading a log
# ──────────────────────────────────────────────────────

class TestReadLogs:

    @pytest.mark.asyncio
    async def test_reads_the_tail_with_timestamps(self, monkeypatch):
        fake = FakeSSH({"192.168.200.13": (0, (
            b"2026-12-17T23:00:00.5Z info: dsv41: ready\n"
            b"2026-12-17T23:00:01.000000001Z \x1b[33mwarning\x1b[0m: slow\n\n"
        ), b"")})
        monkeypatch.setattr(node_logs, "_ssh", fake)

        result = await node_logs.read_logs("worker", "dsv41-1017-exl3-tf", tail=50)

        assert result["lines"] == [
            {"ts": "2026-12-17T23:00:00.500000000Z", "text": "info: dsv41: ready"},
            {"ts": "2026-12-17T23:00:01.000000001Z", "text": "warning: slow"},
        ]
        host, command = fake.calls[0]
        assert host == "192.168.200.13"
        assert "docker logs --timestamps --tail 50 dsv41-1017-exl3-tf 2>&1 | cut -c1-4000" in command
        assert "--since" not in command

    @pytest.mark.asyncio
    async def test_since_returns_only_newer_lines(self, monkeypatch):
        fake = FakeSSH({"192.168.200.12": (0, (
            b"2026-12-17T23:00:00.5Z seen already\n"
            b"2026-12-17T23:00:00.6Z new\n"
        ), b"")})
        monkeypatch.setattr(node_logs, "_ssh", fake)

        result = await node_logs.read_logs("head", "blackwell-gateway", since="2026-12-17T23:00:00.500000000Z")

        assert [line["text"] for line in result["lines"]] == ["new"]
        assert "--since 2026-12-17T23:00:00.500000000Z" in fake.calls[0][1]

    @pytest.mark.asyncio
    async def test_hide_probes_filters_on_the_node(self, monkeypatch):
        fake = FakeSSH({"192.168.200.12": (0, b"2026-12-17T23:00:00.5Z POST /v1/chat/completions -> 200\n", b"")})
        monkeypatch.setattr(node_logs, "_ssh", fake)

        result = await node_logs.read_logs("head", "blackwell-gateway", tail=300, hide_probes=True)

        command = fake.calls[0][1]
        assert f"docker logs --timestamps --tail {node_logs.PROBE_SCAN_LINES} blackwell-gateway 2>&1" in command
        assert "| grep -avE '" in command and command.endswith("| tail -n 300 | cut -c1-4000")
        assert result["hide_probes"] is True and len(result["lines"]) == 1

    def test_the_probe_pattern(self):
        import subprocess

        lines = [
            "2026 │ gateway.access │ INFO │ GET /v1/models → 200 in 0.4 ms",
            'INFO:     172.28.0.1:46166 - "GET /metrics HTTP/1.1" 404 Not Found',
            '[tensorfold] 172.28.0.2 "GET /v1/models HTTP/1.1" 200 -',
            'INFO:     127.0.0.1:55338 - "GET /v1/health HTTP/1.1" 200 OK',
            "GET /status/vram → 200",
            'INFO:     172.28.0.3:58710 - "GET /v1/profiles HTTP/1.1" 200 OK',
            "GET /server_info → 404 in 0.1 ms",
        ]
        kept = [
            "POST /v1/chat/completions → 200 in 4200.1 ms",
            "GET /v1/models/deepseek → 200",
            '"GET /healthz HTTP/1.1" 200',
            "Swap to dsv41 finished",
        ]
        out = subprocess.run(
            ["grep", "-avE", node_logs.PROBE_PATTERN], input="\n".join(lines + kept) + "\n",
            capture_output=True, text=True,
        ).stdout.splitlines()
        assert out == kept

    @pytest.mark.asyncio
    async def test_only_newlines_split_entries(self, monkeypatch):
        # text a container printed can't pose as a line of its own with a forged timestamp
        fake = FakeSSH({"192.168.200.12": (0, (
            b"2026-12-17T23:00:00.5Z a\x1c2099-01-01T00:00:00Z FAKE\xe2\x80\xa82026-99-99T99:99:99Z X\n"
            b"2026-12-17T23:00:01Z  10%|#    | 1/10\r 50%|#####   | 5/10\r\n"
        ), b"")})
        monkeypatch.setattr(node_logs, "_ssh", fake)

        lines = (await node_logs.read_logs("head", "media-node"))["lines"]

        assert [line["ts"] for line in lines] == ["2026-12-17T23:00:00.500000000Z", "2026-12-17T23:00:01.000000000Z"]
        assert lines[0]["text"].startswith("a2099-01-01T00:00:00Z FAKE")
        # a progress bar redrawn with \r: only its last state
        assert lines[1]["text"] == " 50%|#####   | 5/10"

    @pytest.mark.asyncio
    async def test_remote_commands_have_their_own_timeout(self, monkeypatch):
        fake = FakeSSH({"192.168.200.12": (0, b"", b"")})
        monkeypatch.setattr(node_logs, "_ssh", fake)
        await node_logs.read_logs("head", "blackwell-gateway", tail=10)
        command = fake.calls[0][1]
        assert command.startswith(f"timeout {node_logs._INSPECT_TIMEOUT_S} docker container inspect ")
        assert f"timeout {node_logs._REMOTE_TIMEOUT_S} docker logs --timestamps --tail 10 blackwell-gateway" in command
        assert node_logs._REMOTE_TIMEOUT_S < node_logs.SSH_TIMEOUT_S

    @pytest.mark.asyncio
    async def test_a_hung_docker_is_a_502_not_a_404(self, monkeypatch):
        monkeypatch.setattr(node_logs, "_ssh", FakeSSH({"192.168.200.12": (124, b"", b"docker did not answer\n")}))
        with pytest.raises(node_logs.LogsError) as error:
            await node_logs.read_logs("head", "blackwell-gateway")
        assert error.value.status == 502
        assert "docker did not answer" in str(error.value)

    @pytest.mark.asyncio
    async def test_ssh_sessions_per_node_are_capped(self, monkeypatch):
        running = {"now": 0, "max": 0}

        async def slow(host, command):
            running["now"] += 1
            running["max"] = max(running["max"], running["now"])
            await asyncio.sleep(0.01)
            running["now"] -= 1
            return 0, b"", b""

        monkeypatch.setattr(node_logs, "_ssh_unbounded", slow)
        monkeypatch.setattr(node_logs, "_ssh_slots", {})
        await asyncio.gather(*(node_logs._ssh("192.168.200.12", "true") for _ in range(12)))
        assert running["max"] == node_logs._MAX_SSH_PER_HOST

    @pytest.mark.asyncio
    async def test_tail_is_clamped(self, monkeypatch):
        fake = FakeSSH({"192.168.200.12": (0, b"", b"")})
        monkeypatch.setattr(node_logs, "_ssh", fake)
        result = await node_logs.read_logs("head", "blackwell-gateway", tail=10**9)
        assert result["tail"] == node_logs.MAX_TAIL

    @pytest.mark.asyncio
    async def test_missing_container_is_unknown(self, monkeypatch):
        monkeypatch.setattr(node_logs, "_ssh", FakeSSH({"192.168.200.12": (44, b"", b"")}))
        with pytest.raises(node_logs.UnknownContainer):
            await node_logs.read_logs("head", "gone")

    @pytest.mark.asyncio
    async def test_ssh_failure_is_a_502(self, monkeypatch):
        monkeypatch.setattr(node_logs, "_ssh", FakeSSH({"192.168.200.12": (255, b"", b"Permission denied\n")}))
        with pytest.raises(node_logs.LogsError) as error:
            await node_logs.read_logs("head", "blackwell-gateway")
        assert error.value.status == 502
        assert str(error.value) == "192.168.200.12: Permission denied"

    @pytest.mark.asyncio
    @pytest.mark.parametrize("name", ["-v", "a;rm -rf ~", "$(id)", "a b", "../x", "", "gateway\n"])
    async def test_unsafe_names_never_reach_ssh(self, monkeypatch, name):
        fake = FakeSSH({})
        monkeypatch.setattr(node_logs, "_ssh", fake)
        with pytest.raises(node_logs.UnknownContainer):
            await node_logs.read_logs("head", name)
        assert fake.calls == []

    @pytest.mark.asyncio
    async def test_unknown_node(self, monkeypatch):
        fake = FakeSSH({})
        monkeypatch.setattr(node_logs, "_ssh", fake)
        with pytest.raises(node_logs.UnknownNode):
            await node_logs.read_logs("node9", "blackwell-gateway")
        assert fake.calls == []

    @pytest.mark.asyncio
    async def test_bad_since(self, monkeypatch):
        fake = FakeSSH({})
        monkeypatch.setattr(node_logs, "_ssh", fake)
        for since in ("1h; id", "2026-99-99T99:99:99Z", "2026-12-17T23:00:00Z\n"):
            with pytest.raises(node_logs.InvalidRequest):
                await node_logs.read_logs("head", "blackwell-gateway", since=since)
        assert fake.calls == []


# ──────────────────────────────────────────────────────
#  Endpoints
# ──────────────────────────────────────────────────────

@pytest.fixture()
async def client():
    import gateway.app as app_module

    async with AsyncClient(transport=ASGITransport(app=app_module.app), base_url="http://test") as c:
        yield c


class TestEndpoints:

    @pytest.mark.asyncio
    async def test_sources(self, client, monkeypatch):
        async def fake_sources():
            return [{"name": "head", "host": "h", "online": True, "error": None, "containers": []}]

        monkeypatch.setattr(node_logs, "list_sources", fake_sources)
        resp = await client.get("/admin/logs")
        assert resp.status_code == 200
        assert resp.json() == {"nodes": [{"name": "head", "host": "h", "online": True, "error": None, "containers": []}]}

    @pytest.mark.asyncio
    async def test_container_logs(self, client, monkeypatch):
        seen = {}

        async def fake_read(node, container, tail, since, hide_probes):
            seen.update(node=node, container=container, tail=tail, since=since, hide_probes=hide_probes)
            return {"node": node, "container": container, "tail": tail, "since": since, "lines": []}

        monkeypatch.setattr(node_logs, "read_logs", fake_read)
        resp = await client.get("/admin/logs/worker/dsv41-1017-exl3-tf?tail=20&since=2026-12-17T23:00:00Z")
        assert resp.status_code == 200
        assert seen == {
            "node": "worker", "container": "dsv41-1017-exl3-tf", "tail": 20, "since": "2026-12-17T23:00:00Z",
            "hide_probes": False,
        }
        await client.get("/admin/logs/head/blackwell-gateway?hide_probes=true")
        assert seen["hide_probes"] is True

    @pytest.mark.asyncio
    async def test_container_logs_errors_keep_their_status(self, client, monkeypatch):
        async def fake_read(node, container, tail, since, hide_probes):
            raise node_logs.UnknownContainer("No container 'x' on head")

        monkeypatch.setattr(node_logs, "read_logs", fake_read)
        resp = await client.get("/admin/logs/head/x")
        assert resp.status_code == 404
        assert resp.json()["detail"] == "No container 'x' on head"

    @pytest.mark.asyncio
    @pytest.mark.parametrize("query", ["tail=0", "tail=5001", "since=1h"])
    async def test_container_logs_validates_the_query(self, client, query):
        resp = await client.get(f"/admin/logs/head/blackwell-gateway?{query}")
        assert resp.status_code == 422


class TestQuietLogReads:
    @staticmethod
    def _record(path):
        return logging.LogRecord(
            "uvicorn.access", logging.INFO, __file__, 1, '%s - "%s %s HTTP/%s" %d',
            ("172.28.0.1:1234", "GET", path, "1.1", 200), None,
        )

    def test_drops_the_reads_of_the_logs(self):
        from gateway.app import QuietLogReads

        quiet = QuietLogReads()
        assert not quiet.filter(self._record("/admin/logs"))
        assert not quiet.filter(self._record("/admin/logs/head/blackwell-gateway?tail=300&hide_probes=true"))

    def test_keeps_everything_else(self):
        from gateway.app import QuietLogReads

        quiet = QuietLogReads()
        assert quiet.filter(self._record("/v1/chat/completions"))
        assert quiet.filter(self._record("/health"))
        assert quiet.filter(logging.LogRecord("uvicorn.access", logging.INFO, __file__, 1, "plain", None, None))

    def test_is_installed_on_uvicorn_access(self):
        from gateway.app import QuietLogReads

        assert any(isinstance(f, QuietLogReads) for f in logging.getLogger("uvicorn.access").filters)
