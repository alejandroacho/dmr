"""
Tests for models served by several nodes under one name — Qwen4-35B Cyber-Frost
on TensorFold, one replica per Spark.

Each replica is a whole model (TP=1) with its own recipe checkout, container
and port on its own node: the Gateway launches it there over SSH, probes it
there, and spreads requests over the replicas that are up, keeping each
conversation on the replica that holds its prompt cache.
"""

from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
import pytest_asyncio
from httpx import ASGITransport, AsyncClient

from gateway.admission import AdmissionQueue
from gateway.config import (
    ALL_MODELS,
    DEFAULT_PROFILE_KEY,
    DSV41_FLASH,
    PROFILE_DSV41,
    PROFILE_QWEN4,
    PROFILES,
    QWEN4_SPARK1,
    QWEN4_SPARK2,
    RAY_HEAD_HOST,
    SPARK_WORKER_HOSTS,
)
from gateway.orchestrator import ContainerOrchestrator
from gateway.proxy import InferenceProxy
from gateway.replicas import ReplicaBalancer
from gateway.router import SmartRouter
from gateway.schemas import AgentRequest, ContainerState


def _orchestrator(vram_monitor, backend) -> ContainerOrchestrator:
    return ContainerOrchestrator(vram_monitor=vram_monitor, backend=backend)


REPLICAS = [QWEN4_SPARK1, QWEN4_SPARK2]


# ──────────────────────────────────────────────────────
#  Catalog wiring
# ──────────────────────────────────────────────────────

def test_qwen4_is_on_demand_with_one_replica_per_spark():
    assert PROFILES["qwen4"] is PROFILE_QWEN4
    assert DEFAULT_PROFILE_KEY == "dsv41"
    assert PROFILE_QWEN4.primary_models == REPLICAS
    assert all(m in ALL_MODELS for m in REPLICAS)
    assert {m.name for m in REPLICAS} == {"qwen4-35b"}
    assert [m.host for m in REPLICAS] == [RAY_HEAD_HOST, SPARK_WORKER_HOSTS[0]]
    assert len({m.container_name for m in REPLICAS}) == 2
    assert all(m.engine == "tensorfold" and m.cluster_nodes == 1 for m in REPLICAS)
    assert PROFILE_QWEN4.skip_vram_check is True


@pytest.mark.parametrize("model", REPLICAS, ids=lambda m: m.container_name)
def test_qwen4_replica_tells_start_sh_its_settings(model):
    """The recipe defaults to the stock Qwen, port 8888 and one shared
    container name; each replica must say what the Gateway expects."""
    env = model.extra_env
    assert env["CYBER"] == "1"
    assert env["PORT"] == str(model.port)
    assert env["CONTAINER_NAME"] == model.container_name
    assert model.hf_model_id == "Blackfrost-AI/Cyber-Frost-35B-FP8"


def test_router_resolves_qwen4_by_name():
    assert SmartRouter._find_profile_for_model("qwen4-35b") is PROFILE_QWEN4
    assert SmartRouter._find_profile_for_model("qwen4") is PROFILE_QWEN4
    assert SmartRouter._find_profile_for_model("deepseek-v4.1-flash") is PROFILE_DSV41


# ──────────────────────────────────────────────────────
#  Each replica on its own node
# ──────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_worker_replica_starts_on_the_worker(mock_vram_monitor, mock_backend):
    orch = _orchestrator(mock_vram_monitor, mock_backend)

    with patch.object(orch, "_wait_for_free_memory", AsyncMock()), \
         patch.object(orch, "_run_on_head", AsyncMock(return_value="")) as head, \
         patch.object(orch, "_run_on_worker", AsyncMock(return_value="")) as worker:
        await orch._start_tensorfold(QWEN4_SPARK2)

    head.assert_not_awaited()
    host, command = worker.await_args.args
    assert host == QWEN4_SPARK2.host
    assert f"cd {QWEN4_SPARK2.launcher_dir} &&" in command
    assert "./start.sh" in command
    assert f"CONTAINER_NAME={QWEN4_SPARK2.container_name}" in command
    assert f"> {QWEN4_SPARK2.launcher_log_dir}/gateway-start.log" in command


@pytest.mark.asyncio
async def test_head_replica_starts_on_the_head(mock_vram_monitor, mock_backend):
    orch = _orchestrator(mock_vram_monitor, mock_backend)

    with patch.object(orch, "_wait_for_free_memory", AsyncMock()), \
         patch.object(orch, "_run_on_head", AsyncMock(return_value="")) as head, \
         patch.object(orch, "_run_on_worker", AsyncMock(return_value="")) as worker:
        await orch._start_tensorfold(QWEN4_SPARK1)

    worker.assert_not_awaited()
    assert f"CONTAINER_NAME={QWEN4_SPARK1.container_name}" in head.await_args.args[0]


@pytest.mark.asyncio
async def test_worker_replica_stops_on_the_worker(mock_vram_monitor, mock_backend):
    orch = _orchestrator(mock_vram_monitor, mock_backend)

    with patch.object(orch, "_run_on_worker", AsyncMock(return_value="")) as worker:
        await orch._stop_tensorfold(QWEN4_SPARK2)

    host, command = worker.await_args.args
    assert host == QWEN4_SPARK2.host
    assert "./stop.sh" in command
    assert f"CONTAINER_NAME={QWEN4_SPARK2.container_name}" in command


@pytest.mark.asyncio
async def test_memory_gate_checks_only_the_replicas_node(mock_vram_monitor, mock_backend):
    orch = _orchestrator(mock_vram_monitor, mock_backend)
    asked: list[str] = []

    async def _free(host):
        asked.append(host)
        return 115

    with patch.object(orch, "_mem_available_gib", side_effect=_free):
        await orch._wait_for_free_memory(QWEN4_SPARK2)

    assert asked == [QWEN4_SPARK2.host]


@pytest.mark.asyncio
async def test_health_probe_goes_to_the_replicas_node(mock_vram_monitor, mock_backend):
    orch = _orchestrator(mock_vram_monitor, mock_backend)

    response = MagicMock(status=200)
    ctx = MagicMock()
    ctx.__aenter__ = AsyncMock(return_value=response)
    ctx.__aexit__ = AsyncMock(return_value=False)
    session = MagicMock()
    session.get = MagicMock(return_value=ctx)

    with patch.object(orch, "_health_session", AsyncMock(return_value=session)):
        await orch._check_vllm_health(
            QWEN4_SPARK2.container_name, QWEN4_SPARK2.port, QWEN4_SPARK2.engine
        )

    assert session.get.call_args.args[0] == f"http://{QWEN4_SPARK2.host}:8890/v1/models"


def test_proxy_sends_requests_to_the_replicas_node():
    proxy = InferenceProxy(hostname_resolver=lambda name, engine: "resolved")
    assert proxy._backend_host(QWEN4_SPARK2) == QWEN4_SPARK2.host
    assert proxy._backend_host(DSV41_FLASH) == "resolved"


# ──────────────────────────────────────────────────────
#  Swapping to and restarting replicas
# ──────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_swap_starts_replicas_together(mock_vram_monitor, mock_backend):
    """Sequential starts would double the swap: the second replica would only
    begin loading once the first one answered."""
    orch = _orchestrator(mock_vram_monitor, mock_backend)
    running = 0
    peak = 0

    async def _start(model, strategy, restart=False):
        nonlocal running, peak
        running += 1
        peak = max(peak, running)
        await asyncio.sleep(0)
        running -= 1

    with patch.object(orch, "_teardown_current", AsyncMock()), \
         patch.object(orch, "_ensure_container_running", side_effect=_start), \
         patch.object(orch, "_wait_all_ready", AsyncMock()), \
         patch.object(orch, "_persist_state"):
        assert await orch.switch_profile(PROFILE_QWEN4) is True

    assert peak == 2
    assert orch.active_profile == "qwen4"


@pytest.mark.asyncio
async def test_swap_survives_one_failed_replica(mock_vram_monitor, mock_backend):
    orch = _orchestrator(mock_vram_monitor, mock_backend)

    async def _start(model, strategy, restart=False):
        if model is QWEN4_SPARK2:
            raise RuntimeError("start.sh for 'qwen4-35b' failed")

    with patch.object(orch, "_teardown_current", AsyncMock()), \
         patch.object(orch, "_ensure_container_running", side_effect=_start), \
         patch.object(orch, "_wait_all_ready", AsyncMock()) as wait, \
         patch.object(orch, "_persist_state"):
        assert await orch.switch_profile(PROFILE_QWEN4) is True

    assert wait.await_args.args[0] == [QWEN4_SPARK1]
    assert orch._container_states[QWEN4_SPARK2.container_name] == ContainerState.ERROR


@pytest.mark.asyncio
async def test_swap_fails_when_every_replica_fails(mock_vram_monitor, mock_backend):
    orch = _orchestrator(mock_vram_monitor, mock_backend)

    with patch.object(orch, "_teardown_current", AsyncMock()), \
         patch.object(orch, "_ensure_container_running",
                      AsyncMock(side_effect=RuntimeError("no weights"))), \
         patch.object(orch, "_persist_state"):
        assert await orch.switch_profile(PROFILE_QWEN4) is False


@pytest.mark.asyncio
async def test_restart_replica_restarts_only_that_one(mock_vram_monitor, mock_backend):
    orch = _orchestrator(mock_vram_monitor, mock_backend)
    orch._active_profile = "qwen4"
    orch._container_states[QWEN4_SPARK1.container_name] = ContainerState.READY
    orch._container_states[QWEN4_SPARK2.container_name] = ContainerState.ERROR

    with patch.object(orch, "_ensure_container_running", AsyncMock()) as start, \
         patch.object(orch, "_wait_all_ready", AsyncMock()) as wait:
        assert await orch.restart_replica(QWEN4_SPARK2) is True

    assert start.await_args.args[0] is QWEN4_SPARK2
    assert start.await_args.kwargs["restart"] is True
    wait.assert_awaited_once_with([QWEN4_SPARK2])


@pytest.mark.asyncio
async def test_restart_replica_skips_a_profile_no_longer_active(
    mock_vram_monitor, mock_backend
):
    orch = _orchestrator(mock_vram_monitor, mock_backend)
    orch._active_profile = "dsv41"

    with patch.object(orch, "_ensure_container_running", AsyncMock()) as start:
        assert await orch.restart_replica(QWEN4_SPARK2) is False

    start.assert_not_awaited()


@pytest.mark.asyncio
async def test_restart_replica_that_fails_stays_error(mock_vram_monitor, mock_backend):
    orch = _orchestrator(mock_vram_monitor, mock_backend)
    orch._active_profile = "qwen4"

    with patch.object(orch, "_ensure_container_running",
                      AsyncMock(side_effect=RuntimeError("node down"))):
        assert await orch.restart_replica(QWEN4_SPARK2) is False

    assert orch._container_states[QWEN4_SPARK2.container_name] == ContainerState.ERROR


# ──────────────────────────────────────────────────────
#  ReplicaBalancer
# ──────────────────────────────────────────────────────

def _ready(*models):
    names = {m.container_name for m in models}
    return lambda name: name in names


def test_balancer_leaves_single_models_alone():
    balancer = ReplicaBalancer()
    assert balancer.pick(PROFILE_DSV41, DSV41_FLASH, _ready()) is DSV41_FLASH


def test_balancer_only_picks_ready_replicas():
    balancer = ReplicaBalancer()
    chosen = balancer.pick(PROFILE_QWEN4, QWEN4_SPARK1, _ready(QWEN4_SPARK2), "a|")
    assert chosen is QWEN4_SPARK2


def test_balancer_returns_the_routed_model_when_none_is_ready():
    """The caller's not-ready path then swaps or restarts the profile."""
    balancer = ReplicaBalancer()
    assert balancer.pick(PROFILE_QWEN4, QWEN4_SPARK2, _ready()) is QWEN4_SPARK2


def test_balancer_spreads_new_conversations_by_load():
    balancer = ReplicaBalancer()
    ready = _ready(*REPLICAS)
    first = balancer.pick(PROFILE_QWEN4, QWEN4_SPARK1, ready, "agent-a|")
    balancer.acquire(first)
    second = balancer.pick(PROFILE_QWEN4, QWEN4_SPARK1, ready, "agent-b|")
    assert {first.container_name, second.container_name} == {
        m.container_name for m in REPLICAS
    }


def test_balancer_keeps_a_conversation_on_its_replica():
    """Its prompt cache lives there: moving means prefilling it all again."""
    balancer = ReplicaBalancer()
    ready = _ready(*REPLICAS)
    home = balancer.pick(PROFILE_QWEN4, QWEN4_SPARK1, ready, "agent-a|s1")
    balancer.acquire(home)          # one request already running there
    assert balancer.pick(PROFILE_QWEN4, QWEN4_SPARK1, ready, "agent-a|s1") is home


def test_balancer_moves_a_conversation_off_a_much_busier_replica():
    balancer = ReplicaBalancer()
    ready = _ready(*REPLICAS)
    home = balancer.pick(PROFILE_QWEN4, QWEN4_SPARK1, ready, "agent-a|")
    for _ in range(ReplicaBalancer.REBALANCE_GAP):
        balancer.acquire(home)
    assert balancer.pick(PROFILE_QWEN4, QWEN4_SPARK1, ready, "agent-a|") is not home


def test_balancer_moves_a_conversation_off_a_down_replica():
    balancer = ReplicaBalancer()
    home = balancer.pick(PROFILE_QWEN4, QWEN4_SPARK1, _ready(*REPLICAS), "agent-a|")
    other = next(m for m in REPLICAS if m is not home)
    assert balancer.pick(PROFILE_QWEN4, QWEN4_SPARK1, _ready(other), "agent-a|") is other


def test_balancer_release_is_idempotent():
    balancer = ReplicaBalancer()
    release = balancer.acquire(QWEN4_SPARK2)
    balancer.acquire(QWEN4_SPARK2)
    release()
    release()
    assert balancer.inflight(QWEN4_SPARK2) == 1


@pytest.mark.asyncio
async def test_lease_runs_its_release_callbacks_once():
    queue = AdmissionQueue(limit=1, max_waiting=1, timeout=1)
    lease = await queue.acquire("qwen4")
    calls: list[int] = []
    lease.on_release.append(lambda: calls.append(1))
    lease.release()
    lease.release()
    assert calls == [1]
    assert queue.active == 0


# ──────────────────────────────────────────────────────
#  Through the API
# ──────────────────────────────────────────────────────

@pytest.fixture()
def qwen4_app(mock_vram_monitor, mock_backend, monkeypatch):
    """The app with qwen4 active and both replicas up.

    Other modules leave router_engine and _dispatch_to_backend replaced on the
    app module, so this one sets its own for the duration of each test.
    """
    import gateway.app as app_module

    orch = _orchestrator(mock_vram_monitor, mock_backend)
    orch._active_profile = "qwen4"
    orch._container_states = {
        QWEN4_SPARK1.container_name: ContainerState.READY,
        QWEN4_SPARK2.container_name: ContainerState.READY,
    }
    monkeypatch.setattr(app_module, "orchestrator", orch)
    monkeypatch.setattr(app_module, "router_engine", SmartRouter())
    monkeypatch.setattr(app_module, "replica_balancer", ReplicaBalancer())
    monkeypatch.setattr(app_module, "_replica_restarts", {})
    monkeypatch.setattr(app_module, "_replica_restart_at", {})
    monkeypatch.setattr(app_module, "_active_swap_task", None)
    monkeypatch.setattr(app_module, "_active_swap_target", None)
    return app_module


def _serve(app_module, monkeypatch, completion) -> list[str]:
    """Answers every dispatched request with *completion*; returns the
    container names they went to, in order."""
    used: list[str] = []

    async def _dispatch(decision, request):
        used.append(decision.target_model.container_name)
        return await completion()

    monkeypatch.setattr(app_module, "_dispatch_to_backend", _dispatch)
    return used


@pytest_asyncio.fixture()
async def qwen4_client(qwen4_app):
    async with AsyncClient(
        transport=ASGITransport(app=qwen4_app.app), base_url="http://test"
    ) as c:
        yield c


def _body(agent: str) -> dict:
    return {
        "model": "qwen4-35b",
        "agent_id": agent,
        "messages": [{"role": "user", "content": "hi"}],
    }


@pytest.mark.asyncio
async def test_api_spreads_agents_over_both_replicas(qwen4_app, qwen4_client, monkeypatch):
    gate = asyncio.Event()

    async def _completion():
        await gate.wait()
        return {"object": "chat.completion", "choices": []}

    used = _serve(qwen4_app, monkeypatch, _completion)

    first = asyncio.create_task(qwen4_client.post("/v1/chat/completions", json=_body("a")))
    while not used:
        await asyncio.sleep(0)
    second = asyncio.create_task(qwen4_client.post("/v1/chat/completions", json=_body("b")))
    while len(used) < 2:
        await asyncio.sleep(0)
    gate.set()

    assert (await first).status_code == 200
    assert (await second).status_code == 200
    assert sorted(used) == sorted(m.container_name for m in REPLICAS)
    # Both leases released: nothing left in flight.
    assert all(qwen4_app.replica_balancer.inflight(m) == 0 for m in REPLICAS)


@pytest.mark.asyncio
async def test_api_serves_from_the_live_replica_and_restarts_the_other(
    qwen4_app, qwen4_client, monkeypatch
):
    qwen4_app.orchestrator._container_states[QWEN4_SPARK2.container_name] = ContainerState.ERROR

    async def _completion():
        return {"object": "chat.completion", "choices": []}

    used = _serve(qwen4_app, monkeypatch, _completion)

    with patch.object(qwen4_app.orchestrator, "restart_replica", AsyncMock(return_value=True)) as restart, \
         patch.object(qwen4_app, "_get_or_create_swap_task") as swap:
        first = await qwen4_client.post("/v1/chat/completions", json=_body("a"))
        second = await qwen4_client.post("/v1/chat/completions", json=_body("b"))
        await asyncio.sleep(0)

    assert first.status_code == second.status_code == 200
    swap.assert_not_called()
    assert used == [QWEN4_SPARK1.container_name] * 2
    # Once per cooldown, not once per request that notices it.
    restart.assert_awaited_once_with(QWEN4_SPARK2)


@pytest.mark.asyncio
async def test_api_lists_a_replicated_model_once(qwen4_client):
    resp = await qwen4_client.get("/v1/models")
    ids = [m["id"] for m in resp.json()["data"]]
    assert ids.count("qwen4-35b") == 1
    assert "deepseek-v4.1-flash" in ids
