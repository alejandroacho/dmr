"""
Tests for the `tensorfold` engine — GLM-5.3-Flash and DeepSeek-V4.1-Flash on
TensorFold across both Sparks. Qwen4-35B's one-replica-per-Spark profile is
covered in test_replicas.py.

Unlike spark_cluster models, nothing runs inside `vllm_node`: the recipe's own
start.sh/stop.sh create and remove one container per Spark. They need the
head's host tools, so the Gateway runs them there over SSH and never touches
the containers through its Docker backend.
"""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from gateway.config import (
    ALL_MODELS,
    DEFAULT_PROFILE,
    DEFAULT_PROFILE_KEY,
    DSV41_FLASH,
    EXEC_ENGINES,
    GLM53_FLASH,
    PROFILE_DSV41,
    PROFILE_GLM53,
    PROFILES,
    QWEN4_SPARK1,
    QWEN4_SPARK2,
    RAY_HEAD_HOST,
    SPARK_WORKER_HOSTS,
)
from gateway.orchestrator import ContainerOrchestrator
from gateway.schemas import AgentRequest, ContainerState, SwapStrategy


def _orchestrator(vram_monitor, backend) -> ContainerOrchestrator:
    return ContainerOrchestrator(vram_monitor=vram_monitor, backend=backend)


# ──────────────────────────────────────────────────────
#  Catalog wiring
# ──────────────────────────────────────────────────────

def test_glm53_is_off_but_kept():
    """Commented out of PROFILES and ALL_MODELS: a client still naming
    glm-5.3-flash kept swapping the cluster back to it. The definitions stay,
    so restoring it is uncommenting two lines in config.py."""
    assert "glm53" not in PROFILES
    assert GLM53_FLASH not in ALL_MODELS
    assert PROFILE_GLM53.primary_models == [GLM53_FLASH]
    assert GLM53_FLASH.engine == "tensorfold"
    assert GLM53_FLASH.engine in EXEC_ENGINES
    # Sharded across both nodes; local NVML sees only half.
    assert PROFILE_GLM53.skip_vram_check is True


def test_dsv41_is_registered_and_is_the_default():
    assert PROFILES["dsv41"] is PROFILE_DSV41
    assert DEFAULT_PROFILE_KEY == "dsv41"
    assert DEFAULT_PROFILE is PROFILE_DSV41
    assert DSV41_FLASH.engine == "tensorfold"
    assert PROFILE_DSV41.skip_vram_check is True
    # The recipe's MIN_AVAIL_GIB: start.sh refuses below it anyway.
    assert DSV41_FLASH.min_free_gib == 110


def test_qwen_profiles_are_off():
    """Their weights were deleted from both nodes (2026-11-29): a request
    naming qwen must not swap the cluster to a model that cannot start."""
    assert "qwen35" not in PROFILES
    assert "qwen38" not in PROFILES
    from gateway.router import SmartRouter

    assert SmartRouter._find_profile_for_model("qwen3.8-flash-next") is None


def test_dsv41_serves_the_derisked_1214_under_its_own_name():
    """Since 2026-12-19 every client asking for deepseek-v4.1-flash gets the
    1214 DERISKED checkpoint (the recipe's DERISKED=1): there is no stock
    profile to swap to, and the 1017 Keys overlay (ABLIT) is gone."""
    assert DSV41_FLASH.name == "deepseek-v4.1-flash"
    assert DSV41_FLASH.extra_env["DERISKED"] == "1"
    assert "ABLIT" not in DSV41_FLASH.extra_env
    assert "1214-DERISKED" in DSV41_FLASH.hf_model_id
    assert DSV41_FLASH.launcher_dir.endswith("DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks")
    assert [p for p in PROFILES.values() if DSV41_FLASH in p.primary_models] == [PROFILE_DSV41]


@pytest.mark.asyncio
async def test_stop_sh_gets_the_models_own_environment(mock_vram_monitor, mock_backend):
    """stop.sh reads the same settings start.sh got (CONTAINER_NAME, PORT,
    STATE_DIR, DERISKED): a value only in extra_env must reach it too."""
    orch = _orchestrator(mock_vram_monitor, mock_backend)

    with patch.object(orch, "_run_on_head", AsyncMock(return_value="")) as head:
        await orch._stop_tensorfold(DSV41_FLASH)

    command = head.await_args.args[0]
    assert "./stop.sh" in command
    assert "DERISKED=1" in command
    assert f"PORT={DSV41_FLASH.port}" in command
    assert f"> {DSV41_FLASH.launcher_log_dir}/gateway-stop.log" in command


@pytest.mark.parametrize("model", [GLM53_FLASH, DSV41_FLASH], ids=lambda m: m.name)
def test_tensorfold_ports_do_not_collide_with_other_models(model):
    """Two TensorFold models on 8888 would both look up, and adoption could
    pick the one that is not loaded. Replicas share a port, each on its host."""
    others = [m.port for m in ALL_MODELS if m.name != model.name]
    assert model.port not in others


def test_every_backend_has_its_own_host_and_port():
    endpoints = [(m.host or RAY_HEAD_HOST, m.port) for m in ALL_MODELS]
    assert len(endpoints) == len(set(endpoints))


def test_dsv41_tells_start_sh_its_port():
    """The recipe defaults to 8888 (GLM's); the Gateway probes `port`."""
    assert DSV41_FLASH.extra_env["PORT"] == str(DSV41_FLASH.port)
    assert DSV41_FLASH.extra_env["PREPARE"] == "0"


def test_profiles_admit_their_own_number_of_requests():
    """DeepSeek runs 4 streams and queues 4 more itself; Qwen4's two
    replicas run up to 16 each. The Gateway admits per active profile."""
    from gateway.app import inference_queue

    assert PROFILES["dsv41"].max_concurrent_requests == 8
    assert PROFILES["qwen4"].max_concurrent_requests == 16
    assert inference_queue.limit_for("dsv41") == 8
    assert inference_queue.limit_for("qwen4") == 16


def test_profiles_expose_only_the_chat_alias():
    """The `code` alias was dropped on 2026-12-19: every profile pointed it
    at the same model as `chat`."""
    from gateway import config

    # Not PROFILES: test fixtures add their own profiles to it.
    profiles = [v for k, v in vars(config).items() if k.startswith("PROFILE_")]
    assert profiles
    assert all(set(p.labels) == {"chat"} for p in profiles)


def test_dsv41_tells_start_sh_its_container_name():
    """The recipe still defaults to the 1017 name; the Gateway tracks, stops
    and reads logs by `container_name`, so start.sh must create that one."""
    assert DSV41_FLASH.container_name == "dsv41-1214-exl3-tf"
    assert DSV41_FLASH.extra_env["CONTAINER_NAME"] == DSV41_FLASH.container_name


def test_router_falls_back_to_the_default_profile():
    from gateway.router import SmartRouter

    request = AgentRequest(model="auto", messages=[{"role": "user", "content": "hi"}])
    assert SmartRouter()._select_profile(request, active_profile=None) is PROFILE_DSV41


def test_router_resolves_tensorfold_models_by_name():
    from gateway.router import SmartRouter

    assert SmartRouter._find_profile_for_model("deepseek-v4.1-flash") is PROFILE_DSV41
    assert SmartRouter._find_profile_for_model("deepseek") is PROFILE_DSV41


def test_naming_glm53_stays_on_the_active_profile():
    """With glm53 off, its name no longer swaps: the active model serves it."""
    from gateway.router import SmartRouter

    router = SmartRouter()
    request = AgentRequest(model="glm-5.3-flash", messages=[{"role": "user", "content": "hi"}])
    assert SmartRouter._find_profile_for_model("glm-5.3-flash") is None
    profile = router._select_profile(request, active_profile=PROFILE_DSV41)
    assert profile is PROFILE_DSV41
    assert router._select_model(request, profile) is DSV41_FLASH


# ──────────────────────────────────────────────────────
#  Start / stop
# ──────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_start_runs_start_sh_on_the_head_without_prepare(
    mock_vram_monitor, mock_backend
):
    """A swap must never turn into a ~176 GB download or image build."""
    orch = _orchestrator(mock_vram_monitor, mock_backend)

    with patch.object(orch, "_wait_for_free_memory", AsyncMock()) as wait, \
         patch.object(orch, "_run_on_head", AsyncMock(return_value="")) as head:
        await orch._start_tensorfold(GLM53_FLASH)

    wait.assert_awaited_once_with(GLM53_FLASH)
    command = head.await_args.args[0]
    assert f"cd {GLM53_FLASH.launcher_dir} &&" in command
    assert "./start.sh" in command
    assert "PREPARE=0" in command
    assert "WAIT_TIMEOUT=" in command
    # The launcher never goes through the Docker backend.
    mock_backend.create_and_start.assert_not_called()


@pytest.mark.asyncio
async def test_each_recipe_runs_from_its_own_dir_and_logs_there(
    mock_vram_monitor, mock_backend
):
    """Both recipes write gateway-start.log; one shared directory meant the
    second model's start overwrote the first one's evidence."""
    orch = _orchestrator(mock_vram_monitor, mock_backend)
    commands: dict[str, str] = {}

    for model in (GLM53_FLASH, DSV41_FLASH):
        with patch.object(orch, "_wait_for_free_memory", AsyncMock()), \
             patch.object(orch, "_run_on_head", AsyncMock(return_value="")) as head:
            await orch._start_tensorfold(model)
        commands[model.name] = head.await_args.args[0]

    ds = commands[DSV41_FLASH.name]
    assert f"cd {DSV41_FLASH.launcher_dir} &&" in ds
    assert f"> {DSV41_FLASH.launcher_log_dir}/gateway-start.log" in ds
    assert "PORT=8889" in ds
    glm = commands[GLM53_FLASH.name]
    assert f"> {GLM53_FLASH.launcher_log_dir}/gateway-start.log" in glm
    assert "PORT=" not in glm
    assert DSV41_FLASH.launcher_log_dir != GLM53_FLASH.launcher_log_dir


@pytest.mark.asyncio
async def test_restart_stops_and_starts_both_ranks(mock_vram_monitor, mock_backend):
    """Plain start.sh leaves two running ranks alone, so a hung server or a
    settings change needs `restart`. The model itself holds the memory until
    start.sh stops it, so there is nothing to wait for first."""
    orch = _orchestrator(mock_vram_monitor, mock_backend)

    with patch.object(orch, "_wait_for_free_memory", AsyncMock()) as wait, \
         patch.object(orch, "_run_on_head", AsyncMock(return_value="")) as head:
        await orch._start_tensorfold(GLM53_FLASH, restart=True)

    assert "./start.sh restart" in head.await_args.args[0]
    wait.assert_not_awaited()


@pytest.mark.asyncio
async def test_forced_swap_to_the_active_profile_restarts_it(
    mock_vram_monitor, mock_backend
):
    orch = _orchestrator(mock_vram_monitor, mock_backend)
    orch._active_profile = "glm53"
    orch._container_states[GLM53_FLASH.container_name] = ContainerState.ERROR

    with patch.object(orch, "_start_tensorfold", AsyncMock()) as start, \
         patch.object(orch, "_stop_tensorfold", AsyncMock()), \
         patch.object(orch, "_wait_all_ready", AsyncMock()):
        assert await orch.switch_profile(PROFILE_GLM53, force=True) is True

    start.assert_awaited_once_with(GLM53_FLASH, restart=True)


@pytest.mark.asyncio
async def test_plain_swap_does_not_restart(mock_vram_monitor, mock_backend):
    orch = _orchestrator(mock_vram_monitor, mock_backend)
    orch._active_profile = "qwen38"

    with patch.object(orch, "_start_tensorfold", AsyncMock()) as start, \
         patch.object(orch, "_stop_exec_model", AsyncMock()), \
         patch.object(orch, "_wait_all_ready", AsyncMock()):
        assert await orch.switch_profile(PROFILE_GLM53) is True

    start.assert_awaited_once_with(GLM53_FLASH, restart=False)


@pytest.mark.asyncio
async def test_start_waits_for_memory_before_launching(mock_vram_monitor, mock_backend):
    orch = _orchestrator(mock_vram_monitor, mock_backend)
    order: list[str] = []

    async def _wait(model):
        order.append("wait")

    async def _head(command):
        order.append("start")
        return ""

    with patch.object(orch, "_wait_for_free_memory", side_effect=_wait), \
         patch.object(orch, "_run_on_head", side_effect=_head):
        await orch._start_tensorfold(GLM53_FLASH)

    assert order == ["wait", "start"]


@pytest.mark.asyncio
async def test_failed_start_marks_error_and_raises(mock_vram_monitor, mock_backend):
    orch = _orchestrator(mock_vram_monitor, mock_backend)

    with patch.object(orch, "_wait_for_free_memory", AsyncMock()), \
         patch.object(
             orch, "_run_on_head",
             AsyncMock(side_effect=RuntimeError("rank 1 exited (code 1)")),
         ):
        with pytest.raises(RuntimeError, match="rank 1 exited"):
            await orch._ensure_container_running(GLM53_FLASH, SwapStrategy.STOP_START)

    assert orch._container_states[GLM53_FLASH.container_name] == ContainerState.ERROR


@pytest.mark.asyncio
async def test_stop_runs_stop_sh_and_never_raises(mock_vram_monitor, mock_backend):
    orch = _orchestrator(mock_vram_monitor, mock_backend)

    with patch.object(
        orch, "_run_on_head", AsyncMock(side_effect=RuntimeError("worker unreachable"))
    ) as head:
        await orch._stop_tensorfold(GLM53_FLASH)

    assert "./stop.sh" in head.await_args.args[0]
    mock_backend.remove_workload.assert_not_called()


@pytest.mark.asyncio
async def test_swap_away_stops_both_ranks_through_stop_sh(
    mock_vram_monitor, mock_backend
):
    orch = _orchestrator(mock_vram_monitor, mock_backend)
    orch._active_profile = "dsv41"
    orch._container_states[DSV41_FLASH.container_name] = ContainerState.READY

    with patch.object(orch, "_stop_tensorfold", AsyncMock()) as stop:
        await orch._teardown_current(SwapStrategy.STOP_START)

    stop.assert_awaited_with(DSV41_FLASH)
    mock_backend.stop_workload.assert_not_called()
    mock_backend.remove_workload.assert_not_called()
    assert orch._container_states[DSV41_FLASH.container_name] == ContainerState.STOPPED


@pytest.mark.asyncio
async def test_orphan_cleanup_uses_stop_sh_not_the_docker_backend(
    mock_vram_monitor, mock_backend
):
    orch = _orchestrator(mock_vram_monitor, mock_backend)
    mock_backend.get_workload = AsyncMock(return_value=None)

    with patch.object(orch, "_stop_spark_serve", AsyncMock()), \
         patch.object(orch, "_stop_tensorfold", AsyncMock()) as stop:
        await orch.cleanup_orphaned_containers()

    # glm53 is off: only the catalog's TensorFold models are cleaned up,
    # each Qwen4 replica on its own node.
    assert {c.args[0].container_name for c in stop.await_args_list} == {
        DSV41_FLASH.container_name,
        QWEN4_SPARK1.container_name,
        QWEN4_SPARK2.container_name,
    }
    removed = [c.args[0] for c in mock_backend.remove_workload.await_args_list]
    assert DSV41_FLASH.container_name not in removed


# ──────────────────────────────────────────────────────
#  Free-memory gate
# ──────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_memory_gate_checks_head_and_worker(mock_vram_monitor, mock_backend):
    orch = _orchestrator(mock_vram_monitor, mock_backend)
    asked: list[str] = []

    async def _free(host):
        asked.append(host)
        return 115

    with patch.object(orch, "_mem_available_gib", side_effect=_free):
        await orch._wait_for_free_memory(GLM53_FLASH)

    assert asked == [RAY_HEAD_HOST, SPARK_WORKER_HOSTS[0]]


@pytest.mark.asyncio
async def test_memory_gate_waits_until_released(mock_vram_monitor, mock_backend):
    orch = _orchestrator(mock_vram_monitor, mock_backend)
    readings = iter([60, 60, 115, 115])

    async def _free(host):
        return next(readings)

    with patch.object(orch, "_mem_available_gib", side_effect=_free), \
         patch("gateway.orchestrator.asyncio.sleep", AsyncMock()) as sleep:
        await orch._wait_for_free_memory(GLM53_FLASH)

    assert sleep.await_count == 1


@pytest.mark.asyncio
async def test_memory_gate_gives_up_without_raising(mock_vram_monitor, mock_backend):
    """Past the timeout start.sh still runs: a smaller window beats no model."""
    orch = _orchestrator(mock_vram_monitor, mock_backend)

    with patch.object(orch, "_mem_available_gib", AsyncMock(return_value=50)), \
         patch("gateway.orchestrator.MEMORY_RELEASE_TIMEOUT_S", 0):
        await orch._wait_for_free_memory(GLM53_FLASH)


# ──────────────────────────────────────────────────────
#  Health and adoption
# ──────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_health_probe_uses_the_models_route(mock_vram_monitor, mock_backend):
    """start.sh calls the server up on /v1/models, so the Gateway does too."""
    orch = _orchestrator(mock_vram_monitor, mock_backend)
    mock_backend.resolve_hostname = MagicMock(return_value=RAY_HEAD_HOST)

    response = MagicMock(status=200)
    ctx = MagicMock()
    ctx.__aenter__ = AsyncMock(return_value=response)
    ctx.__aexit__ = AsyncMock(return_value=False)
    session = MagicMock()
    session.get = MagicMock(return_value=ctx)

    with patch.object(orch, "_health_session", AsyncMock(return_value=session)):
        healthy = await orch._check_vllm_health(
            DSV41_FLASH.container_name, DSV41_FLASH.port, DSV41_FLASH.engine
        )

    assert healthy is True
    assert session.get.call_args.args[0] == f"http://{RAY_HEAD_HOST}:8889/v1/models"


@pytest.mark.asyncio
async def test_adoption_picks_dsv41_when_only_its_port_answers(
    mock_vram_monitor, mock_backend
):
    orch = _orchestrator(mock_vram_monitor, mock_backend)

    async def _health(name, port, engine="vllm"):
        return engine == "tensorfold" and port == DSV41_FLASH.port

    with patch.object(orch, "_check_vllm_health", side_effect=_health), \
         patch.object(orch, "_stop_exec_model", AsyncMock()):
        mock_backend.get_workload = AsyncMock(return_value=None)
        adopted = await orch.detect_and_adopt_running_profile()

    assert adopted == "dsv41"
    assert orch._container_states[DSV41_FLASH.container_name] == ContainerState.READY
