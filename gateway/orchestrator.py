"""
Container / Pod Lifecycle Orchestrator.
Manages START / STOP / PAUSE / UNPAUSE of inference workloads.
Implements mutex (semaphore) to prevent VRAM collisions.

Backend-agnostic: delegates all runtime operations to an
OrchestrationBackend (Docker or Kubernetes).
"""

from __future__ import annotations

import asyncio
import base64
import json
import logging
import os
import shlex
import time
from typing import Optional

import aiohttp

from gateway.backends.base import OrchestrationBackend
from gateway.config import (
    EXEC_ENGINES,
    MEMORY_RELEASE_TIMEOUT_S,
    MODELS_PATH,
    RAY_HEAD_HOST,
    SPARK_CLUSTER_CONTAINER,
    SPARK_MASTER_PORT,
    SPARK_SSH_KEY,
    SPARK_SSH_USER,
    SPARK_WORKER_HOSTS,
    SWAP_TIMEOUT_S,
    RETRY_LOG_INTERVAL_S,
    ALL_MODELS,
    PROFILES,
    ModelDefinition,
    VRAMProfile,
    get_swap_strategy,
)
from gateway.schemas import (
    ContainerState,
    RayClusterStatus,
    RayStatus,
    SwapStrategy,
)
from gateway.vram_monitor import VRAMMonitor

logger = logging.getLogger("gateway.orchestrator")

STATE_FILE = os.environ.get("GATEWAY_STATE_FILE", "/data/gateway_state.json")

# Name pattern for the Ray head workload
RAY_HEAD_NAME = "ray-node-head"


class ContainerOrchestrator:
    """
    Manages the lifecycle of inference workloads.
    Uses an asyncio.Lock (mutex) to serialize all swap operations
    and prevent memory collisions.
    """

    def __init__(self, vram_monitor: VRAMMonitor, backend: OrchestrationBackend):
        self._backend = backend
        self._vram = vram_monitor
        self._swap_lock = asyncio.Lock()  # Global swap mutex
        self._container_states: dict[str, ContainerState] = {}
        self._active_profile: Optional[str] = None
        self._swap_in_progress = False
        self._swap_start_time: float = 0.0
        # Ray health is polled by the watchdog, not on every /health call:
        # counting nodes means an exec into a container (~100-300 ms).
        self._ray_status: Optional[RayStatus] = None
        self._ray_status_profile: Optional[str] = None
        self._ray_status_at: float = 0.0
        self._health_http: Optional[aiohttp.ClientSession] = None

    # ──────────────── State persistence ────────────────

    def _persist_state(self) -> None:
        """Write active profile to disk so restarts can resume it.

        Written atomically. This box loses power without warning, and
        truncating this file mid-write costs a silent fallback to the default
        profile: `load_persisted_profile` swallows the parse error, so the
        damage would show up as an unexplained model reload, not as an error.
        """
        if not self._active_profile:
            return
        tmp_path = f"{STATE_FILE}.tmp"
        try:
            os.makedirs(os.path.dirname(STATE_FILE), exist_ok=True)
            with open(tmp_path, "w") as f:
                json.dump({"active_profile": self._active_profile}, f)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp_path, STATE_FILE)
        except Exception as exc:
            logger.warning("Could not persist gateway state: %s", exc)

    @staticmethod
    def load_persisted_profile() -> Optional[str]:
        """Return the last persisted profile key, or None if unavailable."""
        try:
            with open(STATE_FILE) as f:
                return json.load(f).get("active_profile")
        except Exception:
            return None

    # ──────────────── Propiedades ──────────────────────

    @property
    def is_swapping(self) -> bool:
        return self._swap_in_progress

    @property
    def active_profile(self) -> Optional[str]:
        return self._active_profile

    @property
    def swap_elapsed(self) -> float:
        if not self._swap_in_progress:
            return 0.0
        return time.time() - self._swap_start_time

    @property
    def active_vram_profile(self) -> Optional[VRAMProfile]:
        """Return the active VRAMProfile object, or None."""
        if not self._active_profile:
            return None
        return PROFILES.get(self._active_profile)

    @property
    def container_states(self) -> dict[str, ContainerState]:
        return dict(self._container_states)

    @property
    def ray_status(self) -> Optional[RayStatus]:
        """Last polled Ray status, or None if Ray is irrelevant right now.

        Returns None when the active profile needs no Ray, and also when the
        cached reading belongs to a profile we have since swapped away from —
        a stale verdict is worse than no verdict.
        """
        if self._ray_status is None:
            return None
        if self._ray_status_profile != self._active_profile:
            return None
        return self._ray_status.model_copy(
            update={"checked_seconds_ago": time.time() - self._ray_status_at}
        )

    def is_model_ready(self, container_name: str) -> bool:
        """Returns True only if the container is in READY state."""
        return self._container_states.get(container_name) == ContainerState.READY

    # ────────────── Startup Cleanup ────────────────

    async def cleanup_orphaned_containers(self) -> None:
        """Remove all known inference workloads on startup.

        For Docker-managed models: force-removes containers.
        For Ray vllm models: kills any lingering vllm serve processes inside
        the Ray head node.
        """
        removed = 0
        ray_cleaned = False

        for model in ALL_MODELS:
            if model.engine == "spark_cluster":
                # Never remove the cluster container: launch-cluster.sh owns it
                # (and applies the mods it needs). Only kill a stale serve.
                await self._stop_spark_serve(model)
                continue

            if model.engine == "tensorfold":
                # Its containers span both nodes; stop.sh removes every rank
                # and keeps their logs. A bare remove would orphan rank 1.
                await self._stop_tensorfold(model)
                continue

            if model.engine == "ray_vllm":
                if not ray_cleaned:
                    await self._kill_all_ray_vllm()
                    ray_cleaned = True
                continue

            name = model.container_name
            workload = await self._backend.get_workload(name)
            if workload is not None:
                await self._backend.remove_workload(name)
                removed += 1
                logger.info("Removed orphaned workload '%s'.", name)

        if removed:
            logger.info("Orphan cleanup: removed %d workload(s).", removed)
        else:
            logger.info("Orphan cleanup: no leftover workloads found.")

    async def detect_and_adopt_running_profile(self) -> Optional[str]:
        """Detects which VRAM profile is already running and adopts it.

        Iterates over all known profiles and checks whether every model
        in the profile is currently running. If a complete match is found,
        the profile is adopted in-memory without restarting anything.

        Returns the adopted profile key, or None if no match was found.
        """
        # Build a map of container_name → status for all known models
        running: dict[str, str] = {}
        exec_managed: set[str] = set()
        # Every spark_cluster model execs into the SAME container, so a
        # container name cannot identify which model is actually serving.
        # Track the healthy models by name or adoption picks whichever
        # profile is first in PROFILES (it always answered "deepseek").
        healthy_exec_models: set[str] = set()
        for model in ALL_MODELS:
            name = model.container_name
            if model.engine in EXEC_ENGINES:
                exec_managed.add(name)
                healthy = await self._check_vllm_health(name, model.port, model.engine)
                if healthy:
                    running[name] = "running"
                    healthy_exec_models.add(model.name)
                continue
            workload = await self._backend.get_workload(name)
            if workload is not None:
                running[name] = workload.status

        if not running:
            logger.info("Autodetect: no inference workloads found.")
            return None

        # Find a profile whose workloads are all present (running or starting)
        valid_statuses = {"running", "created", "restarting", "pending"}
        for profile_key, profile in PROFILES.items():
            all_models = profile.primary_models + profile.secondary_models
            required = {m.container_name for m in all_models}
            # An exec-managed model is only "here" if its own port answered.
            exec_ok = all(
                m.name in healthy_exec_models
                for m in all_models
                if m.engine in EXEC_ENGINES
            )
            if required and exec_ok and required.issubset(running) and all(
                running[n] in valid_statuses for n in required
            ):
                self._active_profile = profile_key
                for model in all_models:
                    name = model.container_name
                    status = running[name]
                    self._container_states[name] = (
                        ContainerState.READY
                        if status == "running"
                        else ContainerState.STARTING
                    )
                    source = {
                        "ray_vllm": "Ray cluster",
                        "spark_cluster": "Spark cluster",
                        "tensorfold": "TensorFold",
                    }.get(model.engine, "backend")
                    logger.info(
                        "Autodetect: adopted '%s' (%s, status: %s).",
                        name, source, status,
                    )

                # Remove workloads that don't belong to this profile
                orphans = set(running) - required
                for name in orphans:
                    if name in exec_managed:
                        # The container is shared infrastructure (Ray head or
                        # Spark cluster node) — removing it would tear down the
                        # cluster. Stop the serve process instead.
                        orphan_def = next(
                            (m for m in ALL_MODELS if m.container_name == name), None
                        )
                        if orphan_def is not None:
                            await self._stop_exec_model(orphan_def)
                        logger.info(
                            "Autodetect: stopped orphan process for '%s' "
                            "(container preserved).", name,
                        )
                        continue
                    await self._backend.remove_workload(name)
                    logger.info("Autodetect: removed orphan '%s'.", name)

                logger.info("Autodetect: adopted profile '%s'.", profile_key)
                self._persist_state()
                return profile_key

        logger.info(
            "Autodetect: found workloads %s but no complete profile match.",
            list(running),
        )
        return None

    # ────────────── Core: Profile Swap ──────────

    async def switch_profile(
        self,
        target_profile: VRAMProfile,
        force: bool = False,
    ) -> bool:
        """
        Switches to the specified VRAM profile.
        Serialized with mutex to prevent collisions.
        Returns True if the switch was successful.
        """
        registry_key = self._registry_key(target_profile)
        profile_key = registry_key  # used in logs below

        async with self._swap_lock:
            # The old profile name remains set while another swap tears it
            # down. Even an apparently matching profile must wait for the lock.
            # Re-check now that we hold the mutex: while queueing behind another
            # swap, that swap may have already brought this very profile up.
            # Without this, the second waiter tears it all down and reloads the
            # weights again — minutes of work for no change.
            if self._active_profile == registry_key and not force:
                logger.info(
                    "Profile '%s' became active while waiting for the swap lock, skipping.",
                    profile_key,
                )
                return True

            self._swap_in_progress = True
            self._swap_start_time = time.time()
            strategy = get_swap_strategy()

            # If the backend doesn't support pause, force STOP_START
            if not self._backend.supports_pause and strategy == SwapStrategy.PAUSE_UNPAUSE:
                strategy = SwapStrategy.STOP_START

            try:
                logger.info(
                    "Starting swap → '%s' (strategy=%s)",
                    profile_key, strategy.value,
                )

                all_models = target_profile.primary_models + target_profile.secondary_models
                target_names = {m.container_name for m in all_models}
                target_model_names = {m.name for m in all_models}

                # 1. Stop/pause workloads from current profile (preserve targets)
                await self._teardown_current(
                    strategy,
                    preserve=target_names,
                    preserve_models=target_model_names,
                )

                # 2. Verify available VRAM
                if target_profile.skip_vram_check:
                    logger.info("Skipping VRAM check for Ray cluster profile '%s'.", profile_key)
                else:
                    await self._ensure_vram_available(
                        target_profile.total_vram_required_mb,
                        target_names,
                        preserve_models=target_model_names,
                    )

                # 3. Start workloads for the target profile. A forced swap to
                # the active profile means "it is unhealthy or its settings
                # changed": engines that would otherwise leave a running model
                # alone restart it. Together, so replicas on different nodes
                # load at once instead of one after the other.
                results = await asyncio.gather(
                    *(
                        self._ensure_container_running(m, strategy, restart=force)
                        for m in all_models
                    ),
                    return_exceptions=True,
                )
                started = [
                    m for m, r in zip(all_models, results)
                    if not isinstance(r, BaseException)
                ]
                started_names = {m.name for m in started}
                for model_def, result in zip(all_models, results):
                    if not isinstance(result, BaseException):
                        continue
                    # One replica down is a degraded profile, not a failed
                    # swap: the others serve while it is restarted later.
                    if model_def.name not in started_names:
                        raise result
                    self._container_states[model_def.container_name] = ContainerState.ERROR
                    logger.error(
                        "Replica '%s' of '%s' failed to start; serving from the others: %s",
                        model_def.container_name, model_def.name, result,
                    )

                # 4. Wait for all to report healthy
                try:
                    await self._wait_all_ready(started)
                except asyncio.TimeoutError:
                    logger.warning(
                        "Health-check timeout for profile '%s'. "
                        "Workloads are running but models may still be loading.",
                        profile_key,
                    )
                    for m in all_models:
                        if self._container_states.get(m.container_name) == ContainerState.STARTING:
                            self._container_states[m.container_name] = ContainerState.READY
                            logger.info(
                                "Promoted '%s' to READY after timeout (still loading).",
                                m.container_name,
                            )

                # 5. Claim the profile
                self._active_profile = registry_key
                self._persist_state()

                elapsed = time.time() - self._swap_start_time
                logger.info("Swap completed → '%s' in %.2fs", profile_key, elapsed)
                return True

            except Exception as exc:
                logger.error("Error in swap to '%s': %s", profile_key, exc, exc_info=True)
                return False
            finally:
                self._swap_in_progress = False

    async def restart_replica(self, model: ModelDefinition) -> bool:
        """Restarts one replica of the active profile while the others serve.

        A forced swap would restart every replica to fix one. Serialized with
        swaps: if the profile changed or the replica recovered meanwhile,
        there is nothing left to do.
        """
        async with self._swap_lock:
            profile = self.active_vram_profile
            members = (profile.primary_models + profile.secondary_models) if profile else []
            if not any(m.container_name == model.container_name for m in members):
                return False
            if self.is_model_ready(model.container_name):
                return True
            logger.warning(
                "Restarting replica '%s' of '%s'; the other replicas keep serving.",
                model.container_name, model.name,
            )
            try:
                await self._ensure_container_running(
                    model, get_swap_strategy(), restart=True
                )
                await self._wait_all_ready([model])
            except Exception as exc:
                self._container_states[model.container_name] = ContainerState.ERROR
                logger.error("Replica '%s' did not come back: %s", model.container_name, exc)
                return False
            return True

    async def _ensure_vram_available(
        self,
        needed_mb: int,
        preserve: set[str],
        wait_seconds: int = 15,
        preserve_models: set[str] | None = None,
    ) -> None:
        """Verify VRAM budget and, if insufficient, force a full teardown
        and wait up to `wait_seconds` for memory to be released.

        Never raises: if VRAM still isn't freed after the wait, logs a
        warning and returns — the caller decides whether to proceed.
        """
        report = await self._vram.query_gpus()
        if self._vram.has_enough_vram(needed_mb, report):
            return

        logger.warning(
            "Insufficient VRAM (%d MB free, %d MB required). Forcing deep cleanup...",
            report.total_free_mb, needed_mb,
        )
        await self._teardown_current(
            SwapStrategy.STOP_START,
            preserve=preserve,
            preserve_models=preserve_models,
        )

        for _ in range(wait_seconds):
            await asyncio.sleep(1)
            report = await self._vram.query_gpus()
            if self._vram.has_enough_vram(needed_mb, report):
                logger.info("VRAM freed: %d MB available.", report.total_free_mb)
                return

        logger.warning(
            "VRAM still not fully freed after %ds (%d MB free). Proceeding anyway...",
            wait_seconds, report.total_free_mb,
        )

    # ────────────── Individual Workloads ───────

    async def _ensure_container_running(
        self,
        model: ModelDefinition,
        strategy: SwapStrategy,
        restart: bool = False,
    ) -> None:
        """Ensures the model is running — either as a workload or
        as a vllm serve process inside the Ray cluster."""
        name = model.container_name
        self._container_states[name] = ContainerState.STARTING

        if model.engine == "spark_cluster":
            logger.info(
                "Starting Spark cluster model '%s' on port %d (%d node(s))...",
                model.name, model.port, model.cluster_nodes,
            )
            await self._verify_spark_cluster_ready(model)
            await self._start_spark_serve(model)
            self._container_states[name] = ContainerState.STARTING
            return

        if model.engine == "tensorfold":
            logger.info(
                "Starting TensorFold model '%s' on port %d (%d node(s))...",
                model.name, model.port, model.cluster_nodes,
            )
            try:
                await self._start_tensorfold(model, restart=restart)
            except RuntimeError:
                self._container_states[name] = ContainerState.ERROR
                raise
            self._container_states[name] = ContainerState.STARTING
            return

        if model.engine == "ray_vllm":
            logger.info("Starting Ray vllm model '%s' on port %d...", model.name, model.port)
            if model.tensor_parallel_size >= 2:
                cluster_ready = await self._verify_ray_cluster_ready(required_nodes=2)
                if not cluster_ready:
                    self._container_states[name] = ContainerState.ERROR
                    raise RuntimeError(
                        f"Ray cluster needs 2 nodes for TP=2 model '{model.name}' "
                        f"but worker is disconnected. Run ray-cluster/reset_ray_node.sh --worker on Node 2."
                    )
            await self._start_ray_vllm(model)
            self._container_states[name] = ContainerState.STARTING
            return

        logger.info("Starting workload '%s'...", name)

        workload = await self._backend.get_workload(name)
        if workload is not None:
            status = workload.status
            if status == "paused" and strategy == SwapStrategy.PAUSE_UNPAUSE:
                await self._backend.unpause_workload(name)
                logger.info("Workload '%s' resumed (unpause).", name)
            elif status in ("exited", "created", "dead"):
                logger.info(
                    "Workload '%s' in state '%s', removing to recreate fresh.",
                    name, status,
                )
                await self._backend.remove_workload(name)
                await self._create_and_start(model)
                logger.info("Workload '%s' recreated and started.", name)
            elif status == "running":
                await self._backend.ensure_network(name)
                logger.info("Workload '%s' already running.", name)
            else:
                await self._backend.remove_workload(name)
                await self._create_and_start(model)
        else:
            await self._create_and_start(model)

        self._container_states[name] = ContainerState.STARTING

    async def _create_and_start(self, model: ModelDefinition) -> None:
        """Creates and starts a new workload for the model."""
        env_vars = self._build_env(model)
        volumes = {**model.extra_volumes}
        if not model.hf_model_id:
            volumes[f"{MODELS_PATH}/{model.model_path}"] = {
                "bind": "/models",
                "mode": "ro",
            }

        cmd = self._build_cmd(model)

        try:
            await self._backend.create_and_start(
                name=model.container_name,
                image=model.container_image,
                command=cmd,
                environment=env_vars,
                volumes=volumes,
                port=model.port,
                shm_size="16g",
                entrypoint=model.container_entrypoint,
            )
            logger.info("Workload '%s' created and started.", model.container_name)
        except Exception as exc:
            logger.error("Error creating '%s': %s", model.container_name, exc)
            self._container_states[model.container_name] = ContainerState.ERROR
            raise

    async def _teardown_current(
        self,
        strategy: SwapStrategy,
        preserve: set[str] | None = None,
        preserve_models: set[str] | None = None,
    ) -> None:
        """Stops or pauses all workloads from the current profile.

        Args:
            strategy: How to tear down (stop or pause).
            preserve: Workload names to SKIP (target profile workloads).
            preserve_models: Model names to SKIP among exec-managed models.
        """
        preserve = preserve or set()
        preserve_models = preserve_models or set()

        # Every spark_cluster model execs into the SAME container, so a
        # preserved container name says nothing about which model is serving
        # inside it: the outgoing model's container is always "preserved"
        # because the incoming one shares it. Stop exec-managed models by
        # identity first, or the old serve process survives the swap and holds
        # both its HTTP port and the distributed master port (29501) against
        # the incoming model, which then dies with EADDRINUSE.
        current = PROFILES.get(self._active_profile or "")
        if current is not None:
            for model in current.primary_models + current.secondary_models:
                if model.engine not in EXEC_ENGINES:
                    continue
                if model.name in preserve_models:
                    continue
                await self._stop_exec_model(model)
                self._container_states[model.container_name] = ContainerState.STOPPED

        for name, state in list(self._container_states.items()):
            if name in preserve:
                continue
            if state not in (ContainerState.READY, ContainerState.STARTING):
                continue

            self._container_states[name] = ContainerState.STOPPING

            # Exec-managed models (Ray head / Spark cluster): stop the serve
            # process, never the shared container.
            model_def = next((m for m in ALL_MODELS if m.container_name == name), None)
            if model_def and model_def.engine in EXEC_ENGINES:
                await self._stop_exec_model(model_def)
                self._container_states[name] = ContainerState.STOPPED
                continue

            try:
                if strategy == SwapStrategy.PAUSE_UNPAUSE and self._backend.supports_pause:
                    await self._backend.pause_workload(name)
                    self._container_states[name] = ContainerState.PAUSED
                    logger.info("Workload '%s' paused.", name)
                else:
                    await self._backend.stop_workload(name, timeout=10)
                    self._container_states[name] = ContainerState.STOPPED
                    logger.info("Workload '%s' stopped.", name)
            except Exception as exc:
                logger.error("Error stopping '%s': %s", name, exc)

    async def _wait_all_ready(
        self,
        models: list[ModelDefinition],
        timeout: int = SWAP_TIMEOUT_S,
    ) -> None:
        """Waits for all workloads to report health OK."""
        start = time.time()

        for model in models:
            name = model.container_name
            last_log: float = 0.0
            while True:
                elapsed = time.time() - start
                if elapsed > timeout:
                    raise asyncio.TimeoutError(
                        f"Timeout waiting for '{name}' (>{timeout}s)"
                    )

                now = time.time()
                should_log = (now - last_log) >= RETRY_LOG_INTERVAL_S

                if model.engine in EXEC_ENGINES:
                    healthy = await self._check_vllm_health(name, model.port, model.engine)
                    if healthy:
                        self._container_states[name] = ContainerState.READY
                        logger.info("%s '%s' READY (%.0fs).", model.engine, name, elapsed)
                        break
                    elif should_log:
                        logger.info(
                            "Waiting for %s '%s' healthcheck... (%.0fs elapsed)",
                            model.engine, name, elapsed,
                        )
                else:
                    workload = await self._backend.get_workload(name)
                    if workload and workload.status == "running":
                        healthy = await self._check_vllm_health(
                            model.container_name, model.port, model.engine
                        )
                        if healthy:
                            self._container_states[name] = ContainerState.READY
                            logger.info("Workload '%s' READY (%.0fs).", name, elapsed)
                            break
                        elif should_log:
                            logger.info(
                                "Waiting for '%s' healthcheck... (%.0fs elapsed)",
                                name, elapsed,
                            )
                    elif should_log:
                        status = workload.status if workload else "not found"
                        logger.info(
                            "Waiting for '%s' to start (status=%s, %.0fs elapsed)",
                            name, status, elapsed,
                        )

                if should_log:
                    last_log = now
                await asyncio.sleep(1)

    async def _check_vllm_health(
        self,
        container_name: str,
        port: int,
        engine: str = "vllm",
    ) -> bool:
        """HTTP healthcheck for an inference backend."""
        model = next(
            (m for m in ALL_MODELS
             if m.container_name == container_name and m.port == port),
            None,
        )
        if model is not None and model.host:
            host = model.host
        else:
            host = self._backend.resolve_hostname(container_name, engine)
        path = model.health_path if model else "/health"
        url = f"http://{host}:{port}{path}"
        try:
            session = await self._health_session()
            async with session.get(
                url, timeout=aiohttp.ClientTimeout(total=3)
            ) as resp:
                return resp.status == 200
        except Exception:
            return False

    async def _health_session(self) -> aiohttp.ClientSession:
        """Shared session for health polling.

        This runs every few seconds per model from `_wait_all_ready` and the
        watchdog. Building a ClientSession per probe means a new connector and
        a fresh TCP handshake each time, and aiohttp warns against it.
        """
        if self._health_http is None or self._health_http.closed:
            self._health_http = aiohttp.ClientSession()
        return self._health_http

    async def aclose(self) -> None:
        """Release the shared health-check session."""
        if self._health_http is not None and not self._health_http.closed:
            await self._health_http.close()
        self._health_http = None

    # ──────────── Workload Stop/Remove ────────────────

    async def stop_container(self, container_name: str) -> None:
        """Stops a specific workload."""
        await self._backend.stop_workload(container_name, timeout=10)
        self._container_states[container_name] = ContainerState.STOPPED

    async def remove_container(self, container_name: str) -> None:
        """Removes a specific workload."""
        await self._backend.remove_workload(container_name)
        self._container_states.pop(container_name, None)

    # ──────────── Helpers ──────────────────────────────

    @staticmethod
    def _build_env(model: ModelDefinition) -> dict[str, str]:
        """Builds environment variables for the workload."""
        env = {
            "MODEL_NAME": model.name,
            "NVIDIA_VISIBLE_DEVICES": "all",
            **model.extra_env,
        }
        if model.engine == "vllm":
            env["VLLM_PORT"] = str(model.port)
        return env

    @staticmethod
    def _build_cmd(model: ModelDefinition) -> str | list[str] | None:
        """Builds the workload startup command."""
        if model.engine in ("vllm", "ray_vllm", "spark_cluster"):
            model_arg = model.hf_model_id if model.hf_model_id else "/models"
            cmd_parts = [
                *model.cmd_prefix,
                model_arg,
                "--port", str(model.port),
                "--served-model-name", model.name,
                "--tensor-parallel-size", str(model.tensor_parallel_size),
                "--max-model-len", str(model.max_model_len),
                "--kv-cache-dtype", model.kv_cache_dtype,
                "--enable-prefix-caching",
                "--trust-remote-code",
            ]
            if model.quantization.lower() != "auto":
                cmd_parts.extend(["--quantization", model.quantization.lower()])
            for key, val in model.extra_args.items():
                if isinstance(val, bool):
                    if val:
                        cmd_parts.append(key)
                else:
                    cmd_parts.extend([key, str(val)])
            return cmd_parts

        # ComfyUI / Diffusers: use the image's entrypoint
        return None

    @staticmethod
    def _profile_key(profile: VRAMProfile) -> str:
        """Generates a display key for a profile (mode:model_names).

        NOTE: not unique when multiple profiles share the same model names
        (e.g. gemma4, gemma4_fp8, gemma4_fp8_vllm all produce
        'focus:gemma-4-31b'). Use _registry_key() for identity.
        """
        model_names = sorted(
            m.name for m in profile.primary_models + profile.secondary_models
        )
        return f"{profile.mode.value}:{'|'.join(model_names)}"

    @staticmethod
    def _registry_key(profile: VRAMProfile) -> str:
        """Return the PROFILES dict key for this profile object.

        Falls back to _profile_key() if the profile isn't in the registry
        (shouldn't happen in practice).
        """
        for key, p in PROFILES.items():
            if p is profile:
                return key
        # Fallback: compute the old-style key
        model_names = sorted(
            m.name for m in profile.primary_models + profile.secondary_models
        )
        return f"{profile.mode.value}:{'|'.join(model_names)}"

    # ──────────── Ray Cluster Management ──────────────

    async def _count_ray_nodes(self, container: str) -> int:
        """Active node count reported by `ray status` inside `container`.

        Returns 0 when the cluster cannot be queried at all, which callers
        treat the same as "not enough nodes".
        """
        try:
            result = await self._backend.exec_in_workload(
                container,
                ["bash", "-c", "ray status 2>/dev/null | grep -c ' node_'"],
            )
            return int(result.output.strip() or 0)
        except Exception as exc:
            logger.warning("Could not read Ray node count in '%s': %s", container, exc)
            return 0

    async def _verify_ray_cluster_ready(self, required_nodes: int = 2) -> bool:
        """Returns True if the Ray cluster has at least `required_nodes` active nodes."""
        ray_workload = await self._find_ray_head()
        if not ray_workload:
            return False
        return await self._count_ray_nodes(ray_workload) >= required_nodes

    async def check_ray_requirement(self) -> Optional[RayStatus]:
        """Check the Ray clusters the *currently loaded* models depend on.

        Returns None when nothing in the active profile uses Ray, so a stopped
        `ray-node-head` is not reported as a problem while serving a model that
        never needed it.
        """
        profile = self.active_vram_profile
        if profile is None:
            return None

        models = [
            m for m in profile.primary_models + profile.secondary_models
            if m.required_ray_nodes > 0
        ]
        if not models:
            return None

        head: Optional[str] = None
        if any(m.engine == "ray_vllm" for m in models):
            head = await self._find_ray_head()

        # Group by the container whose `ray status` describes the cluster:
        # ray_vllm models all share the head, while Ray-sharded spark models
        # each see the cluster from their own container.
        grouped: dict[str, list[ModelDefinition]] = {}
        for model in models:
            if model.engine == "ray_vllm":
                container = head or RAY_HEAD_NAME
            else:
                container = model.container_name
            grouped.setdefault(container, []).append(model)

        clusters: list[RayClusterStatus] = []
        for container, group in grouped.items():
            required = max(m.required_ray_nodes for m in group)
            head_down = head is None and any(m.engine == "ray_vllm" for m in group)
            active = 0 if head_down else await self._count_ray_nodes(container)

            if head_down:
                detail = (
                    f"Ray head workload '{RAY_HEAD_NAME}' is not running. "
                    f"Run ray-cluster/reset_ray_node.sh --head."
                )
            elif active == 0:
                detail = f"'{container}' reports no Ray nodes."
            elif active < required:
                detail = (
                    f"Ray cluster has {active} of {required} nodes. "
                    f"Run ray-cluster/reset_ray_node.sh --worker on the missing node."
                )
            else:
                detail = None

            clusters.append(
                RayClusterStatus(
                    container=container,
                    nodes_active=active,
                    nodes_required=required,
                    models=[m.name for m in group],
                    healthy=active >= required,
                    detail=detail,
                )
            )

        return RayStatus(
            healthy=all(c.healthy for c in clusters),
            clusters=clusters,
        )

    async def refresh_ray_status(self) -> Optional[RayStatus]:
        """Poll Ray and cache the result so /health can answer without an exec."""
        status = await self.check_ray_requirement()
        self._ray_status = status
        self._ray_status_profile = self._active_profile
        self._ray_status_at = time.time()
        return status

    async def _find_ray_head(self) -> Optional[str]:
        """Find the running Ray head workload name."""
        workloads = await self._backend.list_workloads(label_filter=RAY_HEAD_NAME)
        for w in workloads:
            if w.name == RAY_HEAD_NAME or RAY_HEAD_NAME in w.name:
                return w.name
        logger.warning("No Ray head workload found. Run ray-cluster/reset_ray_node.sh --head first.")
        return None

    # ──────────── Spark Cluster Management ────────────
    #
    # Multi-node vLLM on DGX Spark runs one `vllm serve` per node inside the
    # `vllm_node` containers that launch-cluster.sh leaves running: rank 0 owns
    # the HTTP port, ranks >= 1 run --headless. Rank 0 lives on this host and is
    # reached through the Docker socket; the workers live on other machines and
    # are reached over SSH.

    async def _stop_exec_model(self, model: ModelDefinition) -> None:
        """Stops an exec-managed model, dispatching on its engine."""
        if model.engine == "spark_cluster":
            await self._stop_spark_serve(model)
        elif model.engine == "tensorfold":
            await self._stop_tensorfold(model)
        else:
            await self._stop_ray_vllm(model)

    @staticmethod
    def _spark_process_tag(model: ModelDefinition, rank: int) -> str:
        """Unique argv[0] tag so the process can be found and killed by rank."""
        return f"spark-serve-{model.name}-r{rank}"

    async def _run_on_worker(self, host: str, command: str) -> str:
        """Runs a shell command on a worker node over SSH.

        Raises RuntimeError with stderr attached when SSH or the remote command
        fails, so callers can surface a useful message during a swap.
        """
        argv = [
            "ssh",
            "-i", SPARK_SSH_KEY,
            "-o", "BatchMode=yes",
            "-o", "StrictHostKeyChecking=accept-new",
            "-o", "ConnectTimeout=10",
            f"{SPARK_SSH_USER}@{host}",
            command,
        ]
        proc = await asyncio.create_subprocess_exec(
            *argv,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        stdout, stderr = await proc.communicate()
        if proc.returncode != 0:
            raise RuntimeError(
                f"SSH command on {host} failed (rc={proc.returncode}): "
                f"{stderr.decode(errors='replace').strip()}"
            )
        return stdout.decode(errors="replace").strip()

    async def _exec_shell_script(
        self,
        model: ModelDefinition,
        script: str,
        rank: int,
    ) -> None:
        """Runs a bash script inside this model's cluster container on `rank`.

        The script is base64-encoded so it survives the docker/SSH quoting
        layers untouched (it contains JSON with quotes and braces).
        """
        container = model.exec_container or SPARK_CLUSTER_CONTAINER
        payload = base64.b64encode(script.encode()).decode()
        runner = f"echo {payload} | base64 -d | bash"

        if rank == 0:
            await self._backend.exec_in_workload(container, ["bash", "-c", runner])
            return

        host = SPARK_WORKER_HOSTS[rank - 1]
        # payload is [A-Za-z0-9+/=] only, so double quotes are safe here.
        await self._run_on_worker(host, f'docker exec {container} bash -c "{runner}"')

    async def _verify_spark_cluster_ready(self, model: ModelDefinition) -> None:
        """Ensures the cluster container is running on every required node."""
        container = model.exec_container or SPARK_CLUSTER_CONTAINER
        required_workers = model.cluster_nodes - 1

        if required_workers > len(SPARK_WORKER_HOSTS):
            raise RuntimeError(
                f"Model '{model.name}' needs {model.cluster_nodes} nodes but only "
                f"{len(SPARK_WORKER_HOSTS) + 1} are configured (SPARK_WORKER_HOSTS)."
            )

        workload = await self._backend.get_workload(container)
        if workload is None or workload.status != "running":
            status = workload.status if workload else "not found"
            raise RuntimeError(
                f"Cannot start '{model.name}': cluster container '{container}' is "
                f"{status} on this node. Bring it up empty with "
                f"`~/Server/ray-cluster/ensure_vllm_cluster.sh` (or "
                f"`cd ~/spark-vllm-docker && HF_HOME=~/hf-cache "
                f"./launch-cluster.sh -t vllm-node-b12x -d start`)."
            )

        for host in SPARK_WORKER_HOSTS[:required_workers]:
            try:
                state = await self._run_on_worker(
                    host,
                    f"docker inspect -f '{{{{.State.Running}}}}' {container}",
                )
            except RuntimeError as exc:
                raise RuntimeError(
                    f"Cannot start '{model.name}': worker {host} unreachable. {exc}"
                ) from exc
            if state.strip() != "true":
                raise RuntimeError(
                    f"Cannot start '{model.name}': cluster container '{container}' "
                    f"is not running on worker {host}."
                )

        if model.requires_ray_cluster:
            # Ray-sharded models need the cluster inside the containers, which
            # only exists when they were launched in Ray mode.
            nodes = await self._count_ray_nodes(container)
            if nodes < model.tensor_parallel_size:
                raise RuntimeError(
                    f"Cannot start '{model.name}': it shards through Ray but "
                    f"'{container}' sees {nodes} Ray node(s), not "
                    f"{model.tensor_parallel_size}. Relaunch the cluster in Ray "
                    f"mode: `cd ~/spark-vllm-docker && HF_HOME=~/hf-cache "
                    f"./run-recipe.sh qwen3.5-122b-fp8 -d`."
                )

    async def _start_spark_serve(self, model: ModelDefinition) -> None:
        """Starts one vllm serve process per node for a Spark cluster model."""
        await self._stop_spark_serve(model)

        base_cmd = ["vllm", "serve"] + [str(p) for p in self._build_cmd(model)]
        exports = "\n".join(
            f"export {key}={shlex.quote(str(val))}"
            for key, val in model.extra_env.items()
        )

        # Workers first: rank 0 owns the process group and expects the headless
        # ranks to be reachable, which is also the order launch-cluster.sh uses.
        for rank in range(model.cluster_nodes - 1, -1, -1):
            cmd = list(base_cmd)
            # Native multi-node mode only. Ray-sharded models run as a single
            # process and must not receive these arguments.
            if model.cluster_nodes > 1:
                cmd += [
                    "--nnodes", str(model.cluster_nodes),
                    "--node-rank", str(rank),
                    "--master-addr", RAY_HEAD_HOST,
                    "--master-port", str(SPARK_MASTER_PORT),
                ]
                if rank > 0:
                    cmd.append("--headless")

            tag = self._spark_process_tag(model, rank)
            cmd_str = " ".join(shlex.quote(part) for part in cmd)
            log_file = f"/tmp/vllm_{model.name}_r{rank}.log"
            runner = f"/tmp/start_{model.name}_r{rank}.sh"
            # The serve command carries JSON values whose quoting must survive
            # verbatim. Writing it to a file through a quoted heredoc keeps it
            # out of any nested `bash -c '...'`, where shlex's single quotes
            # would collide with the wrapper's and the shell would eat the
            # braces (as --reasoning-config once did).
            script = (
                f"cat > {runner} <<'SPARK_LAUNCH_EOF'\n"
                f"{exports}\n"
                f"exec -a {tag} {cmd_str}\n"
                f"SPARK_LAUNCH_EOF\n"
                f"nohup bash {runner} > {log_file} 2>&1 &\n"
            )
            await self._exec_shell_script(model, script, rank)
            logger.info(
                "Started '%s' rank %d (%s), log: %s",
                model.name, rank,
                "headless" if rank else f"serving :{model.port}",
                log_file,
            )

    async def _stop_spark_serve(self, model: ModelDefinition) -> None:
        """Kills every rank of a Spark cluster model, on all its nodes.

        Two things make this harder than a `pkill` on the launch tag:

        - The tag set with `exec -a` never reaches the process table.
          /usr/local/bin/vllm is a shebang script, so the kernel rebuilds argv
          as "python3 /usr/local/bin/vllm serve ...". `pkill -f <tag>` matched
          nothing, swallowed the failure and still logged "Stopped".
        - vLLM renames its tensor-parallel workers to "VLLM::Worker_TP", and
          those are the processes actually holding the weights. No pattern
          built from the serve command line reaches them.

        So: match the model id, kill the whole process group, and only then
        sweep any worker left orphaned — guarded on no other serve process
        being alive, so a second model on the node is never touched.
        """
        pattern = f"vllm serve {model.hf_model_id or model.name}"
        for rank in range(model.cluster_nodes):
            kill_cmd = (
                f"for pid in $(pgrep -f {shlex.quote(pattern)}); do "
                f"pgid=$(ps -o pgid= -p \"$pid\" 2>/dev/null | tr -d ' '); "
                f"[ -n \"$pgid\" ] && kill -TERM -\"$pgid\" 2>/dev/null; "
                f"done; "
                f"sleep 5; "
                f"pkill -KILL -f {shlex.quote(pattern)} 2>/dev/null; "
                f"pgrep -f 'vllm serve' >/dev/null 2>&1 || "
                f"pkill -KILL -f 'VLLM::' 2>/dev/null; "
                f"true\n"
            )
            try:
                await self._exec_shell_script(model, kill_cmd, rank)
            except Exception as exc:
                # A node being unreachable must not abort a teardown: the swap
                # still needs to release whatever it can.
                logger.warning(
                    "Could not stop '%s' rank %d: %s", model.name, rank, exc
                )
        logger.info(
            "Sent teardown for Spark cluster model '%s' on all ranks.", model.name
        )

    # ──────────── TensorFold (external launcher) ────────────
    #
    # The recipe's start.sh/stop.sh own both ranks: they create one container
    # per Spark (rank 1 on the worker, rank 0 + the API here), pick the RoCE
    # rails and retry the known NCCL start failure. They read the host's
    # `free`, `ss` and docker, and reach the worker with the host user's SSH
    # setup — none of which exists in this container — so they run on the head
    # over SSH, with the same key the Gateway uses for the workers.

    async def _run_on_head(self, command: str) -> str:
        """Runs a shell command on the head node's host over SSH."""
        return await self._run_on_worker(RAY_HEAD_HOST, command)

    async def _run_tensorfold_script(
        self,
        model: ModelDefinition,
        script: str,
        env: dict[str, str] | None = None,
        args: tuple[str, ...] = (),
    ) -> None:
        """Runs one of the recipe's scripts to completion on the model's host.

        That is the head unless the model names another node (a single-Spark
        replica). Its output goes to a log next to the recipe's own; on
        failure the tail goes to stderr, so the swap error says why (start.sh
        names the rank that died and prints both ranks' last log lines).
        """
        # Unquoted: $HOME must expand on the head. Per model, so two recipes'
        # gateway-start.log never overwrite each other.
        log_dir = model.launcher_log_dir
        log = f"{log_dir}/gateway-{script.removesuffix('.sh')}.log"
        assignments = " ".join(
            f"{key}={shlex.quote(str(val))}" for key, val in (env or {}).items()
        )
        argv = " ".join(shlex.quote(a) for a in args)
        command = (
            f"cd {shlex.quote(model.launcher_dir)} && "
            f"mkdir -p {log_dir} && "
            f"if ! env {assignments} ./{script} {argv} > {log} 2>&1; then "
            f"tail -n 25 {log} >&2; exit 1; fi"
        )
        if model.host and model.host != RAY_HEAD_HOST:
            await self._run_on_worker(model.host, command)
        else:
            await self._run_on_head(command)

    async def _mem_available_gib(self, host: str) -> int:
        """MemAvailable on a node in GiB — what `free -g` and start.sh read."""
        try:
            out = await self._run_on_worker(
                host, "awk '/^MemAvailable:/ {print int($2 / 1048576)}' /proc/meminfo"
            )
            return int(out.strip() or 0)
        except Exception as exc:
            logger.warning("Could not read free memory on %s: %s", host, exc)
            return 0

    async def _wait_for_free_memory(self, model: ModelDefinition) -> None:
        """Waits until every node the model spans has `min_free_gib` free.

        The outgoing model's memory is not back the moment its processes are
        signalled. TensorFold sizes its KV pool from free memory at start, so
        launching early does not fail — it serves a smaller window. Never
        raises: past the timeout it logs and lets start.sh decide.
        """
        if model.min_free_gib <= 0:
            return
        if model.host:
            hosts = [model.host]
        else:
            hosts = [RAY_HEAD_HOST, *SPARK_WORKER_HOSTS[: model.cluster_nodes - 1]]
        deadline = time.time() + MEMORY_RELEASE_TIMEOUT_S
        while True:
            free = {h: await self._mem_available_gib(h) for h in hosts}
            if all(gib >= model.min_free_gib for gib in free.values()):
                logger.info(
                    "Free memory for '%s': %s GiB (need %d).",
                    model.name, free, model.min_free_gib,
                )
                return
            if time.time() >= deadline:
                logger.warning(
                    "Free memory for '%s' still %s GiB after %ds (need %d); "
                    "launching anyway — expect a smaller context window.",
                    model.name, free, MEMORY_RELEASE_TIMEOUT_S, model.min_free_gib,
                )
                return
            await asyncio.sleep(3)

    async def _start_tensorfold(
        self, model: ModelDefinition, restart: bool = False
    ) -> None:
        """Starts both ranks with the recipe's start.sh, waiting until it is up.

        start.sh returns once the API answers and a smoke test passed, so a
        zero exit means serving. Plainly it leaves two running ranks alone
        (and restarts both if only one runs) — so a hung server, or one whose
        settings changed, needs `restart`, which stops both first.
        """
        if not restart:
            await self._wait_for_free_memory(model)
        env = {"WAIT_TIMEOUT": str(SWAP_TIMEOUT_S), **model.extra_env}
        args = ("restart",) if restart else ()
        try:
            await self._run_tensorfold_script(model, "start.sh", env, args)
        except RuntimeError as exc:
            raise RuntimeError(f"start.sh for '{model.name}' failed: {exc}") from exc
        logger.info("TensorFold '%s' is up on :%d.", model.name, model.port)

    async def _stop_tensorfold(self, model: ModelDefinition) -> None:
        """Stops and removes both ranks with the recipe's stop.sh.

        Never raises: a teardown must release whatever it can.

        Gets the model's own environment, as start.sh does: stop.sh reads the
        same settings (CONTAINER_NAME, PORT, STATE_DIR, ABLIT), so a value set
        only in extra_env would otherwise stop the wrong ranks or memguard.
        """
        try:
            await self._run_tensorfold_script(model, "stop.sh", model.extra_env)
        except Exception as exc:
            logger.warning("Could not stop '%s': %s", model.name, exc)
            return
        logger.info("Stopped TensorFold model '%s' on all ranks.", model.name)

    async def _start_ray_vllm(self, model: ModelDefinition) -> None:
        """Starts vllm serve inside the Ray head as a background process."""
        ray_name = await self._find_ray_head()
        if not ray_name:
            raise RuntimeError(
                f"Cannot start '{model.name}': Ray head workload not found."
            )

        # Stop any existing vllm process occupying this port
        await self._stop_ray_vllm(model)

        cmd_list = self._build_cmd(model)
        if not model.cmd_prefix:
            cmd_list = ["vllm", "serve"] + list(cmd_list)
        cmd_str = " ".join(shlex.quote(str(p)) for p in cmd_list)

        log_file = f"/tmp/vllm_{model.container_name}.log"
        # The cmd_str is embedded inside bash -c '...', so any single quotes
        # produced by shlex.quote must be escaped for the outer shell layer.
        # Replace ' with '\'' (end quote, escaped quote, start quote).
        inner_cmd = cmd_str.replace("'", "'\\''")
        bg_cmd = (
            f"nohup bash -c 'exec -a vllm-serve-{model.container_name} {inner_cmd}' "
            f"> {log_file} 2>&1 &"
        )

        await self._backend.exec_in_workload(
            ray_name,
            ["bash", "-c", bg_cmd],
        )
        logger.info(
            "Started vllm serve for '%s' in Ray workload '%s' (port %d, TP=%d).",
            model.name, ray_name, model.port, model.tensor_parallel_size,
        )

    async def _stop_ray_vllm(self, model: ModelDefinition) -> None:
        """Kills the vllm serve process for this model inside the Ray head."""
        ray_name = await self._find_ray_head()
        if not ray_name:
            logger.warning("Cannot stop '%s': Ray head not found.", model.name)
            return

        kill_cmd = (
            f"pkill -TERM -f 'vllm-serve-{model.container_name}' 2>/dev/null; "
            f"sleep 2; "
            f"pkill -KILL -f 'vllm-serve-{model.container_name}' 2>/dev/null; "
            f"pkill -f 'vllm.*--port {model.port}' 2>/dev/null; "
            f"true"
        )

        await self._backend.exec_in_workload(
            ray_name,
            ["bash", "-c", kill_cmd],
        )
        logger.info("Stopped vllm serve for '%s' in Ray workload.", model.name)

        # Clean up Ray placement groups that held GPUs for this model.
        # Without this, TP=2 models leave placement groups alive even after
        # the vllm process is killed, blocking GPU allocation for the next model.
        await self._cleanup_ray_placement_groups(ray_name)

    async def _kill_all_ray_vllm(self) -> None:
        """Kills all vllm serve processes inside the Ray head (used at startup cleanup)."""
        ray_name = await self._find_ray_head()
        if not ray_name:
            return
        await self._backend.exec_in_workload(
            ray_name,
            ["bash", "-c", "pkill -f 'vllm-serve-vllm-' 2>/dev/null; pkill -f 'vllm serve' 2>/dev/null; true"],
        )
        logger.info("Killed all vllm serve processes in Ray workload.")

        # Also clean up any stale placement groups
        await self._cleanup_ray_placement_groups(ray_name)

    async def _cleanup_ray_placement_groups(self, ray_name: str) -> None:
        """Remove all Ray placement groups to free reserved GPU resources.

        When a TP=2 vllm serve process is killed, Ray keeps its placement
        group alive (state=CREATED) with GPUs reserved. This prevents the
        next model from allocating GPUs. We must explicitly remove them.
        """
        cleanup_cmd = [
            "python3", "-c",
            # Use RAY_ADDRESS so ray.init() connects as a client driver
            # instead of registering a new worker node.  The driver node
            # still appears briefly in `ray status` but deregisters on
            # ray.shutdown() without leaving a phantom.
            "import os, ray\n"
            "os.environ.setdefault('RAY_ADDRESS', 'auto')\n"
            "ray.init()\n"
            "pgs = ray.util.placement_group_table()\n"
            "for pg_id in pgs:\n"
            "    try:\n"
            "        from ray.util.placement_group import PlacementGroup\n"
            "        pg = PlacementGroup(ray.PlacementGroupID(bytes.fromhex(pg_id)))\n"
            "        ray.util.remove_placement_group(pg)\n"
            "    except Exception:\n"
            "        pass\n"
            "print(f'Removed {len(pgs)} placement group(s)')\n"
            "ray.shutdown()\n"
        ]
        try:
            result = await self._backend.exec_in_workload(ray_name, cleanup_cmd)
            if result.output.strip():
                logger.info("Ray placement group cleanup: %s", result.output.strip())
        except Exception as exc:
            logger.warning("Could not clean up Ray placement groups: %s", exc)
