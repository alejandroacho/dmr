"""
Blackwell Orchestrator & Smart Gateway
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Main FastAPI application.
Manages intelligent routing, Docker container lifecycle,
and dynamic model swapping on an ASUS GX10 with ~120 GB unified VRAM.
"""

from __future__ import annotations

import asyncio
import logging
import os
import time
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from gateway import __version__
from gateway.config import (
    ALL_MODELS,
    EXEC_ENGINES,
    GATEWAY_HOST,
    GATEWAY_PORT,
    LONG_POLLING_ENABLED,
    LONG_POLLING_TIMEOUT_S,
    MAX_CONCURRENT_REQUESTS,
    INFERENCE_QUEUE_SIZE,
    INFERENCE_QUEUE_TIMEOUT_S,
    DEFAULT_PROFILE,
    PROFILES,
    RETRY_AFTER_SECONDS,
)

RAY_WATCHDOG_INTERVAL_S: int = int(os.getenv("RAY_WATCHDOG_INTERVAL_S", "30"))
from gateway import node_logs
from gateway.backends import create_backend
from gateway.admission import (
    AdmissionQueue, AdmittedStreamingResponse, QueueFull, until_disconnect,
)
from gateway.identity import (
    RequestContextFilter,
    client_ip,
    get_context,
    identify,
    new_request_context,
    set_agent,
    set_model,
)
from gateway.orchestrator import ContainerOrchestrator
from gateway.proxy import InferenceProxy
from gateway.replicas import ReplicaBalancer
from gateway.request_buffer import (
    BufferOverflowError,
    RadixPrefixCache,
    RequestBuffer,
)
from gateway.router import SmartRouter
from gateway.schemas import (
    AgentRequest,
    ContainerState,
    GatewayResponse,
    HealthResponse,
    ModelSlot,
    ProfileMode,
    ProfileDetail,
    ProfilesOverviewResponse,
    ProfileStatusResponse,
    SwapStatusResponse,
    VRAMReport,
)
from gateway.vram_monitor import VRAMMonitor

# ──────────────────── Swap Task Tracking ───────────────
# Prevents duplicate swaps and shields from cancellation.
# INVARIANT: reads and writes to the pair below must never straddle an
# `await`. `_get_or_create_swap_task` and `_execute_swap_and_drain`'s
# `finally` are both single-shot critical sections — the asyncio loop's
# single-thread guarantee is what serializes them.

# Paths polled by health checks and dashboards — logged at DEBUG only.
_QUIET_PATHS = frozenset({"/health", "/status/vram", "/status/swap", "/status/profile"})

_active_swap_task: asyncio.Task | None = None
_active_swap_target: str | None = None

# ──────────────────── Logging ──────────────────────────

logging.basicConfig(
    level=logging.INFO,
    format=(
        "%(asctime)s │ %(rid)-8s │ %(agent)-24.24s │ "
        "%(name)-28s │ %(levelname)-7s │ %(message)s"
    ),
    datefmt="%Y-%m-%d %H:%M:%S",
)
# The filter guarantees `rid`/`agent` exist on every record, including those
# emitted by uvicorn and by code running outside a request (startup, watchdogs).
for _handler in logging.getLogger().handlers:
    _handler.addFilter(RequestContextFilter())

logger = logging.getLogger("gateway.app")
access_logger = logging.getLogger("gateway.access")


class QuietLogReads(logging.Filter):
    """Drops uvicorn's access line for /admin/logs (the access_log middleware explains why)."""

    def filter(self, record: logging.LogRecord) -> bool:
        args = record.args
        # uvicorn.access args: (client_addr, method, full_path, http_version, status_code)
        return not (isinstance(args, tuple) and len(args) > 2 and str(args[2]).startswith("/admin/logs"))


logging.getLogger("uvicorn.access").addFilter(QuietLogReads())

# ──────────────────── Singletons ───────────────────────

vram_monitor = VRAMMonitor()
backend = create_backend()
orchestrator = ContainerOrchestrator(vram_monitor, backend)
router_engine = SmartRouter()
request_buffer = RequestBuffer()
inference_queue = AdmissionQueue(
    MAX_CONCURRENT_REQUESTS, INFERENCE_QUEUE_SIZE, INFERENCE_QUEUE_TIMEOUT_S,
    limits={key: p.max_concurrent_requests for key, p in PROFILES.items()
            if p.max_concurrent_requests},
)
prefix_cache = RadixPrefixCache()
inference_proxy = InferenceProxy(hostname_resolver=backend.resolve_hostname)
replica_balancer = ReplicaBalancer()
# Background restarts of a single failed replica, by container name, and when
# each was last attempted.
_replica_restarts: dict[str, asyncio.Task] = {}
_replica_restart_at: dict[str, float] = {}
REPLICA_RESTART_COOLDOWN_S: float = float(os.getenv("REPLICA_RESTART_COOLDOWN_S", "300"))

_start_time: float = 0.0


# ──────────────────── Lifecycle ────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    global _start_time
    _start_time = time.time()

    logger.info("━━━ Blackwell Smart Gateway v%s starting ━━━", __version__)

    # Start subsystems
    await vram_monitor.start()
    await inference_proxy.startup()

    # Try to reuse whatever profile was already running (avoids a 7-min model reload)
    adopted = await orchestrator.detect_and_adopt_running_profile()
    if adopted:
        logger.info("Autodetect: resumed profile '%s' without restarting containers.", adopted)
    else:
        # No usable containers found — restore last known profile or fall back to default
        await orchestrator.cleanup_orphaned_containers()
        last_profile_key = ContainerOrchestrator.load_persisted_profile()
        startup_profile = PROFILES.get(last_profile_key, DEFAULT_PROFILE) if last_profile_key else DEFAULT_PROFILE
        if last_profile_key and last_profile_key in PROFILES:
            logger.info("Restoring last active profile: '%s'", last_profile_key)
        else:
            logger.info("Loading default profile: '%s'", startup_profile.description)
        success = await orchestrator.switch_profile(startup_profile)
        if not success:
            logger.warning("Could not load startup profile '%s'.", startup_profile.description)

    logger.info("━━━ Gateway READY en %s:%d ━━━", GATEWAY_HOST, GATEWAY_PORT)

    watchdog_task = asyncio.create_task(_ray_watchdog_loop())

    yield  # App running

    # Shutdown
    watchdog_task.cancel()
    try:
        await watchdog_task
    except asyncio.CancelledError:
        pass
    logger.info("━━━ Shutting down Smart Gateway ━━━")
    await vram_monitor.stop()
    await inference_proxy.shutdown()
    await orchestrator.aclose()
    logger.info("━━━ Gateway shut down successfully ━━━")


async def _ray_watchdog_tick() -> None:
    """One watchdog pass: check Ray, then health-check the exec-managed models."""
    ray_head = await orchestrator._find_ray_head()
    if ray_head is None:
        # Only an error if something loaded actually needs the head: otherwise
        # a stopped ray-node-head would log ERROR every tick while the gateway
        # happily serves a profile that never touches Ray.
        active = orchestrator.active_vram_profile
        head_needed = active is not None and any(
            m.engine == "ray_vllm"
            for m in active.primary_models + active.secondary_models
        )
        logger.log(
            logging.ERROR if head_needed else logging.DEBUG,
            "WATCHDOG: Ray head container missing. Marking all ray_vllm models as ERROR.",
        )
        for model in ALL_MODELS:
            if model.engine == "ray_vllm":
                orchestrator._container_states[model.container_name] = ContainerState.ERROR
        # spark_cluster models live in their own containers and do not
        # depend on the Ray head, so keep checking them below.

    # Poll the Ray clusters the loaded models actually depend on and cache the
    # verdict for /health. Returns None when none of them use Ray.
    ray_status = await orchestrator.refresh_ray_status()
    ray_degraded: set[str] = set()
    if ray_status and not ray_status.healthy:
        for cluster in ray_status.clusters:
            if cluster.healthy:
                continue
            logger.error(
                "WATCHDOG: Ray degraded for %s — %s",
                ", ".join(cluster.models), cluster.detail,
            )
            ray_degraded.update(cluster.models)

    active_profile = orchestrator.active_vram_profile
    if not active_profile:
        return

    for model in active_profile.primary_models + active_profile.secondary_models:
        # A model whose Ray cluster lost nodes cannot serve, even if its own
        # container is still up and answering.
        if model.name in ray_degraded:
            if orchestrator._container_states.get(
                model.container_name
            ) == ContainerState.READY:
                orchestrator._container_states[model.container_name] = ContainerState.ERROR
            continue
        if model.engine not in EXEC_ENGINES:
            continue
        if model.engine == "ray_vllm" and ray_head is None:
            continue
        healthy = await orchestrator._check_vllm_health(
            model.container_name, model.port, model.engine
        )
        if not healthy and orchestrator._container_states.get(
            model.container_name
        ) == ContainerState.READY:
            logger.error(
                "WATCHDOG: %s '%s' (port %d) failed health check. Marking ERROR.",
                model.engine, model.name, model.port,
            )
            orchestrator._container_states[model.container_name] = ContainerState.ERROR


async def _ray_watchdog_loop() -> None:
    """Runs _ray_watchdog_tick every RAY_WATCHDOG_INTERVAL_S seconds."""
    logger.info("Ray watchdog started (interval=%ds)", RAY_WATCHDOG_INTERVAL_S)
    while True:
        await asyncio.sleep(RAY_WATCHDOG_INTERVAL_S)
        try:
            await _ray_watchdog_tick()
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.error("WATCHDOG: unexpected error: %s", exc)


# ──────────────────── App ──────────────────────────────

app = FastAPI(
    title="Blackwell Orchestrator & Smart Gateway",
    description=(
        "Middleware layer for autonomous VRAM management (~120 GB), "
        "dynamic model swapping, and intelligent routing on an "
        "ASUS GX10 with a single NVIDIA GB10 Blackwell GPU."
    ),
    version=__version__,
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def access_log(request: Request, call_next):
    """Identify the caller, tag every log line of the request, and log the hit.

    The body is deliberately not read here — consuming the ASGI receive stream
    would starve the endpoint. Header-level identity is established up front;
    `chat_completions` refines it from `agent_id`/`user` once Pydantic has
    parsed the body, and because the context is a mutable dict the access-log
    line below still sees the refined name.
    """
    ip = client_ip(request.headers, request.client.host if request.client else None)
    ctx = new_request_context(identify(request.headers, ip), ip)
    ua = request.headers.get("user-agent", "-")
    started = time.perf_counter()

    try:
        response = await call_next(request)
    except asyncio.CancelledError:
        # The agent hung up (timeout, Ctrl-C, killed process). This is exactly
        # when you want to know who it was, and CancelledError is a
        # BaseException — `except Exception` below would never see it, leaving
        # an abandoned request with no access-log line at all.
        elapsed = (time.perf_counter() - started) * 1000
        access_logger.warning(
            "%s %s → client disconnected after %.1f ms (ip=%s ua=%s)",
            request.method, request.url.path, elapsed, ip, ua,
        )
        raise
    except Exception:
        elapsed = (time.perf_counter() - started) * 1000
        access_logger.exception(
            "%s %s → 500 in %.1f ms (ip=%s ua=%s)",
            request.method, request.url.path, elapsed, ip, ua,
        )
        raise

    elapsed = (time.perf_counter() - started) * 1000
    # Health probes every few seconds would drown the log; keep them at DEBUG.
    # A log viewer following a container polls every few seconds: quiet too, or the
    # Gateway's own log would fill with the requests that read it.
    quiet = request.url.path in _QUIET_PATHS or request.url.path.startswith("/admin/logs")
    level = logging.DEBUG if quiet else logging.INFO
    session = ctx.get("session")
    model = ctx.get("model")
    access_logger.log(
        level,
        "%s %s → %d in %.1f ms (model=%s ip=%s ua=%s%s)",
        request.method, request.url.path, response.status_code, elapsed,
        model or "-", ip, ua,
        f" sess={session}" if session else "",
    )
    response.headers["X-Request-Id"] = ctx["rid"]
    return response


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  MAIN ENDPOINTS
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━


# ──────────── Health & Status ─────────────────────────

@app.get("/health", response_model=HealthResponse, tags=["System"])
async def health():
    """Gateway health check and overall cluster status."""
    report = vram_monitor.latest
    profile_name = orchestrator.active_profile
    mode = None
    if profile_name:
        # Read the declared mode instead of guessing from the key: profiles
        # like "qwen36", "gemma4" or "deepseek" are FOCUS but have no "focus"
        # in their name, and were all reported as CREATIVE.
        profile = PROFILES.get(profile_name)
        mode = profile.mode if profile else None

    # Only present when a loaded model needs Ray; a stopped ray-node-head is
    # not a gateway problem while serving a profile that never uses it.
    ray = orchestrator.ray_status
    healthy = report.healthy and (ray is None or ray.healthy)

    return HealthResponse(
        status="ok" if healthy else "degraded",
        version=__version__,
        active_profile=mode,
        vram=report,
        containers=orchestrator.container_states,
        ray=ray,
        uptime_seconds=time.time() - _start_time,
    )


@app.get("/status/vram", response_model=VRAMReport, tags=["System"])
async def vram_status():
    """Detailed VRAM report for the cluster."""
    return await vram_monitor.query_gpus()


@app.get("/status/swap", response_model=SwapStatusResponse, tags=["System"])
async def swap_status():
    """Current model swap status (if in progress)."""
    return SwapStatusResponse(
        swapping=orchestrator.is_swapping,
        elapsed_seconds=orchestrator.swap_elapsed,
        estimated_remaining_seconds=max(0, 5.0 - orchestrator.swap_elapsed),
        queued_requests=request_buffer.queue_size,
    )


@app.get("/status/profile", response_model=ProfileStatusResponse, tags=["System"])
async def profile_status():
    """Detailed status of the active profile and loaded models."""
    profile_key = orchestrator.active_profile
    active = orchestrator.active_vram_profile

    # Build the slots from the active profile's own models. Mapping
    # container_states back to models cannot work: cluster models share one
    # container ("vllm_node"), so the reverse map keeps only the last one and
    # reported whichever model was defined last, not the loaded one.
    models = (
        _build_profile_detail(profile_key, active, is_active=True).models
        if active
        else []
    )

    return ProfileStatusResponse(
        # Read the declared mode instead of guessing from the key — same bug
        # /health had: FOCUS profiles without "focus" in their name (deepseek,
        # qwen35) were all reported as CREATIVE.
        active_profile=active.mode if active else ProfileMode.FOCUS,
        models=models,
        vram=vram_monitor.latest,
    )


def _build_profile_detail(key: str, profile, is_active: bool) -> ProfileDetail:
    """Assemble a ProfileDetail from a registry entry.

    Inactive profiles report their models as STOPPED even if a container
    from a prior profile is still lingering — the profile-level view is
    what the caller is asking for.
    """
    # Keyed by model, not by container: every spark_cluster model execs into
    # the same 'vllm_node', so a container-keyed map collapsed all of them onto
    # whichever label came last and every model reported "code". A model can
    # also hold several labels at once (chat AND code), so keep them all.
    labels_by_model: dict[str, list[str]] = {}
    for lbl, m in profile.labels.items():
        labels_by_model.setdefault(m.name, []).append(lbl)

    slots: list[ModelSlot] = []
    for m in profile.primary_models + profile.secondary_models:
        state = (
            orchestrator.container_states.get(m.container_name, ContainerState.STOPPED)
            if is_active
            else ContainerState.STOPPED
        )
        slot = m.to_slot(state)
        slot.label = ", ".join(sorted(labels_by_model.get(m.name, [])))
        slots.append(slot)

    return ProfileDetail(
        key=key,
        mode=profile.mode,
        description=profile.description,
        total_vram_required_mb=profile.total_vram_required_mb,
        is_active=is_active,
        models=slots,
    )


@app.get("/v1/profiles", response_model=ProfilesOverviewResponse, tags=["System"])
async def list_profiles():
    """Lists all available VRAM profiles and their models."""
    from gateway.config import PROFILES

    active_key = orchestrator.active_profile
    details = [
        _build_profile_detail(key, profile, is_active=(key == active_key))
        for key, profile in PROFILES.items()
    ]
    return ProfilesOverviewResponse(
        active_profile=active_key,
        profiles=details,
    )


@app.get("/v1/profiles/active", response_model=ProfileDetail, tags=["System"])
async def active_profile():
    """Returns the currently active VRAM profile and its models."""
    from gateway.config import PROFILES

    active_key = orchestrator.active_profile
    if not active_key:
        raise HTTPException(status_code=404, detail="No active profile found")

    profile = PROFILES.get(active_key)
    if not profile:
        raise HTTPException(
            status_code=404,
            detail=f"Active profile '{active_key}' not in registry",
        )

    return _build_profile_detail(active_key, profile, is_active=True)


@app.get("/status/cache", tags=["System"])
async def cache_status():
    """Radix Prefix Cache statistics."""
    return prefix_cache.get_stats()


@app.get("/status/queue", tags=["System"])
async def inference_queue_status():
    return inference_queue.stats()


# ──────────── Unified Inference Endpoint ────────

@app.post("/v1/chat/completions", tags=["Inference"])
async def chat_completions(request: AgentRequest, http_request: Request):
    # Resolve labels once so a queued request keeps its intended model.
    decision = router_engine.route(request, active_profile=orchestrator.active_vram_profile)
    profile = orchestrator._registry_key(decision.profile)
    lease = None
    transferred = False
    queued_at = time.monotonic()

    async def admitted():
        nonlocal lease
        try:
            lease = await inference_queue.acquire(profile)
        except QueueFull:
            raise HTTPException(503, "Inference queue is full", headers={
                "Retry-After": str(RETRY_AFTER_SECONDS),
            })
        except asyncio.TimeoutError:
            raise HTTPException(503, "Inference queue wait timed out", headers={
                "Retry-After": str(RETRY_AFTER_SECONDS),
            })
        waited_ms = (time.monotonic() - queued_at) * 1000
        result = await _chat_completions(request, decision, lease)
        if hasattr(result, "headers"):
            result.headers["X-Queue-Wait-Ms"] = f"{waited_ms:.1f}"
        return result

    try:
        response = await until_disconnect(http_request, admitted)
        if isinstance(response, AdmittedStreamingResponse):
            response.lease = lease
            transferred = True
        return response
    finally:
        if lease is not None and not transferred:
            lease.release()


async def _chat_completions(request: AgentRequest, decision, lease=None):
    """
    Unified endpoint compatible with OpenAI Chat Completions.
    The Gateway automatically detects whether the request is for text,
    image, or video and routes to the corresponding backend.
    """
    start_time = time.time()

    # Body-declared identity composes with the header guess: `agent_id` is
    # ours (OpenClaw sets it via params.extra_body), `user` is the
    # OpenAI-standard end-user field, kept in model_extra.
    extra = request.model_extra or {}
    set_agent(
        request.agent_id or extra.get("user"),
        session=request.session_id or extra.get("conversation_id"),
    )

    # 1. Routing (pass active profile so labels resolve without swap)
    set_model(decision.target_model.name, orchestrator._registry_key(decision.profile))

    logger.info(
        "Request model='%s' → '%s' (media=%s) stream=%s priority=%d messages=%d",
        request.model, decision.target_model.name, decision.media_type.value,
        request.stream, request.priority, len(request.messages),
    )

    # 2. Compute prefix if there are system messages
    if request.messages:
        prefix_cache.get_prefix_hash(request.messages)

    # 3. Check if swap is needed. A model with replicas is ready if any
    # replica is: pick one of those first.
    ctx = get_context()
    affinity_key = f"{ctx.get('agent', '')}|{ctx.get('session', '')}"
    decision.target_model = replica_balancer.pick(
        decision.profile, decision.target_model, orchestrator.is_model_ready, affinity_key,
    )
    current_profile = orchestrator.active_profile or ""
    target_key = orchestrator._registry_key(decision.profile)
    model_ready = orchestrator.is_model_ready(decision.target_model.container_name)

    if current_profile != target_key or not model_ready or orchestrator.is_swapping:
        decision.requires_swap = True

        if current_profile == target_key and not model_ready:
            # Profile matches but container is not READY (crashed, restarting, etc.)
            # Force the swap to bring it back up — but only if no swap is
            # already running (otherwise just join the in-flight swap).
            if not orchestrator.is_swapping:
                logger.warning(
                    "Model '%s' is not ready (state=%s). Forcing restart.",
                    decision.target_model.container_name,
                    orchestrator.container_states.get(decision.target_model.container_name),
                )
            else:
                logger.info(
                    "Model '%s' is not ready (state=%s) but swap already in progress, joining.",
                    decision.target_model.container_name,
                    orchestrator.container_states.get(decision.target_model.container_name),
                )

        # Obtain or create a swap task (never duplicate)
        # Only force when the profile matches but is unhealthy AND no swap
        # is already in progress — avoids queuing redundant force-swaps.
        force_swap = (
            current_profile == target_key
            and not model_ready
            and not orchestrator.is_swapping
        )
        swap_task = _get_or_create_swap_task(decision.profile, target_key, force=force_swap)

        if LONG_POLLING_ENABLED:
            # Wait for swap to complete (Long Polling).
            # Use asyncio.shield so the swap continues even if this
            # request times out — prevents the "death loop".
            try:
                success = await asyncio.wait_for(
                    asyncio.shield(swap_task), timeout=LONG_POLLING_TIMEOUT_S
                )
                if not success:
                    raise HTTPException(
                        status_code=503,
                        detail="Model swap failed",
                        headers={"Retry-After": str(RETRY_AFTER_SECONDS)},
                    )
            except asyncio.TimeoutError:
                # The swap is still running — tell the client to retry.
                # Do NOT reject buffered requests (the swap will finish).
                raise HTTPException(
                    status_code=503,
                    detail="Swap still in progress, please retry",
                    headers={"Retry-After": str(RETRY_AFTER_SECONDS)},
                )
        else:
            # Immediate 503
            raise HTTPException(
                status_code=503,
                detail="Profile switch in progress",
                headers={"Retry-After": str(RETRY_AFTER_SECONDS)},
            )

    # 4. Proxy to inference backend, on a replica that is up now that any
    # swap is over. One that is down gets restarted behind the others' backs.
    replicas = replica_balancer.replicas(decision.profile, decision.target_model)
    if len(replicas) > 1:
        decision.target_model = replica_balancer.pick(
            decision.profile, decision.target_model, orchestrator.is_model_ready, affinity_key,
        )
        if lease is not None:
            lease.on_release.append(replica_balancer.acquire(decision.target_model))
        logger.info(
            "Replica '%s' on %s (in flight: %s).",
            decision.target_model.container_name, decision.target_model.host,
            ", ".join(f"{m.container_name}={replica_balancer.inflight(m)}" for m in replicas),
        )
        if not orchestrator.is_swapping:
            for replica in replicas:
                if not orchestrator.is_model_ready(replica.container_name):
                    _schedule_replica_restart(replica)
    try:
        result = await _dispatch_to_backend(decision, request)
    except Exception as exc:
        logger.error("Inference error: %s", exc)
        raise HTTPException(status_code=502, detail=str(exc))

    # Check if the proxy returned an error dict
    if isinstance(result, dict) and "error" in result:
        err = result["error"]
        code = err.get("code", 502)
        raise HTTPException(status_code=code, detail=err.get("message", "Backend error"))

    elapsed = (time.time() - start_time) * 1000

    # 5. If streaming, return SSE. The catalog is text-only, so the proxy
    # always hands back an async iterator here — the image/video wrapper that
    # used to follow was unreachable and has been removed.
    if request.stream:
        return AdmittedStreamingResponse(
            result,
            media_type="text/event-stream",
            headers={"X-Processing-Time-Ms": f"{elapsed:.1f}"},
        )

    # Log VRAM only for non-streaming requests (generator is complete at this point)
    vram = vram_monitor.latest
    if vram.healthy and vram.gpus:
        gpu = vram.gpus[0]
        logger.info(
            "VRAM — used=%d MB / %d MB (free=%d MB) | GPU util=%d%% | temp=%d°C",
            vram.total_used_mb, vram.total_vram_mb, vram.total_free_mb,
            gpu.utilization_pct, gpu.temperature_c,
        )

    # 6. Normal response
    # If the backend already returned an OpenAI-compatible dict (e.g. image
    # generation wrapped as chat.completion), return it directly so clients
    # like OpenWebUI can find choices[0].message.content at the top level.
    if isinstance(result, dict) and result.get("object") == "chat.completion":
        result.setdefault("processing_time_ms", elapsed)
        return JSONResponse(content=result)

    return GatewayResponse(
        success=True,
        data=result,
        profile=decision.profile.mode,
        processing_time_ms=elapsed,
        model_used=decision.target_model.name,
    )


# ──────────── Manual Profile Management ────────────

@app.post("/admin/profile/{profile_name}", tags=["Administration"])
async def set_profile(profile_name: str, force: bool = False):
    """
    Manually switches the VRAM profile.
    Valid values: focus, creative_image, creative_video
    """
    if profile_name not in PROFILES:
        raise HTTPException(
            status_code=400,
            detail=f"Profile '{profile_name}' not valid. "
                   f"Options: {list(PROFILES.keys())}",
        )

    if orchestrator.is_swapping:
        raise HTTPException(
            status_code=409,
            detail="A swap is already in progress",
        )

    profile = PROFILES[profile_name]
    success = await orchestrator.switch_profile(profile, force=force)

    if not success:
        raise HTTPException(status_code=500, detail="Swap failed")

    return GatewayResponse(
        success=True,
        data={"message": f"Profile switched to '{profile_name}'"},
        profile=profile.mode,
    )


@app.post("/admin/container/{container_name}/stop", tags=["Administration"])
async def stop_container(container_name: str):
    """Manually stops an inference container."""
    await orchestrator.stop_container(container_name)
    return {"status": "stopped", "container": container_name}


@app.post("/admin/container/{container_name}/remove", tags=["Administration"])
async def remove_container(container_name: str):
    """Manually removes an inference container."""
    await orchestrator.remove_container(container_name)
    return {"status": "removed", "container": container_name}


# ──────────── Logs (read-only) ──────────────────────

@app.get("/admin/logs", tags=["Administration"])
async def log_sources():
    """The Docker containers of every node (LOG_NODES), running or not, to read their logs."""
    return {"nodes": await node_logs.list_sources()}


@app.get("/admin/logs/{node}/{container_name}", tags=["Administration"])
async def container_logs(
    node: str,
    container_name: str,
    tail: int = Query(node_logs.DEFAULT_TAIL, ge=1, le=node_logs.MAX_TAIL),
    since: str | None = Query(None, pattern=node_logs.SINCE_PATTERN),
    hide_probes: bool = False,
):
    """The last `tail` lines of a container's log on a node, oldest first, each with its
    UTC timestamp (`ts`). With `since` (a `ts` from an earlier answer), only newer lines;
    with `hide_probes`, the last lines that aren't health checks or status polls."""
    try:
        return await node_logs.read_logs(node, container_name, tail, since, hide_probes)
    except node_logs.LogsError as error:
        raise HTTPException(status_code=error.status, detail=str(error)) from None


# ──────────── Model Listing (OpenAI compat) ──────

@app.get("/v1/models", tags=["Inference"])
async def list_models():
    """Lists available models (OpenAI format).

    Each model appears with its real name.  Models in the active profile
    also appear under their label alias (e.g. "chat", "code", "image")
    so agents can use stable identifiers across profile switches.
    """
    from gateway.config import ALL_MODELS

    # Replicas share a name: list each model once.
    unique = {m.name: m for m in ALL_MODELS}
    data = [
        {
            "id": m.name,
            "object": "model",
            "owned_by": "blackwell-gateway",
            "engine": m.engine,
            "vram_mb": m.vram_required_mb,
            "quantization": m.quantization,
        }
        for m in unique.values()
    ]

    # Add label aliases from the active profile
    active = orchestrator.active_vram_profile
    if active:
        for label, model in active.labels.items():
            data.append({
                "id": label,
                "object": "model",
                "owned_by": "blackwell-gateway",
                "engine": model.engine,
                "vram_mb": model.vram_required_mb,
                "quantization": model.quantization,
                "alias_for": model.name,
            })

    return {"object": "list", "data": data}


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  INTERNAL HELPERS
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━


def _get_or_create_swap_task(profile, target_key: str, force: bool = False) -> asyncio.Task:
    """
    Returns the active swap task if it targets the same profile,
    otherwise creates a new one.  Prevents duplicate swaps.

    The task is wrapped in `_execute_swap_and_drain` so it automatically
    drains buffered requests on success or rejects them on failure.

    Pass force=True to re-run the swap even if the profile key matches
    (e.g. when a container crashed and needs to be restarted).
    """
    global _active_swap_task, _active_swap_target

    # Reuse an existing swap to the SAME target.
    # Even with force=True we reuse — the in-flight swap is already
    # restarting this profile; queuing another behind the mutex just
    # causes a redundant stop/start cycle.
    if (
        _active_swap_task is not None
        and not _active_swap_task.done()
        and _active_swap_target == target_key
    ):
        logger.debug("Reusing existing swap task → '%s' (force=%s)", target_key, force)
        return _active_swap_task

    logger.info("Swap required: '%s' → '%s'", orchestrator.active_profile or "", target_key)

    _active_swap_target = target_key
    _active_swap_task = asyncio.create_task(
        _execute_swap_and_drain(profile, force=force)
    )
    return _active_swap_task


def _schedule_replica_restart(model) -> None:
    """Restarts one down replica in the background, at most once per cooldown.

    The other replicas keep serving meanwhile. A replica that cannot start
    (its node is down, its weights are gone) is retried only after
    REPLICA_RESTART_COOLDOWN_S, not on every request that notices it.
    """
    name = model.container_name
    task = _replica_restarts.get(name)
    if task is not None and not task.done():
        return
    if orchestrator.container_states.get(name) == ContainerState.STARTING:
        return
    now = time.monotonic()
    if now - _replica_restart_at.get(name, float("-inf")) < REPLICA_RESTART_COOLDOWN_S:
        return
    _replica_restart_at[name] = now
    _replica_restarts[name] = asyncio.create_task(orchestrator.restart_replica(model))


async def _execute_swap_and_drain(profile, force: bool = False) -> bool:
    """
    Executes the swap and handles buffer drain/reject.
    This runs as a long-lived task that is never cancelled.
    """
    global _active_swap_task, _active_swap_target

    try:
        success = await orchestrator.switch_profile(profile, force=force)
        if success:
            # The processes just restarted; the ids they register may differ.
            inference_proxy.forget_served_names()
            asyncio.create_task(_drain_buffered_requests())
        else:
            await request_buffer.reject_all("Swap failed")
        return success
    except Exception as exc:
        logger.error("Swap task error: %s", exc)
        await request_buffer.reject_all(f"Swap error: {exc}")
        return False
    finally:
        # Clear the tracking only if it still points at *this* task. A swap to
        # a different profile may have replaced it while we ran; blanking that
        # one would leave it untracked and let a later request start a second,
        # redundant swap to the same target.
        if _active_swap_task is asyncio.current_task():
            _active_swap_task = None
            _active_swap_target = None


async def _handle_during_swap(request: AgentRequest):
    """Handles a request when a swap is in progress."""
    if LONG_POLLING_ENABLED:
        try:
            future = await request_buffer.enqueue(request)
            result = await asyncio.wait_for(future, timeout=LONG_POLLING_TIMEOUT_S)
            if isinstance(result, dict) and "error" in result:
                err = result["error"]
                code = err.get("code", 502)
                raise HTTPException(status_code=code, detail=err.get("message", "Backend error"))
            return GatewayResponse(success=True, data=result)
        except BufferOverflowError:
            raise HTTPException(
                status_code=503,
                detail="Queue full — swap in progress",
                headers={"Retry-After": str(RETRY_AFTER_SECONDS)},
            )
        except asyncio.TimeoutError:
            raise HTTPException(
                status_code=503,
                detail="Long polling timeout",
                headers={"Retry-After": str(RETRY_AFTER_SECONDS)},
            )
    else:
        raise HTTPException(
            status_code=503,
            detail="Model swap in progress",
            headers={"Retry-After": str(RETRY_AFTER_SECONDS)},
        )


async def _drain_buffered_requests() -> None:
    """Drains and dispatches all buffered requests after a successful swap."""
    try:
        drained = await request_buffer.drain_all()
        for buffered in drained:
            try:
                decision = router_engine.route(
                    buffered.request,
                    active_profile=orchestrator.active_vram_profile,
                )
                result = await _dispatch_to_backend(decision, buffered.request)
                await request_buffer.resolve(buffered, result)
            except Exception as exc:
                logger.error("Error dispatching buffered request: %s", exc)
                if not buffered.future.done():
                    buffered.future.set_exception(exc)
    except Exception as exc:
        logger.error("Error draining request buffer: %s", exc)


async def _dispatch_to_backend(decision, request: AgentRequest) -> Any:
    """Dispatches the request to the inference backend.

    The catalog is text-only, so there is a single dispatch path.
    """
    return await inference_proxy.chat_completion(
        decision.target_model,
        request.forwarded_params(),
        stream=request.stream,
    )


# ──────────── Direct entry point ────────────────

if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "gateway.app:app",
        host=GATEWAY_HOST,
        port=GATEWAY_PORT,
        log_level="info",
        workers=1,  # Single worker for shared state
        access_log=True,
    )
