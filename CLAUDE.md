# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Commands

### Local development

```bash
# Create and activate virtual environment
python3 -m venv .venv && source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Run the Gateway (requires Docker Engine running for container management)
python -m uvicorn gateway.app:app --host 0.0.0.0 --port 8000 --reload
```

### Docker (recommended)

```bash
# Build and start the Gateway
docker compose build gateway
docker compose up -d gateway

# View logs
docker compose logs -f gateway
```

### Tests

```bash
# Run all tests (Docker and nvidia-smi are fully mocked)
pytest tests/

# Run a single test file
pytest tests/test_app.py

# Run a single test
pytest tests/test_app.py::test_health_endpoint -v
```

## Architecture

The Gateway is a FastAPI middleware layer that routes requests from 9 external agents to locally-running inference containers, managing VRAM budgets automatically.

### Request flow

1. **`gateway/app.py`** — Receives all requests; holds singleton instances of all subsystems. The app runs with a single uvicorn worker (shared in-memory state). Admission (`gateway/admission.py`) lets through `VRAMProfile.max_concurrent_requests` of the request's profile at once (dsv41 4, its engine's own limit; qwen4 16; `MAX_CONCURRENT_REQUESTS` otherwise). Profiles expose one label alias, `chat`; `code` was dropped on 2026-12-19.
2. **`gateway/router.py`** (`SmartRouter`) — Detects media type (text/image/video) from explicit fields, `tool_choice`, or prompt keywords. Selects the VRAM profile and target model.
3. **`gateway/orchestrator.py`** (`ContainerOrchestrator`) — If the required profile differs from the active one, performs a container swap via the Docker SDK. Swap strategy is `pause/unpause` (fast, ~1-2s) for ≥512 GB RAM, otherwise `stop/start` (~3-5s).
4. **`gateway/replicas.py`** (`ReplicaBalancer`) — When the target model has replicas (same name on several nodes), picks the `READY` one that serves the request; see *Replicas* below.
5. **`gateway/proxy.py`** (`InferenceProxy`) — Proxies the request to the backend container via `aiohttp`. Handles text (OpenAI-compatible), image (ComfyUI), and video (Diffusers) backends.
6. **`gateway/request_buffer.py`** (`RequestBuffer`, `RadixPrefixCache`) — **Currently unwired.** The queue was superseded by the shielded-swap-task path in `chat_completions`, which holds the connection open and dispatches once the swap resolves. Nothing calls `enqueue()` in production (its only caller, `_handle_during_swap`, is itself unreferenced), so `drain_all()`/`reject_all()` always operate on an empty queue and `/status/swap` reports `queued_requests: 0` unconditionally. `RadixPrefixCache` is likewise decorative: `chat_completions` computes the prefix hash and discards it — the hint is never sent to vLLM, which does its own prefix caching. Wire them or delete them, but do not trust them as-is.

### Profile and model configuration

All model definitions and VRAM profiles live in **`gateway/config.py`**. Profiles:

| Key | Description |
|---|---|
| `dsv41` | DeepSeek-V4.1-Flash-1214 **DERISKED** EXL3 2.9bpw (refusals removed; since 2026-12-19, served under the same name `deepseek-v4.1-flash` to every client) on TensorFold, TP=2 over RoCE, 1M context, port 8889 — **default at startup** (`DEFAULT_PROFILE`). Replaced the 1017 + Keys overlay, whose weights were deleted from both nodes |
| `qwen4` | Qwen4-35B-A3B **Cyber-Frost** FP8 (refusals removed) on TensorFold, **one replica per Spark** (TP=1 each, both named `qwen4-35b`), 512K context, port 8890 on each node — on demand: a request naming `qwen4-35b` swaps both Sparks to it |
| `glm53` | GLM-5.3-Flash EXL3 4bpw on TensorFold, TP=2 over RoCE, 1M context, port 8888 — **off since 2026-11-19**: commented out of `PROFILES` and `ALL_MODELS`, so a request naming `glm-5.3-flash` is served by the active model instead of swapping. Its weights were deleted from both nodes on 2026-11-29 (recipe and image kept), so restoring it needs a ~164 GB download first |
| `qwen35` | Qwen3.5-122B-A10B-FP8, Ray TP=2, 256K context — **off since 2026-11-29** (commented out of `PROFILES`; its weights were never on the nodes) |
| `qwen38` | Qwen3.8-Flash-Next-NVFP4, native multi-node TP=2, 256K context — **off since 2026-11-29**: weights deleted from both nodes, commented out of `PROFILES`. The spark_cluster tests register both Qwen profiles through the `spark_cluster_catalog` fixture |

The old `deepseek` profile (DeepSeek-V4-Flash-0731 on vLLM) was retired on 2026-11-18 and its weights deleted from both nodes to make room for `dsv41`; don't bring it back without re-downloading them.

Each `ModelDefinition` carries the Docker image, container name, port, quantization, and vLLM args. `VRAMProfile` groups models and computes total VRAM. The default profile only applies when nothing is running and no profile was persisted in `.gateway-state/gateway_state.json`.

### Engines

- `spark_cluster` (qwen35, qwen38) — `vllm serve` exec'd into the long-lived `vllm_node` containers on both nodes; the Gateway manages the processes, never the containers.
- `tensorfold` (glm53, dsv41, qwen4) — not vLLM. Each model's recipe checkout (`launcher_dir`) owns its own container on each node; the Gateway runs its `start.sh` / `stop.sh` on the head over SSH — or on the model's `host`, for a single-Spark replica (`PREPARE=0`, so a swap never downloads). One-time setup is `./scripts/prepare.sh` there; host settings live in each recipe's `scripts/local.sh` (Qwen4's: `.env`). Before launching it waits for `min_free_gib` free on every node the model spans, because TensorFold sizes its KV pool from free memory at start. The Gateway's `gateway-start.log` / `gateway-stop.log` go to the model's `launcher_log_dir`, beside each rank's saved container log. A plain `start.sh` leaves running ranks alone, so a forced swap to the active profile (`POST /admin/profile/<key>?force=true`, or the gateway's own recovery of an unhealthy model) runs `start.sh restart` — that is also how settings in `scripts/local.sh` take effect. Its completion log lines use TensorFold's own `prefill_s`/`decode_s`/`cached`; a rate labelled `end-to-end` includes queueing and prefill.
  - `glm53`: `TENSORFOLD_DIR` (`~/GLM-5.3-Flash-EXL3-2x-DGX-Sparks-TensorFold`), container `glm53-flash-tf`, port 8888, needs 110 GiB free, logs `~/.cache/tensorfold-glm53/logs/`.
  - The recipe dirs are also set in `docker-compose.yml` (`TENSORFOLD_DIR`, `DSV41_TENSORFOLD_DIR`, `QWEN4_TENSORFOLD_DIR`), which wins over `config.py`'s defaults: moving a recipe means changing both.
  - `dsv41`: `DSV41_TENSORFOLD_DIR` (`~/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks`, the 1017 recipe's GitHub repo after its rename; the old 1017 checkout was deleted on 2026-12-19), container `dsv41-1214-exl3-tf` (the recipe still defaults to the 1017 name, so `extra_env` and `scripts/local.sh` both set `CONTAINER_NAME`), port 8889, needs 110 GiB free (the recipe's `MIN_AVAIL_GIB`), logs `~/.cache/dsv41-tensorfold/logs/`. Image built locally by `prepare.sh` (`tensorfold-dsv41:dsv41-mul1-tp2-<patch hash>`, ashhart/TensorFold + `zig/patches-upstream`) and copied to the worker.
    - **Abliterated (`DERISKED=1`, in `extra_env` and the recipe's `scripts/local.sh`):** `Mia-AiLab/DeepSeek-V4.1-Flash-1214-DERISKED-EXL3-v3-2.9bpw`, an EXL3 of Blackfrost-Research's DERISKED FP8. Its checkpoint (198 GiB) lives in `~/models/hf/DeepSeek-V4.1-Flash-1214-DERISKED-EXL3-v3-2.9bpw` on **both** nodes (`prepare.sh` rsyncs it to the worker; no NFS any more). Engram's tables come from `deepseek-ai/DeepSeek-V4.1-Flash-1214` shards 47-48 (~189 GiB), packed per rank into `~/.cache/dsv41-tensorfold/engram-1589ebaa-r{0,1}` (~94 GiB each); the source shards were deleted after packing, so a re-pack re-downloads them. The stock 1214 (`DERISKED=0`) has its own `MODEL_DIR` and caches: it needs its own 198 GiB download and `prepare.sh`. drowzeys' 1214 Keys overlay was not used: it is gated and grafts FP8 `wo_b` tensors, which the EXL3 v3 checkpoint quantizes.
    - `stop.sh` gets the model's `extra_env` like `start.sh`, so `CONTAINER_NAME`/`STATE_DIR`/`PORT`/`DERISKED` set there reach it.
  - `qwen4`: two `ModelDefinition`s (`QWEN4_SPARK1` on the head, `QWEN4_SPARK2` on the worker) with the same `name` and their own `host` and `container_name` (`qwen4-cf-spark1`/`-spark2`). `QWEN4_TENSORFOLD_DIR` (`~/Qwen4-35B-FP8-DGX-Spark`) is checked out at that same path on **each** node, with a `.env` per node (`CYBER=1`, `PORT=8890`, its `CONTAINER_NAME`, `MEMORY_RESERVE_GIB=6`) that must match the replica's `extra_env`: the recipe's `config.sh` sources `.env` *over* the environment. Each node builds its own `tensorfold:source` with `./scripts/rebuild.sh`. Weights in each node's `~/hf-cache`: `Blackfrost-AI/Cyber-Frost-35B-FP8`, `Blackfrost-AI/Cyber-Frost-35B-DFlash2`, and `Qwen/Qwen4-35B-A3B-FP8`'s `tokenizer-compat/` only (Cyber-Frost ships no `tokenizer.json`; `start.sh` copies Qwen's). Needs 100 GiB free on its node. Its `start.sh` sets `--restart unless-stopped`.

### Replicas (`gateway/replicas.py`)

A model `name` listed more than once in a profile is one model served by several nodes. `ModelDefinition.host` says where each one runs: the Gateway runs its `start.sh`/`stop.sh` there over SSH (`_run_tensorfold_script`), checks free memory there only, and probes and proxies to `host:port`. A swap starts a profile's models together (`asyncio.gather`); a replica that fails to start is marked `ERROR` and the swap still succeeds if another replica of the same name came up. `ReplicaBalancer` picks among the `READY` replicas in `_chat_completions`: a conversation (`agent|session` from `identity`) sticks to the replica that served it — TensorFold's prompt cache is per server — unless that one is down or carries `REBALANCE_GAP` more in-flight requests; new ones go to the least busy. In-flight counts end with the admission lease (`Lease.on_release`), so streams count until they finish. A request that finds a replica down while another serves schedules `restart_replica` for it in the background (at most once per `REPLICA_RESTART_COOLDOWN_S`, 300 s), which runs `start.sh restart` on that node only; with every replica down, the profile is force-swapped as before. `/v1/models` lists a replicated name once.

`ray-cluster/ensure_vllm_cluster.sh` (run by `vllm-cluster.timer`) recreates `vllm_node` after a reboot. While a TensorFold profile is active it relaunches the containers empty, and when the Gateway API is down it reads the persisted profile. With no profile to go by (or one without a recipe) it also relaunches them empty, unless `RECIPE`/`PORT` are set.

### Logs (`gateway/node_logs.py`)

`GET /admin/logs` and `GET /admin/logs/{node}/{container}` are read-only: they list the containers of every node in `LOG_NODES` and return a container's `docker logs` tail, each node (the head included) read over SSH with `SPARK_SSH_KEY`. Every value that reaches the remote shell is checked against a pattern (`fullmatch`) and `shlex`-quoted; keep it that way, and never add a route here that changes a container. Each remote docker command runs under `timeout`, and `_ssh` allows 3 sessions per node at a time (`_MAX_SSH_PER_HOST`). Lines split only on `\n`: `splitlines()` would let a container forge a timestamped line with `\x1c` or `\u2028`. `hide_probes` drops health checks and status polls on the node (`PROBE_PATTERN`, ~99% of the Gateway's own log). DGX Studio's cluster page relays exactly these two routes to its admins.

### Swap deduplication

`_get_or_create_swap_task()` in `app.py` ensures only one swap task runs at a time. Concurrent requests that trigger the same swap reuse the existing `asyncio.Task`. The task is wrapped with `asyncio.shield` so a client timeout does not cancel an in-flight swap.

### Key design constraints

- **Single worker only** — all state (active profile, swap task, prefix cache) is in-process. Never run with multiple uvicorn workers.
- **Docker socket required** — the Gateway spawns/stops inference containers at runtime; it must have access to `/var/run/docker.sock`.
- **Schemas in `gateway/schemas.py`** — all Pydantic models and enums. The `AgentRequest` model is the unified OpenAI-compatible request used by all 9 agents.

### Test structure

`tests/conftest.py` patches `docker.DockerClient` globally (via `autouse=True`) and provides a `mock_vram_monitor` fixture that bypasses `nvidia-smi`. All tests run without any GPU or Docker daemon.
