"""
Central configuration for the Smart Gateway.
Defines VRAM profiles, available models, and system parameters.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Any

from gateway.schemas import (
    ContainerState,
    ModelSlot,
    ProfileMode,
    SwapStrategy,
)


# ─────────────────── Environment Variables ──────────────────────

GATEWAY_HOST: str = os.getenv("GATEWAY_HOST", "0.0.0.0")
GATEWAY_PORT: int = int(os.getenv("GATEWAY_PORT", "8000"))

# IP of the Ray head node — used to reach vllm serve running inside the Ray cluster
RAY_HEAD_HOST: str = os.getenv("RAY_HEAD_HOST", "192.168.200.12")

# ─── Spark cluster (spark_vllm_docker) ───
# Container that eugr/spark-vllm-docker's launch-cluster.sh leaves running on
# every node. Its foreground process is `sleep infinity`, so vllm serve runs as
# an exec'd child: the Gateway starts/stops that process, never the container.
# Bring the containers up out-of-band with:
#   cd ~/spark-vllm-docker && HF_HOME=~/hf-cache ./run-recipe.sh <recipe> -d
SPARK_CLUSTER_CONTAINER: str = os.getenv("SPARK_CLUSTER_CONTAINER", "vllm_node")

# Worker nodes of the Spark cluster (rank >= 1), comma-separated.
# Multi-node vLLM needs one `vllm serve --headless` per worker, and those live
# on another machine's Docker daemon, so they are reached over SSH.
SPARK_WORKER_HOSTS: list[str] = [
    h.strip()
    for h in os.getenv("SPARK_WORKER_HOSTS", "192.168.200.13").split(",")
    if h.strip()
]

# SSH identity used to reach the worker nodes. Mounted read-only into the
# Gateway container; grants docker access on the workers, so keep it scoped.
SPARK_SSH_USER: str = os.getenv("SPARK_SSH_USER", "alejandroacho")
SPARK_SSH_KEY: str = os.getenv("SPARK_SSH_KEY", "/ssh/id_spark")

# Port used to coordinate the multi-node vLLM group (matches the launcher's
# MASTER_PORT in ~/spark-vllm-docker/.env).
SPARK_MASTER_PORT: int = int(os.getenv("SPARK_MASTER_PORT", "29501"))

# ─── TensorFold (GLM-5.3-Flash) ───
# Checkout of MiaAI-Lab/GLM-5.3-Flash-EXL3-2x-DGX-Sparks-TensorFold on the head
# node. Its start.sh/stop.sh create and remove one container per Spark (rank 1
# on the worker over SSH, rank 0 + the API here). They need the host's docker,
# `free`, `ss` and SSH setup, so the Gateway runs them on the head over SSH.
# One-time setup (downloads ~176 GB per node) is out-of-band:
#   cd <dir> && ./scripts/prepare.sh
TENSORFOLD_DIR: str = os.getenv(
    "TENSORFOLD_DIR",
    "/home/alejandroacho/GLM-5.3-Flash-EXL3-2x-DGX-Sparks-TensorFold",
)

# ─── TensorFold (DeepSeek-V4.1-Flash-1214) ───
# Checkout of MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks (the 1017
# recipe's repo, renamed): same launcher contract as GLM's (start.sh/stop.sh
# on the head, one container per Spark). prepare.sh rsyncs the EXL3 checkpoint
# to the worker and packs Engram's tables per rank. One-time setup is
# out-of-band:
#   cd <dir> && DERISKED=1 ./scripts/prepare.sh
DSV41_TENSORFOLD_DIR: str = os.getenv(
    "DSV41_TENSORFOLD_DIR",
    "/home/alejandroacho/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks",
)

# ─── TensorFold (Qwen4-35B-A3B, one Spark) ───
# Checkout of MiaAI-Lab/Qwen4-35B-FP8-DGX-Spark, at this same path on every
# Spark: each replica's start.sh/stop.sh runs on its own node over SSH and
# owns the one container there. One-time setup on each node is out-of-band:
#   cd <dir> && ./scripts/rebuild.sh   (plus the weights in ~/hf-cache)
QWEN4_TENSORFOLD_DIR: str = os.getenv(
    "QWEN4_TENSORFOLD_DIR",
    "/home/alejandroacho/Qwen4-35B-FP8-DGX-Spark",
)

# How long to wait for the outgoing model's memory to be released before
# launching a model that budgets its KV pool from free memory at start.
MEMORY_RELEASE_TIMEOUT_S: int = int(os.getenv("MEMORY_RELEASE_TIMEOUT_S", "120"))

# Engines whose backend the Gateway does not create through its Docker
# backend: a process exec'd inside an already-running container (ray_vllm,
# spark_cluster), or containers owned by an external launcher (tensorfold).
# For these the Gateway manages the model through its own entry points;
# removing or recreating the container directly is never correct.
EXEC_ENGINES: tuple[str, ...] = ("ray_vllm", "spark_cluster", "tensorfold")

# Public base URL for generated assets (images, videos).
# Must be reachable from clients like OpenWebUI.
GATEWAY_PUBLIC_URL: str = os.getenv("GATEWAY_PUBLIC_URL", "http://192.168.1.125:8000")

# Local path where model weights reside
MODELS_PATH: str = os.getenv("MODELS_PATH", "/home/alejandroacho/Models")

# Host /proc/meminfo, bind-mounted into the container. On unified-memory
# systems (GB10) this is the real memory budget: NVML answers "Not Supported"
# for device memory, and its per-process accounting cannot see the inference
# processes, which live in another container's PID namespace.
HOST_MEMINFO_PATH: str = os.getenv("HOST_MEMINFO_PATH", "/host/meminfo")


def _detect_system_ram_gb(default: int = 512) -> int:
    """Total RAM in GiB, read from the host when the mount is available.

    Preferred over a hardcoded figure: SYSTEM_RAM_GB caps the VRAM budget, so
    an over-estimate (128 on a 121 GiB box) silently inflates the free margin.
    """
    for path in (HOST_MEMINFO_PATH, "/proc/meminfo"):
        try:
            with open(path) as f:
                for line in f:
                    if line.startswith("MemTotal:"):
                        return int(line.split()[1]) // (1024 * 1024)
        except (OSError, ValueError, IndexError):
            continue
    return default


# Total system RAM; determines swap strategy and caps the VRAM budget.
SYSTEM_RAM_GB: int = int(os.getenv("SYSTEM_RAM_GB", "0")) or _detect_system_ram_gb()

# Maximum timeout for swaps before aborting (seconds)
# GB10 can take ~4 min to load large models (weights + KV cache + warmup)
SWAP_TIMEOUT_S: int = int(os.getenv("SWAP_TIMEOUT_S", "600"))

# nvidia-smi polling interval (seconds)
VRAM_POLL_INTERVAL_S: float = float(os.getenv("VRAM_POLL_INTERVAL_S", "2.0"))

# Safety VRAM margin to always keep free (MB)
VRAM_SAFETY_MARGIN_MB: int = int(os.getenv("VRAM_SAFETY_MARGIN_MB", "4096"))

# Docker socket
DOCKER_SOCKET: str = os.getenv("DOCKER_SOCKET", "unix:///var/run/docker.sock")

# Docker network for inference containers
DOCKER_NETWORK: str = os.getenv("DOCKER_NETWORK", "blackwell_net")

# Retry-After header for 503 during swaps (seconds)
RETRY_AFTER_SECONDS: int = int(os.getenv("RETRY_AFTER_SECONDS", "5"))

# How often to emit retry/wait log lines (seconds); avoids log spam during long swaps
RETRY_LOG_INTERVAL_S: int = int(os.getenv("RETRY_LOG_INTERVAL_S", "10"))

# Maximum queued requests during a swap
MAX_QUEUE_SIZE: int = int(os.getenv("MAX_QUEUE_SIZE", "200"))

# Inference admission, independent of the buffer used during model swaps.
# Default for profiles without their own max_concurrent_requests.
MAX_CONCURRENT_REQUESTS: int = int(os.getenv("MAX_CONCURRENT_REQUESTS", "5"))
INFERENCE_QUEUE_SIZE: int = int(os.getenv("INFERENCE_QUEUE_SIZE", "200"))
INFERENCE_QUEUE_TIMEOUT_S: float = float(os.getenv("INFERENCE_QUEUE_TIMEOUT_S", "600"))

# Long Polling mode vs immediate 503
LONG_POLLING_ENABLED: bool = os.getenv("LONG_POLLING_ENABLED", "true").lower() == "true"

# Maximum Long Polling timeout (seconds)
LONG_POLLING_TIMEOUT_S: int = int(os.getenv("LONG_POLLING_TIMEOUT_S", "600"))

# Orchestration backend: "docker" (default) or "kubernetes"
ORCHESTRATION_BACKEND: str = os.getenv("ORCHESTRATION_BACKEND", "docker")

# Kubernetes namespace (only used when ORCHESTRATION_BACKEND=kubernetes)
K8S_NAMESPACE: str = os.getenv("K8S_NAMESPACE", "blackwell")


# ─────────────────── Model Definitions ───────────────────────

@dataclass
class ModelDefinition:
    """Metadata for a model available in the cluster."""
    name: str
    container_image: str           # Docker image
    container_name: str            # Container name
    vram_required_mb: int
    port: int
    quantization: str = "Q8_0"
    tensor_parallel_size: int = 2
    # Either a token budget or "auto" to let vLLM derive it from the checkpoint.
    max_model_len: int | str = 128000
    kv_cache_dtype: str = "fp8"
    model_path: str = ""           # Path within MODELS_PATH (local)
    hf_model_id: str = ""          # HuggingFace model ID (overrides model_path)
    engine: str = "vllm"           # vllm | ray_vllm | spark_cluster | tensorfold | comfyui | diffusers
    # For EXEC_ENGINES: container to exec the serve process into. Empty means
    # "the Ray head", resolved at runtime.
    exec_container: str = ""
    # For spark_cluster: number of serve processes to launch. >1 selects vLLM's
    # native multi-node mode (rank 0 here + one --headless rank per worker);
    # 1 means a single process that shards the model some other way.
    cluster_nodes: int = 1
    # For spark_cluster: the model shards through Ray instead of the native
    # multi-node mode, so a Ray cluster must already span the containers.
    requires_ray_cluster: bool = False
    extra_args: dict[str, Any] = field(default_factory=dict)
    # Prefix injected before model path in the container command.
    # Needed when the image ENTRYPOINT is a generic shell (e.g. entrypoint.sh
    # that does exec "$@") instead of the vllm binary itself.
    cmd_prefix: list[str] = field(default_factory=list)
    # Extra volumes to mount in addition to the model volume.
    # Format: {host_path: {"bind": container_path, "mode": "ro"|"rw"}}
    extra_volumes: dict[str, Any] = field(default_factory=dict)
    # Extra environment variables to inject into the container.
    extra_env: dict[str, str] = field(default_factory=dict)
    # Override the image ENTRYPOINT (e.g. ["vllm", "serve"] for images
    # whose default entrypoint is a shell like /bin/bash -c).
    container_entrypoint: list[str] | None = None
    # Node whose host runs this model's server and launcher. Empty = the head.
    # Several models with the same `name` on different hosts are replicas of
    # one model: requests are spread across the ones that are READY.
    host: str = ""
    # For tensorfold: the recipe checkout on `host` holding start.sh/stop.sh.
    launcher_dir: str = ""
    # For tensorfold: where the Gateway keeps start.sh/stop.sh output on the
    # head, beside the recipe's own logs. Expanded by the head's shell.
    launcher_log_dir: str = ""
    # Readiness probe. vLLM answers /health only once loaded; other servers
    # may answer it earlier, so they name the route their launcher waits on.
    health_path: str = "/health"
    # Free memory (GiB, MemAvailable) required on every node before launch.
    # 0 = no wait. For servers that size their KV pool from what is free at
    # start: launching before the outgoing model has released its memory
    # silently shrinks the context window.
    min_free_gib: int = 0

    @property
    def required_ray_nodes(self) -> int:
        """Ray nodes this model needs to serve, or 0 if it does not use Ray.

        Two different topologies rely on Ray: `ray_vllm` models run their serve
        process inside the Ray head container, while `requires_ray_cluster`
        models shard through a Ray cluster spanning their own containers.
        Either way the cluster must span one node per tensor-parallel rank.
        """
        if self.engine == "ray_vllm" or self.requires_ray_cluster:
            return max(self.tensor_parallel_size, 1)
        return 0

    def to_slot(self, state: ContainerState = ContainerState.STOPPED) -> ModelSlot:
        return ModelSlot(
            name=self.name,
            container_name=self.container_name,
            vram_allocated_mb=self.vram_required_mb,
            state=state,
            port=self.port,
            quantization=self.quantization,
            tensor_parallel_size=self.tensor_parallel_size,
            max_model_len=self.max_model_len,
            kv_cache_dtype=self.kv_cache_dtype,
        )


# ────── Model Catalog ──────

QWEN35_122B_FP8 = ModelDefinition(
    name="qwen3.5-122b",
    # Same cluster container as Qwen3.8. Its fix-qwen3.5-chat-template mod
    # only drops a jinja file into /workspace, so one container launch serves
    # both models.
    container_image="vllm-node-b12x:latest",
    container_name=SPARK_CLUSTER_CONTAINER,
    # 122B-A10B in Qwen's own FP8: ~127 GB of weights, ~64 GB per node.
    vram_required_mb=140_000,
    port=8021,
    quantization="auto",           # native FP8 checkpoint
    tensor_parallel_size=2,
    max_model_len=262144,
    kv_cache_dtype="auto",         # the recipe leaves KV in its default dtype
    hf_model_id="Qwen/Qwen3.5-122B-A10B-FP8",
    engine="spark_cluster",
    exec_container=SPARK_CLUSTER_CONTAINER,
    # Unlike Qwen3.8, this recipe shards through Ray: a single serve process
    # drives both GPUs, so no headless rank and no --nnodes/--node-rank.
    cluster_nodes=1,
    requires_ray_cluster=True,
    extra_args={
        "--host": "0.0.0.0",
        "--distributed-executor-backend": "ray",
        "--gpu-memory-utilization": "0.8",
        "--max-num-batched-tokens": 8192,
        "--load-format": "instanttensor",
        "--enable-auto-tool-choice": True,
        "--tool-call-parser": "qwen3_coder",
        "--reasoning-parser": "qwen3",
        # Installed by the fix-qwen3.5-chat-template mod. Absolute path so the
        # process does not depend on its working directory.
        "--chat-template": "/workspace/unsloth.jinja",
    },
)


QWEN38_FLASH_NEXT = ModelDefinition(
    name="qwen3.8-flash-next",
    # Same cluster container and image as Qwen3.5. This recipe needs no mods
    # at all (`mods: []` upstream), so it imposes nothing on a launch that
    # already serves Qwen3.5.
    container_image="vllm-node-b12x:latest",
    container_name=SPARK_CLUSTER_CONTAINER,
    # ~106 GB of NVFP4 weights plus a 1M-context KV cache at 0.7 utilization,
    # sharded across both nodes. Not visible to local NVML (skip_vram_check).
    vram_required_mb=150_000,
    port=8022,
    # NVFP4 + MXFP8 mixed checkpoint: vLLM needs the quantization named
    # explicitly here, unlike Qwen3.5's native FP8 checkpoint above.
    quantization="modelopt_mixed",
    tensor_parallel_size=2,
    max_model_len=1_000_000,
    kv_cache_dtype="fp8",
    hf_model_id="local-inference-lab/Qwen3.8-Flash-Next-NVFP4",
    engine="spark_cluster",
    exec_container=SPARK_CLUSTER_CONTAINER,
    # Native multi-node (rank 0 here + one --headless rank on the worker). The recipe passes no --distributed-executor-backend, so this one
    # does NOT need the containers launched in Ray mode.
    cluster_nodes=2,
    requires_ray_cluster=False,
    # launch-cluster.sh exports these inside its launch script rather than via
    # `docker run -e`, so the exec'd serve process must set them itself.
    extra_env={
        "VLLM_ALLOW_LONG_MAX_MODEL_LEN": "1",
        "CUTE_DSL_ARCH": "sm_121a",
        "SAFETENSORS_FAST_GPU": "1",
        "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
        "VLLM_SSM_CONV_STATE_LAYOUT": "DS",
        "VLLM_USE_AOT_COMPILE": "1",
        "VLLM_USE_MEGA_AOT_ARTIFACT": "1",
        "VLLM_USE_V2_MODEL_RUNNER": "1",
        "B12X_POLICY_MODE": "auto",
        # Cluster-only: collectives ride the ConnectX-7 RoCE rails.
        "VLLM_ENABLE_ROCE_ALLREDUCE": "1",
        "VLLM_ROCE_ALLREDUCE_MAX_SIZE": "2MB",
    },
    extra_args={
        # Pinned: `main` moved on 2026-10-02 to a re-export (6909a5b, "step-5500
        # QAD") whose config.json drops `ple_embedding_dtype`. This b12x build
        # then defaults the PLE tables to bf16 and dies loading the packed NVFP4
        # shards ("shape mismatch for PLE shard 10 weight: expected
        # (2500012, 160), got (2500012, 80)"). Bump only with a newer image.
        "--revision": "7c4f1bc1a2d6847e0cbc01ac6b823f00251de8dd",
        # Official Qwen YaRN extension from 262,144 to 1,000,000 tokens.
        "--hf-overrides": (
            '{"text_config":{"rope_parameters":{"mrope_interleaved":true,'
            '"mrope_section":[11,11,10],"rope_type":"yarn",'
            '"rope_theta":10000000,"partial_rotary_factor":0.25,'
            '"factor":4.0,"original_max_position_embeddings":262144}}}'
        ),
        "--host": "0.0.0.0",
        "--pipeline-parallel-size": 1,
        "--dtype": "bfloat16",
        "--block-size": 16,
        "--max-num-seqs": 16,
        "--max-num-batched-tokens": 4096,
        "--gpu-memory-utilization": "0.7",
        # Hybrid attention/SSM model: the Mamba state cache must be aligned to
        # the attention block size or vLLM refuses to allocate it.
        "--mamba-cache-mode": "align",
        "--enable-chunked-prefill": True,
        "--load-format": "b12x",
        "--gdn-decode-kernel": "b12x",
        "--linear-backend": "b12x",
        "--moe-backend": "b12x",
        "--no-enable-flashinfer-autotune": True,
        # Multimodal checkpoint; the encoder replicates per rank instead of
        # sharding. Harmless for the text-only traffic the Gateway serves.
        "--mm-encoder-tp-mode": "data",
        "--enable-auto-tool-choice": True,
        "--tool-call-parser": "qwen3_xml",
        "--reasoning-parser": "qwen3",
        # This B12X build leaves the MTP draft at 262K (and drops the
        # target YaRN overrides), so use ordinary decoding for 1M context.
        "--compilation-config": (
            '{"pass_config":{"fuse_act_quant":true}}'
        ),
    },
)


GLM53_FLASH = ModelDefinition(
    name="glm-5.3-flash",
    # Built (or pulled) by the recipe's prepare.sh: TensorFold v0.6.0 plus the
    # recipe's patches on nvcr.io/nvidia/pytorch. Not vLLM — none of the vLLM
    # fields below (extra_args, quantization flags) reach it.
    container_image="tensorfold-glm53:v0.6.0",
    # Same name on both Sparks; start.sh creates it, stop.sh removes it (after
    # saving each rank's log to ~/.cache/tensorfold-glm53/logs).
    container_name="glm53-flash-tf",
    # ~80 GiB of weights per Spark plus the shared FP8 KV pool. TensorFold
    # takes free memory minus a 14.5 GiB reserve on each node.
    vram_required_mb=190_000,
    port=8888,
    quantization="exl3",           # 4 bpw routed experts, dense layers to q4 at load
    tensor_parallel_size=2,
    max_model_len=1_048_576,
    kv_cache_dtype="fp8",
    hf_model_id="Mia-AiLab/GLM-5.3-Flash-EXL3-4bpw-TensorFold",
    engine="tensorfold",
    cluster_nodes=2,
    launcher_dir=TENSORFOLD_DIR,
    launcher_log_dir="$HOME/.cache/tensorfold-glm53/logs",
    # start.sh waits on /v1/models, not /health, before calling the server up.
    health_path="/v1/models",
    # The recipe's own start threshold. Below it rank 0 refuses the 1M window
    # and start.sh relaunches with the largest one that fits.
    min_free_gib=110,
    # Passed to start.sh (the environment wins over scripts/local.sh). Host
    # settings — worker, HF cache paths — live in the recipe's scripts/local.sh.
    extra_env={
        # A swap must never turn into a ~176 GB download: if the image or the
        # weights are missing, fail and say so.
        "PREPARE": "0",
    },
)


DSV41_FLASH = ModelDefinition(
    name="deepseek-v4.1-flash",
    # Built by the recipe's prepare.sh: ashhart/TensorFold plus the recipe's
    # zig/patches-upstream on nvcr.io/nvidia/pytorch:26.07. The tag is a hash
    # of those patches, so a recipe update that changes them renames it.
    container_image="tensorfold-dsv41:dsv41-mul1-tp2-b8fada8cbca9",
    # Same name on both Sparks; start.sh creates it, stop.sh removes it. The
    # recipe still defaults to the 1017 name: CONTAINER_NAME below and in
    # scripts/local.sh renames it.
    container_name="dsv41-1214-exl3-tf",
    # ~99 GiB of EXL3 weights per Spark plus the KV pool (POOL_TOKENS) and
    # the vision sidecar on the head.
    vram_required_mb=220_000,
    # GLM-5.3 owned 8888; one port per model keeps adoption unambiguous.
    port=8889,
    quantization="exl3",           # EXL3 v3 mul1, 2.92 bpw avg (routed experts 3.0, 2.5 in layers 18-25)
    tensor_parallel_size=2,
    # CONTEXT in the recipe's scripts/local.sh: the head runs a desktop, so
    # watch memguard's floor at the 1M window.
    max_model_len=1_048_576,
    kv_cache_dtype="auto",         # the engine's own FP8 MLA KV pool, not configurable here
    hf_model_id="Mia-AiLab/DeepSeek-V4.1-Flash-1214-DERISKED-EXL3-v3-2.9bpw",
    engine="tensorfold",
    cluster_nodes=2,
    launcher_dir=DSV41_TENSORFOLD_DIR,
    launcher_log_dir="$HOME/.cache/dsv41-tensorfold/logs",
    # start.sh waits on /v1/models before calling the server up.
    health_path="/v1/models",
    # The recipe's MIN_AVAIL_GIB: start.sh refuses to start below it on either
    # Spark, since a rank that takes all the memory freezes the node.
    min_free_gib=110,
    extra_env={
        # A swap must never turn into a ~400 GB download or an image build.
        "PREPARE": "0",
        # The recipe defaults to 8888; scripts/local.sh says the same for
        # manual starts. Must equal `port` above.
        "PORT": "8889",
        # Must equal `container_name` above; scripts/local.sh says the same.
        "CONTAINER_NAME": "dsv41-1214-exl3-tf",
        # Since 2026-12-19 this serves the 1214 DERISKED checkpoint (refusals
        # removed) under the same name, so every client gets it. It replaced
        # the 1017 + Keys overlay (ABLIT=1), whose weights were deleted to make
        # room. scripts/local.sh says DERISKED=1 too, for manual starts; the
        # recipe keeps a separate MODEL_DIR and caches per checkpoint, so the
        # stock 1214 would need its own download and prepare.sh first.
        "DERISKED": "1",
    },
)


def _qwen4_replica(host: str, container_name: str) -> ModelDefinition:
    """One Qwen4-35B Cyber-Frost server on one Spark.

    Every replica answers to the same name, so the Gateway spreads requests
    over the ones that are up. Each one is a whole model (TP=1): no rank
    talks to another, and a replica that dies leaves the rest serving.
    """
    return ModelDefinition(
        name="qwen4-35b",
        # Built on each Spark by the recipe's scripts/rebuild.sh from
        # TensorFold/Dockerfile.source (CUDA 13.0.2).
        container_image="tensorfold:source",
        # One per Spark, named apart: the Gateway keys model state by it.
        container_name=container_name,
        # ~36 GiB of FP8 weights + the DFlash2 drafter, then TensorFold takes
        # free memory minus TENSORFOLD_MEMORY_RESERVE_GIB for the FP8 KV pool.
        vram_required_mb=100_000,
        port=8890,
        quantization="fp8",            # block-FP8 experts, FP8G (1x64 E4M3) dense layers at load
        tensor_parallel_size=1,
        max_model_len=524_288,         # the recipe's CONTEXT default; 1M is supported
        kv_cache_dtype="fp8",
        hf_model_id="Blackfrost-AI/Cyber-Frost-35B-FP8",
        engine="tensorfold",
        cluster_nodes=1,
        host=host,
        launcher_dir=QWEN4_TENSORFOLD_DIR,
        launcher_log_dir="$HOME/.cache/qwen4-tensorfold/logs",
        # start.sh waits on /v1/models before calling the server up.
        health_path="/v1/models",
        # Its KV pool is sized from free memory at start: launching while
        # DeepSeek still holds its ~100 GiB per Spark would start it tiny.
        min_free_gib=100,
        # Passed to start.sh. The recipe's .env on each node says the same
        # for manual starts, and wins over these (config.sh sources it last).
        extra_env={
            # Blackfrost-AI/Cyber-Frost-35B-FP8 (Qwen4-35B-A3B with refusals
            # removed, "derisked") + its own DFlash2 drafter, instead of the
            # stock Qwen/Qwen4-35B-A3B-FP8.
            "CYBER": "1",
            "HF_CACHE": "/home/alejandroacho/hf-cache",
            "PORT": "8890",
            "CONTAINER_NAME": container_name,
            # The head runs a desktop and the Gateway: leave more than the
            # recipe's 2 GiB outside the KV pool.
            "MEMORY_RESERVE_GIB": "6",
        },
    )


# One per Spark: the head and the first worker.
QWEN4_SPARK1 = _qwen4_replica(RAY_HEAD_HOST, "qwen4-cf-spark1")
QWEN4_SPARK2 = _qwen4_replica(SPARK_WORKER_HOSTS[0], "qwen4-cf-spark2")

# ────── Load Profiles ──────

@dataclass
class VRAMProfile:
    """VRAM distribution profile across models."""
    mode: ProfileMode
    description: str
    primary_models: list[ModelDefinition]
    secondary_models: list[ModelDefinition] = field(default_factory=list)
    labels: dict[str, ModelDefinition] = field(default_factory=dict)
    total_vram_required_mb: int = 0
    # Skip local VRAM check for profiles that run on the Ray cluster,
    # where memory is distributed across nodes and not visible to NVML.
    skip_vram_check: bool = False
    # Requests admitted at once while this profile serves (across all its
    # replicas). None = MAX_CONCURRENT_REQUESTS.
    max_concurrent_requests: int | None = None

    def __post_init__(self):
        all_models = self.primary_models + self.secondary_models
        self.total_vram_required_mb = sum(m.vram_required_mb for m in all_models)


PROFILE_QWEN35 = VRAMProfile(
    mode=ProfileMode.FOCUS,
    description=(
        "Qwen3.5-122B-A10B FP8, TP=2 across both Sparks via Ray, "
        "256K context (~140 GB cluster-wide)"
    ),
    primary_models=[QWEN35_122B_FP8],
    secondary_models=[],
    labels={"chat": QWEN35_122B_FP8},
    # Sharded across two nodes; local NVML sees only half.
    skip_vram_check=True,
)

PROFILE_QWEN38 = VRAMProfile(
    mode=ProfileMode.FOCUS,
    description=(
        "Qwen3.8-Flash-Next NVFP4, TP=2 across both Sparks (native multi-node, "
        "no Ray), 256K context + MTP speculative decoding (~150 GB cluster-wide)"
    ),
    primary_models=[QWEN38_FLASH_NEXT],
    secondary_models=[],
    labels={"chat": QWEN38_FLASH_NEXT},
    # Sharded across two nodes; local NVML sees only half.
    skip_vram_check=True,
)

PROFILE_GLM53 = VRAMProfile(
    mode=ProfileMode.FOCUS,
    description=(
        "GLM-5.3-Flash EXL3 4bpw on TensorFold, TP=2 across both Sparks over "
        "RoCE, 1M context, 4 concurrent requests + DFlash2 drafts (~190 GB cluster-wide)"
    ),
    primary_models=[GLM53_FLASH],
    secondary_models=[],
    labels={"chat": GLM53_FLASH},
    # Sharded across two nodes; local NVML sees only half.
    skip_vram_check=True,
)

PROFILE_DSV41 = VRAMProfile(
    mode=ProfileMode.FOCUS,
    description=(
        "DeepSeek-V4.1-Flash-1214 DERISKED EXL3 2.9bpw (refusals removed) on "
        "TensorFold, TP=2 across both Sparks over RoCE, 1M context, "
        "4 concurrent requests + DSpark drafts (~220 GB cluster-wide)"
    ),
    primary_models=[DSV41_FLASH],
    secondary_models=[],
    labels={"chat": DSV41_FLASH},
    # Sharded across two nodes; local NVML sees only half.
    skip_vram_check=True,
    # The engine's own limit (the recipe's PARALLEL): 4 streams sharing one
    # 1.5M-token KV pool (POOL_TOKENS). It queues the rest itself, so a
    # higher value only moves the wait from the Gateway into TensorFold.
    max_concurrent_requests=4,
)

PROFILE_QWEN4 = VRAMProfile(
    mode=ProfileMode.FOCUS,
    description=(
        "Qwen4-35B-A3B Cyber-Frost FP8 (refusals removed) on TensorFold, one "
        "replica per Spark (TP=1 each), 512K context, 16 concurrent requests "
        "per replica + DFlash2 drafts (~100 GB per Spark)"
    ),
    primary_models=[QWEN4_SPARK1, QWEN4_SPARK2],
    secondary_models=[],
    labels={"chat": QWEN4_SPARK1},
    # One replica per node; local NVML sees only the head's.
    skip_vram_check=True,
    # ~8 per replica once balanced; each runs up to 16 streams (PARALLEL)
    # over its own ~3.6M-token KV pool.
    max_concurrent_requests=16,
)

PROFILES: dict[str, VRAMProfile] = {
    "dsv41": PROFILE_DSV41,
    # On demand: a request naming qwen4-35b swaps both Sparks to it.
    "qwen4": PROFILE_QWEN4,
    # Off since 2026-11-29: both models' weights were deleted from the nodes
    # (qwen35's were never there). A request naming qwen used to swap the
    # cluster to a model that cannot start.
    # "qwen35": PROFILE_QWEN35,
    # "qwen38": PROFILE_QWEN38,
    # Off since 2026-11-19, replaced by dsv41: a client still naming
    # glm-5.3-flash kept swapping the cluster back to it. Its weights were
    # deleted on 2026-11-29 (recipe and image kept): restoring it needs a
    # ~164 GB download, then uncomment here and in ALL_MODELS.
    # "glm53": PROFILE_GLM53,
}

# Profile loaded when nothing is running and no profile was persisted, and the
# router's fallback when no profile is active.
DEFAULT_PROFILE_KEY: str = os.getenv("DEFAULT_PROFILE", "dsv41")
DEFAULT_PROFILE: VRAMProfile = PROFILES[DEFAULT_PROFILE_KEY]

# Flat list of every model in the catalog (used for orphan cleanup)
ALL_MODELS: list[ModelDefinition] = [
    DSV41_FLASH,
    QWEN4_SPARK1,
    QWEN4_SPARK2,
    # QWEN35_122B_FP8,
    # QWEN38_FLASH_NEXT,
    # GLM53_FLASH,  # off, see PROFILES
]


def get_swap_strategy() -> SwapStrategy:
    """Determines swap strategy based on available RAM."""
    if SYSTEM_RAM_GB >= 512:
        return SwapStrategy.PAUSE_UNPAUSE
    return SwapStrategy.STOP_START
