#!/usr/bin/env bash
# ─────────────────────────────────────────────────────────────
#  Ensure the two-node vllm_node cluster is up.
#
#  Idempotent: a complete cluster is left strictly alone, so this is safe to
#  run from a boot unit and from a timer.
#
#  It exists because the nodes do not recover on their own after a power cut:
#  launch-cluster.sh creates the containers with `docker run --rm`, which
#  Docker refuses to combine with a restart policy, so a container that dies
#  is removed and never comes back.
# ─────────────────────────────────────────────────────────────
set -uo pipefail

LAUNCHER_DIR="${LAUNCHER_DIR:-$HOME/spark-vllm-docker}"
# Fallback only. The recipe to relaunch is whichever model the Gateway has
# active (see resolve_active_recipe below); these values are used when neither
# the Gateway nor its persisted state names one, or it names a profile with no
# recipe. Empty (the default) relaunches the containers without a model: the
# default profile is TensorFold's, and the old DeepSeek-V4 fallback would now
# download its deleted 156 GB of weights.
RECIPE="${RECIPE:-}"
PORT="${PORT:-}"
GATEWAY_URL="${GATEWAY_URL:-http://localhost:8000}"
# The profile the Gateway last activated, written on every swap. Read when its
# HTTP API is down — at boot, and for the whole of a profile load, during which
# it serves no HTTP at all.
STATE_FILE="${STATE_FILE:-$HOME/Server/.gateway-state/gateway_state.json}"
CLUSTER_IMAGE="${CLUSTER_IMAGE:-vllm-node-b12x}"
WORKER="${WORKER:-192.168.200.13}"
CONTAINER="${CONTAINER:-vllm_node}"
HF_HOME_DIR="${HF_HOME_DIR:-$HOME/hf-cache}"

SSH_OPTS=(-o StrictHostKeyChecking=no -o ConnectTimeout=10 -o BatchMode=yes)

log() { echo "[ensure-vllm-cluster] $*"; }

# Gateway profile key -> launcher recipe. The Gateway knows which profile is
# active but not which recipe launched it, so the mapping lives here. A key
# missing from this table leaves RECIPE/PORT at their defaults.
declare -A PROFILE_RECIPES=(
    [qwen35]="qwen3.5-122b-fp8"
    [qwen38]="qwen3.8-flash-next-nvfp4-cluster"
)
# Same ports as gateway/config.py, for when the profile comes from STATE_FILE
# (the Gateway's API reports the port itself).
declare -A PROFILE_PORTS=(
    [qwen35]=8021
    [qwen38]=8022
)
# Profiles whose model runs outside vllm_node (glm53, dsv41, qwen4: TensorFold's
# own containers). The cluster is still relaunched — a later swap back to a
# vllm_node model needs it — but empty: a recipe's serve exec'd into it would
# fight the loaded model for memory.
BARE_PROFILES=" glm53 dsv41 qwen4 "
BARE=0

# Relaunching always used to bring back DeepSeek, whatever was actually
# loaded. When this fired during a model swap it exec'd DeepSeek into the
# container where the incoming model was still loading, and the two fought
# over the node's memory. Ask the Gateway what it has active instead.

# No profile to go by: the RECIPE/PORT override if one was given, else empty.
fallback() {
    if [ -n "$RECIPE" ]; then
        log "$1 — falling back to recipe '$RECIPE' on port $PORT."
    else
        BARE=1
        log "$1 — relaunching the containers without a model."
    fi
}

resolve_active_recipe() {
    local json key="" port="" source="Gateway"
    if json=$(curl -sf --max-time 5 "$GATEWAY_URL/v1/profiles/active" 2>/dev/null); then
        key=$(printf '%s' "$json" | python3 -c \
            'import json,sys; print(json.load(sys.stdin).get("key",""))' 2>/dev/null) || return 0
        port=$(printf '%s' "$json" | python3 -c \
            'import json,sys; m=json.load(sys.stdin).get("models") or [{}]; print(m[0].get("port",""))' \
            2>/dev/null) || return 0
    else
        # Falling straight back to DeepSeek here relaunched it under whatever
        # the Gateway was busy loading — every load blocks its API.
        source="persisted state"
        key=$(python3 -c \
            'import json,sys; print(json.load(open(sys.argv[1])).get("active_profile",""))' \
            "$STATE_FILE" 2>/dev/null) || key=""
        if [ -z "$key" ]; then
            fallback "Gateway unreachable and no persisted profile"
            return 0
        fi
        port="${PROFILE_PORTS[$key]:-}"
    fi
    if [[ "$BARE_PROFILES" == *" $key "* ]]; then
        BARE=1
        log "$source: profile '$key' runs outside $CONTAINER — relaunching the containers without a model."
    elif [ -n "$key" ] && [ -n "${PROFILE_RECIPES[$key]:-}" ]; then
        RECIPE="${PROFILE_RECIPES[$key]}"
        [ -n "$port" ] && PORT="$port"
        log "$source: profile '$key' active — relaunching recipe '$RECIPE' on port $PORT."
    else
        fallback "$source: profile '$key' has no recipe mapping"
    fi
}

head_running() {
    [ "$(docker inspect -f '{{.State.Running}}' "$CONTAINER" 2>/dev/null)" = "true" ]
}

# Echoes: running | missing | unreachable
worker_state() {
    local out
    if ! out=$(ssh "${SSH_OPTS[@]}" "$WORKER" \
            "docker inspect -f '{{.State.Running}}' $CONTAINER 2>/dev/null || true" \
            2>/dev/null); then
        echo unreachable
        return
    fi
    if [ "$(printf '%s' "$out" | tr -d '[:space:]')" = "true" ]; then
        echo running
    else
        echo missing
    fi
}

worker=$(worker_state)

# A network blip must never be read as "the worker is gone": tearing down a
# healthy cluster costs a full weight reload for nothing.
if [ "$worker" = "unreachable" ]; then
    log "worker $WORKER unreachable — leaving the cluster untouched."
    exit 0
fi

if head_running && [ "$worker" = "running" ]; then
    log "cluster already complete (head + worker). Nothing to do."
    exit 0
fi

log "cluster incomplete (head=$(head_running && echo running || echo missing), worker=$worker). Relaunching."

# Tear down BOTH ranks first. The launcher checks only whether *some*
# container is already running and then prints "Cluster containers are already
# running. Skipping launch." — leaving the node that actually lost its
# container without a rank, while still starting the survivor's. A partial
# cluster cannot serve a TP=2 model, so the clean state is all-or-nothing.
docker stop "$CONTAINER" >/dev/null 2>&1 || true
ssh "${SSH_OPTS[@]}" "$WORKER" "docker stop $CONTAINER" >/dev/null 2>&1 || true

resolve_active_recipe

cd "$LAUNCHER_DIR" || { log "launcher dir '$LAUNCHER_DIR' not found."; exit 1; }
if [ "$BARE" = 1 ]; then
    # Containers only (`sleep infinity`), nodes and NICs from the launcher's
    # .env. HF_HOME sets the cache mount the Gateway's later serves read.
    HF_HOME="$HF_HOME_DIR" ./launch-cluster.sh -t "$CLUSTER_IMAGE" -d start
else
    HF_HOME="$HF_HOME_DIR" ./run-recipe.sh "$RECIPE" --port "$PORT" -d
fi
rc=$?

if [ $rc -ne 0 ]; then
    log "launcher exited $rc."
    exit $rc
fi

# The launcher reports success even when it created nothing, so verify.
for _ in $(seq 1 30); do
    if head_running && [ "$(worker_state)" = "running" ]; then
        if [ "$BARE" = 1 ]; then
            log "cluster up on both nodes, empty (the Gateway starts a model in it on its next swap)."
        else
            log "cluster up on both nodes. The model loads in the background (~3-5 min)."
        fi
        exit 0
    fi
    sleep 2
done

log "ERROR: launcher finished but the containers are not both running."
exit 1
