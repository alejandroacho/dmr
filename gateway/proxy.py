"""
Async HTTP proxy for forwarding requests to the correct inference backend.
Supports streaming (SSE) and synchronous requests.
"""

from __future__ import annotations

import asyncio
import logging
import time
from typing import Any, AsyncIterator, Callable

import aiohttp

from gateway.config import (
    EXEC_ENGINES,
    ModelDefinition,
    RAY_HEAD_HOST,
    RETRY_LOG_INTERVAL_S,
)
from gateway.identity import current_model

logger = logging.getLogger("gateway.proxy")


class InferenceProxy:
    """
    Lightweight proxy that forwards requests to the correct inference
    container (vLLM, ComfyUI or Diffusers).
    """

    CONNECT_RETRIES = 300     # Max retries for connection failures
    CONNECT_RETRY_DELAY = 2   # Seconds between retries (300×2 = 600s window, matches SWAP_TIMEOUT_S)

    def __init__(
        self,
        hostname_resolver: Callable[[str, str], str] | None = None,
    ):
        self._session: aiohttp.ClientSession | None = None
        self._resolve = hostname_resolver or self._default_resolve
        # Served-model-name per model, discovered from the backend.
        self._served_names: dict[str, str] = {}

    @staticmethod
    def _rate(
        completion_tokens: int,
        elapsed_ms: float,
        usage: dict[str, Any],
        timing: dict[str, Any],
    ) -> tuple[float, str, str]:
        """Tokens/s for a completion log line: (rate, timing note, rate kind).

        Prefers the backend's own split: TensorFold reports `prefill_s` and
        `decode_s` (top-level `tensorfold`, or in the final stream chunk);
        vLLM may put a TTFT in usage. Without either the rate is end-to-end —
        queueing and prefill included — and is labelled so, or a 30k-token
        prompt reads as a 2 tok/s "decode".
        """
        decode_s = timing.get("decode_s") or 0
        if decode_s > 0:
            note = (
                f" | prefill={timing.get('prefill_s', 0):.1f}s"
                f" decode={decode_s:.1f}s cached={timing.get('cached', 0)}"
            )
            return completion_tokens / decode_s, note, "decode"
        ttft_ms = usage.get("time_to_first_token_ms", 0)
        if ttft_ms:
            decode_ms = elapsed_ms - ttft_ms
            rate = completion_tokens / (decode_ms / 1000) if decode_ms > 0 else 0
            return rate, f" | TTFT={ttft_ms:.0f}ms", "decode"
        rate = completion_tokens / (elapsed_ms / 1000) if elapsed_ms > 0 else 0
        return rate, "", "end-to-end"

    @staticmethod
    def _default_resolve(name: str, engine: str) -> str:
        """Fallback resolver: head-node IP for exec engines, container name otherwise."""
        return RAY_HEAD_HOST if engine in EXEC_ENGINES else name

    def _backend_host(self, model: ModelDefinition) -> str:
        """Returns the hostname used to reach a model's HTTP backend."""
        return model.host or self._resolve(model.container_name, model.engine)

    async def startup(self) -> None:
        connector = aiohttp.TCPConnector(limit=100, limit_per_host=30)
        timeout = aiohttp.ClientTimeout(total=1800, connect=10)
        self._session = aiohttp.ClientSession(
            connector=connector,
            timeout=timeout,
        )

    async def shutdown(self) -> None:
        if self._session:
            await self._session.close()

    # ──────────── Text (vLLM — OpenAI compatible) ────

    async def chat_completion(
        self,
        model: ModelDefinition,
        payload: dict[str, Any],
        stream: bool = False,
    ) -> dict[str, Any] | AsyncIterator[bytes]:
        """
        Forwards a chat completion request to the vLLM container.
        Retries on transient connection errors (model still loading).
        """
        url = f"http://{self._backend_host(model)}:{model.port}/v1/chat/completions"
        payload["model"] = await self._served_model_name(model)

        if stream:
            return self._stream_response(url, payload)

        last_exc: Exception | None = None
        last_log: float = 0.0
        for attempt in range(1, self.CONNECT_RETRIES + 1):
            start = time.time()
            try:
                async with self._session.post(url, json=payload) as resp:
                    if resp.status != 200:
                        error_body = await resp.text()
                        logger.error(
                            "vLLM error (status=%d): %s", resp.status, error_body[:500]
                        )
                        return {
                            "error": {
                                "message": error_body,
                                "code": resp.status,
                            }
                        }
                    result = await resp.json()
                    elapsed = (time.time() - start) * 1000
                    usage = result.get("usage") or {}
                    completion_tokens = usage.get("completion_tokens", 0)
                    tps, note, kind = self._rate(
                        completion_tokens, elapsed, usage, result.get("tensorfold") or {}
                    )
                    logger.info(
                        "Chat completion %.1fms%s — model=%s | "
                        "prompt=%d | completion=%d | total=%d tokens | %.1f tok/s (%s)",
                        elapsed, note, model.name,
                        usage.get("prompt_tokens", 0),
                        completion_tokens,
                        usage.get("total_tokens", 0),
                        tps, kind,
                    )
                    return result
            except (aiohttp.ClientError, asyncio.TimeoutError, OSError) as exc:
                last_exc = exc
                now = time.time()
                if attempt < self.CONNECT_RETRIES:
                    if now - last_log >= RETRY_LOG_INTERVAL_S:
                        logger.warning(
                            "Connection to %s not ready yet (attempt %d/%d): %s. "
                            "Retrying every %ds...",
                            model.container_name, attempt, self.CONNECT_RETRIES,
                            exc, self.CONNECT_RETRY_DELAY,
                        )
                        last_log = now
                    await asyncio.sleep(self.CONNECT_RETRY_DELAY)

        logger.error(
            "Connection to %s failed after %d attempts: %s",
            model.container_name, self.CONNECT_RETRIES, last_exc,
        )
        return {
            "error": {
                "message": f"Backend '{model.container_name}' unreachable after {self.CONNECT_RETRIES} retries: {last_exc}",
                "code": 502,
            }
        }

    async def _stream_response(
        self,
        url: str,
        payload: dict[str, Any],
    ) -> AsyncIterator[bytes]:
        """Generates SSE chunks from the vLLM backend with retries.

        Requests vLLM to include a final usage chunk (stream_options.include_usage)
        so we can log tokens/sec after the stream completes.
        """
        import json as _json

        payload["stream"] = True
        # Ask vLLM for a final usage chunk — zero overhead, same stream format
        payload.setdefault("stream_options", {"include_usage": True})
        last_exc: Exception | None = None
        last_log: float = 0.0
        # Retrying is only safe until the first chunk reaches the client:
        # re-POSTing after that would replay the completion from the start and
        # the client would see the answer twice, concatenated.
        sent_any = False

        for attempt in range(1, self.CONNECT_RETRIES + 1):
            try:
                stream_start = time.time()
                last_usage: dict = {}
                last_timing: dict = {}

                async with self._session.post(url, json=payload) as resp:
                    if resp.status != 200:
                        error_body = await resp.text()
                        error_event = _json.dumps({"error": {"message": error_body, "code": resp.status}})
                        yield f"data: {error_event}\n\n".encode()
                        return

                    async for chunk in resp.content.iter_any():
                        # Scan for the usage chunk without modifying the stream
                        if b'"usage"' in chunk:
                            try:
                                for line in chunk.split(b"\n"):
                                    line = line.strip()
                                    if line.startswith(b"data: ") and b'"usage"' in line:
                                        data = _json.loads(line[6:])
                                        if data.get("usage"):
                                            last_usage = data["usage"]
                                        if data.get("tensorfold"):
                                            last_timing = data["tensorfold"]
                            except Exception:
                                pass
                        sent_any = True
                        yield chunk

                    elapsed = (time.time() - stream_start) * 1000
                    if last_usage:
                        completion_tokens = last_usage.get("completion_tokens", 0)
                        tps, note, kind = self._rate(
                            completion_tokens, elapsed, last_usage, last_timing
                        )
                        logger.info(
                            "Stream completion %.1fms%s — model=%s | "
                            "prompt=%d | completion=%d | total=%d tokens | %.1f tok/s (%s)",
                            elapsed, note, current_model() or "-",
                            last_usage.get("prompt_tokens", 0),
                            completion_tokens,
                            last_usage.get("total_tokens", 0),
                            tps, kind,
                        )
                    else:
                        logger.info(
                            "Stream completion %.1fms — model=%s (no usage data)",
                            elapsed, current_model() or "-",
                        )
                    return  # Success — exit retry loop

            except (aiohttp.ClientError, asyncio.TimeoutError, OSError) as exc:
                last_exc = exc
                if sent_any:
                    # Mid-stream failure. The client already holds part of the
                    # answer, so surface the break instead of replaying it.
                    logger.error("Stream to %s broke after partial output: %s", url, exc)
                    error_event = _json.dumps(
                        {"error": {"message": f"Stream interrupted: {exc}", "code": 502}}
                    )
                    yield f"data: {error_event}\n\n".encode()
                    return
                now = time.time()
                if attempt < self.CONNECT_RETRIES:
                    if now - last_log >= RETRY_LOG_INTERVAL_S:
                        logger.warning(
                            "Streaming connection to %s not ready yet (attempt %d/%d): %s. "
                            "Retrying every %ds...",
                            url, attempt, self.CONNECT_RETRIES,
                            exc, self.CONNECT_RETRY_DELAY,
                        )
                        last_log = now
                    await asyncio.sleep(self.CONNECT_RETRY_DELAY)

        logger.error("Streaming connection error after %d retries: %s", self.CONNECT_RETRIES, last_exc)
        error_event = _json.dumps({"error": {"message": str(last_exc), "code": 502}})
        yield f"data: {error_event}\n\n".encode()

    # ──────────── Served model name resolution ───────

    async def _served_model_name(self, model: ModelDefinition) -> str:
        """The id this backend actually answers to, cached per model.

        The Gateway starts `vllm serve` with `--served-model-name <name>`, but
        it also adopts processes started by the cluster launcher, whose recipes
        do not pass that flag — vLLM then registers the bare HuggingFace id and
        every request for `<name>` comes back 404. Asking the backend removes
        the guesswork in both directions.
        """
        cached = self._served_names.get(model.name)
        if cached:
            return cached

        url = f"http://{self._backend_host(model)}:{model.port}/v1/models"
        try:
            async with self._session.get(
                url, timeout=aiohttp.ClientTimeout(total=5)
            ) as resp:
                if resp.status == 200:
                    ids = [m["id"] for m in (await resp.json()).get("data", [])]
                    # Prefer the configured name when the backend offers it,
                    # so a correctly-started process keeps its stable alias.
                    served = model.name if model.name in ids else (ids[0] if ids else None)
                    if served:
                        if served != model.name:
                            logger.info(
                                "Backend for '%s' serves as '%s' — using that.",
                                model.name, served,
                            )
                        self._served_names[model.name] = served
                        return served
        except (aiohttp.ClientError, asyncio.TimeoutError, OSError, ValueError, KeyError) as exc:
            logger.debug("Could not read served model name for '%s': %s", model.name, exc)

        # Backend not up yet: fall back to the configured name without caching,
        # so the next call re-resolves once it is.
        return model.name

    def forget_served_names(self, model_name: str | None = None) -> None:
        """Drop cached ids so they are re-resolved.

        Call after a swap: the restarted process may register a different id
        than the one it answered to before.
        """
        if model_name is None:
            self._served_names.clear()
        else:
            self._served_names.pop(model_name, None)

    # ──────────── Generic Healthcheck ────────────────

    async def healthcheck(self, model: ModelDefinition) -> bool:
        """Verifies that the inference backend is responding."""
        url = f"http://{self._backend_host(model)}:{model.port}/health"

        try:
            async with self._session.get(url) as resp:
                return resp.status == 200
        except Exception:
            return False
