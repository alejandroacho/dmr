"""
Replica selection for models served by several nodes under one name.

A profile may list the same model name more than once, one ModelDefinition per
node (Qwen4-35B on each Spark). The router resolves a request to one of them;
this module picks the replica that actually serves it.

A conversation sticks to the replica that served it before: TensorFold keeps a
prompt cache per server, and moving an agent to the other Spark means
prefilling its whole history again. It moves only when its replica is down or
clearly busier than another.
"""

from __future__ import annotations

import logging
from collections import OrderedDict
from typing import Callable

from gateway.config import ModelDefinition, VRAMProfile

logger = logging.getLogger("gateway.replicas")


class ReplicaBalancer:
    """Sticky, least-busy choice among the replicas of a model."""

    # How many more in-flight requests the sticky replica may carry than the
    # least busy one before a conversation moves (and loses its cache).
    REBALANCE_GAP = 2
    # Conversations remembered; the oldest are forgotten first.
    MAX_AFFINITIES = 4096

    def __init__(self) -> None:
        self._inflight: dict[str, int] = {}
        self._affinity: OrderedDict[str, str] = OrderedDict()

    @staticmethod
    def replicas(profile: VRAMProfile, model: ModelDefinition) -> list[ModelDefinition]:
        """Every model in *profile* serving *model*'s name (itself included)."""
        members = profile.primary_models + profile.secondary_models
        found = [m for m in members if m.name == model.name]
        return found or [model]

    def inflight(self, model: ModelDefinition) -> int:
        return self._inflight.get(model.container_name, 0)

    def pick(
        self,
        profile: VRAMProfile,
        model: ModelDefinition,
        is_ready: Callable[[str], bool],
        key: str = "",
    ) -> ModelDefinition:
        """The replica that should serve a request routed to *model*.

        Only READY replicas are candidates, unless none is: then the routed
        model comes back unchanged, and the caller's not-ready path (a swap or
        a forced restart) takes over.
        """
        replicas = self.replicas(profile, model)
        if len(replicas) == 1:
            return replicas[0]
        ready = [m for m in replicas if is_ready(m.container_name)]
        if not ready:
            return model
        least = min(ready, key=self.inflight)

        sticky_name = self._affinity.get(key) if key else None
        sticky = next((m for m in ready if m.container_name == sticky_name), None)
        if sticky is not None and self.inflight(sticky) - self.inflight(least) < self.REBALANCE_GAP:
            chosen = sticky
        else:
            chosen = least
            if sticky_name and sticky is None:
                logger.info(
                    "Replica '%s' is not ready; moving '%s' to '%s'.",
                    sticky_name, key, chosen.container_name,
                )

        if key:
            self._affinity[key] = chosen.container_name
            self._affinity.move_to_end(key)
            while len(self._affinity) > self.MAX_AFFINITIES:
                self._affinity.popitem(last=False)
        return chosen

    def acquire(self, model: ModelDefinition) -> Callable[[], None]:
        """Counts a request against *model*; call the returned function once done."""
        name = model.container_name
        self._inflight[name] = self._inflight.get(name, 0) + 1
        released = False

        def release() -> None:
            nonlocal released
            if released:
                return
            released = True
            self._inflight[name] = max(0, self._inflight.get(name, 0) - 1)

        return release
