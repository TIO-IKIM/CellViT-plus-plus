# -*- coding: utf-8 -*-
"""Architecture-independent Ray actor scheduling for CellViT inference.

Upstream inference always requests at least four BatchPoolingActor workers.
Each actor reserves 8 CPUs. Ray is initialised with ``cpu_count - 2`` CPUs, so
hosts with fewer than 34 visible cores cannot start every requested actor and
``ray.get()`` waits forever. Hosts with fewer than 8 Ray CPUs cannot start even
one actor unless the per-actor CPU reservation is reduced.
"""

from __future__ import annotations

import os
from typing import Optional

import numpy as np

ACTOR_CPU_RESERVATION = 8
ACTOR_GPU_RESERVATION = 0.1


def host_cpu_count() -> int:
    """Return the host CPU count used by the original inference code."""
    return os.cpu_count() or 1


def ray_cpu_budget(cpu_count: Optional[int] = None) -> int:
    """Return the CPU budget passed to ``ray.init``.

    This matches upstream ``os.cpu_count() - 2``, with a floor of 1 so Ray can
    still start on very small hosts.
    """
    if cpu_count is None:
        cpu_count = host_cpu_count()
    return max(1, int(cpu_count) - 2)


def requested_ray_actors(batch_size: int) -> int:
    """Return the upstream actor count for a given inference batch size."""
    return int(np.clip(1 / 2 * batch_size, 4, 8))


def plan_ray_actors(
    batch_size: int, cpu_count: Optional[int] = None
) -> dict[str, int]:
    """Plan Ray actors so every requested worker can actually be scheduled.

    Returns:
        dict with keys:
            ray_cpus: CPUs given to ``ray.init``
            requested_actors: original upstream actor count
            actor_cpus: per-actor CPU reservation
            ray_actors: actor count after resource capping
    """
    ray_cpus = ray_cpu_budget(cpu_count)
    requested = requested_ray_actors(batch_size)
    actor_cpus = min(ACTOR_CPU_RESERVATION, ray_cpus)
    max_actors = max(1, ray_cpus // actor_cpus)
    ray_actors = min(requested, max_actors)
    return {
        "ray_cpus": ray_cpus,
        "requested_actors": requested,
        "actor_cpus": actor_cpus,
        "ray_actors": ray_actors,
    }
