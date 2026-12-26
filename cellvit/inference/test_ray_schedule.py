# -*- coding: utf-8 -*-
"""Regression tests for architecture-independent Ray actor scheduling."""

from __future__ import annotations

import unittest
from pathlib import Path

from cellvit.inference.ray_schedule import (
    ACTOR_CPU_RESERVATION,
    configured_ray_cpus,
    plan_ray_actors,
    ray_cpu_budget,
    requested_ray_actors,
)

LIVE_RAY_TIMEOUT_S = 20
UNSCHEDULABLE_TIMEOUT_S = 3


class RayScheduleTests(unittest.TestCase):
    def test_module_is_loaded_from_this_worktree(self):
        import cellvit.inference.ray_schedule as schedule

        loaded = Path(schedule.__file__).resolve()
        expected_root = Path(__file__).resolve().parents[2]
        self.assertTrue(str(loaded).startswith(str(expected_root)))
        self.assertNotIn("arm64-support", str(loaded))

    def test_upstream_requested_actor_counts(self):
        self.assertEqual(requested_ray_actors(2), 4)
        self.assertEqual(requested_ray_actors(4), 4)
        self.assertEqual(requested_ray_actors(8), 4)
        self.assertEqual(requested_ray_actors(16), 8)
        self.assertEqual(requested_ray_actors(32), 8)

    def test_ray_cpu_budget_matches_upstream_on_large_hosts(self):
        self.assertEqual(ray_cpu_budget(20), 18)
        self.assertEqual(ray_cpu_budget(34), 32)
        self.assertEqual(ray_cpu_budget(66), 64)

    def test_ray_cpu_budget_never_drops_below_one(self):
        self.assertEqual(ray_cpu_budget(1), 1)
        self.assertEqual(ray_cpu_budget(2), 1)
        self.assertEqual(ray_cpu_budget(3), 1)

    def test_exactly_eight_ray_cpus_keeps_one_original_actor(self):
        plan = plan_ray_actors(batch_size=4, ray_cpus=8)
        self.assertEqual(plan["requested_actors"], 4)
        self.assertEqual(plan["actor_cpus"], ACTOR_CPU_RESERVATION)
        self.assertEqual(plan["ray_actors"], 1)

    def test_sixteen_ray_cpus_caps_to_two_original_actors(self):
        plan = plan_ray_actors(batch_size=4, ray_cpus=16)
        self.assertEqual(plan["actor_cpus"], 8)
        self.assertEqual(plan["ray_actors"], 2)

    def test_eighteen_ray_cpus_caps_to_two_original_actors(self):
        plan4 = plan_ray_actors(batch_size=4, cpu_count=20)
        plan16 = plan_ray_actors(batch_size=16, ray_cpus=18)
        self.assertEqual(plan4["ray_cpus"], 18)
        self.assertEqual(plan4["ray_actors"], 2)
        self.assertEqual(plan4["actor_cpus"], 8)
        self.assertEqual(plan16["requested_actors"], 8)
        self.assertEqual(plan16["ray_actors"], 2)
        self.assertEqual(plan16["actor_cpus"], 8)

    def test_thirty_two_ray_cpus_keeps_four_actors_for_small_batches(self):
        plan4 = plan_ray_actors(batch_size=4, ray_cpus=32)
        plan8 = plan_ray_actors(batch_size=8, cpu_count=34)
        plan16 = plan_ray_actors(batch_size=16, ray_cpus=32)
        self.assertEqual(plan4["ray_actors"], 4)
        self.assertEqual(plan4["actor_cpus"], 8)
        self.assertEqual(plan8["ray_actors"], 4)
        self.assertEqual(plan16["requested_actors"], 8)
        self.assertEqual(plan16["ray_actors"], 4)

    def test_sixty_four_ray_cpus_retain_original_actor_counts(self):
        plan4 = plan_ray_actors(batch_size=4, ray_cpus=64)
        plan8 = plan_ray_actors(batch_size=8, cpu_count=66)
        plan16 = plan_ray_actors(batch_size=16, ray_cpus=64)
        self.assertEqual(plan4["ray_actors"], 4)
        self.assertEqual(plan8["ray_actors"], 4)
        self.assertEqual(plan16["ray_actors"], 8)
        self.assertEqual(plan16["actor_cpus"], 8)

    def test_sufficient_cpus_retain_original_actor_counts(self):
        plan4 = plan_ray_actors(batch_size=4, cpu_count=34)
        plan8 = plan_ray_actors(batch_size=8, cpu_count=34)
        plan16 = plan_ray_actors(batch_size=16, cpu_count=66)
        self.assertEqual(plan4["ray_actors"], 4)
        self.assertEqual(plan4["actor_cpus"], 8)
        self.assertEqual(plan8["ray_actors"], 4)
        self.assertEqual(plan16["ray_actors"], 8)
        self.assertEqual(plan16["actor_cpus"], 8)

    def test_fewer_than_eight_ray_cpus_still_schedules_one_actor(self):
        for ray_cpus in (1, 2, 4, 6, 7):
            plan = plan_ray_actors(batch_size=4, ray_cpus=ray_cpus)
            self.assertEqual(plan["ray_actors"], 1)
            self.assertEqual(plan["actor_cpus"], ray_cpus)
            self.assertLessEqual(
                plan["ray_actors"] * plan["actor_cpus"], plan["ray_cpus"]
            )

    def test_actor_reservations_never_exceed_ray_budget(self):
        for cpu_count in range(1, 80):
            for batch_size in (2, 4, 8, 16, 32):
                plan = plan_ray_actors(batch_size=batch_size, cpu_count=cpu_count)
                reserved = plan["ray_actors"] * plan["actor_cpus"]
                self.assertGreaterEqual(plan["ray_actors"], 1)
                self.assertLessEqual(reserved, plan["ray_cpus"])
                self.assertLessEqual(plan["ray_actors"], plan["requested_actors"])

    def test_original_eight_cpu_request_is_unschedulable_on_small_budgets(self):
        for ray_cpus in (6, 8, 16, 18):
            requested = requested_ray_actors(4)
            self.assertGreater(requested * ACTOR_CPU_RESERVATION, ray_cpus)


class RayLiveScheduleTests(unittest.TestCase):
    def setUp(self):
        try:
            import ray
        except ImportError:
            self.skipTest("Ray is not installed")
        self.ray = ray
        if ray.is_initialized():
            ray.shutdown()

    def tearDown(self):
        ray = getattr(self, "ray", None)
        if ray is not None and ray.is_initialized():
            ray.shutdown()

    def test_configured_resources_are_used_after_init(self):
        ray = self.ray
        ray.init(num_cpus=6, ignore_reinit_error=False, include_dashboard=False)
        self.assertEqual(configured_ray_cpus(), 6)
        plan = plan_ray_actors(batch_size=4, ray_cpus=configured_ray_cpus())
        self.assertEqual(plan["actor_cpus"], 6)
        self.assertEqual(plan["ray_actors"], 1)

    def test_one_actor_starts_when_ray_has_fewer_than_eight_cpus(self):
        ray = self.ray
        plan = plan_ray_actors(batch_size=4, cpu_count=8)
        self.assertEqual(plan["ray_cpus"], 6)
        self.assertEqual(plan["actor_cpus"], 6)
        self.assertEqual(plan["ray_actors"], 1)

        ray.init(
            num_cpus=plan["ray_cpus"],
            ignore_reinit_error=False,
            include_dashboard=False,
        )

        @ray.remote
        class Probe:
            def ping(self):
                return "ok"

        actor = Probe.options(num_cpus=plan["actor_cpus"]).remote()
        ready, _ = ray.wait([actor.ping.remote()], timeout=LIVE_RAY_TIMEOUT_S)
        self.assertEqual(len(ready), 1)
        self.assertEqual(ray.get(ready[0], timeout=LIVE_RAY_TIMEOUT_S), "ok")

    def test_unreduced_eight_cpu_actor_cannot_start_with_six_cpus(self):
        ray = self.ray
        ray.init(num_cpus=6, ignore_reinit_error=False, include_dashboard=False)

        @ray.remote(num_cpus=ACTOR_CPU_RESERVATION)
        class Probe:
            def ping(self):
                return "ok"

        actor = Probe.remote()
        ready, pending = ray.wait(
            [actor.ping.remote()], timeout=UNSCHEDULABLE_TIMEOUT_S
        )
        self.assertEqual(ready, [])
        self.assertEqual(len(pending), 1)


if __name__ == "__main__":
    unittest.main()
