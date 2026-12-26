# -*- coding: utf-8 -*-
"""Regression tests for architecture-independent Ray actor scheduling."""

import unittest

from cellvit.inference.ray_schedule import (
    plan_ray_actors,
    ray_cpu_budget,
    requested_ray_actors,
)


class RayScheduleTests(unittest.TestCase):
    def test_upstream_requested_actor_counts(self):
        self.assertEqual(requested_ray_actors(4), 4)
        self.assertEqual(requested_ray_actors(8), 4)
        self.assertEqual(requested_ray_actors(16), 8)

    def test_ray_cpu_budget_matches_upstream_on_large_hosts(self):
        self.assertEqual(ray_cpu_budget(20), 18)
        self.assertEqual(ray_cpu_budget(34), 32)
        self.assertEqual(ray_cpu_budget(66), 64)

    def test_ray_cpu_budget_never_drops_below_one(self):
        self.assertEqual(ray_cpu_budget(1), 1)
        self.assertEqual(ray_cpu_budget(2), 1)
        self.assertEqual(ray_cpu_budget(3), 1)

    def test_gb10_like_host_caps_actors_without_changing_reservation(self):
        plan = plan_ray_actors(batch_size=4, cpu_count=20)
        self.assertEqual(plan["ray_cpus"], 18)
        self.assertEqual(plan["requested_actors"], 4)
        self.assertEqual(plan["actor_cpus"], 8)
        self.assertEqual(plan["ray_actors"], 2)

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
        for cpu_count in (1, 2, 4, 8, 9):
            plan = plan_ray_actors(batch_size=4, cpu_count=cpu_count)
            self.assertGreaterEqual(plan["ray_actors"], 1)
            self.assertLessEqual(plan["actor_cpus"], plan["ray_cpus"])
            self.assertLessEqual(
                plan["ray_actors"] * plan["actor_cpus"], plan["ray_cpus"]
            )
            self.assertEqual(plan["ray_actors"], 1)

    def test_actor_reservations_never_exceed_ray_budget(self):
        for cpu_count in range(1, 80):
            for batch_size in (4, 8, 16):
                plan = plan_ray_actors(batch_size=batch_size, cpu_count=cpu_count)
                reserved = plan["ray_actors"] * plan["actor_cpus"]
                self.assertGreaterEqual(plan["ray_actors"], 1)
                self.assertLessEqual(reserved, plan["ray_cpus"])
                self.assertLessEqual(plan["ray_actors"], plan["requested_actors"])


class RayLiveScheduleTests(unittest.TestCase):
    def test_one_actor_starts_when_ray_has_fewer_than_eight_cpus(self):
        import ray

        plan = plan_ray_actors(batch_size=4, cpu_count=8)
        self.assertEqual(plan["ray_cpus"], 6)
        self.assertEqual(plan["actor_cpus"], 6)
        self.assertEqual(plan["ray_actors"], 1)

        ray.init(num_cpus=plan["ray_cpus"], ignore_reinit_error=True, include_dashboard=False)
        try:
            @ray.remote
            class Probe:
                def ping(self):
                    return "ok"

            actor = Probe.options(num_cpus=plan["actor_cpus"]).remote()
            ready, _ = ray.wait([actor.ping.remote()], timeout=20)
            self.assertEqual(len(ready), 1)
            self.assertEqual(ray.get(ready[0]), "ok")
        finally:
            ray.shutdown()

    def test_unreduced_eight_cpu_actor_cannot_start_with_six_cpus(self):
        import ray

        ray.init(num_cpus=6, ignore_reinit_error=True, include_dashboard=False)
        try:
            @ray.remote(num_cpus=8)
            class Probe:
                def ping(self):
                    return "ok"

            actor = Probe.remote()
            ready, pending = ray.wait([actor.ping.remote()], timeout=3)
            self.assertEqual(ready, [])
            self.assertEqual(len(pending), 1)
        finally:
            ray.shutdown()


if __name__ == "__main__":
    unittest.main()
