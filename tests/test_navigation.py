"""Unit tests for A* hospital navigation, LiDAR obstacle avoidance, and L298N kinematics."""

import math
from pathlib import Path
import sys
import unittest

PKG_SRC = Path(__file__).resolve().parents[1] / "ros_ws" / "src" / "medical_assistant_robot" / "src"
if str(PKG_SRC) not in sys.path:
    sys.path.insert(0, str(PKG_SRC))

from medical_assistant_robot.core.config_loader import load_hospital_map
from medical_assistant_robot.core.navigation import (
    AStarPlanner,
    DifferentialDriveKinematics,
    ObstacleAvoidanceController,
    OccupancyGrid,
    Pose2D,
    simulate_lidar_scan,
)


class TestNavigation(unittest.TestCase):
    def setUp(self) -> None:
        self.map_data = load_hospital_map()
        self.occ_grid = OccupancyGrid(
            self.map_data.grid,
            resolution_m=self.map_data.resolution_m,
            origin=self.map_data.origin,
        )
        self.planner = AStarPlanner(self.occ_grid, inflation_radius_m=0.25)

    def test_all_hospital_waypoints_reachable_from_nurse_station(self) -> None:
        home = self.map_data.waypoints["nurse_station"]
        for name, wp in self.map_data.waypoints.items():
            path = self.planner.plan((home.x, home.y), (wp.x, wp.y))
            self.assertTrue(len(path) >= 1, f"Expected valid A* path to {name}")
            self.assertAlmostEqual(path[-1][0], wp.x, places=3)
            self.assertAlmostEqual(path[-1][1], wp.y, places=3)

    def test_dynamic_obstacle_triggers_reroute(self) -> None:
        start = (self.map_data.waypoints["nurse_station"].x, self.map_data.waypoints["nurse_station"].y)
        goal = (self.map_data.waypoints["ward_a"].x, self.map_data.waypoints["ward_a"].y)
        base_path = self.planner.plan(start, goal)
        self.assertTrue(len(base_path) >= 2)

        # Place obstacle in central corridor and verify planner finds an alternate route.
        self.occ_grid.set_dynamic_obstacle_world(3.5, 4.25, radius_m=0.4)
        rerouted = self.planner.plan(start, goal)
        self.assertTrue(len(rerouted) >= 2)
        for wx, wy in rerouted:
            r, c = self.occ_grid.world_to_grid(wx, wy)
            self.assertTrue(self.occ_grid.is_free(r, c))

    def test_lidar_obstacle_avoidance_emergency_stop_and_slowdown(self) -> None:
        ctrl = ObstacleAvoidanceController(stop_dist_m=0.40, slow_dist_m=0.85)
        pose = Pose2D(x=2.0, y=4.0, yaw=0.0)
        num_beams = 72
        # Front beam index in [-pi, pi) is index 36 (angle ~ 0 rad).
        blocked_scan = [4.0] * num_beams
        blocked_scan[36] = 0.25
        v_stop, omega_avoid, reached = ctrl.compute_velocity(pose, (6.0, 4.0), scan_ranges=blocked_scan)
        self.assertFalse(reached)
        self.assertEqual(v_stop, 0.0)
        self.assertNotEqual(omega_avoid, 0.0)

        clear_scan = [4.0] * num_beams
        v_clear, _, _ = ctrl.compute_velocity(pose, (6.0, 4.0), scan_ranges=clear_scan)
        self.assertGreater(v_clear, 0.3)

    def test_kinematics_pwm_and_odometry(self) -> None:
        kin = DifferentialDriveKinematics(wheelbase_m=0.34, wheel_radius_m=0.065)
        l_spd, r_spd = kin.twist_to_wheel_speeds(0.4, 0.0)
        self.assertAlmostEqual(l_spd, r_spd, places=6)
        l_pwm, r_pwm = kin.wheel_speeds_to_pwm(l_spd, r_spd)
        self.assertEqual(l_pwm, r_pwm)
        self.assertGreater(l_pwm, 0)
        self.assertLessEqual(l_pwm, 255)

        next_pose = kin.step_odometry(Pose2D(1.0, 1.0, 0.0), 0.5, 0.0, 1.0)
        self.assertAlmostEqual(next_pose.x, 1.5, places=4)
        self.assertAlmostEqual(next_pose.y, 1.0, places=4)

        scan = simulate_lidar_scan(self.occ_grid, Pose2D(5.5, 4.0, 0.0), num_beams=36)
        self.assertEqual(len(scan), 36)
        self.assertTrue(all(0.0 < r <= 6.0 for r in scan))


if __name__ == "__main__":
    unittest.main()
