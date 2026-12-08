#!/usr/bin/env python3
"""ROS autonomous navigation node running A* path planning and LiDAR obstacle avoidance."""

from dataclasses import asdict
import math
import threading
import time
from typing import List, Optional, Tuple

from medical_assistant_robot.core.config_loader import (
    HospitalMapData,
    RobotParams,
    load_hospital_map,
    load_robot_params,
)
from medical_assistant_robot.core.navigation import (
    AStarPlanner,
    DifferentialDriveKinematics,
    ObstacleAvoidanceController,
    OccupancyGrid,
    Pose2D,
    normalize_angle,
    simulate_lidar_scan,
)
from medical_assistant_robot.ros_compat import InProcessBus, JsonTopicMsg, RosNodeRuntime, TwistMsg


class NavigationNode:
    """Plans global A* routes between hospital waypoints and streams obstacle-safe `/cmd_vel`."""

    def __init__(
        self,
        runtime: Optional[RosNodeRuntime] = None,
        map_data: Optional[HospitalMapData] = None,
        params: Optional[RobotParams] = None,
        use_internal_sim: bool = True,
    ) -> None:
        self.map_data = map_data or load_hospital_map()
        self.params = params or load_robot_params()
        self.runtime = runtime or RosNodeRuntime("navigation_node")
        self.use_internal_sim = use_internal_sim

        self.occ_grid = OccupancyGrid(
            self.map_data.grid,
            resolution_m=self.map_data.resolution_m,
            origin=self.map_data.origin,
        )
        self.planner = AStarPlanner(
            self.occ_grid, inflation_radius_m=self.params.inflation_radius_m
        )
        self.controller = ObstacleAvoidanceController(
            max_linear_vel=self.params.max_linear_vel_mps,
            max_angular_vel=self.params.max_angular_vel_rps,
            stop_dist_m=self.params.obstacle_stop_dist_m,
            slow_dist_m=self.params.obstacle_slow_dist_m,
            goal_tolerance_m=self.params.goal_tolerance_m,
        )

        home_wp = self.map_data.waypoints[self.params.home_waypoint]
        self.pose = Pose2D(x=home_wp.x, y=home_wp.y, yaw=home_wp.yaw)
        self.goal_waypoint: Optional[str] = None
        self.path: List[Tuple[float, float]] = []
        self.path_idx = 0
        self.latest_scan: List[float] = []
        self.emergency_stop = False
        self._lock = threading.RLock()

        self.cmd_vel_pub = self.runtime.publisher("/cmd_vel", msg_kind="twist")
        self.odom_pub = self.runtime.publisher("/odom", msg_kind="json")
        self.scan_pub = self.runtime.publisher("/scan", msg_kind="json")
        self.path_pub = self.runtime.publisher("/nav/path", msg_kind="json")
        self.arrived_pub = self.runtime.publisher("/nav/arrived", msg_kind="json")

        self.runtime.subscriber("/nav/goal", "json", self.on_goal)
        self.runtime.subscriber("/nav/emergency_stop", "json", self.on_emergency_stop)
        self.runtime.subscriber("/nav/dynamic_obstacle", "json", self.on_dynamic_obstacle)

    def on_goal(self, msg: JsonTopicMsg) -> None:
        wp_name = str(msg.data.get("waypoint", ""))
        if wp_name not in self.map_data.waypoints:
            self.runtime.logwarn(f"Ignored unknown navigation waypoint '{wp_name}'")
            return
        wp = self.map_data.waypoints[wp_name]
        with self._lock:
            self.emergency_stop = False
            self.goal_waypoint = wp_name
            self.path = self.planner.plan((self.pose.x, self.pose.y), (wp.x, wp.y))
            self.path_idx = 0
            self.path_pub.publish({"waypoint": wp_name, "points": [list(p) for p in self.path]})
            self.runtime.loginfo(f"Planned A* route to {wp_name} with {len(self.path)} waypoints")

    def on_emergency_stop(self, msg: JsonTopicMsg) -> None:
        active = bool(msg.data.get("active", True))
        with self._lock:
            self.emergency_stop = active
            if active:
                self.cmd_vel_pub.publish(TwistMsg(0.0, 0.0))

    def on_dynamic_obstacle(self, msg: JsonTopicMsg) -> None:
        action = msg.data.get("action", "add")
        with self._lock:
            if action == "clear":
                self.occ_grid.clear_dynamic_obstacles()
            else:
                self.occ_grid.set_dynamic_obstacle_world(
                    float(msg.data["x"]),
                    float(msg.data["y"]),
                    float(msg.data.get("radius_m", 0.25)),
                )
            if self.goal_waypoint:
                wp = self.map_data.waypoints[self.goal_waypoint]
                self.path = self.planner.plan((self.pose.x, self.pose.y), (wp.x, wp.y))
                self.path_idx = 0
                self.path_pub.publish(
                    {"waypoint": self.goal_waypoint, "points": [list(p) for p in self.path]}
                )

    def step(self, dt: float) -> None:
        """Advance one control cycle: LiDAR scan -> velocity control -> odometry update."""
        arrived_waypoint: Optional[str] = None
        with self._lock:
            if self.use_internal_sim:
                self.latest_scan = simulate_lidar_scan(
                    self.occ_grid,
                    self.pose,
                    num_beams=self.params.lidar_num_beams,
                    max_range_m=self.params.lidar_max_range_m,
                )
                self.scan_pub.publish(
                    {
                        "angle_min": -math.pi,
                        "angle_increment": 2.0 * math.pi / max(1, len(self.latest_scan)),
                        "ranges": self.latest_scan,
                    }
                )

            if self.emergency_stop or not self.goal_waypoint or not self.path:
                self.cmd_vel_pub.publish(TwistMsg(0.0, 0.0))
                self.odom_pub.publish(asdict(self.pose))
                return

            target_xy = self.path[self.path_idx]
            linear_v, angular_v, reached = self.controller.compute_velocity(
                self.pose, target_xy, scan_ranges=self.latest_scan
            )
            if reached:
                if self.path_idx < len(self.path) - 1:
                    self.path_idx += 1
                    target_xy = self.path[self.path_idx]
                    linear_v, angular_v, _ = self.controller.compute_velocity(
                        self.pose, target_xy, scan_ranges=self.latest_scan
                    )
                else:
                    wp = self.map_data.waypoints[self.goal_waypoint]
                    yaw_err = normalize_angle(wp.yaw - self.pose.yaw)
                    if abs(yaw_err) <= self.params.yaw_tolerance_rad:
                        arrived_waypoint = self.goal_waypoint
                        self.goal_waypoint = None
                        self.path = []
                        self.cmd_vel_pub.publish(TwistMsg(0.0, 0.0))
                        self.odom_pub.publish(asdict(self.pose))
                    else:
                        linear_v = 0.0
                        angular_v = max(
                            -self.params.max_angular_vel_rps,
                            min(self.params.max_angular_vel_rps, 2.0 * yaw_err),
                        )

            if arrived_waypoint is None:
                self.cmd_vel_pub.publish(TwistMsg(linear_v, angular_v))
                if self.use_internal_sim:
                    self.pose = DifferentialDriveKinematics.step_odometry(
                        self.pose, linear_v, angular_v, dt
                    )
                self.odom_pub.publish(asdict(self.pose))

        if arrived_waypoint is not None:
            self.arrived_pub.publish({"waypoint": arrived_waypoint, "timestamp": time.time()})

    def run_loop(self) -> None:
        dt = 1.0 / max(1.0, self.params.control_rate_hz)
        while not self.runtime.is_shutdown():
            self.step(dt)
            self.runtime.sleep(dt)


def main(bus: Optional[InProcessBus] = None) -> None:
    node = NavigationNode(runtime=RosNodeRuntime("navigation_node", bus=bus))
    node.runtime.loginfo("Autonomous navigation node online")
    node.run_loop()


if __name__ == "__main__":
    main()
