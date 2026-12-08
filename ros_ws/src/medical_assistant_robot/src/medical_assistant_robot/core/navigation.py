"""Occupancy-grid A* path planning, LiDAR obstacle avoidance, and differential-drive kinematics."""

from dataclasses import dataclass
import heapq
import math
from typing import Dict, List, Optional, Tuple

import numpy as np


@dataclass
class Pose2D:
    """2D robot pose in hospital map frame (meters, radians)."""

    x: float
    y: float
    yaw: float = 0.0


def normalize_angle(angle_rad: float) -> float:
    """Wrap angle to [-pi, pi]."""
    return (angle_rad + math.pi) % (2.0 * math.pi) - math.pi


class OccupancyGrid:
    """2D occupancy grid supporting inflation, coordinate transforms, and line-of-sight checks."""

    def __init__(
        self,
        grid: np.ndarray,
        resolution_m: float,
        origin: Tuple[float, float, float] = (0.0, 0.0, 0.0),
    ) -> None:
        self.grid = np.asarray(grid, dtype=np.uint8)
        self.height, self.width = self.grid.shape
        self.resolution_m = float(resolution_m)
        self.origin_x, self.origin_y, _ = origin
        self.dynamic_obstacles: List[Tuple[int, int]] = []

    def world_to_grid(self, x: float, y: float) -> Tuple[int, int]:
        """Convert world (x, y) meters into (row, col) grid indices."""
        col = int(math.floor((x - self.origin_x) / self.resolution_m))
        row = int(math.floor((y - self.origin_y) / self.resolution_m))
        return row, col

    def grid_to_world(self, row: int, col: int) -> Tuple[float, float]:
        """Convert (row, col) cell indices to cell-center world (x, y) meters."""
        x = self.origin_x + (col + 0.5) * self.resolution_m
        y = self.origin_y + (row + 0.5) * self.resolution_m
        return x, y

    def in_bounds(self, row: int, col: int) -> bool:
        return 0 <= row < self.height and 0 <= col < self.width

    def is_free(self, row: int, col: int, grid_override: Optional[np.ndarray] = None) -> bool:
        target = grid_override if grid_override is not None else self.grid
        if not self.in_bounds(row, col):
            return False
        if target[row, col] != 0:
            return False
        return (row, col) not in self.dynamic_obstacles

    def set_dynamic_obstacle_world(self, x: float, y: float, radius_m: float = 0.25) -> None:
        """Add a temporary obstacle (e.g., parked stretcher or staff member) in world coords."""
        center_r, center_c = self.world_to_grid(x, y)
        cell_radius = max(0, int(round(radius_m / self.resolution_m)))
        for dr in range(-cell_radius, cell_radius + 1):
            for dc in range(-cell_radius, cell_radius + 1):
                if dr * dr + dc * dc <= cell_radius * cell_radius:
                    rr, cc = center_r + dr, center_c + dc
                    if self.in_bounds(rr, cc) and (rr, cc) not in self.dynamic_obstacles:
                        self.dynamic_obstacles.append((rr, cc))

    def clear_dynamic_obstacles(self) -> None:
        self.dynamic_obstacles.clear()

    def inflate(self, radius_m: float) -> np.ndarray:
        """Return a binary occupancy mask inflated by circular `radius_m`."""
        inflated = self.grid.copy()
        for rr, cc in self.dynamic_obstacles:
            if self.in_bounds(rr, cc):
                inflated[rr, cc] = 1

        cell_radius = max(0, int(round(radius_m / self.resolution_m)))
        if cell_radius == 0:
            return inflated

        offsets = [
            (dr, dc)
            for dr in range(-cell_radius, cell_radius + 1)
            for dc in range(-cell_radius, cell_radius + 1)
            if dr * dr + dc * dc <= cell_radius * cell_radius
        ]
        occupied_rows, occupied_cols = np.where(inflated > 0)
        for r, c in zip(occupied_rows, occupied_cols):
            for dr, dc in offsets:
                nr, nc = int(r) + dr, int(c) + dc
                if self.in_bounds(nr, nc):
                    inflated[nr, nc] = 1
        return inflated


class AStarPlanner:
    """8-connected A* global path planner with line-of-sight path pruning."""

    _MOTIONS = (
        (-1, 0, 1.0),
        (1, 0, 1.0),
        (0, -1, 1.0),
        (0, 1, 1.0),
        (-1, -1, math.sqrt(2.0)),
        (-1, 1, math.sqrt(2.0)),
        (1, -1, math.sqrt(2.0)),
        (1, 1, math.sqrt(2.0)),
    )

    def __init__(self, occ_grid: OccupancyGrid, inflation_radius_m: float = 0.25) -> None:
        self.occ_grid = occ_grid
        self.inflation_radius_m = inflation_radius_m

    @staticmethod
    def _heuristic(a: Tuple[int, int], b: Tuple[int, int]) -> float:
        return math.hypot(b[0] - a[0], b[1] - a[1])

    def _nearest_free_cell(
        self, start: Tuple[int, int], planning_grid: np.ndarray
    ) -> Optional[Tuple[int, int]]:
        """Snap slightly-off-cell coordinates to closest traversable cell within 3 cells."""
        sr, sc = start
        if self.occ_grid.is_free(sr, sc, planning_grid):
            return start
        for radius in range(1, 4):
            for dr in range(-radius, radius + 1):
                for dc in range(-radius, radius + 1):
                    nr, nc = sr + dr, sc + dc
                    if self.occ_grid.is_free(nr, nc, planning_grid):
                        return (nr, nc)
        return None

    def _line_of_sight(
        self, a: Tuple[int, int], b: Tuple[int, int], planning_grid: np.ndarray
    ) -> bool:
        """Verify unobstructed supercover grid ray between cells `a` and `b`."""
        r0, c0 = a
        r1, c1 = b
        steps = max(abs(r1 - r0), abs(c1 - c0)) * 2
        if steps == 0:
            return self.occ_grid.is_free(r0, c0, planning_grid)
        for i in range(steps + 1):
            t = i / steps
            r = int(round(r0 + (r1 - r0) * t))
            c = int(round(c0 + (c1 - c0) * t))
            if not self.occ_grid.is_free(r, c, planning_grid):
                return False
        return True

    def _smooth_cells(
        self, cells: List[Tuple[int, int]], planning_grid: np.ndarray
    ) -> List[Tuple[int, int]]:
        if len(cells) <= 2:
            return cells
        smoothed = [cells[0]]
        anchor_idx = 0
        while anchor_idx < len(cells) - 1:
            far_idx = len(cells) - 1
            while far_idx > anchor_idx + 1:
                if self._line_of_sight(cells[anchor_idx], cells[far_idx], planning_grid):
                    break
                far_idx -= 1
            smoothed.append(cells[far_idx])
            anchor_idx = far_idx
        return smoothed

    def plan(self, start_xy: Tuple[float, float], goal_xy: Tuple[float, float]) -> List[Tuple[float, float]]:
        """Compute a smooth collision-free world-coordinate path from `start_xy` to `goal_xy`."""
        planning_grid = self.occ_grid.inflate(self.inflation_radius_m)
        raw_start = self.occ_grid.world_to_grid(*start_xy)
        raw_goal = self.occ_grid.world_to_grid(*goal_xy)

        start = self._nearest_free_cell(raw_start, planning_grid)
        goal = self._nearest_free_cell(raw_goal, planning_grid)
        if start is None or goal is None:
            return []
        if start == goal:
            return [goal_xy]

        open_heap: List[Tuple[float, Tuple[int, int]]] = [(0.0, start)]
        came_from: Dict[Tuple[int, int], Tuple[int, int]] = {}
        g_score: Dict[Tuple[int, int], float] = {start: 0.0}
        closed = set()

        while open_heap:
            _, current = heapq.heappop(open_heap)
            if current in closed:
                continue
            if current == goal:
                cells = [current]
                while current in came_from:
                    current = came_from[current]
                    cells.append(current)
                cells.reverse()
                pruned = self._smooth_cells(cells, planning_grid)
                path = [self.occ_grid.grid_to_world(r, c) for r, c in pruned]
                path[-1] = goal_xy
                return path

            closed.add(current)
            cr, cc = current
            for dr, dc, step_cost in self._MOTIONS:
                nr, nc = cr + dr, cc + dc
                if not self.occ_grid.is_free(nr, nc, planning_grid):
                    continue
                # Disallow cutting tightly across diagonal wall corners.
                if dr != 0 and dc != 0:
                    if not (
                        self.occ_grid.is_free(cr + dr, cc, planning_grid)
                        and self.occ_grid.is_free(cr, cc + dc, planning_grid)
                    ):
                        continue
                neighbor = (nr, nc)
                tentative_g = g_score[current] + step_cost
                if tentative_g < g_score.get(neighbor, float("inf")):
                    came_from[neighbor] = current
                    g_score[neighbor] = tentative_g
                    f_score = tentative_g + self._heuristic(neighbor, goal)
                    heapq.heappush(open_heap, (f_score, neighbor))

        return []


class ObstacleAvoidanceController:
    """Local path tracker + reactive 2D LiDAR obstacle avoidance."""

    def __init__(
        self,
        max_linear_vel: float = 0.60,
        max_angular_vel: float = 1.40,
        stop_dist_m: float = 0.40,
        slow_dist_m: float = 0.85,
        goal_tolerance_m: float = 0.22,
    ) -> None:
        self.max_linear_vel = max_linear_vel
        self.max_angular_vel = max_angular_vel
        self.stop_dist_m = stop_dist_m
        self.slow_dist_m = slow_dist_m
        self.goal_tolerance_m = goal_tolerance_m

    def compute_velocity(
        self,
        pose: Pose2D,
        target_xy: Tuple[float, float],
        scan_ranges: Optional[List[float]] = None,
        angle_min: float = -math.pi,
        angle_increment: Optional[float] = None,
    ) -> Tuple[float, float, bool]:
        """Return `(linear_v, angular_omega, reached_target)` given pose, target, and LiDAR scan."""
        dx = target_xy[0] - pose.x
        dy = target_xy[1] - pose.y
        dist = math.hypot(dx, dy)
        if dist <= self.goal_tolerance_m:
            return 0.0, 0.0, True

        heading_err = normalize_angle(math.atan2(dy, dx) - pose.yaw)
        angular_v = max(-self.max_angular_vel, min(self.max_angular_vel, 2.0 * heading_err))

        # Slow down cleanly on sharp turns and near targets.
        turn_scale = max(0.15, math.cos(min(abs(heading_err), math.pi / 2.0)))
        linear_v = min(self.max_linear_vel, 0.9 * dist + 0.15) * turn_scale
        if abs(heading_err) > 1.05:
            linear_v = 0.05

        if scan_ranges:
            linear_v, angular_v = self._apply_lidar_safety(
                linear_v, angular_v, scan_ranges, angle_min, angle_increment
            )

        return linear_v, angular_v, False

    def _apply_lidar_safety(
        self,
        linear_v: float,
        angular_v: float,
        scan_ranges: List[float],
        angle_min: float,
        angle_increment: Optional[float],
    ) -> Tuple[float, float]:
        n = len(scan_ranges)
        inc = angle_increment if angle_increment is not None else (2.0 * math.pi / max(1, n))
        front_min = float("inf")
        left_clear = 0.0
        right_clear = 0.0
        left_count = 0
        right_count = 0

        for idx, rng in enumerate(scan_ranges):
            if not math.isfinite(rng) or rng <= 0.0:
                continue
            beam_angle = normalize_angle(angle_min + idx * inc)
            if abs(beam_angle) <= math.radians(40):
                front_min = min(front_min, rng)
            if math.radians(15) <= beam_angle <= math.radians(85):
                left_clear += rng
                left_count += 1
            elif -math.radians(85) <= beam_angle <= -math.radians(15):
                right_clear += rng
                right_count += 1

        if front_min <= self.stop_dist_m:
            avg_left = left_clear / max(1, left_count)
            avg_right = right_clear / max(1, right_count)
            avoid_dir = 1.0 if avg_left >= avg_right else -1.0
            return 0.0, avoid_dir * (0.7 * self.max_angular_vel)

        if front_min < self.slow_dist_m:
            scale = (front_min - self.stop_dist_m) / max(1e-4, self.slow_dist_m - self.stop_dist_m)
            linear_v *= max(0.2, min(1.0, scale))
            avg_left = left_clear / max(1, left_count)
            avg_right = right_clear / max(1, right_count)
            repulsion = 0.55 if avg_left >= avg_right else -0.55
            angular_v = max(-self.max_angular_vel, min(self.max_angular_vel, angular_v + repulsion))

        return linear_v, angular_v


class DifferentialDriveKinematics:
    """Conversions between unicycle `(v, omega)`, wheel angular rates, L298N PWM, and odometry."""

    def __init__(
        self,
        wheelbase_m: float = 0.34,
        wheel_radius_m: float = 0.065,
        max_linear_vel_mps: float = 0.60,
        max_angular_vel_rps: float = 1.40,
    ) -> None:
        self.wheelbase_m = wheelbase_m
        self.wheel_radius_m = wheel_radius_m
        max_wheel_linear = max_linear_vel_mps + 0.5 * wheelbase_m * max_angular_vel_rps
        self.max_wheel_rad_s = max(1e-3, max_wheel_linear / wheel_radius_m)

    def twist_to_wheel_speeds(self, linear_v: float, angular_v: float) -> Tuple[float, float]:
        """Compute `(left_rad_s, right_rad_s)` from body linear and angular velocity."""
        v_left = linear_v - 0.5 * self.wheelbase_m * angular_v
        v_right = linear_v + 0.5 * self.wheelbase_m * angular_v
        return v_left / self.wheel_radius_m, v_right / self.wheel_radius_m

    def wheel_speeds_to_pwm(self, left_rad_s: float, right_rad_s: float) -> Tuple[int, int]:
        """Scale wheel speeds into L298N 8-bit PWM values in [-255, 255]."""
        left_pwm = int(round((left_rad_s / self.max_wheel_rad_s) * 255.0))
        right_pwm = int(round((right_rad_s / self.max_wheel_rad_s) * 255.0))
        return max(-255, min(255, left_pwm)), max(-255, min(255, right_pwm))

    @staticmethod
    def step_odometry(pose: Pose2D, linear_v: float, angular_v: float, dt: float) -> Pose2D:
        """Integrate unicycle pose over time step `dt` using midpoint yaw approximation."""
        mid_yaw = pose.yaw + 0.5 * angular_v * dt
        new_x = pose.x + linear_v * math.cos(mid_yaw) * dt
        new_y = pose.y + linear_v * math.sin(mid_yaw) * dt
        new_yaw = normalize_angle(pose.yaw + angular_v * dt)
        return Pose2D(x=new_x, y=new_y, yaw=new_yaw)


def simulate_lidar_scan(
    occ_grid: OccupancyGrid,
    pose: Pose2D,
    num_beams: int = 72,
    max_range_m: float = 6.0,
    step_m: float = 0.08,
) -> List[float]:
    """Raycast a 360-degree 2D LaserScan over the hospital occupancy grid."""
    ranges: List[float] = []
    angle_min = -math.pi
    angle_inc = (2.0 * math.pi) / max(1, num_beams)

    for idx in range(num_beams):
        beam_world_angle = pose.yaw + angle_min + idx * angle_inc
        cos_a = math.cos(beam_world_angle)
        sin_a = math.sin(beam_world_angle)
        hit_dist = max_range_m
        dist = step_m
        while dist <= max_range_m:
            rx = pose.x + dist * cos_a
            ry = pose.y + dist * sin_a
            row, col = occ_grid.world_to_grid(rx, ry)
            if not occ_grid.is_free(row, col):
                hit_dist = dist
                break
            dist += step_m
        ranges.append(round(hit_dist, 3))
    return ranges
