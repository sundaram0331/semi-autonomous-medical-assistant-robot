"""Shared configuration loading and typed data models for the medical assistant robot."""

from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import yaml


@dataclass(frozen=True)
class Waypoint:
    """Named navigation waypoint in hospital coordinates."""

    name: str
    x: float
    y: float
    yaw: float = 0.0
    room_label: str = ""


@dataclass
class HospitalMapData:
    """Hospital occupancy grid and named room waypoints."""

    resolution_m: float
    origin: Tuple[float, float, float]
    grid: np.ndarray  # shape (height, width), 0=free, 1=occupied, row 0 = bottom (y=origin_y)
    waypoints: Dict[str, Waypoint]


@dataclass
class RobotParams:
    """Tunable parameters for kinematics, navigation, sensors, vision, and dispenser."""

    name: str = "medbot_01"
    home_waypoint: str = "nurse_station"
    wheelbase_m: float = 0.34
    wheel_radius_m: float = 0.065
    robot_radius_m: float = 0.22
    inflation_radius_m: float = 0.25
    max_linear_vel_mps: float = 0.60
    max_angular_vel_rps: float = 1.40
    goal_tolerance_m: float = 0.22
    yaw_tolerance_rad: float = 0.25
    control_rate_hz: float = 15.0
    obstacle_stop_dist_m: float = 0.40
    obstacle_slow_dist_m: float = 0.85
    lidar_num_beams: int = 72
    lidar_max_range_m: float = 6.0
    use_mock_hardware: bool = True
    serial_port: str = "/dev/ttyUSB0"
    serial_baudrate: int = 115200
    l298n_pins: Dict[str, int] = field(
        default_factory=lambda: {"ena": 18, "in1": 23, "in2": 24, "enb": 19, "in3": 27, "in4": 22}
    )
    vision_threshold: float = 0.72
    face_db_dir: str = "data/face_db"
    vitals_window_size: int = 5
    hypothermia_temp_c: float = 35.0
    fever_temp_c: float = 37.8
    high_fever_temp_c: float = 39.2
    bradycardia_bpm: float = 50.0
    tachycardia_bpm: float = 110.0
    critical_hr_bpm: float = 135.0
    low_spo2_pct: float = 92.0
    num_slots: int = 4
    confirmation_timeout_s: float = 30.0
    slot_servo_angles: Dict[str, int] = field(
        default_factory=lambda: {"slot_1": 30, "slot_2": 75, "slot_3": 120, "slot_4": 165}
    )


@dataclass
class PatientRecord:
    """Registered hospital patient and assigned medication compartment."""

    patient_id: str
    name: str
    ward: str
    medicine: str
    dosage: str
    slot_id: str
    schedule_times: List[str] = field(default_factory=list)
    notes: str = ""


def find_repo_root(start: Optional[Path] = None) -> Path:
    """Locate repository root by searching upward for the `config/` directory."""
    cursor = (start or Path(__file__)).resolve()
    for candidate in [cursor, *cursor.parents]:
        if (candidate / "config" / "hospital_map.yaml").exists():
            return candidate
    return Path.cwd()


def resolve_config_path(relative_or_abs: str, repo_root: Optional[Path] = None) -> Path:
    """Resolve a path relative to repository root unless already absolute."""
    path = Path(relative_or_abs)
    if path.is_absolute():
        return path
    return (repo_root or find_repo_root()) / path


def load_hospital_map(path: Optional[str] = None) -> HospitalMapData:
    """Load `hospital_map.yaml` into an occupancy grid (bottom-up rows) and waypoints."""
    map_path = resolve_config_path(path or "config/hospital_map.yaml")
    raw = yaml.safe_load(map_path.read_text(encoding="utf-8"))
    rows = raw["grid_rows"]
    if not rows:
        raise ValueError("hospital_map.yaml contains empty grid_rows")

    # Flip vertically so grid[0] corresponds to y = origin_y (ROS OccupancyGrid convention).
    matrix = np.array(
        [[1 if ch == "#" else 0 for ch in row.strip()] for row in reversed(rows)],
        dtype=np.uint8,
    )
    waypoints = {
        name: Waypoint(
            name=name,
            x=float(wp["x"]),
            y=float(wp["y"]),
            yaw=float(wp.get("yaw", 0.0)),
            room_label=str(wp.get("room_label", name)),
        )
        for name, wp in raw.get("waypoints", {}).items()
    }
    origin_raw = raw.get("origin", [0.0, 0.0, 0.0])
    origin = (float(origin_raw[0]), float(origin_raw[1]), float(origin_raw[2]))
    return HospitalMapData(
        resolution_m=float(raw["resolution_m"]),
        origin=origin,
        grid=matrix,
        waypoints=waypoints,
    )


def load_robot_params(path: Optional[str] = None) -> RobotParams:
    """Load robot and subsystem thresholds from `robot_params.yaml`."""
    params_path = resolve_config_path(path or "config/robot_params.yaml")
    raw = yaml.safe_load(params_path.read_text(encoding="utf-8"))
    robot = raw.get("robot", {})
    nav = raw.get("navigation", {})
    hw = raw.get("hardware", {})
    vis = raw.get("vision", {})
    vit = raw.get("vitals", {})
    disp = raw.get("dispenser", {})
    return RobotParams(
        name=str(robot.get("name", "medbot_01")),
        home_waypoint=str(robot.get("home_waypoint", "nurse_station")),
        wheelbase_m=float(robot.get("wheelbase_m", 0.34)),
        wheel_radius_m=float(robot.get("wheel_radius_m", 0.065)),
        robot_radius_m=float(robot.get("robot_radius_m", 0.22)),
        inflation_radius_m=float(robot.get("inflation_radius_m", 0.25)),
        max_linear_vel_mps=float(robot.get("max_linear_vel_mps", 0.60)),
        max_angular_vel_rps=float(robot.get("max_angular_vel_rps", 1.40)),
        goal_tolerance_m=float(robot.get("goal_tolerance_m", 0.22)),
        yaw_tolerance_rad=float(robot.get("yaw_tolerance_rad", 0.25)),
        control_rate_hz=float(nav.get("control_rate_hz", 15.0)),
        obstacle_stop_dist_m=float(nav.get("obstacle_stop_dist_m", 0.40)),
        obstacle_slow_dist_m=float(nav.get("obstacle_slow_dist_m", 0.85)),
        lidar_num_beams=int(nav.get("lidar_num_beams", 72)),
        lidar_max_range_m=float(nav.get("lidar_max_range_m", 6.0)),
        use_mock_hardware=bool(hw.get("use_mock_hardware", True)),
        serial_port=str(hw.get("serial_port", "/dev/ttyUSB0")),
        serial_baudrate=int(hw.get("serial_baudrate", 115200)),
        l298n_pins={str(k): int(v) for k, v in hw.get("l298n_pins", {}).items()}
        or RobotParams().l298n_pins,
        vision_threshold=float(vis.get("confidence_threshold", 0.72)),
        face_db_dir=str(vis.get("face_db_dir", "data/face_db")),
        vitals_window_size=int(vit.get("window_size", 5)),
        hypothermia_temp_c=float(vit.get("hypothermia_temp_c", 35.0)),
        fever_temp_c=float(vit.get("fever_temp_c", 37.8)),
        high_fever_temp_c=float(vit.get("high_fever_temp_c", 39.2)),
        bradycardia_bpm=float(vit.get("bradycardia_bpm", 50.0)),
        tachycardia_bpm=float(vit.get("tachycardia_bpm", 110.0)),
        critical_hr_bpm=float(vit.get("critical_hr_bpm", 135.0)),
        low_spo2_pct=float(vit.get("low_spo2_pct", 92.0)),
        num_slots=int(disp.get("num_slots", 4)),
        confirmation_timeout_s=float(disp.get("confirmation_timeout_s", 30.0)),
        slot_servo_angles={str(k): int(v) for k, v in disp.get("slot_servo_angles", {}).items()}
        or RobotParams().slot_servo_angles,
    )


def load_patients(path: Optional[str] = None) -> Dict[str, PatientRecord]:
    """Load patient medication registry keyed by `patient_id`."""
    patients_path = resolve_config_path(path or "config/patients.json")
    raw = json.loads(patients_path.read_text(encoding="utf-8"))
    return {
        item["patient_id"]: PatientRecord(
            patient_id=item["patient_id"],
            name=item["name"],
            ward=item["ward"],
            medicine=item["medicine"],
            dosage=item["dosage"],
            slot_id=item["slot_id"],
            schedule_times=list(item.get("schedule_times", [])),
            notes=item.get("notes", ""),
        )
        for item in raw
    }
