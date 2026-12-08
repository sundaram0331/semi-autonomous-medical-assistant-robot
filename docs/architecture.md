# System Architecture — Semi-Autonomous Medical Assistant Robot

This document maps the software modules and ROS node topology directly to the block diagram in [`block_diagram.drawio`](block_diagram.drawio).

## 1. Block-to-Module Mapping

| Block Diagram Component | Implementation | ROS Node / Interface |
|---|---|---|
| Mobile App (Facial Recognition / Task Dispatch) | `app/server.py`, `app/static/index.html` | REST + WebSocket -> `/mission/task`, `/vision/verify_request`, `/mission/confirm_delivery` |
| Camera & Face Detection + Patient Identification | `core/vision.py` (`FaceDetector`, `PatientFaceRecognizer`) | `face_recognition_node.py` -> `/patient/identity` |
| ROS Master Node | `core/mission_controller.py` (`MissionController`) | `master_coordinator_node.py` -> `/mission/status` |
| Vitals Sensors (IR Temp + Heart Rate) + Processing + Staff Alert | `core/vitals.py` (`VitalsMonitor`), `firmware/arduino_iot_bridge/arduino_iot_bridge.ino` | `vitals_monitor_node.py` -> `/vitals/reading`, `/alerts/staff` |
| Navigation System + SLAM & Obstacle Avoidance | `core/navigation.py` (`OccupancyGrid`, `AStarPlanner`, `ObstacleAvoidanceController`) | `navigation_node.py` + `launch/navigation_slam.launch` (`gmapping` + `move_base`) -> `/cmd_vel`, `/odom`, `/scan` |
| Motor Driver (L298N) + Left & Right Motors | `core/navigation.py` (`DifferentialDriveKinematics`), `core/hardware_hal.py` (`RaspberryPiL298NDriver`, `SimulatedMotorDriver`) | `motor_driver_node.py` -> `/motor/pwm` |
| Medicine Dispenser Unit + Delivery Confirmation | `core/dispenser.py` (`MedicineDispenser`) | `medicine_dispenser_node.py` -> `/dispenser/command`, `/dispenser/status` |

## 2. ROS Topic Graph

```text
Mobile App / Web UI (app/server.py)
   ├── /mission/task ──────────▶ master_coordinator_node
   ├── /mission/confirm_delivery ┘        │
   │                                      ├──▶ /nav/goal ──▶ navigation_node ──▶ /cmd_vel ──▶ motor_driver_node (L298N)
   │                                      │                        │
   │                                      │◀── /nav/arrived ───────┘
   │                                      ├──▶ /vision/verify_request ──▶ face_recognition_node ──▶ /patient/identity
   │                                      ├──▶ /vitals/sample_request ──▶ vitals_monitor_node ──▶ /vitals/reading & /alerts/staff
   │                                      └──▶ /dispenser/command ──────▶ medicine_dispenser_node ──▶ /dispenser/status
```

## 3. Safety Interlocks

1. **Verification Gate:** `MedicineDispenser.dispense()` refuses to unlock any compartment unless `patient_verified=True` and the slot's assigned `patient_id` matches the mission target.
2. **Clinical Vitals Gate:** If smoothed vitals enter `CRITICAL` range (high fever `>= 39.2 °C`, hypothermia `<= 35.0 °C`, severe tachycardia `>= 135 BPM`, bradycardia `<= 50 BPM`, or `SpO2 < 92%`), dispensing is held, a critical staff alert is published on `/alerts/staff`, and the robot returns to the nurse station.
3. **LiDAR Stop & Slowdown:** `ObstacleAvoidanceController` scales down forward speed below `0.85 m` front clearance and halts forward motion below `0.40 m` while steering toward the clearer side.
4. **Pickup Timeout Re-Lock:** Uncollected compartments automatically re-lock after `confirmation_timeout_s` and raise an `UNCOLLECTED_MEDICATION` alert.

## 4. Hardware Pin & Serial Mapping

- **L298N Motor Driver (BCM GPIO):** `ENA=18`, `IN1=23`, `IN2=24`, `ENB=19`, `IN3=27`, `IN4=22`
- **Arduino IoT Bridge (`115200` baud USB Serial):**
  - `L298N` (`ENA=5, IN1=6, IN2=7, ENB=10, IN3=8, IN4=9`)
  - `Dispenser Servo` (`D11`), `Delivery Confirmation Pushbutton` (`D2`), `Pulse Sensor` (`A0`), `I2C MLX90614 / MAX30102` (`SDA/SCL`)
