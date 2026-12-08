# Semi-Autonomous Medical Assistant Robot (`MedBot-01`)

A **ROS-based semi-autonomous medical assistant robot** designed for hospital ward navigation, facial patient identification, IoT vitals monitoring, and verified medicine delivery. Built in Python for Ubuntu/ROS Noetic with a standalone cross-platform simulation stack and interactive hospital companion dashboard.

## System Architecture

```mermaid
flowchart TD
    APP["Mobile App / Nurse Web UI<br/>(Task Dispatch & Facial Data)"] --> CAM["Camera & Face Detection<br/>(OpenCV)"]
    CAM --> PID["Patient Identification System<br/>(Spatial LBP + Gradient Embedding)"]
    PID --> ROS["ROS Master Coordinator Node<br/>(Mission State Machine)"]

    ROS --> NAV["Navigation System<br/>(A* Global Planner)"]
    NAV --> SLAM["SLAM & Obstacle Avoidance<br/>(2D LiDAR + gmapping / move_base)"]
    SLAM --> L298N["Motor Driver (L298N)<br/>(Differential Drive Kinematics)"]
    L298N --> WHEELS["Left & Right Motors"]

    ROS --> VITALS["IoT Vitals Sensors<br/>(IR Temperature + Heart Rate / SpO2)"]
    VITALS --> VPROC["Vitals Processing Unit<br/>(Sliding-Window Filter)"]
    VPROC --> ALERT["Hospital Staff Alert System"]

    ROS --> DISP["Medicine Dispenser Unit<br/>(Servo-Locked Multi-Slot Tray)"]
    DISP --> CONF["Delivery Confirmation Module<br/>(Pickup Sensor / Mobile App)"]
```

See [docs/architecture.md](docs/architecture.md) and [docs/block_diagram.drawio](docs/block_diagram.drawio) for the full architecture specification and ROS topic graph.

## Key Capabilities

- **Autonomous Hospital Navigation & Obstacle Avoidance:** 8-connected A* global path planning with circular obstacle inflation and line-of-sight smoothing over a configurable hospital floor layout ([`config/hospital_map.yaml`](config/hospital_map.yaml)), paired with reactive 2D LiDAR slowdown/emergency stop and differential-drive L298N PWM mixing.
- **ROS Noetic + Gazebo Ready:** Complete Catkin package (`medical_assistant_robot`) with custom `.msg` / `.srv` definitions, URDF xacro robot model, Gazebo hospital ward world, `gmapping` SLAM + `move_base` launch files, and `rospy` / standalone dual-mode node runtime.
- **Computer-Vision Patient Verification:** OpenCV face detection (YuNet / Haar Cascade / structural CV fallback) and illumination-normalized facial identification ensuring medication compartments unlock only for the intended patient.
- **IoT Vitals Monitoring & Staff Alerts:** Processes MLX90614 IR temperature, heart rate, and SpO2 telemetry from Arduino serial or simulation with sliding-window filtering and clinical threshold alerting (fever, hyperthermia, hypothermia, tachycardia, bradycardia, hypoxia).
- **Verified Medicine Dispenser:** 4-slot servo-locked dispenser state machine with patient-slot safety interlocks, delivery confirmation tracking, timeout auto-relock, and JSON audit logging.
- **Live Mobile Companion & Nurse Dashboard:** FastAPI + WebSocket control panel with an interactive 2D hospital map (click anywhere on the map to inject dynamic obstacles and watch live A* replanning), facial recognition tester, vitals anomaly simulator, and staff alert feed.

## Repository Structure

```text
semi-autonomous-medical-assistant-robot/
├── app/
│   ├── server.py                  # FastAPI + WebSocket control gateway
│   └── static/index.html          # Live 2D hospital map & mobile companion UI
├── config/
│   ├── hospital_map.yaml          # 12m x 8m hospital floor plan & named waypoints
│   ├── robot_params.yaml          # Kinematics, L298N pins, vitals & dispenser thresholds
│   └── patients.json              # Patient medication & tray slot registry
├── docs/
│   ├── architecture.md
│   └── block_diagram.drawio
├── firmware/
│   └── arduino_iot_bridge/
│       └── arduino_iot_bridge.ino # Arduino sketch (L298N, IR temp, pulse sensor, servo)
├── ros_ws/src/medical_assistant_robot/
│   ├── CMakeLists.txt
│   ├── package.xml
│   ├── setup.py
│   ├── config/                    # move_base global & local costmap parameters
│   ├── launch/                    # robot_bringup, navigation_slam, simulation_demo
│   ├── msg/ & srv/                # Custom ROS messages and services
│   ├── urdf/                      # Differential-drive robot model with LiDAR & camera
│   ├── world/                     # Gazebo hospital ward world
│   └── src/medical_assistant_robot/
│       ├── ros_compat.py          # Dual-mode rospy / InProcessBus runtime
│       ├── core/                  # Pure Python navigation, vision, vitals, dispenser, HAL, FSM
│       └── nodes/                 # 6 ROS nodes (master, nav, motor, vision, vitals, dispenser)
├── scripts/
│   ├── run_standalone_sim.py      # One-command full system simulator + web dashboard
│   └── enroll_sample_faces.py     # Generates & enrolls sample patient face templates
├── tests/                         # Unit & end-to-end mission integration tests
├── requirements.txt
├── requirements-ros.txt
└── setup_ros_env.sh
```

## Quick Start

### Option 1: Standalone Simulation & Web Dashboard (macOS / Linux / Windows)

Runs all 6 ROS nodes over the in-process message bus with simulated 2D LiDAR, OpenCV facial recognition, IoT vitals, and the live hospital dashboard:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

python3 scripts/enroll_sample_faces.py
python3 scripts/run_standalone_sim.py
```

Open **http://127.0.0.1:8000** in your browser to:
1. Select a patient (`P101`–`P104`) and click **Send Delivery**.
2. Click anywhere on the 2D hospital map to drop a dynamic obstacle and observe live A* rerouting and LiDAR avoidance.
3. Test **Scan Expected Patient** vs. **Test Unknown Impostor** or upload an image.
4. Trigger **Simulate Fever / Tachycardia / Critical Vitals** to see staff alerts and clinical safety interlocks.
5. Click **Confirm Medicine Pickup** to complete delivery and send `MedBot-01` back to the Nurse Station.

### Option 2: Ubuntu 20.04 + ROS Noetic (Gazebo or Physical Hardware)

```bash
pip install -r requirements.txt -r requirements-ros.txt
chmod +x setup_ros_env.sh
./setup_ros_env.sh
source ros_ws/devel/setup.bash

# Launch full Gazebo hospital simulation + SLAM + navigation:
roslaunch medical_assistant_robot simulation_demo.launch

# Or bring up physical robot nodes with Arduino USB bridge:
roslaunch medical_assistant_robot robot_bringup.launch use_mock_hardware:=false serial_port:=/dev/ttyUSB0
```

## Running Tests

```bash
python3 -m unittest discover -s tests -v
```

The test suite verifies A* pathfinding across all hospital wards, dynamic obstacle rerouting, LiDAR obstacle avoidance and L298N kinematics, OpenCV patient enrollment and impostor rejection, IoT telemetry parsing and clinical alerts, dispenser verification interlocks, full 6-node end-to-end delivery missions, and FastAPI endpoints.
