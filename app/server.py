"""FastAPI Mobile Companion & Nurse Station Control Gateway for MedBot-01."""

from contextlib import asynccontextmanager
import asyncio
import base64
from dataclasses import asdict
from pathlib import Path
import sys
import threading
import time
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

# Ensure the ROS package Python source is importable when launched outside catkin.
_REPO_ROOT = Path(__file__).resolve().parents[1]
_PKG_SRC = _REPO_ROOT / "ros_ws" / "src" / "medical_assistant_robot" / "src"
if str(_PKG_SRC) not in sys.path:
    sys.path.insert(0, str(_PKG_SRC))

from medical_assistant_robot.core.config_loader import (
    load_hospital_map,
    load_patients,
    load_robot_params,
)
from medical_assistant_robot.nodes.face_recognition_node import FaceRecognitionNode
from medical_assistant_robot.nodes.master_coordinator_node import MasterCoordinatorNode
from medical_assistant_robot.nodes.medicine_dispenser_node import MedicineDispenserNode
from medical_assistant_robot.nodes.motor_driver_node import MotorDriverNode
from medical_assistant_robot.nodes.navigation_node import NavigationNode
from medical_assistant_robot.nodes.vitals_monitor_node import VitalsMonitorNode
from medical_assistant_robot.ros_compat import InProcessBus, JsonTopicMsg, RosNodeRuntime


class TaskDispatchRequest(BaseModel):
    patient_id: str
    requested_by: str = "mobile_app"


class FaceVerifyRequest(BaseModel):
    expected_patient_id: Optional[str] = None
    simulated_face_id: Optional[str] = None
    image_b64: Optional[str] = None


class VitalsScenarioRequest(BaseModel):
    patient_id: str
    scenario: str
    sample_now: bool = True


class ConfirmDeliveryRequest(BaseModel):
    confirmed_by: str = "mobile_app"


class RestockRequest(BaseModel):
    slot_id: str
    quantity: int = 1


class DynamicObstacleRequest(BaseModel):
    action: str = "add"  # "add" | "clear"
    x: float = 0.0
    y: float = 0.0
    radius_m: float = 0.25


class EmergencyStopRequest(BaseModel):
    active: bool = True


class RobotSystemRunner:
    """Hosts all 6 ROS nodes over `InProcessBus` and advances the physics/navigation loop."""

    def __init__(self, start_loop: bool = True) -> None:
        self.bus = InProcessBus()
        self.map_data = load_hospital_map()
        self.params = load_robot_params()
        self.patients = load_patients()

        self.motor_node = MotorDriverNode(
            runtime=RosNodeRuntime("motor_driver_node", bus=self.bus), params=self.params
        )
        self.nav_node = NavigationNode(
            runtime=RosNodeRuntime("navigation_node", bus=self.bus),
            map_data=self.map_data,
            params=self.params,
        )
        self.face_node = FaceRecognitionNode(
            runtime=RosNodeRuntime("face_recognition_node", bus=self.bus), params=self.params
        )
        self.vitals_node = VitalsMonitorNode(
            runtime=RosNodeRuntime("vitals_monitor_node", bus=self.bus), params=self.params
        )
        self.dispenser_node = MedicineDispenserNode(
            runtime=RosNodeRuntime("medicine_dispenser_node", bus=self.bus), params=self.params
        )
        self.master_node = MasterCoordinatorNode(
            runtime=RosNodeRuntime("master_coordinator_node", bus=self.bus),
            map_data=self.map_data,
            params=self.params,
        )

        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        if start_loop:
            self.start()

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()
        dt = 1.0 / max(1.0, self.params.control_rate_hz)

        def _loop() -> None:
            while not self._stop_event.is_set():
                self.nav_node.step(dt)
                time.sleep(dt)

        self._thread = threading.Thread(target=_loop, daemon=True, name="medbot-sim-loop")
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=1.5)
            self._thread = None
        self.motor_node.shutdown()

    def get_state_payload(self) -> Dict[str, Any]:
        snapshot = self.master_node.controller.snapshot()
        motor_pwm = self.bus.latest("/motor/pwm")
        scan_msg = self.bus.latest("/scan")
        return {
            "robot_name": self.params.name,
            "mission": snapshot,
            "map": {
                "resolution_m": self.map_data.resolution_m,
                "width": int(self.map_data.grid.shape[1]),
                "height": int(self.map_data.grid.shape[0]),
                "grid": self.map_data.grid.tolist(),
                "dynamic_obstacles": list(self.nav_node.occ_grid.dynamic_obstacles),
                "waypoints": {k: asdict(v) for k, v in self.map_data.waypoints.items()},
            },
            "planned_path": [list(p) for p in self.nav_node.path],
            "scan_ranges": scan_msg.data.get("ranges", []) if isinstance(scan_msg, JsonTopicMsg) else [],
            "motor_pwm": motor_pwm.data if isinstance(motor_pwm, JsonTopicMsg) else {},
            "patients": {k: asdict(v) for k, v in self.patients.items()},
            "enrolled_faces": self.face_node.recognizer.enrolled_patient_ids(),
        }


_runner: Optional[RobotSystemRunner] = None


def get_runner() -> RobotSystemRunner:
    global _runner
    if _runner is None:
        _runner = RobotSystemRunner(start_loop=True)
    return _runner


@asynccontextmanager
async def lifespan(_app: FastAPI):
    runner = get_runner()
    try:
        yield
    finally:
        runner.stop()


app = FastAPI(title="MedBot-01 Medical Assistant Control Gateway", lifespan=lifespan)


@app.get("/", response_class=HTMLResponse)
def index() -> str:
    html_path = Path(__file__).resolve().parent / "static" / "index.html"
    return html_path.read_text(encoding="utf-8")


@app.get("/api/state")
def api_state() -> Dict[str, Any]:
    return get_runner().get_state_payload()


@app.post("/api/tasks")
def api_dispatch_task(req: TaskDispatchRequest) -> Dict[str, Any]:
    runner = get_runner()
    if req.patient_id not in runner.patients:
        raise HTTPException(status_code=404, detail=f"Unknown patient '{req.patient_id}'")
    runner.bus.publish(
        "/mission/task",
        JsonTopicMsg({"patient_id": req.patient_id, "requested_by": req.requested_by}),
    )
    return {"ok": True, "state": runner.get_state_payload()}


@app.post("/api/verify-face")
def api_verify_face(req: FaceVerifyRequest) -> Dict[str, Any]:
    runner = get_runner()
    active = runner.master_node.controller.active_task
    expected = req.expected_patient_id or (active.patient_id if active else None)
    payload: Dict[str, Any] = {"expected_patient_id": expected}
    if req.image_b64:
        # Validate base64 cleanly before publishing.
        try:
            raw_b64 = req.image_b64.split(",", 1)[-1]
            base64.b64decode(raw_b64, validate=True)
            payload["image_b64"] = raw_b64
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Invalid base64 image: {exc}") from exc
    elif req.simulated_face_id:
        payload["simulated_face_id"] = req.simulated_face_id

    runner.bus.publish("/vision/verify_request", JsonTopicMsg(payload))
    latest_id = runner.bus.latest("/patient/identity")
    return {
        "ok": True,
        "identity": latest_id.data if isinstance(latest_id, JsonTopicMsg) else None,
        "state": runner.get_state_payload(),
    }


@app.post("/api/vitals/scenario")
def api_vitals_scenario(req: VitalsScenarioRequest) -> Dict[str, Any]:
    runner = get_runner()
    try:
        runner.bus.publish(
            "/vitals/scenario",
            JsonTopicMsg({"patient_id": req.patient_id, "scenario": req.scenario}),
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if req.sample_now:
        runner.bus.publish("/vitals/sample_request", JsonTopicMsg({"patient_id": req.patient_id}))
    return {"ok": True, "state": runner.get_state_payload()}


@app.post("/api/confirm-delivery")
def api_confirm_delivery(req: ConfirmDeliveryRequest) -> Dict[str, Any]:
    runner = get_runner()
    runner.bus.publish(
        "/mission/confirm_delivery", JsonTopicMsg({"confirmed_by": req.confirmed_by})
    )
    return {"ok": True, "state": runner.get_state_payload()}


@app.post("/api/dispenser/restock")
def api_restock(req: RestockRequest) -> Dict[str, Any]:
    runner = get_runner()
    runner.master_node.dispenser.restock_slot(req.slot_id, req.quantity)
    runner.bus.publish(
        "/dispenser/command",
        JsonTopicMsg({"action": "restock", "slot_id": req.slot_id, "quantity": req.quantity}),
    )
    return {"ok": True, "state": runner.get_state_payload()}


@app.post("/api/obstacle")
def api_dynamic_obstacle(req: DynamicObstacleRequest) -> Dict[str, Any]:
    runner = get_runner()
    runner.bus.publish(
        "/nav/dynamic_obstacle",
        JsonTopicMsg({"action": req.action, "x": req.x, "y": req.y, "radius_m": req.radius_m}),
    )
    return {"ok": True, "state": runner.get_state_payload()}


@app.post("/api/emergency-stop")
def api_emergency_stop(req: EmergencyStopRequest) -> Dict[str, Any]:
    runner = get_runner()
    runner.bus.publish("/mission/emergency_stop", JsonTopicMsg({"active": req.active}))
    return {"ok": True, "state": runner.get_state_payload()}


@app.websocket("/ws")
async def websocket_stream(websocket: WebSocket) -> None:
    await websocket.accept()
    runner = get_runner()
    try:
        while True:
            await websocket.send_json(runner.get_state_payload())
            await asyncio.sleep(0.12)
    except WebSocketDisconnect:
        pass
