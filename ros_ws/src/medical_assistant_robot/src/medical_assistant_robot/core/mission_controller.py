"""Mission finite-state machine coordinating navigation, vision, vitals, and dispensing."""

from collections import deque
from dataclasses import asdict, dataclass, field
from enum import Enum
import time
from typing import Deque, Dict, List, Optional
import uuid

from .config_loader import HospitalMapData, PatientRecord, RobotParams
from .dispenser import DeliveryReceipt, MedicineDispenser
from .navigation import Pose2D
from .vision import IdentificationResult
from .vitals import VitalsAlert, VitalsAssessment


class MissionState(str, Enum):
    """High-level operating states of the ROS master mission coordinator."""

    IDLE = "IDLE"
    NAVIGATING_TO_PATIENT = "NAVIGATING_TO_PATIENT"
    VERIFYING_PATIENT = "VERIFYING_PATIENT"
    MONITORING_VITALS = "MONITORING_VITALS"
    AWAITING_CONFIRMATION = "AWAITING_CONFIRMATION"
    RETURNING_HOME = "RETURNING_HOME"
    EMERGENCY_STOP = "EMERGENCY_STOP"


@dataclass
class MissionTask:
    """Queued or active medication delivery request."""

    task_id: str
    patient_id: str
    target_waypoint: str
    slot_id: str
    medicine_name: str
    requested_by: str = "nurse_dashboard"
    created_at: float = field(default_factory=time.time)


class MissionController:
    """State machine linking mobile-app requests, navigation, face ID, vitals, and dispenser."""

    def __init__(
        self,
        map_data: HospitalMapData,
        params: RobotParams,
        patients: Dict[str, PatientRecord],
        dispenser: MedicineDispenser,
    ) -> None:
        self.map_data = map_data
        self.params = params
        self.patients = patients
        self.dispenser = dispenser

        home_wp = map_data.waypoints[params.home_waypoint]
        self.pose = Pose2D(x=home_wp.x, y=home_wp.y, yaw=home_wp.yaw)
        self.state = MissionState.IDLE
        self.queue: Deque[MissionTask] = deque()
        self.active_task: Optional[MissionTask] = None
        self.last_identity: Optional[IdentificationResult] = None
        self.last_vitals: Optional[VitalsAssessment] = None
        self.alerts: List[VitalsAlert] = []
        self.status_message = "Ready at nurse station"
        self.current_goal_waypoint: Optional[str] = None

    def enqueue_delivery(
        self,
        patient_id: str,
        requested_by: str = "mobile_app",
        target_waypoint: Optional[str] = None,
        slot_id: Optional[str] = None,
    ) -> MissionTask:
        """Create and queue a medication delivery task for a registered patient."""
        patient = self.patients.get(patient_id)
        if patient is None:
            raise ValueError(f"Unknown patient_id '{patient_id}'")

        wp_name = target_waypoint or patient.ward
        if wp_name not in self.map_data.waypoints:
            raise ValueError(f"Unknown waypoint '{wp_name}'")

        task = MissionTask(
            task_id=f"TASK-{uuid.uuid4().hex[:6].upper()}",
            patient_id=patient.patient_id,
            target_waypoint=wp_name,
            slot_id=slot_id or patient.slot_id,
            medicine_name=patient.medicine,
            requested_by=requested_by,
        )
        self.queue.append(task)
        if self.state == MissionState.IDLE:
            self._start_next_task()
        return task

    def _start_next_task(self) -> Optional[MissionTask]:
        if not self.queue:
            self.active_task = None
            self.current_goal_waypoint = None
            self.state = MissionState.IDLE
            self.status_message = "Idle at nurse station"
            return None

        self.active_task = self.queue.popleft()
        self.last_identity = None
        self.last_vitals = None
        self.current_goal_waypoint = self.active_task.target_waypoint
        self.state = MissionState.NAVIGATING_TO_PATIENT
        self.status_message = (
            f"Navigating to {self.active_task.target_waypoint} for {self.active_task.patient_id}"
        )
        return self.active_task

    def on_navigation_arrived(self, waypoint_name: str) -> MissionState:
        """Advance state machine when the navigation stack reaches its goal waypoint."""
        if self.state == MissionState.NAVIGATING_TO_PATIENT and self.active_task:
            if waypoint_name == self.active_task.target_waypoint:
                self.state = MissionState.VERIFYING_PATIENT
                self.status_message = f"Arrived at {waypoint_name}; verifying patient face"
        elif self.state == MissionState.RETURNING_HOME:
            if waypoint_name == self.params.home_waypoint:
                if self.queue:
                    self._start_next_task()
                else:
                    self.active_task = None
                    self.current_goal_waypoint = None
                    self.state = MissionState.IDLE
                    self.status_message = "Returned to nurse station; ready"
        return self.state

    def on_face_verified(self, result: IdentificationResult) -> MissionState:
        """Handle facial recognition output and either advance to vitals or raise mismatch alert."""
        self.last_identity = result
        if self.state != MissionState.VERIFYING_PATIENT or self.active_task is None:
            return self.state

        if not result.matched or result.patient_id != self.active_task.patient_id:
            self.push_alert(
                VitalsAlert(
                    severity="WARNING",
                    category="IDENTITY_MISMATCH",
                    patient_id=self.active_task.patient_id,
                    message=f"Face verification failed for {self.active_task.patient_id}: {result.message}",
                    timestamp=time.time(),
                )
            )
            self.status_message = f"Hold: {result.message}"
            return self.state

        self.state = MissionState.MONITORING_VITALS
        self.status_message = f"Patient {result.patient_id} verified; checking IoT vitals"
        return self.state

    def on_vitals_assessed(self, assessment: VitalsAssessment) -> Optional[DeliveryReceipt]:
        """Record vitals assessment, emit staff alerts if needed, and unlock dispenser when safe."""
        self.last_vitals = assessment
        for alert in assessment.alerts:
            self.push_alert(alert)

        if self.state != MissionState.MONITORING_VITALS or self.active_task is None:
            return None

        if assessment.status == "CRITICAL":
            self.status_message = (
                f"CRITICAL vitals for {self.active_task.patient_id}; "
                "dispensing held pending nurse review"
            )
            self.state = MissionState.RETURNING_HOME
            self.current_goal_waypoint = self.params.home_waypoint
            self.active_task = None
            return None

        receipt = self.dispenser.dispense(
            task_id=self.active_task.task_id,
            patient_id=self.active_task.patient_id,
            slot_id=self.active_task.slot_id,
            patient_verified=True,
            verified_by="facial_recognition",
        )
        if receipt.status == "DISPENSING":
            self.state = MissionState.AWAITING_CONFIRMATION
            self.status_message = (
                f"Tray {receipt.slot_id} unlocked ({receipt.medicine_name}); "
                "waiting for delivery confirmation"
            )
        else:
            self.push_alert(
                VitalsAlert(
                    severity="WARNING",
                    category="DISPENSE_DENIED",
                    patient_id=self.active_task.patient_id,
                    message=receipt.notes,
                    timestamp=time.time(),
                )
            )
            self.state = MissionState.RETURNING_HOME
            self.current_goal_waypoint = self.params.home_waypoint
            self.active_task = None
        return receipt

    def on_delivery_confirmed(self, confirmed_by: str = "patient_button") -> Optional[DeliveryReceipt]:
        """Complete medicine delivery and send robot back to home station (or next queued task)."""
        if self.state != MissionState.AWAITING_CONFIRMATION or self.active_task is None:
            return None
        receipt = self.dispenser.confirm_delivery(
            task_id=self.active_task.task_id, confirmed_by=confirmed_by
        )
        self.active_task = None
        if self.queue:
            self._start_next_task()
        else:
            self.state = MissionState.RETURNING_HOME
            self.current_goal_waypoint = self.params.home_waypoint
            self.status_message = f"Delivery confirmed; returning to {self.params.home_waypoint}"
        return receipt

    def on_dispenser_timeout(self) -> Optional[DeliveryReceipt]:
        """Handle uncollected medication timeout by alerting staff and returning home."""
        receipt = self.dispenser.check_timeout()
        if receipt is None:
            return None
        self.push_alert(
            VitalsAlert(
                severity="WARNING",
                category="UNCOLLECTED_MEDICATION",
                patient_id=receipt.patient_id,
                message=f"[{receipt.patient_id}] {receipt.notes}",
                timestamp=time.time(),
            )
        )
        self.active_task = None
        self.state = MissionState.RETURNING_HOME
        self.current_goal_waypoint = self.params.home_waypoint
        self.status_message = "Medication pickup timed out; returning home"
        return receipt

    def emergency_stop(self) -> None:
        self.state = MissionState.EMERGENCY_STOP
        self.current_goal_waypoint = None
        self.status_message = "EMERGENCY STOP activated"
        self.push_alert(
            VitalsAlert(
                severity="CRITICAL",
                category="EMERGENCY_STOP",
                patient_id=self.active_task.patient_id if self.active_task else "SYSTEM",
                message="Emergency stop activated by operator",
                timestamp=time.time(),
            )
        )

    def clear_emergency_stop(self) -> None:
        if self.state == MissionState.EMERGENCY_STOP:
            if self.active_task:
                self.state = MissionState.NAVIGATING_TO_PATIENT
                self.current_goal_waypoint = self.active_task.target_waypoint
                self.status_message = f"Resuming task {self.active_task.task_id}"
            else:
                self.state = MissionState.IDLE
                self.status_message = "Emergency stop cleared; idle"

    def push_alert(self, alert: VitalsAlert) -> None:
        self.alerts.append(alert)
        if len(self.alerts) > 100:
            self.alerts = self.alerts[-100:]

    def snapshot(self) -> Dict[str, object]:
        """Return JSON-serializable state snapshot for ROS status topics and web UI."""
        return {
            "state": self.state.value,
            "status_message": self.status_message,
            "pose": asdict(self.pose),
            "current_goal_waypoint": self.current_goal_waypoint,
            "active_task": asdict(self.active_task) if self.active_task else None,
            "queued_count": len(self.queue),
            "last_identity": asdict(self.last_identity) if self.last_identity else None,
            "last_vitals": asdict(self.last_vitals) if self.last_vitals else None,
            "alerts": [asdict(a) for a in self.alerts[-15:]],
            "dispenser_slots": {k: asdict(v) for k, v in self.dispenser.slots.items()},
            "delivery_history": [asdict(r) for r in self.dispenser.history[-15:]],
        }
