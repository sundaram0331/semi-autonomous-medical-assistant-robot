#!/usr/bin/env python3
"""ROS master coordinator node orchestrating autonomous delivery, face ID, vitals, and dispensing."""

from typing import Optional

from medical_assistant_robot.core.config_loader import (
    HospitalMapData,
    RobotParams,
    load_hospital_map,
    load_patients,
    load_robot_params,
    resolve_config_path,
)
from medical_assistant_robot.core.dispenser import MedicineDispenser
from medical_assistant_robot.core.mission_controller import MissionController, MissionState
from medical_assistant_robot.core.navigation import Pose2D
from medical_assistant_robot.core.vision import IdentificationResult
from medical_assistant_robot.core.vitals import VitalsAlert, VitalsAssessment
from medical_assistant_robot.ros_compat import InProcessBus, JsonTopicMsg, RosNodeRuntime


class MasterCoordinatorNode:
    """Central ROS Master Node linking Mobile App, Vision, Vitals, Navigation, and Dispenser."""

    def __init__(
        self,
        runtime: Optional[RosNodeRuntime] = None,
        map_data: Optional[HospitalMapData] = None,
        params: Optional[RobotParams] = None,
        dispenser: Optional[MedicineDispenser] = None,
        auto_verify_on_arrival: bool = True,
    ) -> None:
        self.map_data = map_data or load_hospital_map()
        self.params = params or load_robot_params()
        self.patients = load_patients()
        self.runtime = runtime or RosNodeRuntime("master_coordinator_node")
        self.auto_verify_on_arrival = auto_verify_on_arrival

        self.dispenser = dispenser or MedicineDispenser(
            params=self.params,
            patients=self.patients,
            log_path=resolve_config_path("data/delivery_logs.json"),
        )
        self.controller = MissionController(
            map_data=self.map_data,
            params=self.params,
            patients=self.patients,
            dispenser=self.dispenser,
        )

        self.nav_goal_pub = self.runtime.publisher("/nav/goal", msg_kind="json")
        self.estop_pub = self.runtime.publisher("/nav/emergency_stop", msg_kind="json")
        self.verify_req_pub = self.runtime.publisher("/vision/verify_request", msg_kind="json")
        self.vitals_req_pub = self.runtime.publisher("/vitals/sample_request", msg_kind="json")
        self.dispenser_cmd_pub = self.runtime.publisher("/dispenser/command", msg_kind="json")
        self.status_pub = self.runtime.publisher("/mission/status", msg_kind="json")

        self.runtime.subscriber("/mission/task", "json", self.on_mission_task)
        self.runtime.subscriber("/mission/emergency_stop", "json", self.on_emergency_stop)
        self.runtime.subscriber("/mission/confirm_delivery", "json", self.on_confirm_delivery)
        self.runtime.subscriber("/odom", "json", self.on_odom)
        self.runtime.subscriber("/nav/arrived", "json", self.on_nav_arrived)
        self.runtime.subscriber("/patient/identity", "json", self.on_patient_identity)
        self.runtime.subscriber("/vitals/reading", "json", self.on_vitals_reading)

    def _publish_goal_if_needed(self) -> None:
        if self.controller.current_goal_waypoint:
            self.nav_goal_pub.publish({"waypoint": self.controller.current_goal_waypoint})
        self.status_pub.publish(self.controller.snapshot())

    def on_mission_task(self, msg: JsonTopicMsg) -> None:
        patient_id = str(msg.data["patient_id"])
        was_idle = self.controller.state == MissionState.IDLE
        task = self.controller.enqueue_delivery(
            patient_id=patient_id,
            requested_by=str(msg.data.get("requested_by", "mobile_app")),
            target_waypoint=msg.data.get("target_waypoint"),
            slot_id=msg.data.get("slot_id"),
        )
        self.runtime.loginfo(f"Queued delivery {task.task_id} for {patient_id}")
        if was_idle:
            self._publish_goal_if_needed()
        else:
            self.status_pub.publish(self.controller.snapshot())

    def on_odom(self, msg: JsonTopicMsg) -> None:
        self.controller.pose = Pose2D(
            x=float(msg.data["x"]),
            y=float(msg.data["y"]),
            yaw=float(msg.data["yaw"]),
        )

    def on_nav_arrived(self, msg: JsonTopicMsg) -> None:
        waypoint = str(msg.data["waypoint"])
        new_state = self.controller.on_navigation_arrived(waypoint)
        self.status_pub.publish(self.controller.snapshot())
        if new_state == MissionState.VERIFYING_PATIENT and self.controller.active_task:
            if self.auto_verify_on_arrival:
                self.verify_req_pub.publish(
                    {"expected_patient_id": self.controller.active_task.patient_id}
                )
        elif new_state == MissionState.NAVIGATING_TO_PATIENT:
            self._publish_goal_if_needed()

    def on_patient_identity(self, msg: JsonTopicMsg) -> None:
        data = msg.data
        result = IdentificationResult(
            matched=bool(data.get("matched", False)),
            patient_id=str(data.get("patient_id", "UNKNOWN")),
            confidence=float(data.get("confidence", 0.0)),
            bbox=tuple(data["bbox"]) if data.get("bbox") else None,
            method=str(data.get("method", "vision")),
            message=str(data.get("message", "")),
        )
        new_state = self.controller.on_face_verified(result)
        self.status_pub.publish(self.controller.snapshot())
        if new_state == MissionState.MONITORING_VITALS and self.controller.active_task:
            self.vitals_req_pub.publish({"patient_id": self.controller.active_task.patient_id})

    def on_vitals_reading(self, msg: JsonTopicMsg) -> None:
        data = msg.data
        alerts = [
            VitalsAlert(
                severity=str(a["severity"]),
                category=str(a["category"]),
                patient_id=str(a["patient_id"]),
                message=str(a["message"]),
                timestamp=float(a["timestamp"]),
            )
            for a in data.get("alerts", [])
        ]
        assessment = VitalsAssessment(
            patient_id=str(data["patient_id"]),
            status=str(data["status"]),
            smoothed_temp_c=float(data["smoothed_temp_c"]),
            smoothed_hr_bpm=float(data["smoothed_hr_bpm"]),
            smoothed_spo2_pct=float(data["smoothed_spo2_pct"]),
            alerts=alerts,
        )
        prev_task = self.controller.active_task
        receipt = self.controller.on_vitals_assessed(assessment)
        if receipt is not None and receipt.status == "DISPENSING" and prev_task is not None:
            self.dispenser_cmd_pub.publish(
                {
                    "action": "dispense",
                    "task_id": prev_task.task_id,
                    "patient_id": prev_task.patient_id,
                    "slot_id": prev_task.slot_id,
                    "patient_verified": True,
                    "verified_by": "facial_recognition",
                }
            )
        elif self.controller.state == MissionState.RETURNING_HOME:
            self._publish_goal_if_needed()
        self.status_pub.publish(self.controller.snapshot())

    def on_confirm_delivery(self, msg: JsonTopicMsg) -> None:
        task_id = self.controller.active_task.task_id if self.controller.active_task else None
        confirmed_by = str(msg.data.get("confirmed_by", "mobile_app"))
        receipt = self.controller.on_delivery_confirmed(confirmed_by=confirmed_by)
        if receipt is not None and task_id:
            self.dispenser_cmd_pub.publish(
                {"action": "confirm", "task_id": task_id, "confirmed_by": confirmed_by}
            )
        self._publish_goal_if_needed()

    def on_emergency_stop(self, msg: JsonTopicMsg) -> None:
        active = bool(msg.data.get("active", True))
        if active:
            self.controller.emergency_stop()
            self.estop_pub.publish({"active": True})
        else:
            self.controller.clear_emergency_stop()
            self.estop_pub.publish({"active": False})
            self._publish_goal_if_needed()
        self.status_pub.publish(self.controller.snapshot())


def main(bus: Optional[InProcessBus] = None) -> None:
    node = MasterCoordinatorNode(runtime=RosNodeRuntime("master_coordinator_node", bus=bus))
    node.runtime.loginfo("ROS master coordinator node online")
    node.runtime.spin()


if __name__ == "__main__":
    main()
