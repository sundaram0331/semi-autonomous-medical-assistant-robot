"""End-to-end ROS node bus integration tests for full medicine delivery missions."""

from pathlib import Path
import sys
import tempfile
import unittest

PKG_SRC = Path(__file__).resolve().parents[1] / "ros_ws" / "src" / "medical_assistant_robot" / "src"
if str(PKG_SRC) not in sys.path:
    sys.path.insert(0, str(PKG_SRC))

from medical_assistant_robot.core.config_loader import load_hospital_map, load_patients, load_robot_params
from medical_assistant_robot.core.dispenser import MedicineDispenser
from medical_assistant_robot.core.mission_controller import MissionState
from medical_assistant_robot.core.vision import PatientFaceRecognizer, generate_synthetic_face
from medical_assistant_robot.nodes.face_recognition_node import FaceRecognitionNode
from medical_assistant_robot.nodes.master_coordinator_node import MasterCoordinatorNode
from medical_assistant_robot.nodes.medicine_dispenser_node import MedicineDispenserNode
from medical_assistant_robot.nodes.motor_driver_node import MotorDriverNode
from medical_assistant_robot.nodes.navigation_node import NavigationNode
from medical_assistant_robot.nodes.vitals_monitor_node import VitalsMonitorNode
from medical_assistant_robot.ros_compat import InProcessBus, JsonTopicMsg, RosNodeRuntime


class TestMissionIntegration(unittest.TestCase):
    def _build_stack(self, tmpdir: str):
        bus = InProcessBus()
        map_data = load_hospital_map()
        params = load_robot_params()
        patients = load_patients()

        recognizer = PatientFaceRecognizer(db_dir=Path(tmpdir) / "face_db", threshold=params.vision_threshold)
        for pid in patients:
            recognizer.enroll_patient(pid, [generate_synthetic_face(pid, jitter=i) for i in range(2)])

        motor = MotorDriverNode(RosNodeRuntime("motor", bus=bus), params=params)
        nav = NavigationNode(RosNodeRuntime("nav", bus=bus), map_data=map_data, params=params)
        face = FaceRecognitionNode(
            RosNodeRuntime("face", bus=bus),
            params=params,
            recognizer=recognizer,
            auto_enroll_demo_faces=False,
        )
        vitals = VitalsMonitorNode(RosNodeRuntime("vitals", bus=bus), params=params)
        dispenser_node = MedicineDispenserNode(
            RosNodeRuntime("dispenser", bus=bus),
            params=params,
            dispenser=MedicineDispenser(params, patients=patients, log_path=Path(tmpdir) / "hw_logs.json"),
        )
        master = MasterCoordinatorNode(
            RosNodeRuntime("master", bus=bus),
            map_data=map_data,
            params=params,
            dispenser=MedicineDispenser(params, patients=patients, log_path=Path(tmpdir) / "logs.json"),
        )
        return bus, nav, master, motor, face, vitals, dispenser_node

    def test_full_delivery_mission_and_return_home(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            bus, nav, master, *_ = self._build_stack(tmpdir)

            bus.publish("/mission/task", JsonTopicMsg({"patient_id": "P101", "requested_by": "test"}))
            self.assertEqual(master.controller.state, MissionState.NAVIGATING_TO_PATIENT)

            # Advance navigation loop until robot reaches Ward A, verifies face, checks vitals, unlocks tray.
            for _ in range(900):
                nav.step(0.08)
                if master.controller.state == MissionState.AWAITING_CONFIRMATION:
                    break

            self.assertEqual(master.controller.state, MissionState.AWAITING_CONFIRMATION)
            self.assertIsNotNone(master.controller.last_identity)
            assert master.controller.last_identity is not None
            self.assertTrue(master.controller.last_identity.matched)
            self.assertTrue(master.controller.dispenser.slots["slot_1"].unlocked)

            bus.publish("/mission/confirm_delivery", JsonTopicMsg({"confirmed_by": "test_button"}))
            self.assertEqual(master.controller.state, MissionState.RETURNING_HOME)
            self.assertFalse(master.controller.dispenser.slots["slot_1"].unlocked)

            for _ in range(900):
                nav.step(0.08)
                if master.controller.state == MissionState.IDLE:
                    break

            self.assertEqual(master.controller.state, MissionState.IDLE)
            self.assertEqual(master.controller.dispenser.history[-1].status, "DELIVERED")

    def test_critical_vitals_holds_dispensing_and_alerts_staff(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            bus, nav, master, *_ = self._build_stack(tmpdir)

            bus.publish("/vitals/scenario", JsonTopicMsg({"patient_id": "P104", "scenario": "critical"}))
            bus.publish("/mission/task", JsonTopicMsg({"patient_id": "P104", "requested_by": "test"}))

            for _ in range(900):
                nav.step(0.08)
                if master.controller.state == MissionState.RETURNING_HOME:
                    break

            self.assertEqual(master.controller.state, MissionState.RETURNING_HOME)
            self.assertFalse(master.controller.dispenser.slots["slot_4"].unlocked)
            self.assertTrue(any(a.severity == "CRITICAL" for a in master.controller.alerts))


if __name__ == "__main__":
    unittest.main()
