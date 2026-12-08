"""Unit tests for medicine dispenser safety interlocks, confirmation, and timeouts."""

import json
from pathlib import Path
import sys
import tempfile
import time
import unittest

PKG_SRC = Path(__file__).resolve().parents[1] / "ros_ws" / "src" / "medical_assistant_robot" / "src"
if str(PKG_SRC) not in sys.path:
    sys.path.insert(0, str(PKG_SRC))

from medical_assistant_robot.core.config_loader import RobotParams, load_patients
from medical_assistant_robot.core.dispenser import MedicineDispenser


class TestDispenser(unittest.TestCase):
    def test_requires_patient_verification_and_matching_slot(self) -> None:
        patients = load_patients()
        with tempfile.TemporaryDirectory() as tmpdir:
            log_path = Path(tmpdir) / "logs.json"
            dispenser = MedicineDispenser(RobotParams(), patients=patients, log_path=log_path)

            denied_unverified = dispenser.dispense("T1", "P101", "slot_1", patient_verified=False)
            self.assertEqual(denied_unverified.status, "DENIED")
            self.assertFalse(dispenser.slots["slot_1"].unlocked)

            denied_wrong_slot = dispenser.dispense("T2", "P102", "slot_1", patient_verified=True)
            self.assertEqual(denied_wrong_slot.status, "DENIED")
            self.assertFalse(dispenser.slots["slot_1"].unlocked)

            ok = dispenser.dispense("T3", "P101", "slot_1", patient_verified=True)
            self.assertEqual(ok.status, "DISPENSING")
            self.assertTrue(dispenser.slots["slot_1"].unlocked)

            delivered = dispenser.confirm_delivery("T3", confirmed_by="tray_ir_sensor")
            self.assertIsNotNone(delivered)
            assert delivered is not None
            self.assertEqual(delivered.status, "DELIVERED")
            self.assertFalse(dispenser.slots["slot_1"].unlocked)
            self.assertEqual(dispenser.slots["slot_1"].quantity_remaining, 0)

            saved = json.loads(log_path.read_text(encoding="utf-8"))
            self.assertEqual(saved[-1]["status"], "DELIVERED")

    def test_uncollected_timeout_relocks_tray(self) -> None:
        patients = load_patients()
        params = RobotParams(confirmation_timeout_s=0.5)
        dispenser = MedicineDispenser(params, patients=patients)
        receipt = dispenser.dispense("T4", "P101", "slot_1", patient_verified=True)
        self.assertEqual(receipt.status, "DISPENSING")
        self.assertTrue(dispenser.slots["slot_1"].unlocked)

        timed_out = dispenser.check_timeout(now=receipt.started_at + 1.0)
        self.assertIsNotNone(timed_out)
        assert timed_out is not None
        self.assertEqual(timed_out.status, "TIMED_OUT")
        self.assertFalse(dispenser.slots["slot_1"].unlocked)


if __name__ == "__main__":
    unittest.main()
