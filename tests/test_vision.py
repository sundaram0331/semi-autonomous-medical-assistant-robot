"""Unit tests for OpenCV face detection and patient identity verification."""

from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

PKG_SRC = Path(__file__).resolve().parents[1] / "ros_ws" / "src" / "medical_assistant_robot" / "src"
if str(PKG_SRC) not in sys.path:
    sys.path.insert(0, str(PKG_SRC))

from medical_assistant_robot.core.vision import PatientFaceRecognizer, generate_synthetic_face


class TestVision(unittest.TestCase):
    def test_enroll_reload_and_verify_patients(self) -> None:
        patient_ids = ["P101", "P102", "P103", "P104"]
        with tempfile.TemporaryDirectory() as tmpdir:
            db_dir = Path(tmpdir) / "face_db"
            recognizer = PatientFaceRecognizer(db_dir=db_dir, threshold=0.72)
            for pid in patient_ids:
                enrolled = recognizer.enroll_patient(
                    pid, [generate_synthetic_face(pid, jitter=i) for i in range(3)]
                )
                self.assertEqual(enrolled, 3)

            reloaded = PatientFaceRecognizer(db_dir=db_dir, threshold=0.72)
            self.assertEqual(reloaded.enrolled_patient_ids(), patient_ids)

            for pid in patient_ids:
                probe = generate_synthetic_face(pid, jitter=5)
                res = reloaded.identify(probe, expected_patient_id=pid)
                self.assertTrue(res.matched, f"Expected match for {pid}, got: {res}")
                self.assertEqual(res.patient_id, pid)

    def test_rejects_wrong_patient_impostor_and_blank_frame(self) -> None:
        recognizer = PatientFaceRecognizer(threshold=0.72)
        for pid in ["P101", "P102"]:
            recognizer.enroll_patient(pid, [generate_synthetic_face(pid, jitter=i) for i in range(2)])

        wrong_probe = generate_synthetic_face("P102", jitter=4)
        mismatch = recognizer.identify(wrong_probe, expected_patient_id="P101")
        self.assertFalse(mismatch.matched)
        self.assertIn("mismatch", mismatch.message.lower())

        # Unenrolled stranger should either fail threshold or not match P101.
        stranger = generate_synthetic_face("STRANGER_999", jitter=0)
        stranger_res = recognizer.identify(stranger, expected_patient_id="P101")
        self.assertFalse(stranger_res.matched)

        blank_wall = np.full((200, 200, 3), 225, dtype=np.uint8)
        blank_res = recognizer.identify(blank_wall, expected_patient_id="P101")
        self.assertFalse(blank_res.matched)
        self.assertEqual(blank_res.patient_id, "UNKNOWN")


if __name__ == "__main__":
    unittest.main()
