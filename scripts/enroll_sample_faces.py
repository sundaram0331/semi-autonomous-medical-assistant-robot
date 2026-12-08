#!/usr/bin/env python3
"""Generate and enroll sample patient facial templates into data/face_db/."""

from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
PKG_SRC = REPO_ROOT / "ros_ws" / "src" / "medical_assistant_robot" / "src"
if str(PKG_SRC) not in sys.path:
    sys.path.insert(0, str(PKG_SRC))

from medical_assistant_robot.core.config_loader import (
    load_patients,
    load_robot_params,
    resolve_config_path,
)
from medical_assistant_robot.core.vision import PatientFaceRecognizer, generate_synthetic_face


def main() -> None:
    params = load_robot_params()
    patients = load_patients()
    db_dir = resolve_config_path(params.face_db_dir)
    recognizer = PatientFaceRecognizer(db_dir=db_dir, threshold=params.vision_threshold)

    for pid, record in patients.items():
        samples = [generate_synthetic_face(pid, jitter=i) for i in range(4)]
        count = recognizer.enroll_patient(pid, samples)
        probe = generate_synthetic_face(pid, jitter=5)
        check = recognizer.identify(probe, expected_patient_id=pid)
        print(
            f"Enrolled {pid} ({record.name}): {count} samples | "
            f"self-check matched={check.matched} score={check.confidence:.3f}"
        )


if __name__ == "__main__":
    main()
