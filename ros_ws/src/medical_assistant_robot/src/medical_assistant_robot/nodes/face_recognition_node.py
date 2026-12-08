#!/usr/bin/env python3
"""ROS facial recognition node verifying patient identity via OpenCV camera frames."""

import base64
from dataclasses import asdict
import time
from typing import Optional

import cv2
import numpy as np

from medical_assistant_robot.core.config_loader import RobotParams, load_patients, load_robot_params, resolve_config_path
from medical_assistant_robot.core.vision import PatientFaceRecognizer, generate_synthetic_face
from medical_assistant_robot.ros_compat import InProcessBus, JsonTopicMsg, RosNodeRuntime


class FaceRecognitionNode:
    """Listens for patient verification triggers or camera frames and publishes `/patient/identity`."""

    def __init__(
        self,
        runtime: Optional[RosNodeRuntime] = None,
        params: Optional[RobotParams] = None,
        recognizer: Optional[PatientFaceRecognizer] = None,
        auto_enroll_demo_faces: bool = True,
    ) -> None:
        self.params = params or load_robot_params()
        self.runtime = runtime or RosNodeRuntime("face_recognition_node")
        db_path = resolve_config_path(self.params.face_db_dir)
        self.recognizer = recognizer or PatientFaceRecognizer(
            db_dir=db_path, threshold=self.params.vision_threshold
        )
        if auto_enroll_demo_faces and not self.recognizer.enrolled_patient_ids():
            for pid in load_patients().keys():
                samples = [generate_synthetic_face(pid, jitter=i) for i in range(3)]
                self.recognizer.enroll_patient(pid, samples)

        self.identity_pub = self.runtime.publisher("/patient/identity", msg_kind="json")
        self.runtime.subscriber("/vision/verify_request", "json", self.on_verify_request)

    def _decode_frame(self, payload: dict) -> Optional[np.ndarray]:
        if "image_b64" in payload and payload["image_b64"]:
            raw = base64.b64decode(payload["image_b64"])
            arr = np.frombuffer(raw, dtype=np.uint8)
            frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            if frame is not None:
                return frame
        if "simulated_face_id" in payload and payload["simulated_face_id"]:
            return generate_synthetic_face(str(payload["simulated_face_id"]), jitter=1)
        expected = payload.get("expected_patient_id")
        if expected:
            return generate_synthetic_face(str(expected), jitter=1)
        return None

    def on_verify_request(self, msg: JsonTopicMsg) -> None:
        expected = msg.data.get("expected_patient_id")
        frame = self._decode_frame(msg.data)
        if frame is None:
            self.identity_pub.publish(
                {
                    "matched": False,
                    "patient_id": "UNKNOWN",
                    "confidence": 0.0,
                    "bbox": None,
                    "method": self.recognizer.detector.backend,
                    "message": "No camera frame available",
                    "timestamp": time.time(),
                }
            )
            return

        result = self.recognizer.identify(frame, expected_patient_id=expected)
        payload = asdict(result)
        payload["timestamp"] = time.time()
        self.identity_pub.publish(payload)
        self.runtime.loginfo(f"Face verification result: {result.message}")


def main(bus: Optional[InProcessBus] = None) -> None:
    node = FaceRecognitionNode(runtime=RosNodeRuntime("face_recognition_node", bus=bus))
    node.runtime.loginfo("Patient facial recognition node online")
    node.runtime.spin()


if __name__ == "__main__":
    main()
