"""REST API tests for the FastAPI hospital companion dashboard."""

from pathlib import Path
import sys
import unittest

from fastapi.testclient import TestClient

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import app.server as server_module


class TestFastApiGateway(unittest.TestCase):
    def setUp(self) -> None:
        self.client_ctx = TestClient(server_module.app)
        self.client = self.client_ctx.__enter__()

    def tearDown(self) -> None:
        self.client_ctx.__exit__(None, None, None)
        server_module._runner = None

    def test_ui_and_core_api_endpoints(self) -> None:
        home_res = self.client.get("/")
        self.assertEqual(home_res.status_code, 200)
        self.assertIn("MedBot-01", home_res.text)

        state_res = self.client.get("/api/state")
        self.assertEqual(state_res.status_code, 200)
        payload = state_res.json()
        self.assertIn("P101", payload["patients"])
        self.assertEqual(payload["mission"]["state"], "IDLE")

        task_res = self.client.post("/api/tasks", json={"patient_id": "P101"})
        self.assertEqual(task_res.status_code, 200)

        face_res = self.client.post(
            "/api/verify-face",
            json={"expected_patient_id": "P101", "simulated_face_id": "P101"},
        )
        self.assertEqual(face_res.status_code, 200)
        self.assertTrue(face_res.json()["identity"]["matched"])

        vitals_res = self.client.post(
            "/api/vitals/scenario",
            json={"patient_id": "P101", "scenario": "fever", "sample_now": True},
        )
        self.assertEqual(vitals_res.status_code, 200)
        alerts = vitals_res.json()["state"]["mission"]["alerts"]
        self.assertTrue(any(a["category"] == "FEVER" for a in alerts))

        estop_res = self.client.post("/api/emergency-stop", json={"active": True})
        self.assertEqual(estop_res.status_code, 200)
        self.assertEqual(estop_res.json()["state"]["mission"]["state"], "EMERGENCY_STOP")


if __name__ == "__main__":
    unittest.main()
