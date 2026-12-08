"""Unit tests for IoT vitals sensor parsing, smoothing, and staff alerting."""

from pathlib import Path
import sys
import unittest

PKG_SRC = Path(__file__).resolve().parents[1] / "ros_ws" / "src" / "medical_assistant_robot" / "src"
if str(PKG_SRC) not in sys.path:
    sys.path.insert(0, str(PKG_SRC))

from medical_assistant_robot.core.config_loader import RobotParams
from medical_assistant_robot.core.vitals import SimulatedVitalsSource, VitalsMonitor, VitalsSample


class TestVitals(unittest.TestCase):
    def test_parse_json_and_csv_arduino_frames(self) -> None:
        s1 = VitalsMonitor.parse_sensor_frame('{"temp_c":36.8,"hr_bpm":78,"spo2":98.5}', "P101")
        self.assertIsNotNone(s1)
        assert s1 is not None
        self.assertEqual(s1.patient_id, "P101")
        self.assertAlmostEqual(s1.temperature_c, 36.8)

        s2 = VitalsMonitor.parse_sensor_frame("TEMP:38.4,HR:112,SPO2:95.0", "P102")
        self.assertIsNotNone(s2)
        assert s2 is not None
        self.assertEqual(s2.patient_id, "P102")
        self.assertAlmostEqual(s2.heart_rate_bpm, 112.0)

    def test_clinical_alert_thresholds_and_simulation_scenarios(self) -> None:
        monitor = VitalsMonitor(RobotParams(vitals_window_size=3))
        sim = SimulatedVitalsSource()

        normal = monitor.ingest(sim.sample("P101"))
        self.assertEqual(normal.status, "NORMAL")
        self.assertEqual(normal.alerts, [])

        monitor.reset_patient("P102")
        fever_res = monitor.ingest(VitalsSample("P102", temperature_c=38.6, heart_rate_bpm=92.0, spo2_pct=97.0))
        self.assertEqual(fever_res.status, "WARNING")
        self.assertEqual([a.category for a in fever_res.alerts], ["FEVER"])

        monitor.reset_patient("P104")
        crit_res = monitor.ingest(VitalsSample("P104", temperature_c=39.6, heart_rate_bpm=140.0, spo2_pct=89.0))
        self.assertEqual(crit_res.status, "CRITICAL")
        categories = {a.category for a in crit_res.alerts}
        self.assertEqual(categories, {"HIGH_FEVER", "SEVERE_TACHYCARDIA", "HYPOXIA"})


if __name__ == "__main__":
    unittest.main()
