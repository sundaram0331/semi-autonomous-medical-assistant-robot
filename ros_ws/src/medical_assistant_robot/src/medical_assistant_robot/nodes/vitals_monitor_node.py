#!/usr/bin/env python3
"""ROS IoT vitals monitoring node reading IR temperature & heart rate sensors and raising alerts."""

from dataclasses import asdict
import time
from typing import Optional

from medical_assistant_robot.core.config_loader import RobotParams, load_robot_params
from medical_assistant_robot.core.hardware_hal import SerialArduinoBridge
from medical_assistant_robot.core.vitals import SimulatedVitalsSource, VitalsMonitor, VitalsSample
from medical_assistant_robot.ros_compat import InProcessBus, JsonTopicMsg, RosNodeRuntime


class VitalsMonitorNode:
    """Processes IR temperature & heart rate telemetry, publishing `/vitals/reading` and `/alerts/staff`."""

    def __init__(
        self,
        runtime: Optional[RosNodeRuntime] = None,
        params: Optional[RobotParams] = None,
        arduino_bridge: Optional[SerialArduinoBridge] = None,
    ) -> None:
        self.params = params or load_robot_params()
        self.runtime = runtime or RosNodeRuntime("vitals_monitor_node")
        self.monitor = VitalsMonitor(params=self.params)
        self.sim_source = SimulatedVitalsSource()
        self.arduino_bridge = arduino_bridge
        if self.arduino_bridge is None and not self.params.use_mock_hardware:
            bridge = SerialArduinoBridge(
                port=self.params.serial_port, baudrate=self.params.serial_baudrate
            )
            if bridge.connect():
                self.arduino_bridge = bridge

        self.vitals_pub = self.runtime.publisher("/vitals/reading", msg_kind="json")
        self.alert_pub = self.runtime.publisher("/alerts/staff", msg_kind="json")

        self.runtime.subscriber("/vitals/sample_request", "json", self.on_sample_request)
        self.runtime.subscriber("/vitals/scenario", "json", self.on_set_scenario)
        self.runtime.subscriber("/vitals/raw_sample", "json", self.on_raw_sample)

    def on_set_scenario(self, msg: JsonTopicMsg) -> None:
        patient_id = str(msg.data["patient_id"])
        scenario = str(msg.data["scenario"])
        self.monitor.reset_patient(patient_id)
        self.sim_source.set_scenario(patient_id, scenario)
        self.runtime.loginfo(f"Set vitals simulation scenario for {patient_id} -> {scenario}")

    def on_raw_sample(self, msg: JsonTopicMsg) -> None:
        sample = VitalsSample(
            patient_id=str(msg.data.get("patient_id", "UNKNOWN")),
            temperature_c=float(msg.data["temperature_c"]),
            heart_rate_bpm=float(msg.data["heart_rate_bpm"]),
            spo2_pct=float(msg.data.get("spo2_pct", 98.0)),
            timestamp=time.time(),
            source=str(msg.data.get("source", "manual_inject")),
        )
        self._publish_assessment(sample)

    def on_sample_request(self, msg: JsonTopicMsg) -> None:
        patient_id = str(msg.data.get("patient_id", "UNKNOWN"))
        sample: Optional[VitalsSample] = None
        if self.arduino_bridge is not None:
            raw_line = self.arduino_bridge.read_line()
            if raw_line:
                sample = VitalsMonitor.parse_sensor_frame(raw_line, default_patient_id=patient_id)
        if sample is None:
            sample = self.sim_source.sample(patient_id)
        self._publish_assessment(sample)

    def _publish_assessment(self, sample: VitalsSample) -> None:
        assessment = self.monitor.ingest(sample)
        self.vitals_pub.publish(asdict(assessment))
        for alert in assessment.alerts:
            self.alert_pub.publish(asdict(alert))
            self.runtime.logwarn(alert.message)


def main(bus: Optional[InProcessBus] = None) -> None:
    node = VitalsMonitorNode(runtime=RosNodeRuntime("vitals_monitor_node", bus=bus))
    node.runtime.loginfo("IoT vitals monitor node online")
    node.runtime.spin()


if __name__ == "__main__":
    main()
