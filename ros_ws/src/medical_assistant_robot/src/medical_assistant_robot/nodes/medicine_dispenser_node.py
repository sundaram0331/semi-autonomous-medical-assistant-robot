#!/usr/bin/env python3
"""ROS medicine dispenser node managing servo compartment locks and delivery confirmation."""

from dataclasses import asdict
from typing import Optional

from medical_assistant_robot.core.config_loader import RobotParams, load_patients, load_robot_params, resolve_config_path
from medical_assistant_robot.core.dispenser import MedicineDispenser
from medical_assistant_robot.core.hardware_hal import SerialArduinoBridge
from medical_assistant_robot.ros_compat import InProcessBus, JsonTopicMsg, RosNodeRuntime


class MedicineDispenserNode:
    """Subscribes to dispense & confirmation topics and publishes compartment/receipt status."""

    def __init__(
        self,
        runtime: Optional[RosNodeRuntime] = None,
        params: Optional[RobotParams] = None,
        dispenser: Optional[MedicineDispenser] = None,
    ) -> None:
        self.params = params or load_robot_params()
        self.runtime = runtime or RosNodeRuntime("medicine_dispenser_node")
        bridge = None
        if not self.params.use_mock_hardware:
            candidate = SerialArduinoBridge(
                port=self.params.serial_port, baudrate=self.params.serial_baudrate
            )
            if candidate.connect():
                bridge = candidate

        self.dispenser = dispenser or MedicineDispenser(
            params=self.params,
            patients=load_patients(),
            arduino_bridge=bridge,
            log_path=resolve_config_path("data/delivery_logs.json"),
        )
        self.status_pub = self.runtime.publisher("/dispenser/status", msg_kind="json")
        self.runtime.subscriber("/dispenser/command", "json", self.on_command)

    def on_command(self, msg: JsonTopicMsg) -> None:
        action = msg.data.get("action", "dispense")
        if action == "dispense":
            receipt = self.dispenser.dispense(
                task_id=str(msg.data["task_id"]),
                patient_id=str(msg.data["patient_id"]),
                slot_id=str(msg.data["slot_id"]),
                patient_verified=bool(msg.data.get("patient_verified", False)),
                verified_by=str(msg.data.get("verified_by", "facial_recognition")),
            )
            self.status_pub.publish({"event": "dispense", "receipt": asdict(receipt)})
        elif action == "confirm":
            receipt = self.dispenser.confirm_delivery(
                task_id=msg.data.get("task_id"),
                confirmed_by=str(msg.data.get("confirmed_by", "mobile_app")),
            )
            if receipt is not None:
                self.status_pub.publish({"event": "confirmed", "receipt": asdict(receipt)})
        elif action == "restock":
            self.dispenser.restock_slot(
                str(msg.data["slot_id"]), int(msg.data.get("quantity", 1))
            )
            self.status_pub.publish({"event": "restocked", "slot_id": msg.data["slot_id"]})


def main(bus: Optional[InProcessBus] = None) -> None:
    node = MedicineDispenserNode(runtime=RosNodeRuntime("medicine_dispenser_node", bus=bus))
    node.runtime.loginfo("Medicine dispenser node online")
    node.runtime.spin()


if __name__ == "__main__":
    main()
