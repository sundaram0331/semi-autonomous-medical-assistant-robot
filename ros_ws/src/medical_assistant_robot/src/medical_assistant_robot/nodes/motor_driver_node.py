#!/usr/bin/env python3
"""ROS motor driver node converting `/cmd_vel` Twist commands to L298N PWM signals."""

from typing import Optional

from medical_assistant_robot.core.config_loader import RobotParams, load_robot_params
from medical_assistant_robot.core.hardware_hal import BaseMotorDriver, create_motor_driver
from medical_assistant_robot.core.navigation import DifferentialDriveKinematics
from medical_assistant_robot.ros_compat import InProcessBus, RosNodeRuntime, TwistMsg


class MotorDriverNode:
    """Subscribes to `/cmd_vel`, computes wheel speeds, drives L298N, and publishes `/motor/pwm`."""

    def __init__(
        self,
        runtime: Optional[RosNodeRuntime] = None,
        params: Optional[RobotParams] = None,
        driver: Optional[BaseMotorDriver] = None,
    ) -> None:
        self.params = params or load_robot_params()
        self.runtime = runtime or RosNodeRuntime("motor_driver_node")
        self.kinematics = DifferentialDriveKinematics(
            wheelbase_m=self.params.wheelbase_m,
            wheel_radius_m=self.params.wheel_radius_m,
            max_linear_vel_mps=self.params.max_linear_vel_mps,
            max_angular_vel_rps=self.params.max_angular_vel_rps,
        )
        self.driver = driver or create_motor_driver(
            use_mock=self.params.use_mock_hardware,
            pins=self.params.l298n_pins,
        )
        self.pwm_pub = self.runtime.publisher("/motor/pwm", msg_kind="json")
        self.runtime.subscriber("/cmd_vel", "twist", self.on_cmd_vel)

    def on_cmd_vel(self, msg: TwistMsg) -> None:
        left_rad, right_rad = self.kinematics.twist_to_wheel_speeds(msg.linear_x, msg.angular_z)
        left_pwm, right_pwm = self.kinematics.wheel_speeds_to_pwm(left_rad, right_rad)
        state = self.driver.set_pwm(left_pwm, right_pwm)
        self.pwm_pub.publish(
            {
                "left_pwm": state.left_pwm,
                "right_pwm": state.right_pwm,
                "left_dir": state.left_dir,
                "right_dir": state.right_dir,
            }
        )

    def shutdown(self) -> None:
        self.driver.cleanup()
        self.runtime.stop()


def main(bus: Optional[InProcessBus] = None) -> None:
    node = MotorDriverNode(runtime=RosNodeRuntime("motor_driver_node", bus=bus))
    node.runtime.loginfo("L298N motor driver node online")
    try:
        node.runtime.spin()
    finally:
        node.shutdown()


if __name__ == "__main__":
    main()
