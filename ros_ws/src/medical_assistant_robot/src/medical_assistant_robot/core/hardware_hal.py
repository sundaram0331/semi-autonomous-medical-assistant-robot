"""Hardware abstraction layer for L298N motor driver, dispenser actuator, and IoT sensors."""

from dataclasses import dataclass
import logging
from typing import Dict, Optional, Tuple

logger = logging.getLogger(__name__)


@dataclass
class MotorCommandState:
    """Latest PWM state applied to the L298N dual H-bridge driver."""

    left_pwm: int = 0
    right_pwm: int = 0
    left_dir: str = "STOP"
    right_dir: str = "STOP"


class BaseMotorDriver:
    """Abstract interface for left/right differential-drive motor controllers."""

    def set_pwm(self, left_pwm: int, right_pwm: int) -> MotorCommandState:
        raise NotImplementedError

    def stop(self) -> MotorCommandState:
        return self.set_pwm(0, 0)

    def cleanup(self) -> None:
        pass


class SimulatedMotorDriver(BaseMotorDriver):
    """In-memory motor driver recording L298N PWM and H-bridge direction signals."""

    def __init__(self, pins: Optional[Dict[str, int]] = None) -> None:
        self.pins = pins or {"ena": 18, "in1": 23, "in2": 24, "enb": 19, "in3": 27, "in4": 22}
        self.state = MotorCommandState()

    @staticmethod
    def _direction_label(pwm: int) -> str:
        if pwm > 0:
            return "FWD"
        if pwm < 0:
            return "REV"
        return "STOP"

    def set_pwm(self, left_pwm: int, right_pwm: int) -> MotorCommandState:
        clamped_left = max(-255, min(255, int(left_pwm)))
        clamped_right = max(-255, min(255, int(right_pwm)))
        self.state = MotorCommandState(
            left_pwm=clamped_left,
            right_pwm=clamped_right,
            left_dir=self._direction_label(clamped_left),
            right_dir=self._direction_label(clamped_right),
        )
        return self.state


class RaspberryPiL298NDriver(SimulatedMotorDriver):
    """Hardware L298N driver using RPi.GPIO PWM when running on Ubuntu/Raspberry Pi."""

    def __init__(self, pins: Optional[Dict[str, int]] = None, pwm_freq_hz: int = 1000) -> None:
        super().__init__(pins=pins)
        import RPi.GPIO as GPIO  # type: ignore[import-not-found]

        self._gpio = GPIO
        GPIO.setmode(GPIO.BCM)
        for pin in self.pins.values():
            GPIO.setup(pin, GPIO.OUT)

        self._pwm_a = GPIO.PWM(self.pins["ena"], pwm_freq_hz)
        self._pwm_b = GPIO.PWM(self.pins["enb"], pwm_freq_hz)
        self._pwm_a.start(0)
        self._pwm_b.start(0)

    def _drive_channel(self, pwm_val: int, in_a: int, in_b: int, pwm_obj) -> None:
        if pwm_val > 0:
            self._gpio.output(in_a, self._gpio.HIGH)
            self._gpio.output(in_b, self._gpio.LOW)
        elif pwm_val < 0:
            self._gpio.output(in_a, self._gpio.LOW)
            self._gpio.output(in_b, self._gpio.HIGH)
        else:
            self._gpio.output(in_a, self._gpio.LOW)
            self._gpio.output(in_b, self._gpio.LOW)
        duty_cycle = min(100.0, abs(pwm_val) * 100.0 / 255.0)
        pwm_obj.ChangeDutyCycle(duty_cycle)

    def set_pwm(self, left_pwm: int, right_pwm: int) -> MotorCommandState:
        state = super().set_pwm(left_pwm, right_pwm)
        self._drive_channel(state.left_pwm, self.pins["in1"], self.pins["in2"], self._pwm_a)
        self._drive_channel(state.right_pwm, self.pins["in3"], self.pins["in4"], self._pwm_b)
        return state

    def cleanup(self) -> None:
        self.stop()
        self._pwm_a.stop()
        self._pwm_b.stop()
        self._gpio.cleanup()


class SerialArduinoBridge:
    """Shared serial link to the Arduino IoT + servo dispenser + motor telemetry microcontroller."""

    def __init__(self, port: str = "/dev/ttyUSB0", baudrate: int = 115200, timeout: float = 0.2) -> None:
        self.port = port
        self.baudrate = baudrate
        self.timeout = timeout
        self._serial = None

    def connect(self) -> bool:
        """Open serial device if `pyserial` and port are available."""
        try:
            import serial  # type: ignore[import-not-found]

            self._serial = serial.Serial(self.port, self.baudrate, timeout=self.timeout)
            return True
        except Exception as exc:
            logger.warning("Serial bridge unavailable on %s: %s", self.port, exc)
            self._serial = None
            return False

    def send_command(self, line: str) -> bool:
        """Send a newline-terminated command to Arduino."""
        if self._serial is None:
            return False
        self._serial.write((line.strip() + "\n").encode("utf-8"))
        return True

    def read_line(self) -> Optional[str]:
        """Read one telemetry line from Arduino, or None when idle/disconnected."""
        if self._serial is None:
            return None
        raw = self._serial.readline().decode("utf-8", errors="ignore").strip()
        return raw or None

    def close(self) -> None:
        if self._serial is not None:
            self._serial.close()
            self._serial = None


def create_motor_driver(
    use_mock: bool = True, pins: Optional[Dict[str, int]] = None
) -> BaseMotorDriver:
    """Instantiate hardware L298N driver when available, falling back cleanly to simulation."""
    if not use_mock:
        try:
            return RaspberryPiL298NDriver(pins=pins)
        except Exception as exc:
            logger.warning("RPi.GPIO unavailable (%s); falling back to SimulatedMotorDriver", exc)
    return SimulatedMotorDriver(pins=pins)
