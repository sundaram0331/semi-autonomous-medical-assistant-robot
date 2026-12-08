"""IoT vitals sensor processing (IR temperature, heart rate, SpO2) and clinical alert engine."""

from collections import deque
from dataclasses import dataclass, field
import json
import math
import time
from typing import Deque, Dict, List, Optional, Tuple

from .config_loader import RobotParams


@dataclass
class VitalsSample:
    """Single vitals reading emitted by MLX90614 / MAX30102 or simulation."""

    patient_id: str
    temperature_c: float
    heart_rate_bpm: float
    spo2_pct: float = 98.0
    timestamp: float = field(default_factory=time.time)
    source: str = "iot_sensor"


@dataclass
class VitalsAlert:
    """Clinical alert emitted to hospital staff when vitals cross safety bounds."""

    severity: str  # "WARNING" | "CRITICAL"
    category: str
    patient_id: str
    message: str
    timestamp: float


@dataclass
class VitalsAssessment:
    """Smoothed patient vitals evaluation and triggered alerts."""

    patient_id: str
    status: str  # "NORMAL" | "WARNING" | "CRITICAL"
    smoothed_temp_c: float
    smoothed_hr_bpm: float
    smoothed_spo2_pct: float
    alerts: List[VitalsAlert] = field(default_factory=list)


class VitalsMonitor:
    """Applies sliding-window filtering and evaluates clinical threshold rules."""

    def __init__(self, params: Optional[RobotParams] = None) -> None:
        self.params = params or RobotParams()
        self._windows: Dict[str, Deque[VitalsSample]] = {}

    def _window_for(self, patient_id: str) -> Deque[VitalsSample]:
        if patient_id not in self._windows:
            self._windows[patient_id] = deque(maxlen=max(1, self.params.vitals_window_size))
        return self._windows[patient_id]

    @staticmethod
    def parse_sensor_frame(raw_line: str, default_patient_id: str = "UNKNOWN") -> Optional[VitalsSample]:
        """Parse JSON or key-value telemetry lines from the Arduino IoT sensor bridge."""
        line = raw_line.strip()
        if not line:
            return None

        if line.startswith("{"):
            payload = json.loads(line)
            return VitalsSample(
                patient_id=str(payload.get("patient_id", default_patient_id)),
                temperature_c=float(payload["temp_c"]),
                heart_rate_bpm=float(payload["hr_bpm"]),
                spo2_pct=float(payload.get("spo2", 98.0)),
                source="arduino_serial",
            )

        # Parse comma-separated key:value format e.g. "TEMP:36.8,HR:78,SPO2:98"
        fields: Dict[str, float] = {}
        for token in line.split(","):
            if ":" not in token:
                continue
            key, val = token.split(":", 1)
            key = key.strip().upper()
            try:
                fields[key] = float(val.strip())
            except ValueError:
                continue

        if "TEMP" not in fields or "HR" not in fields:
            return None
        return VitalsSample(
            patient_id=default_patient_id,
            temperature_c=fields["TEMP"],
            heart_rate_bpm=fields["HR"],
            spo2_pct=fields.get("SPO2", 98.0),
            source="arduino_serial",
        )

    def ingest(self, sample: VitalsSample) -> VitalsAssessment:
        """Record `sample`, compute smoothed values, and generate clinical staff alerts."""
        window = self._window_for(sample.patient_id)
        window.append(sample)

        avg_temp = round(sum(s.temperature_c for s in window) / len(window), 2)
        avg_hr = round(sum(s.heart_rate_bpm for s in window) / len(window), 1)
        avg_spo2 = round(sum(s.spo2_pct for s in window) / len(window), 1)

        alerts: List[VitalsAlert] = []
        now = sample.timestamp

        # Table-driven clinical rules keep threshold evaluation uniform.
        rules: List[Tuple[bool, str, str, str]] = [
            (
                avg_temp >= self.params.high_fever_temp_c,
                "CRITICAL",
                "HIGH_FEVER",
                f"Critical hyperthermia detected: {avg_temp:.1f} C",
            ),
            (
                self.params.fever_temp_c <= avg_temp < self.params.high_fever_temp_c,
                "WARNING",
                "FEVER",
                f"Elevated body temperature detected: {avg_temp:.1f} C",
            ),
            (
                avg_temp <= self.params.hypothermia_temp_c,
                "CRITICAL",
                "HYPOTHERMIA",
                f"Low body temperature detected: {avg_temp:.1f} C",
            ),
            (
                avg_hr >= self.params.critical_hr_bpm,
                "CRITICAL",
                "SEVERE_TACHYCARDIA",
                f"Critical tachycardia detected: {avg_hr:.0f} BPM",
            ),
            (
                self.params.tachycardia_bpm <= avg_hr < self.params.critical_hr_bpm,
                "WARNING",
                "TACHYCARDIA",
                f"Elevated heart rate detected: {avg_hr:.0f} BPM",
            ),
            (
                avg_hr <= self.params.bradycardia_bpm,
                "CRITICAL",
                "BRADYCARDIA",
                f"Low heart rate (bradycardia) detected: {avg_hr:.0f} BPM",
            ),
            (
                avg_spo2 < self.params.low_spo2_pct,
                "CRITICAL",
                "HYPOXIA",
                f"Low blood oxygen saturation (SpO2): {avg_spo2:.1f}%",
            ),
        ]

        for triggered, severity, category, msg in rules:
            if triggered:
                alerts.append(
                    VitalsAlert(
                        severity=severity,
                        category=category,
                        patient_id=sample.patient_id,
                        message=f"[{sample.patient_id}] {msg}",
                        timestamp=now,
                    )
                )

        status = "NORMAL"
        if any(a.severity == "CRITICAL" for a in alerts):
            status = "CRITICAL"
        elif alerts:
            status = "WARNING"

        return VitalsAssessment(
            patient_id=sample.patient_id,
            status=status,
            smoothed_temp_c=avg_temp,
            smoothed_hr_bpm=avg_hr,
            smoothed_spo2_pct=avg_spo2,
            alerts=alerts,
        )

    def reset_patient(self, patient_id: str) -> None:
        self._windows.pop(patient_id, None)


class SimulatedVitalsSource:
    """Generates realistic IR temperature + pulse readings with injectable anomaly scenarios."""

    _PRESETS = {
        "normal": (36.8, 76.0, 98.2),
        "fever": (38.6, 98.0, 96.5),
        "tachycardia": (37.1, 126.0, 95.0),
        "critical": (39.5, 142.0, 89.5),
    }

    def __init__(self) -> None:
        self._mode_by_patient: Dict[str, str] = {}
        self._tick = 0

    def set_scenario(self, patient_id: str, scenario: str) -> None:
        if scenario not in self._PRESETS:
            raise ValueError(f"Unknown vitals scenario '{scenario}'")
        self._mode_by_patient[patient_id] = scenario

    def sample(self, patient_id: str) -> VitalsSample:
        self._tick += 1
        mode = self._mode_by_patient.get(patient_id, "normal")
        base_temp, base_hr, base_spo2 = self._PRESETS[mode]
        wave = math.sin(self._tick * 0.45)
        return VitalsSample(
            patient_id=patient_id,
            temperature_c=round(base_temp + 0.08 * wave, 2),
            heart_rate_bpm=round(base_hr + 2.5 * wave, 1),
            spo2_pct=round(min(100.0, base_spo2 + 0.3 * wave), 1),
            timestamp=time.time(),
            source=f"sim_{mode}",
        )
