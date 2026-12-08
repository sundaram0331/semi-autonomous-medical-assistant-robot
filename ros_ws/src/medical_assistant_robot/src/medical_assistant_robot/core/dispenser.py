"""Medicine dispenser tray controller and delivery confirmation audit log."""

from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
import time
from typing import Dict, List, Optional

from .config_loader import PatientRecord, RobotParams
from .hardware_hal import SerialArduinoBridge


@dataclass
class DispenserSlot:
    """State of one physical servo-locked compartment on the robot."""

    slot_id: str
    servo_angle_deg: int
    medicine_name: str = ""
    assigned_patient_id: str = ""
    quantity_remaining: int = 1
    unlocked: bool = False


@dataclass
class DeliveryReceipt:
    """Immutable audit record for each medicine dispensing attempt."""

    task_id: str
    patient_id: str
    slot_id: str
    medicine_name: str
    status: str  # "DISPENSING" | "DELIVERED" | "TIMED_OUT" | "DENIED"
    verified_by: str
    started_at: float
    confirmed_at: Optional[float] = None
    notes: str = ""


class MedicineDispenser:
    """Enforces patient verification before unlocking compartments and tracks delivery confirmation."""

    def __init__(
        self,
        params: Optional[RobotParams] = None,
        patients: Optional[Dict[str, PatientRecord]] = None,
        arduino_bridge: Optional[SerialArduinoBridge] = None,
        log_path: Optional[Path] = None,
    ) -> None:
        self.params = params or RobotParams()
        self.arduino_bridge = arduino_bridge
        self.log_path = Path(log_path) if log_path else None
        self.slots: Dict[str, DispenserSlot] = {
            slot_id: DispenserSlot(slot_id=slot_id, servo_angle_deg=angle)
            for slot_id, angle in self.params.slot_servo_angles.items()
        }
        if patients:
            for patient in patients.values():
                if patient.slot_id in self.slots:
                    slot = self.slots[patient.slot_id]
                    slot.medicine_name = patient.medicine
                    slot.assigned_patient_id = patient.patient_id

        self.active_receipt: Optional[DeliveryReceipt] = None
        self.history: List[DeliveryReceipt] = []

    def dispense(
        self,
        task_id: str,
        patient_id: str,
        slot_id: str,
        patient_verified: bool,
        verified_by: str = "facial_recognition",
    ) -> DeliveryReceipt:
        """Unlock `slot_id` only if patient identity was verified and compartment matches."""
        now = time.time()
        if not patient_verified:
            receipt = DeliveryReceipt(
                task_id=task_id,
                patient_id=patient_id,
                slot_id=slot_id,
                medicine_name="",
                status="DENIED",
                verified_by="unverified",
                started_at=now,
                notes="Blocked dispense: patient identity not verified",
            )
            self._record(receipt)
            return receipt

        slot = self.slots.get(slot_id)
        if slot is None:
            receipt = DeliveryReceipt(
                task_id=task_id,
                patient_id=patient_id,
                slot_id=slot_id,
                medicine_name="",
                status="DENIED",
                verified_by=verified_by,
                started_at=now,
                notes=f"Invalid dispenser slot '{slot_id}'",
            )
            self._record(receipt)
            return receipt

        if slot.assigned_patient_id and slot.assigned_patient_id != patient_id:
            receipt = DeliveryReceipt(
                task_id=task_id,
                patient_id=patient_id,
                slot_id=slot_id,
                medicine_name=slot.medicine_name,
                status="DENIED",
                verified_by=verified_by,
                started_at=now,
                notes=(
                    f"Slot safety mismatch: {slot_id} assigned to {slot.assigned_patient_id}, "
                    f"not {patient_id}"
                ),
            )
            self._record(receipt)
            return receipt

        if slot.quantity_remaining <= 0:
            receipt = DeliveryReceipt(
                task_id=task_id,
                patient_id=patient_id,
                slot_id=slot_id,
                medicine_name=slot.medicine_name,
                status="DENIED",
                verified_by=verified_by,
                started_at=now,
                notes=f"Slot {slot_id} is empty; restock required",
            )
            self._record(receipt)
            return receipt

        slot.unlocked = True
        if self.arduino_bridge is not None:
            self.arduino_bridge.send_command(f"DISPENSE:{slot_id}:{slot.servo_angle_deg}")

        receipt = DeliveryReceipt(
            task_id=task_id,
            patient_id=patient_id,
            slot_id=slot_id,
            medicine_name=slot.medicine_name,
            status="DISPENSING",
            verified_by=verified_by,
            started_at=now,
            notes=f"Compartment {slot_id} unlocked; awaiting pickup confirmation",
        )
        self.active_receipt = receipt
        return receipt

    def confirm_delivery(
        self, task_id: Optional[str] = None, confirmed_by: str = "tray_ir_sensor"
    ) -> Optional[DeliveryReceipt]:
        """Mark active dispense as delivered and re-lock the dispenser tray."""
        if self.active_receipt is None:
            return None
        if task_id and self.active_receipt.task_id != task_id:
            return None

        receipt = self.active_receipt
        slot = self.slots[receipt.slot_id]
        slot.unlocked = False
        slot.quantity_remaining = max(0, slot.quantity_remaining - 1)
        if self.arduino_bridge is not None:
            self.arduino_bridge.send_command(f"LOCK:{receipt.slot_id}")

        receipt.status = "DELIVERED"
        receipt.confirmed_at = time.time()
        receipt.notes = f"Medication collected and confirmed via {confirmed_by}"
        self.active_receipt = None
        self._record(receipt)
        return receipt

    def check_timeout(self, now: Optional[float] = None) -> Optional[DeliveryReceipt]:
        """Re-lock compartment and flag timeout if patient has not collected medication."""
        if self.active_receipt is None:
            return None
        current = now if now is not None else time.time()
        if current - self.active_receipt.started_at < self.params.confirmation_timeout_s:
            return None

        receipt = self.active_receipt
        self.slots[receipt.slot_id].unlocked = False
        if self.arduino_bridge is not None:
            self.arduino_bridge.send_command(f"LOCK:{receipt.slot_id}")
        receipt.status = "TIMED_OUT"
        receipt.notes = "Medication uncollected before timeout; tray re-locked"
        self.active_receipt = None
        self._record(receipt)
        return receipt

    def restock_slot(self, slot_id: str, quantity: int = 1) -> None:
        if slot_id in self.slots:
            self.slots[slot_id].quantity_remaining = max(0, int(quantity))

    def _record(self, receipt: DeliveryReceipt) -> None:
        self.history.append(receipt)
        if self.log_path is not None:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            serialized = [asdict(item) for item in self.history]
            self.log_path.write_text(json.dumps(serialized, indent=2), encoding="utf-8")
