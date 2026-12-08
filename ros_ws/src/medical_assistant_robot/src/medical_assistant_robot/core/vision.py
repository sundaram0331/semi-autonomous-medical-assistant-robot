"""Computer-vision face detection and patient facial recognition module."""

from dataclasses import dataclass
import hashlib
import json
import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class FaceDetection:
    """Detected face bounding box `(x, y, w, h)` and detector score."""

    bbox: Tuple[int, int, int, int]
    confidence: float


@dataclass
class IdentificationResult:
    """Result of patient identity verification from a camera frame."""

    matched: bool
    patient_id: str
    confidence: float
    bbox: Optional[Tuple[int, int, int, int]]
    method: str
    message: str


def _resolve_cascade_path(explicit_path: Optional[str] = None) -> Optional[Path]:
    candidates = []
    if explicit_path:
        candidates.append(Path(explicit_path))
    data_dir = getattr(getattr(cv2, "data", None), "haarcascades", "")
    if data_dir:
        candidates.append(Path(data_dir) / "haarcascade_frontalface_default.xml")
    candidates.extend(
        [
            Path("/usr/share/opencv4/haarcascades/haarcascade_frontalface_default.xml"),
            Path("/usr/share/opencv/haarcascades/haarcascade_frontalface_default.xml"),
        ]
    )
    for path in candidates:
        if path.is_file():
            return path
    return None


class FaceDetector:
    """Detects faces using YuNet, Haar Cascade, or OpenCV structural fallback."""

    def __init__(
        self,
        cascade_path: Optional[str] = None,
        yunet_model_path: Optional[str] = None,
    ) -> None:
        self._yunet = None
        self._cascade = None
        self.backend = "structural_cv"

        if yunet_model_path and Path(yunet_model_path).is_file() and hasattr(cv2, "FaceDetectorYN"):
            self._yunet = cv2.FaceDetectorYN.create(yunet_model_path, "", (320, 240), 0.6, 0.3, 10)
            self.backend = "yunet"
            return

        resolved_cascade = _resolve_cascade_path(cascade_path)
        if resolved_cascade is not None:
            cascade = cv2.CascadeClassifier(str(resolved_cascade))
            if not cascade.empty():
                self._cascade = cascade
                self.backend = "haar_cascade"

    def detect(self, bgr_image: np.ndarray) -> List[FaceDetection]:
        """Return detected faces sorted from largest area to smallest."""
        if bgr_image is None or bgr_image.size == 0:
            return []

        if self._yunet is not None:
            h, w = bgr_image.shape[:2]
            self._yunet.setInputSize((w, h))
            _, faces = self._yunet.detect(bgr_image)
            if faces is not None and len(faces) > 0:
                results = [
                    FaceDetection((int(f[0]), int(f[1]), int(f[2]), int(f[3])), float(f[-1]))
                    for f in faces
                ]
                return sorted(results, key=lambda d: d.bbox[2] * d.bbox[3], reverse=True)

        if self._cascade is not None:
            gray = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2GRAY)
            rects = self._cascade.detectMultiScale(
                gray, scaleFactor=1.15, minNeighbors=5, minSize=(40, 40)
            )
            if len(rects) > 0:
                results = [
                    FaceDetection((int(x), int(y), int(w), int(h)), 0.90)
                    for (x, y, w, h) in rects
                ]
                return sorted(results, key=lambda d: d.bbox[2] * d.bbox[3], reverse=True)

        return self._detect_structural_fallback(bgr_image)

    def _detect_structural_fallback(self, bgr_image: np.ndarray) -> List[FaceDetection]:
        """Locate prominent facial region via foreground contrast, skin tone, and edge structure."""
        h, w = bgr_image.shape[:2]
        gray = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2GRAY)
        if float(np.std(gray)) < 8.0:
            return []

        # Estimate border background color and isolate foreground silhouette.
        border_pixels = np.concatenate(
            [bgr_image[0, :, :], bgr_image[-1, :, :], bgr_image[:, 0, :], bgr_image[:, -1, :]],
            axis=0,
        )
        bg_color = np.median(border_pixels, axis=0)
        diff = np.linalg.norm(bgr_image.astype(np.float32) - bg_color.astype(np.float32), axis=2)
        fg_mask = (diff > 18.0).astype(np.uint8) * 255

        ycrcb = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2YCrCb)
        skin_mask = cv2.inRange(ycrcb, (20, 132, 76), (250, 180, 134))
        combined = cv2.bitwise_or(fg_mask, skin_mask)
        kernel = np.ones((5, 5), np.uint8)
        combined = cv2.morphologyEx(combined, cv2.MORPH_CLOSE, kernel)

        contours, _ = cv2.findContours(combined, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        best_det: Optional[FaceDetection] = None
        best_area = 0.0
        min_area = 0.03 * h * w

        for cnt in contours:
            x, y, bw, bh = cv2.boundingRect(cnt)
            area = float(bw * bh)
            aspect = bw / max(1.0, float(bh))
            if area < min_area or not (0.45 <= aspect <= 1.75):
                continue
            roi = gray[y : y + bh, x : x + bw]
            if float(np.std(roi)) < 12.0:
                continue
            if area > best_area:
                best_area = area
                best_det = FaceDetection((x, y, bw, bh), 0.78)

        if best_det is not None:
            return [best_det]

        # Final fallback for tightly cropped webcam frames with internal facial contrast.
        edges = cv2.Canny(gray, 50, 140)
        if float(np.mean(edges > 0)) > 0.03:
            cw, ch = int(w * 0.6), int(h * 0.7)
            cx, cy = (w - cw) // 2, (h - ch) // 2
            return [FaceDetection((cx, cy, cw, ch), 0.65)]
        return []


class PatientFaceRecognizer:
    """Extracts illumination-normalized spatial LBP + gradient embeddings for patient ID."""

    def __init__(
        self,
        db_dir: Optional[Path] = None,
        threshold: float = 0.72,
        detector: Optional[FaceDetector] = None,
    ) -> None:
        self.threshold = float(threshold)
        self.detector = detector or FaceDetector()
        self.db_dir = Path(db_dir) if db_dir else None
        self._templates: Dict[str, np.ndarray] = {}
        if self.db_dir is not None:
            self.load_database()

    @staticmethod
    def _compute_lbp(gray_96: np.ndarray) -> np.ndarray:
        """Compute 8-neighbor Local Binary Pattern map (border excluded)."""
        center = gray_96[1:-1, 1:-1]
        neighbors = [
            gray_96[:-2, :-2],
            gray_96[:-2, 1:-1],
            gray_96[:-2, 2:],
            gray_96[1:-1, 2:],
            gray_96[2:, 2:],
            gray_96[2:, 1:-1],
            gray_96[2:, :-2],
            gray_96[1:-1, :-2],
        ]
        lbp = np.zeros_like(center, dtype=np.uint8)
        for bit, nbr in enumerate(neighbors):
            lbp |= ((nbr >= center).astype(np.uint8) << bit)
        return lbp

    @staticmethod
    def _zero_center_l2(vec: np.ndarray) -> np.ndarray:
        centered = vec.astype(np.float32) - float(np.mean(vec))
        norm = float(np.linalg.norm(centered))
        if norm < 1e-6:
            return np.zeros_like(centered, dtype=np.float32)
        return centered / norm

    def extract_embedding(self, bgr_image: np.ndarray, bbox: Tuple[int, int, int, int]) -> np.ndarray:
        """Compute L2-normalized facial descriptor inside `bbox`."""
        x, y, w, h = bbox
        img_h, img_w = bgr_image.shape[:2]
        x0, y0 = max(0, x), max(0, y)
        x1, y1 = min(img_w, x + w), min(img_h, y + h)
        crop = bgr_image[y0:y1, x0:x1]
        if crop.size == 0:
            return np.zeros(768, dtype=np.float32)

        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        resized = cv2.resize(gray, (96, 96), interpolation=cv2.INTER_AREA)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4))
        norm_gray = clahe.apply(resized)

        # 4x4 spatial cells of 16-bin quantized LBP histograms -> 256 dims.
        lbp = self._compute_lbp(norm_gray)
        cell_h, cell_w = lbp.shape[0] // 4, lbp.shape[1] // 4
        lbp_chunks = []
        for r in range(4):
            for c in range(4):
                patch = lbp[r * cell_h : (r + 1) * cell_h, c * cell_w : (c + 1) * cell_w]
                hist, _ = np.histogram(patch, bins=16, range=(0, 256))
                lbp_chunks.append(self._zero_center_l2(hist.astype(np.float32)))
        lbp_vec = np.concatenate(lbp_chunks)

        # 16x16 global intensity + Sobel edge magnitude -> 512 dims.
        small = cv2.resize(norm_gray, (16, 16), interpolation=cv2.INTER_AREA).astype(np.float32)
        gx = cv2.Sobel(norm_gray, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(norm_gray, cv2.CV_32F, 0, 1, ksize=3)
        grad = cv2.resize(cv2.magnitude(gx, gy), (16, 16), interpolation=cv2.INTER_AREA)

        app_vec = self._zero_center_l2(small.flatten())
        grad_vec = self._zero_center_l2(grad.flatten())
        combined = np.concatenate([0.50 * lbp_vec, 0.55 * app_vec, 0.45 * grad_vec])
        norm = float(np.linalg.norm(combined))
        return (combined / norm).astype(np.float32) if norm > 1e-6 else combined.astype(np.float32)

    def enroll_patient(self, patient_id: str, bgr_images: List[np.ndarray]) -> int:
        """Enroll one or more sample images for `patient_id` and persist template."""
        embeddings: List[np.ndarray] = []
        for img in bgr_images:
            detections = self.detector.detect(img)
            if not detections:
                continue
            embeddings.append(self.extract_embedding(img, detections[0].bbox))

        if not embeddings:
            raise ValueError(f"No detectable face found in enrollment images for {patient_id}")

        centroid = np.mean(np.stack(embeddings, axis=0), axis=0).astype(np.float32)
        norm = float(np.linalg.norm(centroid))
        if norm > 1e-6:
            centroid /= norm
        self._templates[patient_id] = centroid
        if self.db_dir is not None:
            self.save_database()
        return len(embeddings)

    def enrolled_patient_ids(self) -> List[str]:
        return sorted(self._templates.keys())

    def save_database(self) -> None:
        if self.db_dir is None:
            return
        self.db_dir.mkdir(parents=True, exist_ok=True)
        npz_path = self.db_dir / "embeddings.npz"
        np.savez(npz_path, **self._templates)
        manifest = {"patients": self.enrolled_patient_ids(), "threshold": self.threshold}
        (self.db_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    def load_database(self) -> None:
        if self.db_dir is None:
            return
        npz_path = self.db_dir / "embeddings.npz"
        if npz_path.is_file():
            with np.load(npz_path) as data:
                self._templates = {key: data[key].astype(np.float32) for key in data.files}

    def identify(
        self,
        bgr_image: np.ndarray,
        expected_patient_id: Optional[str] = None,
    ) -> IdentificationResult:
        """Detect face and verify against enrolled patient templates."""
        detections = self.detector.detect(bgr_image)
        if not detections:
            return IdentificationResult(
                matched=False,
                patient_id="UNKNOWN",
                confidence=0.0,
                bbox=None,
                method=self.detector.backend,
                message="No face detected in camera frame",
            )

        if not self._templates:
            return IdentificationResult(
                matched=False,
                patient_id="UNKNOWN",
                confidence=0.0,
                bbox=detections[0].bbox,
                method=self.detector.backend,
                message="Face database is empty; enroll patients first",
            )

        best_bbox = detections[0].bbox
        probe = self.extract_embedding(bgr_image, best_bbox)
        scores = {
            pid: max(0.0, float(np.dot(probe, tmpl)))
            for pid, tmpl in self._templates.items()
        }
        best_pid = max(scores, key=scores.get)
        best_score = scores[best_pid]

        if best_score < self.threshold:
            return IdentificationResult(
                matched=False,
                patient_id="UNKNOWN",
                confidence=round(best_score, 4),
                bbox=best_bbox,
                method=self.detector.backend,
                message=f"Face confidence {best_score:.2f} below threshold {self.threshold:.2f}",
            )

        if expected_patient_id and best_pid != expected_patient_id:
            return IdentificationResult(
                matched=False,
                patient_id=best_pid,
                confidence=round(best_score, 4),
                bbox=best_bbox,
                method=self.detector.backend,
                message=(
                    f"Identity mismatch: recognized {best_pid}, "
                    f"expected {expected_patient_id}"
                ),
            )

        return IdentificationResult(
            matched=True,
            patient_id=best_pid,
            confidence=round(best_score, 4),
            bbox=best_bbox,
            method=self.detector.backend,
            message=f"Verified patient {best_pid} (score={best_score:.2f})",
        )


def generate_synthetic_face(
    seed_id: str, size: Tuple[int, int] = (200, 200), jitter: int = 0
) -> np.ndarray:
    """Create a deterministic synthetic facial portrait for offline testing and simulation."""
    digest = hashlib.sha256(seed_id.encode("utf-8")).digest()
    rng_seed = int.from_bytes(digest[:4], "big")
    rng = np.random.default_rng(rng_seed)

    h, w = size
    img = np.full((h, w, 3), 236, dtype=np.uint8)
    cx = w // 2 + (jitter % 3 - 1) * 2
    cy = h // 2 + ((jitter // 3) % 3 - 1) * 2

    face_rx = int(w * rng.uniform(0.24, 0.30))
    face_ry = int(h * rng.uniform(0.30, 0.36))
    skin = (
        int(rng.integers(125, 185)),
        int(rng.integers(150, 205)),
        int(rng.integers(180, 235)),
    )
    hair_color = (
        int(rng.integers(20, 90)),
        int(rng.integers(20, 85)),
        int(rng.integers(25, 95)),
    )

    # Hair crown + face oval.
    hair_style = int(rng.integers(0, 3))
    if hair_style == 0:
        cv2.ellipse(img, (cx, cy - int(face_ry * 0.28)), (face_rx + 8, int(face_ry * 0.85)), 0, 180, 360, hair_color, -1)
    elif hair_style == 1:
        cv2.rectangle(img, (cx - face_rx - 6, cy - face_ry - 8), (cx + face_rx + 6, cy + int(face_ry * 0.3)), hair_color, -1)
    else:
        cv2.circle(img, (cx, cy - int(face_ry * 0.25)), face_rx + 10, hair_color, -1)

    cv2.ellipse(img, (cx, cy), (face_rx, face_ry), 0, 0, 360, skin, -1)

    # Eyes & eyebrows.
    eye_dx = int(face_rx * rng.uniform(0.36, 0.48))
    eye_y = cy - int(face_ry * rng.uniform(0.14, 0.24))
    eye_r = int(rng.integers(5, 9))
    cv2.circle(img, (cx - eye_dx, eye_y), eye_r + 2, (245, 245, 245), -1)
    cv2.circle(img, (cx + eye_dx, eye_y), eye_r + 2, (245, 245, 245), -1)
    cv2.circle(img, (cx - eye_dx, eye_y), max(3, eye_r - 2), (35, 35, 45), -1)
    cv2.circle(img, (cx + eye_dx, eye_y), max(3, eye_r - 2), (35, 35, 45), -1)

    brow_thick = int(rng.integers(2, 5))
    brow_y = eye_y - eye_r - int(rng.integers(5, 10))
    cv2.line(img, (cx - eye_dx - 10, brow_y), (cx - eye_dx + 10, brow_y - 2), hair_color, brow_thick)
    cv2.line(img, (cx + eye_dx - 10, brow_y - 2), (cx + eye_dx + 10, brow_y), hair_color, brow_thick)

    # Optional glasses frame as strong identity feature.
    if int(rng.integers(0, 2)) == 1:
        cv2.rectangle(img, (cx - eye_dx - 14, eye_y - 10), (cx - eye_dx + 14, eye_y + 10), (40, 40, 40), 2)
        cv2.rectangle(img, (cx + eye_dx - 14, eye_y - 10), (cx + eye_dx + 14, eye_y + 10), (40, 40, 40), 2)
        cv2.line(img, (cx - eye_dx + 14, eye_y), (cx + eye_dx - 14, eye_y), (40, 40, 40), 2)

    # Nose bridge & mouth.
    nose_h = int(face_ry * rng.uniform(0.24, 0.36))
    nose_w = int(rng.integers(4, 9))
    nose_pts = np.array([[cx, eye_y + 6], [cx - nose_w, eye_y + nose_h], [cx + nose_w, eye_y + nose_h]])
    cv2.polylines(img, [nose_pts], False, (95, 80, 75), 2)

    mouth_y = cy + int(face_ry * rng.uniform(0.36, 0.48))
    mouth_w = int(face_rx * rng.uniform(0.28, 0.45))
    mouth_curve = int(rng.integers(4, 12))
    cv2.ellipse(img, (cx, mouth_y), (mouth_w, mouth_curve), 0, 10, 170, (70, 55, 145), 3)

    if jitter != 0:
        brightness = ((jitter % 5) - 2) * 5
        img = np.clip(img.astype(np.int16) + brightness, 0, 255).astype(np.uint8)
    return img
