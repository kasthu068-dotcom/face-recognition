from __future__ import annotations

import os
from pathlib import Path

import cv2
import numpy as np


class RecognitionUnavailable(RuntimeError):
    pass


class FaceRecognitionService:
    """OpenCV YuNet face detection + pretrained SFace embeddings."""

    def __init__(self, config):
        self.config = config
        self.detector = None
        self.face_model = None
        self._references: list[tuple[str, np.ndarray]] = []
        self._references_mtime: float | None = None
        self.status_message = "Recognition models or enrolled face data are not ready."

    @property
    def ready(self) -> bool:
        return (self.config.YUNET_MODEL.is_file() and self.config.SFACE_MODEL.is_file()
            and self.config.EMBEDDINGS_PATH.is_file())

    def _ensure_loaded(self) -> None:
        self._ensure_models_only()
        if not self.config.EMBEDDINGS_PATH.is_file():
            raise RecognitionUnavailable("No face references are processed yet. Complete datasets/students.csv and run scripts/process_dataset.py.")
        mtime = self.config.EMBEDDINGS_PATH.stat().st_mtime
        if self._references_mtime != mtime:
            try:
                with np.load(self.config.EMBEDDINGS_PATH, allow_pickle=False) as data:
                    ids = data["student_ids"].astype(str)
                    vectors = data["embeddings"].astype(np.float32)
                if len(ids) == 0 or vectors.ndim != 2 or len(ids) != len(vectors):
                    raise ValueError("empty or inconsistent embedding index")
                self._references = [(sid, self._normalize(vec)) for sid, vec in zip(ids, vectors)]
                self._references_mtime = mtime
            except (OSError, KeyError, ValueError) as exc:
                raise RecognitionUnavailable("Face reference index is invalid; rerun scripts/process_dataset.py.") from exc
        self.status_message = "Ready"

    @staticmethod
    def _normalize(vector: np.ndarray) -> np.ndarray:
        vec = np.asarray(vector, dtype=np.float32).reshape(-1)
        norm = float(np.linalg.norm(vec))
        if norm <= 1e-12:
            raise ValueError("Invalid empty face embedding")
        return vec / norm

    def _decode_and_detect(self, raw: bytes) -> tuple[np.ndarray, np.ndarray]:
        image = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
        if image is None or image.size == 0:
            raise ValueError("Could not decode the submitted image frame.")
        height, width = image.shape[:2]
        if width < 100 or height < 100 or width * height > 12_000_000:
            raise ValueError("The camera frame has an unsupported size.")
        self.detector.setInputSize((width, height))
        _, faces = self.detector.detect(image)
        return image, faces if faces is not None else np.empty((0, 15), dtype=np.float32)

    def _embedding(self, image: np.ndarray, face: np.ndarray) -> np.ndarray:
        aligned = self.face_model.alignCrop(image, face)
        feature = self.face_model.feature(aligned)
        return self._normalize(feature)

    def recognize(self, raw: bytes) -> dict:
        self._ensure_loaded()
        try:
            image, faces = self._decode_and_detect(raw)
        except ValueError as exc:
            return {"status": "error", "message": str(exc)}
        if len(faces) == 0:
            return {"status": "no_face", "message": "NO FACE DETECTED"}
        if len(faces) > 1:
            return {"status": "multiple_faces", "message": "MULTIPLE FACES DETECTED"}
        try:
            probe = self._embedding(image, faces[0])
        except (cv2.error, ValueError) as exc:
            return {"status": "error", "message": "Could not create a reliable face embedding from this frame."}
        best_by_student: dict[str, float] = {}
        for student_id, reference in self._references:
            similarity = float(np.dot(probe, reference))
            best_by_student[student_id] = max(similarity, best_by_student.get(student_id, -1.0))
        ranked = sorted(best_by_student.items(), key=lambda pair: pair[1], reverse=True)
        if not ranked or ranked[0][1] < self.config.FACE_THRESHOLD:
            return {"status": "not_recognized", "message": "NOT RECOGNIZED"}
        if (
            len(ranked) > 1
            and ranked[0][1] - ranked[1][1] < self.config.FACE_MARGIN
            and not (ranked[0][0].startswith("dataset_") and ranked[1][0].startswith("dataset_"))
        ):
            return {"status": "not_recognized", "message": "NOT RECOGNIZED"}
        return {"status": "recognized", "message": "FACE RECOGNIZED SUCCESSFULLY!", "studentId": ranked[0][0], "confidence": round(ranked[0][1], 4)}

    def embed_one_face(self, raw: bytes) -> np.ndarray:
        self._ensure_models_only()
        try:
            image, faces = self._decode_and_detect(raw)
        except ValueError as exc:
            raise ValueError(str(exc)) from exc
        if len(faces) != 1:
            raise ValueError("Enrollment requires exactly one detectable face in the image.")
        return self._embedding(image, faces[0])

    def _ensure_models_only(self) -> None:
        if not self.config.YUNET_MODEL.is_file() or not self.config.SFACE_MODEL.is_file():
            raise RecognitionUnavailable("Face models are missing. Run scripts/fetch_models.py first.")
        if self.detector is None:
            try:
                score_threshold = getattr(self.config, "DETECTION_THRESHOLD", 0.6)
                self.detector = cv2.FaceDetectorYN.create(str(self.config.YUNET_MODEL), "", (320, 320), score_threshold, 0.3, 5000)
                self.face_model = cv2.FaceRecognizerSF.create(str(self.config.SFACE_MODEL), "")
            except (cv2.error, AttributeError) as exc:
                raise RecognitionUnavailable("Could not load YuNet/SFace models.") from exc

    def store_enrollment(self, student_id: str, embedding: np.ndarray) -> None:
        path: Path = self.config.EMBEDDINGS_PATH
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.is_file() and (not self._references or self._references_mtime != path.stat().st_mtime):
            try:
                with np.load(path, allow_pickle=False) as data:
                    ids = data["student_ids"].astype(str)
                    vectors = data["embeddings"].astype(np.float32)
                self._references = [(sid, self._normalize(vec)) for sid, vec in zip(ids, vectors)]
                self._references_mtime = path.stat().st_mtime
            except (OSError, KeyError, ValueError) as exc:
                raise RecognitionUnavailable("Existing face reference index is invalid; rebuild it before enrollment.") from exc
        pairs = list(self._references)
        pairs = [(sid, vec) for sid, vec in pairs if sid != student_id]
        pairs.append((student_id, self._normalize(embedding)))
        ids = np.asarray([sid for sid, _ in pairs], dtype=np.str_)
        vectors = np.stack([vec for _, vec in pairs]).astype(np.float32)
        temporary = path.with_suffix(path.suffix + ".tmp.npz")
        np.savez_compressed(temporary, student_ids=ids, embeddings=vectors)
        os.replace(temporary, path)
        self._references = pairs
        self._references_mtime = path.stat().st_mtime
