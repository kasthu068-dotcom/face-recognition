from __future__ import annotations

import csv
import os
from collections import defaultdict
from pathlib import Path

import numpy as np

from config import Config
from database import Database
from services.face_recognition import FaceRecognitionService


def process_dataset() -> int:
    manifest: Path = Config.DATASET_MANIFEST
    if not manifest.is_file():
        raise FileNotFoundError(f"Dataset manifest not found: {manifest}")
    service = FaceRecognitionService(Config)
    service._ensure_models_only()
    root = manifest.parent.resolve()
    rows_by_student: dict[str, list[dict[str, str]]] = defaultdict(list)
    with manifest.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    required = {"student_id", "name", "roll_number", "department", "image_filename"}
    if not rows or not required.issubset(rows[0].keys()):
        raise ValueError("Manifest needs columns: student_id,name,roll_number,department,image_filename")
    for number, row in enumerate(rows, start=2):
        filename = (row.get("image_filename") or "").strip()
        if not filename:
            raise ValueError(f"Manifest row {number} is missing image_filename.")
        candidate = (root / filename).resolve()
        if root not in candidate.parents or candidate.suffix.lower() not in {".jpg", ".jpeg", ".png", ".webp"} or not candidate.is_file():
            raise ValueError(f"Manifest row {number} has an invalid image filename.")
        student_id = (row.get("student_id") or "").strip() or f"dataset_{number - 1:02d}"
        name = (row.get("name") or "").strip()
        roll_number = (row.get("roll_number") or "").strip()
        department = (row.get("department") or "").strip()
        rows_by_student[student_id].append({
            "student_id": student_id,
            "name": name,
            "roll_number": roll_number,
            "department": department,
            "image_filename": filename,
            "_path": str(candidate),
        })
    embeddings: list[np.ndarray] = []
    ids: list[str] = []
    db = Database(Config.DATABASE_PATH)
    for student_id, records in rows_by_student.items():
        identities = {(r["name"], r["roll_number"], r["department"]) for r in records}
        if len(identities) != 1:
            raise ValueError(f"Student {student_id} has conflicting metadata rows.")
        name, roll_number, department = next(iter(identities))
        for record in records:
            raw = Path(record["_path"]).read_bytes()
            embedding = service.embed_one_face(raw)
            ids.append(student_id)
            embeddings.append(embedding)
        db.upsert_student(student_id, name, roll_number, department)
    Config.EMBEDDINGS_PATH.parent.mkdir(parents=True, exist_ok=True)
    output = Config.EMBEDDINGS_PATH
    temporary = output.with_suffix(output.suffix + ".tmp.npz")
    np.savez_compressed(temporary, student_ids=np.asarray(ids, dtype=np.str_), embeddings=np.stack(embeddings).astype(np.float32))
    os.replace(temporary, output)
    return len(rows_by_student)


if __name__ == "__main__":
    print(f"Processed {process_dataset()} student(s).")
