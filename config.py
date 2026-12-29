import os
from pathlib import Path

from dotenv import load_dotenv


ROOT = Path(__file__).resolve().parent
load_dotenv(ROOT / ".env")


class Config:
    PORT = int(os.getenv("PORT", "5000"))
    DATABASE_PATH = Path(os.getenv("DATABASE_PATH", str(ROOT / "data" / "attendance.sqlite3")))
    DATASET_MANIFEST = Path(os.getenv("DATASET_MANIFEST", str(ROOT / "datasets" / "students.csv")))
    EMBEDDINGS_PATH = Path(os.getenv("EMBEDDINGS_PATH", str(ROOT / "data" / "face_embeddings.npz")))
    YUNET_MODEL = Path(os.getenv("YUNET_MODEL", str(ROOT / "models" / "face_detection_yunet_2023mar.onnx")))
    SFACE_MODEL = Path(os.getenv("SFACE_MODEL", str(ROOT / "models" / "face_recognition_sface_2021dec.onnx")))
    FACE_THRESHOLD = float(os.getenv("FACE_THRESHOLD", "0.363"))
    FACE_MARGIN = float(os.getenv("FACE_MARGIN", "0.04"))
    DETECTION_THRESHOLD = float(os.getenv("DETECTION_THRESHOLD", "0.68"))
    MAX_FRAME_BYTES = int(os.getenv("MAX_FRAME_BYTES", str(5 * 1024 * 1024)))
