from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from services.dataset_processor import process_dataset


if __name__ == "__main__":
    try:
        count = process_dataset()
    except Exception as exc:
        raise SystemExit(f"Dataset processing failed: {exc}") from exc
    print(f"Processed face references for {count} student(s).")
