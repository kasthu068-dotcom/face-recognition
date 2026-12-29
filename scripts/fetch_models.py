from __future__ import annotations

import os
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from config import Config

MODELS = {
    Config.YUNET_MODEL: "https://github.com/opencv/opencv_zoo/raw/refs/heads/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx",
    Config.SFACE_MODEL: "https://github.com/opencv/opencv_zoo/raw/refs/heads/main/models/face_recognition_sface/face_recognition_sface_2021dec.onnx",
}


def main() -> None:
    for destination, url in MODELS.items():
        if destination.is_file() and destination.stat().st_size > 100_000:
            print(f"Already present: {destination.name}")
            continue
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_suffix(destination.suffix + ".download")
        print(f"Downloading {destination.name} from the OpenCV Zoo...")
        request = urllib.request.Request(url, headers={"User-Agent": "StudentAttendanceSetup/1.0"})
        try:
            with urllib.request.urlopen(request, timeout=90) as response, temporary.open("wb") as output:
                total = 0
                while chunk := response.read(1024 * 1024):
                    total += len(chunk)
                    if total > 100_000_000:
                        raise ValueError("Model download exceeded 100 MB.")
                    output.write(chunk)
            if total < 100_000:
                raise ValueError("Downloaded file is unexpectedly small; refusing to install it.")
            os.replace(temporary, destination)
            print(f"Saved {destination.name} ({total / 1_000_000:.1f} MB)")
        finally:
            temporary.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
