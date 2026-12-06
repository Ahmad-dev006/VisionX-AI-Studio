from pathlib import Path

import requests
from ultralytics import YOLO


PROJECT_ROOT = Path(__file__).resolve().parents[2]
WEIGHTS_DIR = PROJECT_ROOT / "models" / "pretrained"
WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)
WEIGHT_PATH = WEIGHTS_DIR / "yolov8n.pt"
OFFICIAL_URL = "https://github.com/ultralytics/assets/releases/download/v8.4.0/yolov8n.pt"


def weight_status():
    if not WEIGHT_PATH.exists():
        return False
    if WEIGHT_PATH.stat().st_size < 1_000_000:
        return False
    return True


def download_weights(timeout=180):
    if weight_status():
        return WEIGHT_PATH

    temporary = WEIGHT_PATH.with_suffix(".download")
    temporary.unlink(missing_ok=True)

    try:
        with requests.get(OFFICIAL_URL, stream=True, timeout=timeout) as response:
            response.raise_for_status()
            with temporary.open("wb") as output:
                for chunk in response.iter_content(chunk_size=1024 * 1024):
                    if chunk:
                        output.write(chunk)
        if temporary.stat().st_size < 1_000_000:
            raise RuntimeError("Downloaded YOLO weight file is unexpectedly small.")

        # Verify and only publish the weight file after Ultralytics accepts it.
        temporary.replace(WEIGHT_PATH)
        try:
            YOLO(str(WEIGHT_PATH)).to("cpu")
        except Exception:
            WEIGHT_PATH.unlink(missing_ok=True)
            raise
        return WEIGHT_PATH
    except Exception:
        temporary.unlink(missing_ok=True)
        raise
