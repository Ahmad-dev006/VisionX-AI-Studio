import csv
import json
from pathlib import Path

import numpy as np


OUTPUT_DIR = Path(__file__).resolve().parents[2] / "outputs" / "benchmarks"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def save_csv(filename, rows):
    path = OUTPUT_DIR / filename
    rows = list(rows)
    if not rows:
        raise ValueError("No benchmark rows to export.")
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    return path


def save_json(filename, payload):
    path = OUTPUT_DIR / filename

    def serialize(value):
        if isinstance(value, np.ndarray):
            return value.tolist()
        if isinstance(value, np.generic):
            return value.item()
        if isinstance(value, dict):
            return {key: serialize(item) for key, item in value.items()}
        if isinstance(value, (list, tuple)):
            return [serialize(item) for item in value]
        return value

    with path.open("w", encoding="utf-8") as handle:
        json.dump(serialize(payload), handle, indent=2, ensure_ascii=False)
    return path
