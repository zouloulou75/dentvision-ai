"""How often does an anomaly found by YOLO get the right tooth number, on Dev?

Runs both detectors as ``/detect`` does. A detected anomaly is scored when it
matches an expert box (IoU >= 0.5); its number must be the expert's. The numbering
model was selected on some Dev radiographs, so the others are also scored apart.
Needs Ultralytics; run it in the API image (command in docs/09).
"""

from __future__ import annotations

import argparse
import json
import zipfile
from collections import defaultdict
from pathlib import Path

from src.api import detector
from src.api.detector import load_detector, number_teeth, overlap, read_radiograph

RAW = Path("data/raw/dentex")
IMAGES = Path("data/processed/yolo_dataset/images/dev")


def expert_boxes() -> dict[str, list[dict]]:
    """Expert anomalies with their FDI number, by file name."""
    path = RAW / "train_quadrant_enumeration_disease.json"
    document = json.loads(path.read_text(encoding="utf-8"))
    quadrants = {c["id"]: str(c["name"]) for c in document["categories_1"]}
    teeth = {c["id"]: str(c["name"]) for c in document["categories_2"]}
    names = {i["id"]: i["file_name"] for i in document["images"]}
    found = defaultdict(list)
    for a in document["annotations"]:
        fdi = quadrants[a["category_id_1"]] + teeth[a["category_id_2"]]
        box = dict(zip(("x", "y", "width", "height"), a["bbox"]))
        found[names[a["image_id"]]].append({"box": box, "tooth": int(fdi)})
    return found


def used_for_selection() -> set[str]:
    """Radiographs that are also in the tooth numbering subset."""
    with zipfile.ZipFile(RAW / "training_data.zip") as archive:
        infos = [i for i in archive.infolist() if i.filename.endswith(".png")]
    numbering = {
        (i.CRC, i.file_size) for i in infos if "/quadrant_enumeration/" in i.filename
    }
    return {
        Path(i.filename).name
        for i in infos
        if "/quadrant-enumeration-disease/" in i.filename
        and (i.CRC, i.file_size) in numbering
    }


def main() -> int:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description="Tooth number accuracy on Dev.")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    anomalies = load_detector()
    teeth = load_detector("DENTVISION_TEETH_WEIGHTS", detector.DEFAULT_TEETH_WEIGHTS)
    if anomalies is None or teeth is None:
        raise SystemExit("weights or Ultralytics are missing")
    experts, selection = expert_boxes(), used_for_selection()
    counts = {name: {"right": 0, "none": 0, "total": 0} for name in ("all", "unseen")}
    for path in sorted(IMAGES.glob("*.png")):
        image = read_radiograph(path.read_bytes())
        found = number_teeth(
            anomalies.detect(image, 0.25),
            teeth.detect(image, detector.TOOTH_CONFIDENCE),
        )
        for item in found:
            truth = max(
                experts[path.name], key=lambda e: overlap(item["box"], e["box"])
            )
            if overlap(item["box"], truth["box"]) < 0.5:
                continue  # false alarm: there is no expert number to compare with
            for name in ("all",) if path.name in selection else ("all", "unseen"):
                counts[name]["total"] += 1
                counts[name]["right"] += item["tooth"] == truth["tooth"]
                counts[name]["none"] += item["tooth"] is None
    for values in counts.values():
        values["accuracy"] = round(values["right"] / values["total"], 4)
    args.output.write_text(json.dumps(counts, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(counts, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
