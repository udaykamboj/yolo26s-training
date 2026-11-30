"""Validate YOLO labels, split by generated set, and create a shareable ZIP."""

import argparse
import json
import random
import shutil
import tempfile
import zipfile
import sys
from pathlib import Path

from portability.config import ROOT, paths, read_config, resolve

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="Legacy synthetic export with images/, labels/, sets/. Omit all arguments to prepare existing data/.")
    parser.add_argument("--output", type=Path, default=Path("processed Data/fuel-yolo-dataset.zip"))
    args = parser.parse_args()
    source = resolve(args.source)
    output = resolve(args.output)
    processed = paths(read_config())['processed']
    if processed not in output.parents:
        raise SystemExit(f"Dataset exports must be written inside {processed}; data/ is read-only.")
    image_dir, label_dir = source / "images", source / "labels"
    sets_dir = source / "sets"
    if not image_dir.is_dir() or not label_dir.is_dir() or not sets_dir.is_dir():
        raise SystemExit(f"Expected images/, labels/, and sets/ under {source}")

    images = {p.stem: p for p in image_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES}
    labels = {p.stem: p for p in label_dir.glob("*.txt")}
    if not images:
        raise SystemExit("No PNG/JPG images found")
    missing_labels = sorted(set(images) - set(labels))
    missing_images = sorted(set(labels) - set(images))
    if missing_labels or missing_images:
        raise SystemExit(f"Unpaired files: {len(missing_labels)} images lack labels; {len(missing_images)} labels lack images")

    frame_set = {}
    for path in sets_dir.glob("*.json"):
        entry = json.loads(path.read_text(encoding="utf-8"))
        first, last = int(entry["first_frame"]), int(entry["last_frame"])
        for frame in range(first, last + 1):
            frame_set[f"frame_{frame:04d}"] = entry["set_id"]
    if set(images) - set(frame_set):
        raise SystemExit("Some image names do not map to a frame range in sets/*.json")

    for stem, path in labels.items():
        for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            parts = line.split()
            if len(parts) != 5:
                raise SystemExit(f"{path.name}:{line_no}: expected 5 YOLO HBB values, got {len(parts)}")
            try:
                cls, cx, cy, width, height = map(float, parts)
            except ValueError as exc:
                raise SystemExit(f"{path.name}:{line_no}: non-numeric YOLO label") from exc
            if cls != 0 or not (0 <= cx <= 1 and 0 <= cy <= 1 and 0 < width <= 1 and 0 < height <= 1):
                raise SystemExit(f"{path.name}:{line_no}: invalid one-class normalized HBB label")

    groups = sorted(set(frame_set[stem] for stem in images))
    random.Random(26).shuffle(groups)
    if len(groups) < 3:
        raise SystemExit("Need at least 3 independent sets to create train/val/test splits")
    n_test = max(1, round(len(groups) * 0.1))
    n_val = max(1, round(len(groups) * 0.1))
    test_groups = set(groups[:n_test])
    val_groups = set(groups[n_test:n_test + n_val])
    splits = {
        stem: "test" if frame_set[stem] in test_groups else "val" if frame_set[stem] in val_groups else "train"
        for stem in images
    }

    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="yolo26s-", dir=processed) as temp:
        root = Path(temp) / "fuel-yolo-dataset"
        for split in ("train", "val", "test"):
            (root / "images" / split).mkdir(parents=True)
            (root / "labels" / split).mkdir(parents=True)
        for stem, image in images.items():
            split = splits[stem]
            shutil.copy2(image, root / "images" / split / image.name)
            shutil.copy2(labels[stem], root / "labels" / split / f"{stem}.txt")
        (root / "data.yaml").write_text(
            "path: .\ntrain: images/train\nval: images/val\ntest: images/test\nnames:\n  0: fuel\n",
            encoding="utf-8",
        )
        with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=1) as archive:
            for path in root.rglob("*"):
                if path.is_file():
                    archive.write(path, path.relative_to(root.parent))
    counts = {split: sum(which == split for which in splits.values()) for split in ("train", "val", "test")}
    print(f"Validated {len(images)} image/label pairs; created {output}")
    print("Images by split: " + ", ".join(f"{key}={value}" for key, value in counts.items()))


if __name__ == "__main__":
    if len(sys.argv) == 1:
        from portable import main as portable_main
        raise SystemExit(portable_main(['--prepare-only']))
    main()
