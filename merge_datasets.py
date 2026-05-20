#!/usr/bin/env python3
"""
Merge multiple Roboflow YOLOv8 datasets under ./dataset/ into a single
single-class cricket-ball dataset at ./dataset/merged/.

Rules:
- Any class whose name matches BALL_REGEX (e.g. "ball", "bola", "Cricket Ball",
  "cricketBall", "cricket-balls") is remapped to class 0.
- Any other class (e.g. "dog", "-", "1", "2", "undefined", "0") is DROPPED:
  its annotation lines are removed from label files.
- Images are copied with filenames prefixed by their source dataset name to
  avoid collisions.
- Splits are kept separate: train -> train, valid -> valid, test -> test.

Usage:
  python merge_datasets.py --dry-run        # print the plan, copy nothing
  python merge_datasets.py                  # run the merge (drop junk classes)
  python merge_datasets.py --keep-all       # remap EVERY annotation to class 0
                                            # (use when you've verified all boxes
                                            # are around balls, regardless of name)
  python merge_datasets.py --clean          # wipe dataset/merged first, then run
"""

import argparse
import re
import shutil
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent
DATASET_ROOT = ROOT / "dataset"
OUTPUT_ROOT = DATASET_ROOT / "merged"
ROOT_DATA_YAML = ROOT / "data.yaml"  # fallback for the existing cricket_ball dataset

# A class is treated as "ball" iff its name (case-insensitive) matches this.
BALL_REGEX = re.compile(r"ball|bola", re.IGNORECASE)

SPLITS = ["train", "valid", "test"]
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def find_datasets(dataset_root: Path) -> list[Path]:
    """A dataset = any directory containing a train/images subfolder."""
    out: list[Path] = []
    for train_images in sorted(dataset_root.rglob("train/images")):
        ds_dir = train_images.parent.parent
        # Skip merged output
        if OUTPUT_ROOT in [ds_dir, *ds_dir.parents]:
            continue
        if ds_dir not in out:
            out.append(ds_dir)
    return out


def resolve_data_yaml(ds_dir: Path) -> Path | None:
    """Find the data.yaml for a dataset: in the dir itself, its parent, or the root fallback."""
    for p in (ds_dir / "data.yaml", ds_dir.parent / "data.yaml", ROOT_DATA_YAML):
        if p.exists():
            return p
    return None


def load_names(yaml_path: Path):
    with open(yaml_path) as f:
        cfg = yaml.safe_load(f)
    return cfg.get("names")


def build_class_map(names, keep_all: bool = False) -> dict[int, int | None]:
    """For each old class id, return new id (0) if it's a ball, else None (drop).

    If keep_all=True, every class is remapped to 0 regardless of its name.
    """
    if isinstance(names, dict):
        items = sorted((int(k), v) for k, v in names.items())
    else:
        items = list(enumerate(names))
    mapping: dict[int, int | None] = {}
    for idx, name in items:
        if keep_all:
            mapping[int(idx)] = 0
        else:
            mapping[int(idx)] = 0 if BALL_REGEX.search(str(name)) else None
    return mapping


def print_class_plan(ds_dir: Path, names, class_map: dict[int, int | None]) -> None:
    print(f"  {ds_dir.relative_to(DATASET_ROOT)}")
    if isinstance(names, dict):
        items = sorted((int(k), v) for k, v in names.items())
    else:
        items = list(enumerate(names))
    for idx, name in items:
        verdict = "-> class 0 (ball)" if class_map[int(idx)] == 0 else "-> DROP"
        print(f"      [{idx}] {name!r}  {verdict}")
    print()


def sanitize_prefix(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", name).strip("_")


def remap_label_file(src: Path, dst: Path, class_map: dict[int, int | None]) -> tuple[int, int]:
    """Rewrite a YOLO label file with remapped class ids. Returns (kept, dropped)."""
    kept_lines: list[str] = []
    dropped = 0
    if src.exists():
        for line in src.read_text().splitlines():
            line = line.strip()
            if not line:
                continue
            parts = line.split()
            try:
                old_id = int(parts[0])
            except ValueError:
                continue
            new_id = class_map.get(old_id)
            if new_id is None:
                dropped += 1
                continue
            parts[0] = str(new_id)
            kept_lines.append(" ".join(parts))
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(("\n".join(kept_lines) + "\n") if kept_lines else "")
    return len(kept_lines), dropped


def process_dataset(ds_dir: Path, class_map: dict[int, int | None], out_root: Path) -> dict[str, int]:
    prefix = sanitize_prefix(ds_dir.relative_to(DATASET_ROOT).as_posix().replace("/", "__"))
    totals = {"images_copied": 0, "boxes_kept": 0, "boxes_dropped": 0, "empty_labels": 0}

    for split in SPLITS:
        img_dir = ds_dir / split / "images"
        lbl_dir = ds_dir / split / "labels"
        if not img_dir.is_dir():
            continue

        out_img_dir = out_root / split / "images"
        out_lbl_dir = out_root / split / "labels"
        out_img_dir.mkdir(parents=True, exist_ok=True)
        out_lbl_dir.mkdir(parents=True, exist_ok=True)

        for img_path in sorted(img_dir.iterdir()):
            if img_path.suffix.lower() not in IMG_EXTS:
                continue
            new_stem = f"{prefix}__{img_path.stem}"
            new_img = out_img_dir / (new_stem + img_path.suffix.lower())
            new_lbl = out_lbl_dir / (new_stem + ".txt")
            src_lbl = lbl_dir / (img_path.stem + ".txt")

            shutil.copy2(img_path, new_img)
            kept, dropped = remap_label_file(src_lbl, new_lbl, class_map)

            totals["images_copied"] += 1
            totals["boxes_kept"] += kept
            totals["boxes_dropped"] += dropped
            if kept == 0:
                totals["empty_labels"] += 1
    return totals


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", default=str(OUTPUT_ROOT), help="output directory")
    p.add_argument("--dry-run", action="store_true", help="show the plan only, copy nothing")
    p.add_argument("--clean", action="store_true", help="delete the output dir before writing")
    p.add_argument(
        "--keep-all",
        action="store_true",
        help="remap every annotation to class 0 regardless of its class name "
             "(use when you've confirmed all boxes are around balls)",
    )
    args = p.parse_args()

    out_root = Path(args.out).resolve()
    datasets = find_datasets(DATASET_ROOT)
    if not datasets:
        print(f"No datasets found under {DATASET_ROOT} (looking for */train/images).")
        return

    # Build the plan for every dataset.
    mode = "keep-all (every box -> class 0)" if args.keep_all else "drop junk classes"
    print(f"=== class remapping plan  [mode: {mode}] ===\n")
    plans = []
    for ds in datasets:
        yaml_path = resolve_data_yaml(ds)
        if yaml_path is None:
            print(f"  SKIP {ds.relative_to(DATASET_ROOT)}: no data.yaml found")
            continue
        names = load_names(yaml_path)
        if names is None:
            print(f"  SKIP {ds.relative_to(DATASET_ROOT)}: data.yaml has no 'names'")
            continue
        class_map = build_class_map(names, keep_all=args.keep_all)
        plans.append((ds, class_map))
        print_class_plan(ds, names, class_map)

    if args.dry_run:
        print("(dry run — no files copied)")
        return

    if args.clean and out_root.exists():
        print(f"Cleaning {out_root}")
        shutil.rmtree(out_root)

    print("=== copying ===\n")
    grand = {"images_copied": 0, "boxes_kept": 0, "boxes_dropped": 0, "empty_labels": 0}
    for ds, class_map in plans:
        t = process_dataset(ds, class_map, out_root)
        print(
            f"  {ds.relative_to(DATASET_ROOT)}: "
            f"images={t['images_copied']:>5}  "
            f"boxes kept={t['boxes_kept']:>5}  "
            f"dropped={t['boxes_dropped']:>4}  "
            f"empty labels={t['empty_labels']:>4}"
        )
        for k in grand:
            grand[k] += t[k]

    print(
        f"\n  TOTAL: images={grand['images_copied']}  "
        f"boxes kept={grand['boxes_kept']}  "
        f"boxes dropped={grand['boxes_dropped']}  "
        f"empty labels={grand['empty_labels']}"
    )

    # Write merged data.yaml
    merged_yaml = out_root / "data.yaml"
    merged_yaml.parent.mkdir(parents=True, exist_ok=True)
    with open(merged_yaml, "w") as f:
        yaml.safe_dump(
            {
                "path": str(out_root),
                "train": "train/images",
                "val": "valid/images",
                "test": "test/images",
                "names": {0: "cricketBall"},
            },
            f,
            sort_keys=False,
        )
    print(f"\n  wrote {merged_yaml}")


if __name__ == "__main__":
    main()
