"""Extract original-only Cotton & Paddy CV images, deduplicate with pHash, and create stratified 70/15/15 CSV splits.

Avoids duplicating gigabytes on disk by writing CSV manifests pointing into
datasets/extracted/<crop>/. Strictly excludes pre-augmented folders and visual
annotation overlays.
"""
import csv
import re
import zipfile
from collections import Counter
from pathlib import Path

import imagehash
from PIL import Image
from sklearn.model_selection import train_test_split

REPO = Path(__file__).resolve().parents[1]
DATASETS = REPO / "datasets"
EXTRACTED = DATASETS / "extracted"
PREPARED = DATASETS / "prepared"

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp"}


def normalize_class(raw_name: str, crop: str) -> str:
    s = re.sub(r"[^a-z0-9]+", "_", raw_name.strip().lower()).strip("_")
    aliases = {
        "healthy_leaf": "healthy",
        "healthy_leaves": "healthy",
        "healthy_plant": "healthy",
        "leaf_hopper_jassids": "jassids_leafhopper",
        "leaf_hopper": "jassids_leafhopper",
        "jassids": "jassids_leafhopper",
        "rice_tungro": "tungro",
    }
    return aliases.get(s, s)


def extract_zip_class_images(zip_path: Path, out_dir: Path, crop: str, required_prefix: str = "", source_tag: str = "src"):
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    with zipfile.ZipFile(zip_path) as zf:
        for info in zf.infolist():
            if info.is_dir():
                continue
            norm = info.filename.replace("\\", "/")
            if required_prefix and required_prefix not in norm:
                continue
            ext = Path(norm).suffix.lower()
            if ext not in IMAGE_EXTS:
                continue
            parts = norm.split("/")
            if len(parts) < 2:
                continue
            raw_cls = parts[-2]
            cls_name = normalize_class(raw_cls, crop)
            dest_cls_dir = out_dir / cls_name
            dest_cls_dir.mkdir(parents=True, exist_ok=True)
            dest_file = dest_cls_dir / f"{source_tag}_{Path(norm).name}"
            if not dest_file.exists():
                with zf.open(info) as src, open(dest_file, "wb") as dst:
                    dst.write(src.read())
            rows.append({"path": str(dest_file.relative_to(REPO)), "label": cls_name, "source": source_tag})
    return rows


def deduplicate_phash(rows: list[dict], crop: str) -> tuple[list[dict], int]:
    seen = set()
    kept = []
    dropped = 0
    for row in rows:
        abs_path = REPO / row["path"]
        try:
            with Image.open(abs_path) as im:
                h = str(imagehash.phash(im.convert("RGB")))
        except Exception:
            dropped += 1
            continue
        if h in seen:
            dropped += 1
            continue
        seen.add(h)
        kept.append(row)
    print(f"[{crop}] pHash dedup: kept {len(kept):,}, dropped {dropped:,} corrupt/duplicate images")
    return kept, dropped


def write_splits(rows: list[dict], crop: str):
    out_dir = PREPARED / crop
    out_dir.mkdir(parents=True, exist_ok=True)

    counts = Counter(r["label"] for r in rows)
    # Require >= 10 images per class for reliable 70/15/15 stratified split
    valid_labels = {k for k, v in counts.items() if v >= 10}
    filtered = [r for r in rows if r["label"] in valid_labels]
    labels = [r["label"] for r in filtered]

    train_rows, temp_rows = train_test_split(
        filtered, test_size=0.30, random_state=42, stratify=labels
    )
    temp_labels = [r["label"] for r in temp_rows]
    val_rows, test_rows = train_test_split(
        temp_rows, test_size=0.50, random_state=42, stratify=temp_labels
    )

    csv_path = out_dir / "split.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["split", "label", "source", "path"])
        w.writeheader()
        for split_name, subset in [("train", train_rows), ("val", val_rows), ("test", test_rows)]:
            for r in subset:
                w.writerow({"split": split_name, "label": r["label"], "source": r["source"], "path": r["path"]})

    print(f"[{crop}] Wrote {csv_path} -> train={len(train_rows)}, val={len(val_rows)}, test={len(test_rows)}")
    print(f"[{crop}] Class distribution: {dict(sorted(Counter(labels).items()))}")


def main():
    # 1. Cotton: SAR-CLD-2024 + Ripon 2025 (originals only)
    print("=== Extracting Cotton originals ===")
    cotton_dir = EXTRACTED / "cotton"
    cotton_rows = []
    cotton_rows += extract_zip_class_images(
        DATASETS / "cotton" / "sar_cld_2024" / "Original_Dataset.zip",
        cotton_dir, "cotton", source_tag="sar",
    )
    cotton_rows += extract_zip_class_images(
        DATASETS / "cotton" / "ripon_2025" / "Cotton_Original_Dataset.zip",
        cotton_dir, "cotton", source_tag="ripon",
    )
    cotton_clean, _ = deduplicate_phash(cotton_rows, "cotton")
    write_splits(cotton_clean, "cotton")

    # 2. Paddy: RiceLeafDiseaseBD (Original images/ only — skip visual bbox overlays)
    print("\n=== Extracting Paddy originals (RiceLeafDiseaseBD) ===")
    paddy_dir = EXTRACTED / "paddy"
    paddy_rows = extract_zip_class_images(
        DATASETS / "paddy" / "rice_leaf_disease_bd" / "RiceLeafDiseaseBD.zip",
        paddy_dir, "paddy", required_prefix="Original images/", source_tag="rlbd",
    )
    paddy_clean, _ = deduplicate_phash(paddy_rows, "paddy")
    write_splits(paddy_clean, "paddy")

    print("\nDONE preparing CV datasets!")


if __name__ == "__main__":
    main()
