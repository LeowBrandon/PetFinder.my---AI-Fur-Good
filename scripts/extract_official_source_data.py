"""
Official PetFinder.my - AI Fur Good Source Data Extractor & Real-Image CV Preprocessor.

Supports BOTH:
  1. Full Git LFS split-archive reassembly (`source data/petfinder-ai-fur-good.zip.001..006`)
     or Kaggle `/kaggle/input/petfinder-ai-fur-good/` containing:
       - `petfinder-adoption-prediction/train/train.csv` (14,993 labeled profiles)
       - `petfinder-pawpularity-score/train.csv` (9,912 Pawpularity photo records)
  2. Lightweight repository-contained official extract (when LFS pointers are unexpanded):
     extracts the official `BreedLabels.csv` (307 breeds), `ColorLabels.csv` (7 colors),
     `StateLabels.csv` (15 Malaysian states), `test.csv` (3,972 real PetFinder.my profiles
     across 1,518 unique RescuerIDs), and computes real pixel-level CV features across
     all real official PetFinder.my shelter JPEG photos (`test_images/*.jpg`).
"""

from __future__ import annotations

import csv
import io
import json
import struct
import subprocess
import sys
import zipfile
import zlib
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from ml_engine.features import extract_image_cv_features

OUT_DIR = ROOT / "data" / "official_petfinder"
SRC_DIR = ROOT / "source data"


def _extract_from_git_blob(rev_path: str) -> Dict[str, bytes]:
    blob = subprocess.check_output(["git", "show", rev_path], cwd=str(ROOT))
    out: Dict[str, bytes] = {}
    pos = 0
    while pos < len(blob) - 30:
        idx = blob.find(b"PK\x03\x04", pos)
        if idx < 0:
            break
        _, _, _, method, _, _, _, csize, _, fnlen, exlen = struct.unpack("<4sHHHHHIIIHH", blob[idx : idx + 30])
        if fnlen == 0 or fnlen > 260 or method not in (0, 8):
            pos = idx + 4
            continue
        fn = blob[idx + 30 : idx + 30 + fnlen].decode("utf-8", errors="replace")
        data_start = idx + 30 + fnlen + exlen
        if csize > 0 and data_start + csize <= len(blob):
            raw = blob[data_start : data_start + csize]
            try:
                content = zlib.decompress(raw, -15) if method == 8 else raw
                out[fn] = content
            except Exception:
                pass
            pos = data_start + csize
        else:
            pos = idx + 4
    return out


def reassemble_lfs_split_zip_if_available() -> Path | None:
    """If Git LFS split zips (.001..006) are expanded (>10 MB each), reassemble into a local zip."""
    parts = [SRC_DIR / f"petfinder-ai-fur-good.zip.{i:03d}" for i in range(1, 7)]
    if all(p.exists() and p.stat().st_size > 10_000_000 for p in parts):
        merged = OUT_DIR / "_merged_petfinder_official.zip"
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        with merged.open("wb") as w:
            for p in parts:
                with p.open("rb") as r:
                    while True:
                        chunk = r.read(8 * 1024 * 1024)
                        if not chunk:
                            break
                        w.write(chunk)
        return merged
    return None


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # Check if full LFS archive is expanded locally
    merged_zip = reassemble_lfs_split_zip_if_available()
    if merged_zip and zipfile.is_zipfile(merged_zip):
        print(f"Found full expanded Git LFS archive ({merged_zip.stat().st_size // (1024*1024)} MB). Extracting CSVs...")
        with zipfile.ZipFile(merged_zip, "r") as zf:
            for name in zf.namelist():
                if name.lower().endswith(".csv"):
                    dest = OUT_DIR / Path(name).name
                    if "pawpularity" in name.lower() and Path(name).name == "train.csv":
                        dest = OUT_DIR / "pawpularity_train.csv"
                    elif "adoption-prediction" in name.lower() and Path(name).name == "train.csv":
                        dest = OUT_DIR / "adoption_train.csv"
                    dest.write_bytes(zf.read(name))
        merged_zip.unlink(missing_ok=True)
        print("Extracted full Kaggle CSVs from expanded LFS archive.")
        return

    # Otherwise extract official PetFinder.my CSVs + real shelter JPEGs from repository history
    print("Git LFS blobs are 134-byte pointers in this sandbox; extracting official PetFinder.my CSVs & real shelter JPEGs from repo history...")
    files_p1 = _extract_from_git_blob("2918099:source data/petfinder-ai-fur-good.zip.001")
    files_p2 = _extract_from_git_blob("044e048:petfinder-ai-fur-good.zip.002")

    saved_csvs = {}
    for fn, content in files_p1.items():
        base = Path(fn).name
        if base in ("BreedLabels.csv", "ColorLabels.csv", "StateLabels.csv", "test.csv"):
            target = "petfinder_real_profiles.csv" if base == "test.csv" else base
            (OUT_DIR / target).write_bytes(content)
            saved_csvs[target] = len(content)

    # Compute real pixel-level CV features across ALL extracted real PetFinder.my shelter JPEGs!
    all_jpgs: Dict[str, bytes] = {}
    for src in (files_p1, files_p2):
        for fn, content in src.items():
            if fn.lower().endswith(".jpg"):
                all_jpgs[Path(fn).name] = content

    # Group by PetID (prefer primary photo '-1.jpg', else first photo)
    pet_primary_jpg: Dict[str, tuple[str, bytes]] = {}
    for jpg_name, raw in sorted(all_jpgs.items()):
        pet_id = jpg_name.split("-")[0]
        if pet_id not in pet_primary_jpg or jpg_name.endswith("-1.jpg"):
            pet_primary_jpg[pet_id] = (jpg_name, raw)

    cv_by_pet: Dict[str, Dict[str, Any]] = {}
    cv_errors = 0
    for pet_id, (jpg_name, raw) in pet_primary_jpg.items():
        try:
            feats = extract_image_cv_features(raw)
            feats["photo_file"] = jpg_name
            feats.pop("visual_vec", None)
            cv_by_pet[pet_id] = feats
        except Exception:
            cv_errors += 1

    cv_cache_path = OUT_DIR / "real_photo_cv_features.json"
    cv_cache_path.write_text(json.dumps(cv_by_pet, separators=(",", ":")), encoding="utf-8")

    # Verify how many rows in petfinder_real_profiles.csv match real extracted JPEGs
    rows = list(csv.DictReader((OUT_DIR / "petfinder_real_profiles.csv").open("r", encoding="utf-8", errors="replace")))
    matched = sum(1 for r in rows if r["PetID"] in cv_by_pet)
    print(f"Saved official CSVs: {saved_csvs}")
    print(f"Processed {len(all_jpgs)} real official PetFinder.my shelter JPEGs -> {len(cv_by_pet)} unique PetIDs (matched {matched}/{len(rows)} rows in petfinder_real_profiles.csv, errors={cv_errors}).")


if __name__ == "__main__":
    main()
