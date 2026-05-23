"""Download Rajagopal2016 model and geometry from opensim-models."""

from __future__ import annotations

import shutil
import sys
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "models" / "Rajagopal"
ZIP_URL = "https://github.com/opensim-org/opensim-models/archive/refs/heads/master.zip"
ZIP_PATH = ROOT / "_opensim_models.zip"
EXTRACT_ROOT = ROOT / "_opensim_models_extract"


def download_and_extract() -> None:
    print(f"Downloading {ZIP_URL} ...")
    urllib.request.urlretrieve(ZIP_URL, ZIP_PATH)
    if EXTRACT_ROOT.exists():
        shutil.rmtree(EXTRACT_ROOT)
    print("Extracting...")
    with zipfile.ZipFile(ZIP_PATH, "r") as zf:
        zf.extractall(EXTRACT_ROOT)
    repo = EXTRACT_ROOT / "opensim-models-master"
    src = repo / "Models" / "Rajagopal"
    if not src.exists():
        raise FileNotFoundError(f"Expected Rajagopal folder at {src}")
    MODEL_DIR.parent.mkdir(parents=True, exist_ok=True)
    if MODEL_DIR.exists():
        shutil.rmtree(MODEL_DIR)
    shutil.copytree(src, MODEL_DIR)
    shared_geom = repo / "Geometry"
    if shared_geom.exists():
        dest_geom = MODEL_DIR / "Geometry"
        dest_geom.mkdir(parents=True, exist_ok=True)
        for item in shared_geom.iterdir():
            target = dest_geom / item.name
            if item.is_file() and not target.exists():
                shutil.copy2(item, target)
    print(f"Installed model to {MODEL_DIR.resolve()}")
    ZIP_PATH.unlink(missing_ok=True)
    shutil.rmtree(EXTRACT_ROOT, ignore_errors=True)


def main() -> None:
    osim_path = MODEL_DIR / "Rajagopal2016.osim"
    if osim_path.exists():
        print(f"Model already present: {osim_path}")
        return
    try:
        download_and_extract()
    except Exception as exc:
        print(f"Download failed: {exc}", file=sys.stderr)
        print(
            "Manual: copy Models/Rajagopal from opensim-models into models/Rajagopal/",
            file=sys.stderr,
        )
        sys.exit(1)


if __name__ == "__main__":
    main()
