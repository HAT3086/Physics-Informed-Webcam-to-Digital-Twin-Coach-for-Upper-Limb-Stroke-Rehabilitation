"""Idempotent downloader and extractor for the Toronto Rehab Stroke Pose Dataset (TRSPD)."""

from __future__ import annotations

import argparse
import shutil
import urllib.request
import zipfile
from pathlib import Path

TRSPD_ARCHIVE_URL = (
    "https://www.kaggle.com/api/v1/datasets/download/"
    "derekdb/toronto-robot-stroke-posture-dataset"
)


def download_trspd(dest_dir: Path, force: bool = False) -> Path:
    """Download and extract TRSPD into ``dest_dir``, returning the extracted root."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    archive_path = dest_dir / "archive.zip"
    data_new_dir = dest_dir / "data_new"

    if data_new_dir.is_dir() and any(data_new_dir.iterdir()) and not force:
        print(f"TRSPD already extracted at {data_new_dir}; skipping download.")
        return data_new_dir

    if force or not archive_path.is_file() or archive_path.stat().st_size == 0:
        print(f"Downloading TRSPD from Kaggle -> {archive_path} ...")
        tmp_path = archive_path.with_suffix(".zip.tmp")
        req = urllib.request.Request(
            TRSPD_ARCHIVE_URL,
            headers={"User-Agent": "rehab-coach/0.1"},
        )
        with urllib.request.urlopen(req, timeout=120) as resp, tmp_path.open("wb") as out:
            shutil.copyfileobj(resp, out, length=1024 * 1024)
        tmp_path.replace(archive_path)
        size_mb = archive_path.stat().st_size / (1024.0 * 1024.0)
        print(f"Downloaded {size_mb:.2f} MB to {archive_path}")

    print(f"Extracting {archive_path} -> {dest_dir} ...")
    with zipfile.ZipFile(archive_path, "r") as zf:
        zf.extractall(dest_dir)

    if not data_new_dir.is_dir():
        raise FileNotFoundError(
            f"Expected extracted directory {data_new_dir} not found after extraction."
        )
    print(f"Extracted TRSPD to {data_new_dir}")
    return data_new_dir


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download and extract TRSPD dataset.")
    parser.add_argument(
        "--dest",
        type=Path,
        default=Path("data/raw/trspd"),
        help="Destination directory for raw TRSPD archive and extracted files.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-download and re-extract even if already present.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    download_trspd(args.dest, force=args.force)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
