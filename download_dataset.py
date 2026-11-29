#!/usr/bin/env python3
"""Download the Kaggle 'Fake and Real News' dataset into data/.

Usage
-----
  # Option A — if you have the kaggle CLI installed and configured:
  python download_dataset.py

  # Option B — manual download:
  1. Go to https://www.kaggle.com/datasets/clmentbisaillon/fake-and-real-news-dataset
  2. Click "Download" and extract the ZIP.
  3. Place  True.csv  and  Fake.csv  into the  data/  folder.

After downloading, retrain the model:
  python -m fake_news_detector train
"""

from __future__ import annotations

import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent / "data"
KAGGLE_DATASET = "clmentbisaillon/fake-and-real-news-dataset"


def _kaggle_available() -> bool:
    """Check whether the kaggle CLI is installed."""
    return shutil.which("kaggle") is not None


def download_with_kaggle_cli() -> bool:
    """Use `kaggle datasets download` to fetch the dataset."""
    if not _kaggle_available():
        return False

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    zip_path = DATA_DIR / "fake-and-real-news-dataset.zip"

    print("⬇️  Downloading dataset via Kaggle CLI …")
    result = subprocess.run(
        ["kaggle", "datasets", "download", "-d", KAGGLE_DATASET, "-p", str(DATA_DIR)],
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        print(f"❌ Kaggle CLI error:\n{result.stderr}")
        return False

    # Extract
    if zip_path.exists():
        print("📦 Extracting …")
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(DATA_DIR)
        zip_path.unlink()

    return (DATA_DIR / "True.csv").exists() and (DATA_DIR / "Fake.csv").exists()


def main() -> None:
    if (DATA_DIR / "True.csv").exists() and (DATA_DIR / "Fake.csv").exists():
        print("✅ Dataset already present in data/. Nothing to do.")
        return

    if download_with_kaggle_cli():
        print("✅ Dataset downloaded and extracted into data/.")
        print("   Run: python -m fake_news_detector train")
        return

    # Fallback — print manual instructions
    print("=" * 60)
    print("  Kaggle CLI not found or not configured.")
    print()
    print("  To install it:")
    print("    pip install kaggle")
    print("    # Then place your kaggle.json in ~/.kaggle/")
    print()
    print("  Or download manually:")
    print("    1. Visit: https://www.kaggle.com/datasets/clmentbisaillon/fake-and-real-news-dataset")
    print("    2. Download and unzip into the  data/  folder")
    print("    3. Ensure  data/True.csv  and  data/Fake.csv  exist")
    print()
    print("  Then retrain:")
    print("    python -m fake_news_detector train")
    print("=" * 60)
    sys.exit(1)


if __name__ == "__main__":
    main()
