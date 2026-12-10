#!/usr/bin/env python3
"""Download the 13-band EuroSAT (Sentinel-2) parquet files from the Hugging Face mirror.

The mirror blanchon/EuroSAT_MSI keeps the official 27000 images as uint16 arrays
of shape (64, 64, 13) split into train (16200), validation (5400) and test (5400).
Files are stored outside the vault by default, because the full set is about 2.4 GB.
"""

import argparse
import os
from pathlib import Path

REPO_ID = "blanchon/EuroSAT_MSI"
REVISION = "fceda27a3c49aec8c9a9ecc674097a21d6b9b793"
DEFAULT_DIR = Path(os.environ.get("EUROSAT_MSI_ROOT", Path.home() / "datasets" / "eurosat_msi"))


def main() -> None:
    parser = argparse.ArgumentParser(description="Download EuroSAT_MSI parquet files")
    parser.add_argument("--dest", type=Path, default=DEFAULT_DIR, help="Destination directory")
    args = parser.parse_args()

    try:
        import certifi

        os.environ.setdefault("SSL_CERT_FILE", certifi.where())
        os.environ["REQUESTS_CA_BUNDLE"] = certifi.where()
        os.environ["SSL_CERT_FILE"] = certifi.where()
    except ImportError:
        pass

    from huggingface_hub import snapshot_download

    path = snapshot_download(
        repo_id=REPO_ID,
        repo_type="dataset",
        revision=REVISION,
        local_dir=str(args.dest),
        allow_patterns=["data/*.parquet"],
    )
    print(f"DONE {path}")


if __name__ == "__main__":
    main()
