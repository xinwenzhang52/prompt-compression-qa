"""Download the QuALITY train and dev files into data/raw and check their checksums.

    python experiments/download_data.py
"""
from __future__ import annotations

import hashlib
import sys
import urllib.request

from pcqa.config import load_config, resolve

BASE_URL = "https://raw.githubusercontent.com/nyu-mll/quality/main/data/v1.0.1/"
FILES = {
    "QuALITY.v1.0.1.htmlstripped.train": "4011e9952d5395beb8ff7637b963481a400630c1bbe2f40dc0d83f5d59f926ed",
    "QuALITY.v1.0.1.htmlstripped.dev": "99852d874994078e4b4112b71ceca4dd35aa3a24ff6d3a35c051be25295b4fef",
}


def sha256(path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    data_dir = resolve(load_config()["data_dir"])
    data_dir.mkdir(parents=True, exist_ok=True)
    for name, expected in FILES.items():
        path = data_dir / name
        if not path.exists():
            print(f"downloading {name} ...")
            urllib.request.urlretrieve(BASE_URL + name, path)
        actual = sha256(path)
        if actual != expected:
            sys.exit(f"{path}: checksum mismatch\n  expected {expected}\n  got      {actual}")
        print(f"ok  {path}")


if __name__ == "__main__":
    main()
