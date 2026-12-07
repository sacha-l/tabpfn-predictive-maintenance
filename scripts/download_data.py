"""Download the NASA C-MAPSS FD001 files into ./data.

Source: NASA Prognostics Center of Excellence, "CMAPSS Jet Engine Simulated Data"
https://data.nasa.gov/dataset/cmapss-jet-engine-simulated-data

The official NASA download is a zip behind a web page, so by default this script
pulls the same plain-text files from a public GitHub mirror of that zip
(https://github.com/edwardzjl/CMAPSSData). If you prefer the official copy,
download the zip from NASA, unzip it, and put the three FD001 files in ./data.

Reference: A. Saxena, K. Goebel, D. Simon, N. Eklund (2008),
"Damage Propagation Modeling for Aircraft Engine Run-to-Failure Simulation", PHM08.

Usage:
    python scripts/download_data.py
"""

from __future__ import annotations

import sys
import urllib.request
from pathlib import Path

MIRROR = "https://raw.githubusercontent.com/edwardzjl/CMAPSSData/master"
FILES = ["train_FD001.txt", "test_FD001.txt", "RUL_FD001.txt"]
DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def main() -> int:
    DATA_DIR.mkdir(exist_ok=True)
    for name in FILES:
        target = DATA_DIR / name
        if target.exists() and target.stat().st_size > 0:
            print(f"  ✓ {name} already present")
            continue
        url = f"{MIRROR}/{name}"
        print(f"  ↓ {name}  ←  {url}")
        try:
            urllib.request.urlretrieve(url, target)
        except Exception as exc:  # network errors, proxies, etc.
            print(f"\nCould not download {name}: {exc}", file=sys.stderr)
            print("Download the zip from the NASA page above and copy the FD001 files into ./data.",
                  file=sys.stderr)
            return 1
    # Quick sanity check: FD001 has 100 training engines.
    first_col = {line.split()[0] for line in (DATA_DIR / "train_FD001.txt").read_text().splitlines() if line.strip()}
    print(f"Done. Training engines found: {len(first_col)} (expected 100)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
