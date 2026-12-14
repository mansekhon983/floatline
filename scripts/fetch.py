"""Fetch the published CSV or pass an already downloaded DataSet.csv."""
import argparse
import sys
from pathlib import Path

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root))

from floatline.data import fetch

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("source", type=Path, nargs="?")
args = parser.parse_args()
target = root / "data/tehran.csv"
fetch(target, args.source)
print(f"Verified {target}")
