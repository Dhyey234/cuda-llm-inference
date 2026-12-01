"""Extract the CUDA runtime API report from an Nsight Systems stats log."""
import argparse
import csv
from pathlib import Path

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("log", type=Path)
parser.add_argument("output", type=Path)
args = parser.parse_args()

lines = args.log.read_text().splitlines()
start = next(i for i, line in enumerate(lines) if line.startswith("Time (%),Total Time (ns),")
             and line.endswith(",Name"))
table = [next(csv.reader([lines[start]]))]
for line in lines[start + 1:]:
    if not line.strip():
        break
    row = next(csv.reader([line]))
    if len(row) != len(table[0]):
        break
    table.append(row)
if len(table) == 1:
    raise ValueError("no CUDA API data")
with args.output.open("w", newline="") as stream:
    csv.writer(stream, lineterminator="\n").writerows(table)
