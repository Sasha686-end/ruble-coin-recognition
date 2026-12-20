"""Общий реестр сырых данных без повторной записи одного и того же лота."""
import csv
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FIELDS = ["file","rubles","lot_id","source_page","lot_page","original","auction","title","sha256"]


def lots():
    used = set()
    for folder in ("raw_lots","raw_anumis"):
        manifest = ROOT / folder / "sources.csv"
        if not manifest.exists():
            continue
        with manifest.open() as f:
            for row in csv.DictReader(f):
                if row["lot_id"] in used:
                    continue
                used.add(row["lot_id"])
                yield row


def main():
    out = ROOT / "results/raw_sources.csv"
    out.parent.mkdir(exist_ok=True)
    by_label = Counter()
    with out.open("w",newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        for row in lots():
            writer.writerow(row)
            by_label[int(row["rubles"])] += 1
    print(dict(sorted(by_label.items())))


if __name__ == "__main__":
    main()
