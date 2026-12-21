"""Download front and back reference images from the Bank of Russia."""
import csv
from pathlib import Path
from urllib.parse import urljoin

import requests
from bs4 import BeautifulSoup

from .model import ROOT

YEARS = {100: (1997, 2001, 2004, 2022, 2026),
         1000: (1997, 2004, 2010, 2025),
         5000: (1997, 2010, 2023)}
OUT = ROOT / "banknote_refs"


def main():
    OUT.mkdir(exist_ok=True)
    rows = []
    for nominal, years in YEARS.items():
        for year in years:
            page = f"https://www.cbr.ru/cash_circulation/banknotes/{nominal}rub/?tab.current=y{year}"
            response = requests.get(page, timeout=30)
            response.raise_for_status()
            soup = BeautifulSoup(response.text, "html.parser")
            images = [im["src"].strip() for im in soup.select("img[src]")]
            for side, suffix in (("front", "av"), ("back", "rv")):
                # The full face images precede the close-up security-feature photographs.
                matches = [p for p in images if f"{nominal}r_{str(year)[-2:]}_{suffix}.jpg" in p.lower()]
                if not matches:
                    raise RuntimeError(f"Reference missing: {nominal} {year} {side}")
                image_url = urljoin(page, matches[0])
                image = requests.get(image_url, timeout=30)
                image.raise_for_status()
                dest = OUT / f"{nominal}_{year}_{side}.jpg"
                dest.write_bytes(image.content)
                rows.append((dest.name, nominal, year, side, page, image_url))
                print(dest.name, len(image.content), flush=True)
    with (OUT / "sources.csv").open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(("file", "nominal", "issue", "side", "page", "image_url"))
        writer.writerows(rows)


if __name__ == "__main__":
    main()
