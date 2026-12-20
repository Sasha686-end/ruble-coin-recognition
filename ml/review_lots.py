"""Листы визуальной проверки с номерами, устойчивыми к пополнению выборки."""
import csv
from collections import defaultdict
from pathlib import Path
from PIL import Image, ImageOps, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "lots_review"


def render():
    OUT.mkdir(parents=True, exist_ok=True)
    by_label = defaultdict(list)
    with (ROOT / "results/raw_sources.csv").open() as manifest:
        for row in csv.DictReader(manifest):
            by_label[int(row["rubles"])].append(row)
    for label, rows in by_label.items():
        for offset in range(0, len(rows), 50):
            batch = rows[offset:offset+50]
            canvas = Image.new("RGB",(1000, ((len(batch)+9)//10)*120),"white")
            draw = ImageDraw.Draw(canvas)
            for i, row in enumerate(batch):
                with Image.open(ROOT / row["file"]) as src:
                    thumb = ImageOps.contain(src,(98,98))
                x, y = (i%10)*100, (i//10)*120
                canvas.paste(thumb,(x+(100-thumb.width)//2,y))
                draw.text((x+3,y+99),str(offset+i+1),fill="black")
            canvas.save(OUT / f"{label}rub_{offset+1:03d}.jpg",quality=90)
    print({k:len(v) for k,v in by_label.items()})


if __name__ == "__main__":
    render()
