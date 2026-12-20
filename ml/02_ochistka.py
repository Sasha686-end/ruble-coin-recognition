"""Аудит исходных файлов и подготовка листа визуальной проверки."""
import csv
import hashlib
from pathlib import Path
from PIL import Image, ImageOps, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results"
CLASSES = ["1_rub", "2_rub", "5_rub", "10_rub"]


def dhash(img):
    pixels = img.convert("L").resize((9, 8), Image.Resampling.LANCZOS).tobytes()
    return sum(int(pixels[i] > pixels[i + 1]) << (i - i // 9)
               for i in range(72) if i % 9 < 8)


def audit():
    OUT.mkdir(exist_ok=True)
    records, hashes, fingerprints, previews = [], {}, [], []
    for label in CLASSES:
        for path in sorted((ROOT / "images" / label).rglob("*")):
            if not path.is_file() or path.name.startswith("."):
                continue
            relative = str(path.relative_to(ROOT))
            status, similar, size = "ok", "", ""
            try:
                with Image.open(path) as src:
                    img = ImageOps.exif_transpose(src).convert("RGB")
                size = f"{img.width}x{img.height}"
                exact = hashlib.sha256(path.read_bytes()).digest()
                fingerprint = dhash(img)
                if min(img.size) < 64:
                    status = "small"
                elif exact in hashes:
                    status, similar = "duplicate", hashes[exact]
                else:
                    for other, name in fingerprints:
                        if (other ^ fingerprint).bit_count() <= 4:
                            status, similar = "review_similar", name
                            break
                    hashes[exact] = relative
                    fingerprints.append((fingerprint, relative))
                previews.append((label, path.name, ImageOps.contain(img, (130, 130))))
            except (OSError, ValueError, Image.DecompressionBombError):
                status = "broken"
            records.append((relative, label, size, status, similar))
    with (OUT / "audit.csv").open("w") as f:
        writer = csv.writer(f)
        writer.writerow(["file", "class", "size", "status", "compare_with"])
        writer.writerows(records)
    for start in range(0, len(previews), 40):
        batch = previews[start:start+40]
        sheet = Image.new("RGB", (4*170, ((len(batch)+3)//4)*160), "white")
        draw = ImageDraw.Draw(sheet)
        for i, (label, name, thumb) in enumerate(batch):
            x, y = i%4*170, i//4*160
            sheet.paste(thumb, (x + (170-thumb.width)//2, y))
            draw.text((x+4, y+132), f"{label} {name[:19]}", fill="black")
        sheet.save(OUT / f"examples_{start//40+1}.jpg")
    return records


if __name__ == "__main__":
    from collections import Counter
    print(Counter(row[3] for row in audit()))
