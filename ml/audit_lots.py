"""Журнал проверки фотографий аукционных лотов и пары для сравнения."""
import csv
import hashlib
import numpy as np
from collections import Counter
from pathlib import Path
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]


def fingerprint(image):
    small = image.convert("L").resize((9, 8), Image.Resampling.LANCZOS).tobytes()
    bits = [small[i] > small[i+1] for i in range(72) if i % 9 != 8]
    return int("".join("1" if bit else "0" for bit in bits), 2)


def main():
    out = ROOT / "results/lots_review"
    out.mkdir(parents=True, exist_ok=True)
    by_hash, prior = {}, []
    counts = Counter()
    with (ROOT / "results/raw_sources.csv").open() as manifest, (out / "audit.csv").open("w") as audit, (out / "similar.csv").open("w") as pairs:
        writer = csv.writer(audit)
        similar = csv.writer(pairs)
        writer.writerow(["rubles","sheet_number","lot_id","file","width","height","sha256","status"])
        similar.writerow(["lot_id","compare_with","dhash_distance","correlation","mean_rgb_error","near_copy"])
        for row in csv.DictReader(manifest):
            label = row["rubles"]
            counts[label] += 1
            path = ROOT / row["file"]
            w = h = 0
            sha = ""
            try:
                with Image.open(path) as src:
                    src.load()
                    w, h = src.size
                    dh = fingerprint(src)
                    thumb = np.asarray(src.convert("RGB").resize((64,64), Image.Resampling.LANCZOS), dtype=np.float32)
                sha = hashlib.sha256(path.read_bytes()).hexdigest()
                status = "small" if min(w,h)<64 else "ok"
                if sha in by_hash:
                    status = "duplicate"
                else:
                    by_hash[sha] = row["lot_id"]
                    for prev, key, previous_thumb in prior:
                        distance = (dh^prev).bit_count()
                        if distance <= 4:
                            corr = float(np.corrcoef(thumb.ravel(), previous_thumb.ravel())[0, 1])
                            error = float(np.abs(thumb - previous_thumb).mean())
                            near = corr >= 0.985 and error <= 10
                            similar.writerow([row["lot_id"],key,distance,round(corr,5),round(error,3),int(near)])
                    prior.append((dh,row["lot_id"],thumb))
            except (OSError,ValueError,Image.DecompressionBombError):
                status = "broken"
            writer.writerow([label,counts[label],row["lot_id"],row["file"],w,h,sha,status])
    print("Проверено",dict(counts))


if __name__ == "__main__":
    main()
