"""Оригинальные фото Anumis из карточек, сохранённых основным сборщиком."""
import csv
import hashlib
import io
import re
import argparse
from urllib.parse import urljoin

from PIL import Image, ImageOps

from .collect_lots import BASE, CACHE, ROOT, get, page, pages

FIELDS = ["file","rubles","lot_id","source_page","lot_page","original","auction","title","sha256"]


def run(n, target):
    folder = ROOT / "raw_anumis"
    folder.mkdir(exist_ok=True)
    manifest = folder / "sources.csv"
    existing = list(csv.DictReader(manifest.open())) if manifest.exists() else []
    ids = {r["lot_id"] for r in existing if int(r["rubles"]) == n}
    if len(ids) >= target:
        return
    hashes = {r["sha256"] for r in existing}
    queue = pages(n)
    # Сначала берём карточки, уже сохранённые первой частью сборщика.
    queue.sort(key=lambda url: not (CACHE/hashlib.sha256(url.encode()).hexdigest()).exists())
    with manifest.open("a",newline="") as out:
        writer = csv.DictWriter(out,fieldnames=FIELDS)
        if not existing:
            writer.writeheader()
        seen_pages = set()
        for addr in queue:
            if addr in seen_pages:
                continue
            seen_pages.add(addr)
            soup = page(addr)
            for tr in soup.select("tr[data-key]"):
                key = tr["data-key"]
                photos = tr.select('a[href^="https://static.anumis.ru/global/images/photos/"]')
                cells = tr.select("td")
                if key in ids or not photos or len(cells)<5:
                    continue
                lot = cells[3].find("a",href=True)
                if not lot or not re.match(fr"^{n}\s+руб",lot.get_text(strip=True),re.I):
                    continue
                url = photos[0]["href"]
                try:
                    with Image.open(io.BytesIO(get(url))) as img:
                        img = ImageOps.exif_transpose(img).convert("RGB")
                        sha = hashlib.sha256(img.tobytes()).hexdigest()
                        if sha in hashes or min(img.size)<64:
                            continue
                        dest = folder / f"{n}_rub" / (key+".jpg")
                        dest.parent.mkdir(exist_ok=True)
                        img.save(dest,quality=94)
                except OSError as exc:
                    print(key,exc,flush=True)
                    continue
                writer.writerow(dict(zip(FIELDS,[dest.relative_to(ROOT),n,key,addr,lot["href"],url,
                                                   "Anumis",lot.get_text(strip=True),sha])))
                out.flush()
                hashes.add(sha)
                ids.add(key)
                if len(ids)>=target:
                    print("Собрано",len(ids),flush=True)
                    return
            for a in soup.select("li.next a[href]"):
                queue.append(urljoin(addr,a["href"]))
            print("Фото Anumis",len(ids),flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--rubles", type=int, nargs="+", choices=[1, 2, 5, 10], default=[10])
    parser.add_argument("--target", type=int, default=200)
    args = parser.parse_args()
    for rubles in args.rubles:
        run(rubles, args.target)
