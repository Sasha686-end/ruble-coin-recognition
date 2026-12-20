"""Сбор очищенной выборки по журналу ручного просмотра."""
import csv
import random
from collections import Counter, defaultdict
from pathlib import Path
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/lots_review"


def rows(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def write_csv(path, fields, records):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(records)


def main():
    audit = rows(OUT / "audit.csv")
    rejected = {r["lot_id"]: r["reason"] for r in rows(OUT / "decisions.csv") if r["reason"] != "keep"}
    approved = {r["lot_id"] for r in rows(OUT / "decisions.csv") if r["reason"] == "keep"}
    if {r["lot_id"] for r in audit} != (approved | set(rejected)):
        raise SystemExit("Журнал решений должен покрывать все лоты текущего аудита.")
    # Компоненты связности собирают все цепочки пар, включая косвенные совпадения.
    parent = {}
    def root(key):
        while parent.get(key, key) != key:
            key = parent[key]
        return key
    for pair in rows(OUT / "similar.csv"):
        if pair["near_copy"] != "1":
            continue
        a, b = root(pair["lot_id"]), root(pair["compare_with"])
        if a != b:
            parent[a] = b
    groups = defaultdict(list)
    for r in audit:
        if r["lot_id"] in approved and r["status"] == "ok":
            groups[root(r["lot_id"])].append(r)
    by_label = defaultdict(list)
    for group in groups.values():
        if len({r["rubles"] for r in group}) != 1:
            for r in group:
                rejected[r["lot_id"]] = "similar_mixed_labels"
            continue
        ranked = sorted(group, key=lambda r: (-int(r["width"])*int(r["height"]), r["lot_id"]))
        by_label[ranked[0]["rubles"]].append(ranked[0])
        for r in ranked[1:]:
            rejected[r["lot_id"]] = "near_duplicate"
    assignments = {}
    rng = random.Random(42)
    for label, group in sorted(by_label.items()):
        group.sort(key=lambda r:r["lot_id"])
        rng.shuffle(group)
        val = round(len(group)*0.15)
        for i,r in enumerate(group):
            assignments[r["lot_id"]] = "val" if i < val else "test" if i < 2*val else "train"
    # Пишем в отдельный каталог. Повторный запуск требует нового имени или архивации предыдущей версии.
    dest = ROOT / "data"
    if dest.exists():
        raise SystemExit("Каталог data уже существует. Сохраните прежнюю версию перед новой сборкой.")
    from tempfile import TemporaryDirectory
    with TemporaryDirectory(dir=ROOT) as temp:
        staging = Path(temp)/"data"
        staging.mkdir()
        entries = []
        for r in audit:
            key = r["lot_id"]
            split = assignments.get(key,"")
            if split:
                target = staging/split/(r["rubles"]+"_rub")/(key+".jpg")
                target.parent.mkdir(parents=True,exist_ok=True)
                with Image.open(ROOT/r["file"]) as img:
                    img = ImageOps.exif_transpose(img).convert("RGB")
                    img.save(target,quality=95)
            entries.append(dict(file=r["file"],rubles=r["rubles"],lot_id=key,split=split,
                                reason="keep" if split else rejected.get(key,r["status"])))
        write_csv(staging/"manifest.csv",entries[0].keys(),entries)
        staging.rename(dest)
    print(Counter((e["rubles"],e["split"]) for e in entries))


if __name__ == "__main__":
    main()
