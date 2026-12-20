"""Сбор одного снимка на лот из каталога ccat.su."""
import argparse
import csv
import hashlib
import io
import random
import re
import time
from collections import Counter
from pathlib import Path
from urllib.parse import urljoin, urlsplit
from urllib.robotparser import RobotFileParser

import requests
from bs4 import BeautifulSoup
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
BASE = "https://www.ccat.su"
AGENT = "CoinCourseDataset/1.0"
INDEX = {1: "CuZn/1-rubl", 2: "CuZn/2-rublya", 5: "CuNi/5-rubley", 10: "St/10-rubley"}
CACHE = ROOT / ".lot-cache"
session = requests.Session()
session.headers["User-Agent"] = AGENT
rules = {}
last = {}


def get(url):
    host = urlsplit(url).netloc
    if host not in {"www.ccat.su", "proxy.ccat.su", "ccat.su", "static.anumis.ru"}:
        raise ValueError(f"Внешний хост {host}")
    if host not in rules:
        response = session.get(f"https://{host}/robots.txt", timeout=20)
        if response.status_code not in (404, 410):
            response.raise_for_status()
        parser = RobotFileParser()
        parser.parse(response.text.splitlines() if response.ok and not response.content.startswith(b"\x89PNG") else [])
        rules[host] = parser
        last[host] = time.monotonic()
    if not rules[host].can_fetch(AGENT, url):
        raise ValueError(f"Запрещено robots.txt: {url}")
    delay = max(1, rules[host].crawl_delay(AGENT) or 0)
    time.sleep(max(0, last[host]+delay-time.monotonic()))
    last[host] = time.monotonic()
    response = session.get(url, timeout=20)
    response.raise_for_status()
    return response.content


def page(url):
    target = CACHE / hashlib.sha256(url.encode()).hexdigest()
    if not target.exists():
        target.write_bytes(get(url))
    return BeautifulSoup(target.read_bytes(), "html.parser")


def pages(n):
    index = page(f"{BASE}/coins/russia/{INDEX[n]}")
    links = set()
    for tr in index.select("tr"):
        cells = tr.find_all("td", recursive=False)
        if len(cells) < 3:
            continue
        label = cells[1].get_text(" ", strip=True)
        if not re.fullmatch(fr"{n}\s+\S+\s+(?:199[789]|20\d\d)", label):
            continue
        for a in tr.select('a[href^="/coin/russia/"]'):
            if a["href"].endswith(("/MS", "/AU", "/VF", "/XF")):
                links.add(urljoin(BASE, a["href"]))
    links = sorted(links)
    random.Random(42).shuffle(links)
    return links


def collect(target):
    raw = ROOT / "raw_lots"
    raw.mkdir(exist_ok=True)
    CACHE.mkdir(exist_ok=True)
    manifest = raw / "sources.csv"
    fields = ["file","rubles","lot_id","source_page","lot_page","original","auction","title","sha256"]
    records = list(csv.DictReader(manifest.open())) if manifest.exists() else []
    counts = Counter(int(r["rubles"]) for r in records)
    ids = {r["lot_id"] for r in records}
    hashes = {r["sha256"] for r in records}
    rejected = CACHE / "rejected.txt"
    skipped = set(rejected.read_text().splitlines()) if rejected.exists() else set()
    queues = {n: pages(n) for n in INDEX if counts[n] < target}
    print("Страницы по номиналам", {n:len(q) for n,q in queues.items()},flush=True)
    with manifest.open("a",newline="") as out, rejected.open("a") as log:
        writer = csv.DictWriter(out,fieldnames=fields)
        if not records:
            writer.writeheader()
        while any(counts[n] < target and q for n,q in queues.items()):
            for n,q in queues.items():
                if not q or counts[n] >= target:
                    continue
                addr = q.pop(0)
                soup = page(addr)
                for tr in soup.select("tr[data-key]"):
                    key = tr["data-key"]
                    anchors = tr.select("a[data-fancybox]")
                    cells = tr.select("td")
                    if key in ids or key in skipped or len(anchors)<2 or len(cells)<5:
                        continue
                    lot = cells[3].find("a",href=True)
                    if not lot or not re.match(fr"^{n}\s+руб",lot.get_text(strip=True), re.I):
                        continue
                    auction = cells[4].get_text(strip=True)
                    side = 1 if auction == "Конрос" else 0
                    imgurl = urljoin(BASE, anchors[side]["href"])
                    try:
                        blob = get(imgurl)
                        if blob.startswith(b"\x89PNG") and blob == placeholder:
                            raise ValueError("Заглушка")
                        with Image.open(io.BytesIO(blob)) as img:
                            img = ImageOps.exif_transpose(img).convert("RGB")
                            if min(img.size)<64:
                                raise ValueError("Малое фото")
                            fingerprint = hashlib.sha256(img.tobytes()).hexdigest()
                            if fingerprint in hashes:
                                raise ValueError("Повтор")
                            dest = raw / f"{n}_rub" / f"{key}.jpg"
                            dest.parent.mkdir(exist_ok=True)
                            img.save(dest,quality=94)
                    except (ValueError,OSError) as exc:
                        if isinstance(exc,requests.RequestException):
                            print("Сетевая ошибка",key,str(exc)[:90],flush=True)
                            continue
                        skipped.add(key)
                        log.write(key+"\n"); log.flush()
                        continue
                    writer.writerow(dict(zip(fields,[dest.relative_to(ROOT),n,key,addr,lot["href"],imgurl,
                                                       cells[4].get_text(strip=True),lot.get_text(strip=True),fingerprint])))
                    out.flush()
                    ids.add(key); hashes.add(fingerprint); counts[n]+=1
                    if counts[n]>=target:
                        break
                for a in soup.select("li.next a[href]"):
                    nxt = urljoin(addr,a["href"])
                    if nxt not in q:
                        q.append(nxt)
                print(n,counts[n],flush=True)
    print("Итого",dict(counts),flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--target",type=int,default=200)
    args = parser.parse_args()
    placeholder = get("https://proxy.ccat.su/robots.txt")
    collect(args.target)
