"""Восстановление исходных изображений по журналу источников."""
import csv
import time
from io import BytesIO
from pathlib import Path
from urllib.request import urlopen, Request
from urllib.robotparser import RobotFileParser
from urllib.parse import urlsplit
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
robots = {}
agent = "CoinCourseDataset/1.0"


def fetch(url):
    try:
        with urlopen(Request(url, headers={"User-Agent": agent}), timeout=30) as response:
            return response.read()
    finally:
        time.sleep(1)


if __name__ == "__main__":
    with (ROOT / "sources.csv").open() as manifest:
        for row in csv.DictReader(manifest):
            target = ROOT / row["file"]
            if target.exists():
                continue
            url = row["original"]
            host = urlsplit(url).netloc
            if host not in robots:
                rules = RobotFileParser()
                rules.parse(fetch(f"https://{host}/robots.txt").decode().splitlines())
                robots[host] = rules
            if not robots[host].can_fetch(agent, url):
                print("Пропущено по robots.txt", url)
                continue
            with Image.open(BytesIO(fetch(url))) as img:
                target.parent.mkdir(parents=True, exist_ok=True)
                temp = target.with_suffix(".part")
                img.convert("RGB").save(temp, format="PNG")
                temp.replace(target)
