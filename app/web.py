"""Локальный сайт курсовой. Запуск: python -m app.web"""
import argparse
import base64
import io
import json
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlsplit
from threading import Lock
from PIL import Image, ImageOps
from pillow_heif import register_heif_opener
import torch
from ml.model import ROOT
from ml.phone_predict import phone_predictor
from ml.banknote_predict import BanknoteMatcher, REFS
from ml.inference import predictor

register_heif_opener()

STATIC = ROOT / "app/site"
FILES = {"/": (STATIC/"index.html", "text/html; charset=utf-8"),
         "/style.css": (STATIC/"style.css", "text/css"),
         "/site.js": (STATIC/"site.js", "text/javascript")}
for nominal in [1, 2, 5, 10]:
    img = next((ROOT/"images"/f"{nominal}_rub").glob(f"97_{nominal}R_R*.png"))
    FILES[f"/examples/{nominal}.png"] = img, "image/png"
for nominal, year in [(100, 2022), (1000, 2025), (5000, 2023)]:
    FILES[f"/examples/{nominal}.jpg"] = REFS / f"{nominal}_{year}_front.jpg", "image/jpeg"


class Handler(BaseHTTPRequestHandler):
    def reply(self, status, mime, body):
        self.send_response(status)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(body)

    def json(self, status, payload):
        self.reply(status, "application/json", json.dumps(payload, ensure_ascii=False).encode())

    def do_GET(self):
        item = FILES.get(urlsplit(self.path).path)
        if item is None:
            self.send_error(404)
            return
        path, mime = item
        self.reply(200, mime, path.read_bytes())

    def do_POST(self):
        if self.path != "/predict":
            self.send_error(404)
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            length = 0
        if not 0 < length <= 12*1024*1024:
            self.json(413, {"error":"Выберите изображение размером до 12 МБ."})
            return
        try:
            with Image.open(io.BytesIO(self.rfile.read(length))) as img:
                if img.format not in {"JPEG","PNG","WEBP","HEIF"}:
                    raise ValueError("Поддерживаются JPG, PNG, WebP и HEIC.")
                with self.server.inference_lock:
                    banknote, evidence = self.server.banknotes.match(img)
                    if banknote is not None:
                        matches, nominal, _ = banknote
                        total = sum(evidence.values())
                        shown = ImageOps.exif_transpose(img).convert("RGB")
                        shown.thumbnail((640, 640))
                        preview = io.BytesIO()
                        shown.save(preview, format="JPEG", quality=85)
                        self.json(200, {"kind":"banknote", "nominal":nominal,
                                        "matches":matches, "clear":matches >= 40,
                                        "scores":[[key, value / total] for key, value in
                                                  sorted(evidence.items(), key=lambda item:-item[1])],
                                        "preview":base64.b64encode(preview.getvalue()).decode("ascii")})
                        return
                    scores, crop, found, clear = self.server.predict(img)
                    cnn_scores = self.server.cnn_predict(crop if min(crop.size) >= 64 else img)
                crop.thumbnail((320, 320))
                preview = io.BytesIO()
                crop.convert("RGB").save(preview, format="JPEG", quality=88)
        except (OSError, ValueError, Image.DecompressionBombError) as err:
            self.json(400, {"error":str(err) if isinstance(err, ValueError) else "Не удалось прочитать изображение."})
            return
        self.json(200, {"kind":"coin", "found":found, "clear":clear,
                        "preview":base64.b64encode(preview.getvalue()).decode("ascii"),
                        "scores":[[int(key.split("_")[0]),prob] for key,prob in scores],
                        "cnn_scores":[[int(key.split("_")[0]),prob] for key,prob in cnn_scores]})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="127.0.0.1", help="IP-адрес сетевого интерфейса")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--open-browser", action="store_true", help="Открыть сайт в браузере")
    args = parser.parse_args()
    torch.set_num_threads(2)
    with ThreadingHTTPServer((args.host,args.port),Handler) as server:
        server.inference_lock = Lock()
        server.banknotes = BanknoteMatcher()
        server.predict = phone_predictor(ROOT/"results/course/user_phone/candidate.pt")
        server.cnn_predict, _ = predictor(ROOT/"results/course/cnn/model.pt")
        print(f"http://{server.server_address[0]}:{server.server_port}",flush=True)
        if args.open_browser:
            webbrowser.open(f"http://127.0.0.1:{server.server_port}")
        server.serve_forever()


if __name__ == "__main__":
    main()
