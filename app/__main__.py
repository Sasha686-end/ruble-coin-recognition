import argparse
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, ttk

from PIL import Image, ImageOps, ImageTk
from ml.inference import DEFAULT_MODEL, predictor
from ml.banknote_predict import BanknoteMatcher

def build_window(model_path=DEFAULT_MODEL, image_path=None):
    predict, pilot = predictor(model_path)
    banknotes = BanknoteMatcher()
    root = tk.Tk()
    root.title("Распознавание российских монет и купюр")
    body = ttk.Frame(root, padding=22)
    body.pack()
    ttk.Label(body, text="Номинал монеты или купюры", font=("Helvetica", 22, "bold")).pack(anchor="w")
    ttk.Label(body, text="Выберите фото одной монеты со стороны цифры или одной купюры.").pack(anchor="w", pady=(3, 12))
    preview = ttk.Label(body, anchor="center")
    preview.pack(fill="x")
    result = tk.StringVar(value="Ожидание фотографии")
    ttk.Label(body, textvariable=result, justify="left", font=("Helvetica", 15)).pack(anchor="w", pady=12)
    if pilot:
        ttk.Label(body, text="Пилотная модель").pack(anchor="w")

    def show(filename):
        if not filename:
            return
        try:
            with Image.open(filename) as img:
                banknote = banknotes.predict(img)
                scores = None if banknote else predict(img)
                thumb = ImageTk.PhotoImage(ImageOps.contain(ImageOps.exif_transpose(img), (300, 215)))
            preview.configure(image=thumb)
            preview.image = thumb
            if banknote:
                result.set(f"{banknote[1]} ₽ · купюра\nСопоставление с эталоном Банка России.\nПодлинность не проверяется.")
            else:
                result.set("\n".join(f"{key.split('_')[0]} ₽     {value:.1%}" for key, value in scores))
        except (OSError, ValueError, Image.DecompressionBombError):
            preview.configure(image="")
            result.set("Файл не подходит. Выберите фото от 64 пикселей\nпо каждой стороне и до 24 мегапикселей.")

    ttk.Button(body, text="Выбрать фото…", command=lambda: show(filedialog.askopenfilename())).pack(anchor="w")
    if image_path:
        show(image_path)
    return root


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--image", type=Path, help="Открыть указанное изображение при запуске")
    args = parser.parse_args()
    build_window(args.model, args.image).mainloop()


if __name__ == "__main__":
    main()
