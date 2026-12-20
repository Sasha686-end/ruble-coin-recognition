"""Отдельный эксперимент на 14 каталожных реверсах Банка России."""
import csv
from PIL import Image, ImageFilter, ImageOps
import torch
from app.__main__ import predictor, DEFAULT_MODEL
from .model import ROOT


def variants(img):
    img = ImageOps.pad(img.convert("RGB"),(256,256),color="white")
    yield "original",img
    yield "rotation90",img.transpose(Image.Transpose.ROTATE_90)
    yield "rotation180",img.transpose(Image.Transpose.ROTATE_180)
    yield "blur",img.filter(ImageFilter.GaussianBlur(radius=6))
    scene = Image.new("RGB",(512,512),(146,132,119))
    scene.paste(img.resize((128,128)),(270,115))
    yield "small",scene


def main():
    torch.set_num_threads(2)
    predict,_=predictor(DEFAULT_MODEL)
    out=ROOT/"results/course/stress"
    out.mkdir(exist_ok=True)
    with (out/"predictions.csv").open("w") as f:
        writer=csv.writer(f)
        writer.writerow(["source","change","true","predicted","probability","image"])
        for src in sorted((ROOT/"images").glob("*/*.png")):
            label=src.parent.name.split("_")[0]
            with Image.open(src) as original:
                for change,img in variants(original):
                    (best,prob),*rest=predict(img)
                    dest=out/(src.stem+"_"+change+".png")
                    img.save(dest)
                    writer.writerow([src.relative_to(ROOT),change,label,best.split("_")[0],prob,dest.relative_to(ROOT)])


if __name__=="__main__":
    main()
