"""Распознавание рельефа монеты при разных ориентациях."""
import numpy as np
import torch
from PIL import Image
from .coin_photo import locate,relief
from .model import ROOT,network
from .train_phone import NORMALIZE


def phone_predictor(path=ROOT/"results/course/phone/model.pt"):
    ckpt=torch.load(path,weights_only=True,map_location='cpu')
    model=network('resnet18',len(ckpt['classes']))
    model.load_state_dict(ckpt['weights'])
    model.eval()

    def predict(im):
        crop,found=locate(im)
        face=relief(crop)
        views=torch.stack([NORMALIZE(face.rotate(a,Image.Resampling.BILINEAR,fillcolor=(245,245,245)))
                           for a in range(0,360,45)])
        with torch.inference_mode():
            probs=model(views).softmax(1)
        mean=probs.mean(0)
        best=int(mean.argmax())
        scores=sorted(zip(ckpt['classes'],mean.tolist()),key=lambda row:-row[1])
        consistent=int((probs.argmax(1)==best).sum())>=6
        clear=consistent and float(mean[best])>=0.65
        if not found and max(im.size)/min(im.size)>1.25:
            clear=False
        return scores,crop,found,clear
    return predict
