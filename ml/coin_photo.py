"""Локализация монеты и нормализация рельефа для телефонных фотографий."""
import cv2
import numpy as np
from PIL import Image, ImageOps


def locate(src):
    if min(src.size) < 64 or src.width * src.height > 24000000:
        raise ValueError("Нужен снимок от 64 пикселей по стороне и до 24 Мп.")
    img = ImageOps.exif_transpose(src).convert("RGB")
    small = img.copy()
    small.thumbnail((680,680))
    gray = cv2.cvtColor(np.array(small), cv2.COLOR_RGB2GRAY)
    side = min(small.size)
    circles = cv2.HoughCircles(cv2.GaussianBlur(gray,(5,5),1),cv2.HOUGH_GRADIENT_ALT,
                               1.3,side/8,param1=140,param2=0.85,
                               minRadius=max(10,side//30),maxRadius=int(side*.54))
    if circles is None:
        return img, False
    # Prefer the largest complete circular contour; scale back to the original pixels.
    for x,y,r in sorted(circles[0],key=lambda c:-c[2]):
        if min(x,y,small.width-x,small.height-y) < 0.88*r:
            continue
        sx,sy=img.width/small.width,img.height/small.height
        box=tuple(round(v) for v in ((x-r)*sx,(y-r)*sy,(x+r)*sx,(y+r)*sy))
        return img.crop(box),True
    return img,False


def relief(img):
    gray = np.array(ImageOps.fit(img.convert("L"),(128,128)))
    yy,xx=np.ogrid[:128,:128]
    disk=(xx-63.5)**2+(yy-63.5)**2 < 61**2
    low,high=np.percentile(gray[disk],[2,98])
    normalized=np.clip((gray.astype(np.float32)-low)*220/max(12,high-low)+15,0,255).astype('uint8')
    normalized[~disk]=245
    return Image.fromarray(normalized).convert("RGB")
