"""Match photographed banknotes against official reference faces using ORB."""
import csv

import cv2
import numpy as np
from PIL import Image, ImageOps

from .model import ROOT

REFS = ROOT / "banknote_refs"


def gray(image):
    image = ImageOps.exif_transpose(image).convert("RGB")
    image.thumbnail((1200, 1200))
    return cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2GRAY)


class BanknoteMatcher:
    def __init__(self, folder=REFS):
        self.orb = cv2.ORB_create(nfeatures=1800, fastThreshold=12)
        self.matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
        self.refs = []
        with (folder / "sources.csv").open(newline="") as source:
            for row in csv.DictReader(source):
                with Image.open(folder / row["file"]) as image:
                    keypoints, descriptors = self.orb.detectAndCompute(gray(image), None)
                if descriptors is None or len(keypoints) < 30:
                    raise ValueError(f"Нет признаков на {row['file']}")
                self.refs.append((int(row["nominal"]), row["file"], keypoints, descriptors))

    def predict(self, image):
        return self.match(image)[0]

    def match(self, image):
        if min(image.size) < 64 or image.width * image.height > 24000000:
            raise ValueError("Нужен снимок от 64 пикселей по стороне и до 24 Мп.")
        query = gray(image)
        points, descriptors = self.orb.detectAndCompute(query, None)
        if descriptors is None or len(points) < 12:
            return None, {100: 0, 1000: 0, 5000: 0}
        best = None
        evidence = {100: 0, 1000: 0, 5000: 0}
        for nominal, filename, reference_points, reference_desc in self.refs:
            pairs = self.matcher.knnMatch(reference_desc, descriptors, k=2)
            good = [a for a, b in pairs if a.distance < .72 * b.distance]
            if len(good) < 12:
                continue
            src = np.float32([reference_points[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
            dst = np.float32([points[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
            homography, mask = cv2.findHomography(src, dst, cv2.RANSAC, 5)
            if homography is None or mask is None:
                continue
            inliers = int(mask.sum())
            # A few incidental matches are common on patterned coin photographs.
            if inliers / len(good) < .35:
                continue
            evidence[nominal] = max(evidence[nominal], inliers)
            if inliers < 25:
                continue
            result = (inliers, nominal, filename)
            if best is None or result > best:
                best = result
        return best, evidence
