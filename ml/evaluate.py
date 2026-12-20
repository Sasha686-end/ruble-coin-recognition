"""Оценка зафиксированных контрольных точек на val и test."""
import csv
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from torch.utils.data import DataLoader
from torchvision.datasets import ImageFolder
from .model import ROOT, network, transform

OUT = ROOT / "results/course"


def evaluate():
    torch.set_num_threads(2)
    with (OUT/"metrics.csv").open("w", newline="") as metrics, (OUT/"predictions.csv").open("w", newline="") as pred:
        summary, details = csv.writer(metrics), csv.writer(pred)
        summary.writerow(["model","split","epoch","correct","total","accuracy","macro_f1","f1_1","f1_2","f1_5","f1_10"])
        details.writerow(["model","split","file","true","predicted","probability"])
        for name in ("cnn","resnet18"):
            saved = torch.load(OUT/name/"model.pt", map_location="cpu", weights_only=True)
            classes = saved["classes"]
            model = network(name,len(classes))
            model.load_state_dict(saved["weights"])
            model.eval()
            for split in ("val","test"):
                ds = ImageFolder(ROOT/"data"/split,transform())
                assert ds.classes == classes
                truth, guessed = [], []
                with torch.inference_mode():
                    for x, y in DataLoader(ds,batch_size=16):
                        probs, indices = model(x).softmax(1).max(dim=1)
                        for actual, guess, prob in zip(y.tolist(),indices.tolist(),probs.tolist()):
                            path = Path(ds.samples[len(truth)][0]).relative_to(ROOT)
                            a = int(classes[actual].split("_")[0])
                            g = int(classes[guess].split("_")[0])
                            truth.append(a)
                            guessed.append(g)
                            details.writerow([name,split,path,a,g,prob])
                labels = [1,2,5,10]
                f1 = f1_score(truth,guessed,labels=labels,average=None,zero_division=0)
                correct = sum(a==b for a,b in zip(truth,guessed))
                summary.writerow([name,split,saved["epoch"],correct,len(ds),accuracy_score(truth,guessed),f1.mean(),*f1])
                matrix = confusion_matrix(truth,guessed,labels=labels)
                np.savetxt(OUT/name/f"matrix_{split}.csv",matrix,delimiter=",",fmt="%d",header="1,2,5,10",comments="")


if __name__ == "__main__":
    evaluate()
