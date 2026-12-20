"""Дообучение на размеченных фото телефона с добавлением каталожных примеров."""
import csv
import random
from copy import deepcopy
from PIL import Image
import torch
from torch.utils.data import DataLoader, ConcatDataset, Subset
from .coin_photo import locate, relief
from .model import ROOT, network
from .train_phone import Photos, OUT

USER_OUT = ROOT / "results/course/user_phone"


def main():
    random.seed(42)
    torch.manual_seed(42)
    torch.set_num_threads(3)
    checkpoint = torch.load(OUT / "model.pt", weights_only=True, map_location="cpu")
    classes = checkpoint["classes"]
    catalogue = Photos("train")
    assert classes == catalogue.classes
    phone = deepcopy(catalogue)
    phone.samples = []
    with (ROOT / "phone_data/manifest.csv").open() as f:
        for row in csv.DictReader(f):
            if row["split"] == "train":
                path = ROOT / row["file"]
                with Image.open(path) as im:
                    crop, _ = locate(im)
                    phone.samples.append((relief(crop),classes.index(path.parent.name)))
    model = network("resnet18",len(classes))
    model.load_state_dict(checkpoint["weights"])
    optimizer = torch.optim.Adam(model.parameters(),lr=0.000035)
    criterion = torch.nn.CrossEntropyLoss()
    for epoch in range(5):
        replay = Subset(catalogue,random.sample(range(len(catalogue)),3*len(phone)))
        batch = ConcatDataset([phone,phone,phone,replay])
        model.train()
        for x,y in DataLoader(batch,batch_size=24,shuffle=True):
            optimizer.zero_grad()
            criterion(model(x),y).backward()
            optimizer.step()
    USER_OUT.mkdir(exist_ok=True)
    torch.save(dict(weights=model.state_dict(),classes=classes,epoch=5),USER_OUT/"candidate.pt")


if __name__=="__main__":
    main()
