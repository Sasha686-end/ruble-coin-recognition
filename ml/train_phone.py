"""Адаптация ResNet-18 на train с имитацией поворота и малого масштаба."""
import csv
import random
import torch
from PIL import Image, ImageFilter
from torchvision.datasets import ImageFolder
from torchvision import transforms as T
from torch.utils.data import DataLoader,Dataset
from .model import ROOT,network
from .coin_photo import locate,relief
from .inference import DEFAULT_MODEL

NORMALIZE=T.Compose([T.ToTensor(),T.Normalize([.485,.456,.406],[.229,.224,.225])])
OUT=ROOT/'results/course/phone'


class Photos(Dataset):
    def __init__(self, split):
        self.training=split=='train'
        folder=ImageFolder(ROOT/'data'/split)
        self.classes=folder.classes
        self.samples=[]
        for path,label in folder.samples:
            with Image.open(path) as im:
                crop,_=locate(im)
                self.samples.append((relief(crop),label))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self,idx):
        im,label=self.samples[idx]
        angle=random.uniform(-180,180) if self.training else (idx*47)%360
        side=random.randint(38,128) if self.training else 48+idx%64
        im=im.rotate(angle,Image.Resampling.BILINEAR,fillcolor=(245,245,245))
        im=im.resize((side,side),Image.Resampling.LANCZOS).resize((128,128),Image.Resampling.BICUBIC)
        if self.training:
            im=T.ColorJitter(brightness=.25,contrast=.35)(im)
        return NORMALIZE(im),label


def main():
    torch.manual_seed(42);random.seed(42);torch.set_num_threads(3)
    train,val=Photos('train'),Photos('val')
    ckpt=torch.load(DEFAULT_MODEL,weights_only=True,map_location='cpu')
    model=network('resnet18',4)
    model.load_state_dict(ckpt['weights'])
    opt=torch.optim.Adam(model.parameters(),lr=0.00015)
    loss_fn=torch.nn.CrossEntropyLoss()
    OUT.mkdir(exist_ok=True)
    best=-1
    with (OUT/'history.csv').open('w') as f:
        writer=csv.writer(f);writer.writerow(['epoch','val_correct','val_total'])
        for epoch in range(1,11):
            model.train()
            for x,y in DataLoader(train,batch_size=24,shuffle=True):
                opt.zero_grad()
                loss_fn(model(x),y).backward()
                opt.step()
            model.eval()
            with torch.no_grad():
                correct=sum((model(x).argmax(1)==y).sum().item() for x,y in DataLoader(val,batch_size=24))
            writer.writerow([epoch,correct,len(val)]);f.flush()
            if correct>best:
                best=correct
                torch.save(dict(weights=model.state_dict(),classes=train.classes,epoch=epoch),OUT/'model.pt')


if __name__=='__main__':
    main()
