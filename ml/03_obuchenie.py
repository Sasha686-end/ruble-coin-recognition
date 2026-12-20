import argparse
import csv
import torch
from torch import nn
from torch.utils.data import DataLoader, Subset
from torchvision.datasets import ImageFolder
from .model import ROOT, network, transform


def load(folder, training):
    return ImageFolder(folder, transform(training), loader=lambda p: read_image(p))


def read_image(path):
    from PIL import Image
    with Image.open(path) as img:
        return img.copy()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--model", choices=["cnn", "resnet18"], default="cnn")
    parser.add_argument("--epochs", type=int, default=12)
    args = parser.parse_args()
    torch.manual_seed(42)
    torch.set_num_threads(2)
    if args.epochs < 1:
        parser.error("Нужна хотя бы одна эпоха")
    if args.pilot:
        train = load(ROOT / "images", True)
        with (ROOT / "results/audit.csv").open() as f:
            approved = {str(ROOT / r["file"]) for r in csv.DictReader(f) if r["status"] == "ok"}
        classes = train.classes
        train = Subset(train, [i for i, (p, _) in enumerate(train.samples) if p in approved])
        val = None
    else:
        train = load(ROOT / "data/train", True)
        val = load(ROOT / "data/val", False)
        classes = train.classes
        if classes != val.classes:
            raise ValueError("Разные классы в train и val")
    model = network(args.model, len(classes), pretrained=args.model == "resnet18")
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001 if args.model == "cnn" else 0.0001)
    criterion = nn.CrossEntropyLoss()
    best = -1
    out = ROOT / "results" / ("pilot" if args.pilot else "course") / args.model
    out.mkdir(parents=True, exist_ok=True)
    with (out / "history.csv").open("w") as log:
        writer = csv.writer(log)
        writer.writerow(["epoch", "train_loss", "train_accuracy", "val_loss", "val_accuracy"])
        for epoch in range(1, args.epochs+1):
            model.train()
            train_correct = 0
            loss_sum = 0
            for x, y in DataLoader(train, batch_size=16, shuffle=True):
                optimizer.zero_grad()
                logits = model(x)
                train_correct += (logits.argmax(1) == y).sum().item()
                loss = criterion(logits, y)
                loss.backward()
                optimizer.step()
                loss_sum += loss.item()*len(y)
            val_loss = None
            accuracy = None
            if val is not None:
                model.eval()
                with torch.no_grad():
                    correct = 0
                    val_loss = 0
                    for x, y in DataLoader(val, batch_size=16):
                        logits = model(x)
                        correct += (logits.argmax(1) == y).sum().item()
                        val_loss += criterion(logits, y).item() * len(y)
                    val_loss /= len(val)
                accuracy = correct/len(val)
            writer.writerow([epoch, loss_sum/len(train), train_correct/len(train), val_loss, accuracy])
            log.flush()
            if accuracy is None or accuracy > best:
                if accuracy is not None:
                    best = accuracy
                torch.save(dict(model=args.model, classes=classes, weights=model.state_dict(),
                                pilot=args.pilot, epoch=epoch), out / "model.pt")
    print(out / "model.pt")


if __name__ == "__main__":
    main()
