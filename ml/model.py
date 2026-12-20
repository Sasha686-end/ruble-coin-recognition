from pathlib import Path
from PIL import Image, ImageOps
from torch import nn
from torchvision import models, transforms as T

ROOT = Path(__file__).resolve().parents[1]


def prepare(img):
    if min(img.size) < 64 or img.width * img.height > 24000000:
        raise ValueError("Нужен снимок от 64 пикселей по каждой стороне и до 24 Мп.")
    img = ImageOps.exif_transpose(img).convert("RGBA")
    return ImageOps.pad(Image.alpha_composite(Image.new("RGBA", img.size, "white"), img)
                        .convert("RGB"), (128, 128), color="white")


def transform(training=False):
    steps = [prepare]
    if training:
        steps.extend([T.RandomRotation(12, fill=(255, 255, 255)), T.ColorJitter(0.15, 0.15, 0.1)])
    return T.Compose(steps + [T.ToTensor(), T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])


def network(name, count, pretrained=False):
    if name == "resnet18":
        model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT if pretrained else None)
        model.fc = nn.Linear(model.fc.in_features, count)
        return model
    blocks = []
    channels = 3
    for width in (16, 32, 64):
        blocks.extend([nn.Conv2d(channels, width, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2)])
        channels = width
    return nn.Sequential(*blocks, nn.AdaptiveAvgPool2d((4, 4)), nn.Flatten(), nn.Linear(1024, count))
