import torch
from .model import ROOT, network, transform

DEFAULT_MODEL = ROOT / "results/course/resnet18/model.pt"


def predictor(path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    classes = checkpoint["classes"]
    model = network(checkpoint["model"], len(classes))
    model.load_state_dict(checkpoint["weights"])
    model.eval()
    preprocess = transform()

    def predict(img):
        with torch.inference_mode():
            probs = model(preprocess(img).unsqueeze(0)).softmax(1)[0].tolist()
        return sorted(zip(classes, probs), key=lambda pair: -pair[1])

    return predict, checkpoint["pilot"]


