"""Ensemble and nutrient inference with attribution."""

from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps
from torch import nn
from torchvision import models, transforms

from .common import read_json

MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]


def device_for(request="auto"):
    if request == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if request.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is unavailable. Install the correct PyTorch CUDA build and NVIDIA driver."
        )
    return torch.device(request)


def transform(training=False, size=224):
    ops = [transforms.Resize((size, size))]
    if training:
        ops += [
            transforms.RandomHorizontalFlip(),
            transforms.RandomVerticalFlip(),
            transforms.RandomRotation(15),
        ]
    return transforms.Compose(
        ops + [transforms.ToTensor(), transforms.Normalize(MEAN, STD)]
    )


def decode(image):
    if not isinstance(image, Image.Image):
        image = Image.open(image)
    image = ImageOps.exif_transpose(image).convert("RGB")
    image.load()
    if min(image.size) < 32:
        raise ValueError("Use an image at least 32 pixels across.")
    return image


def build_model(name, classes, pretrained=True):
    if name == "efficientnet_b0":
        m = models.efficientnet_b0(
            weights=models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
        )
    elif name == "mobilenet_v3_small":
        m = models.mobilenet_v3_small(
            weights=models.MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
        )
    else:
        raise ValueError(f"Unknown model: {name}")
    last = m.classifier[-1]
    m.classifier[-1] = nn.Linear(last.in_features, classes)
    return m


class ImagePredictor:
    def __init__(self, directory, device="auto"):
        self.directory = Path(directory)
        self.meta = read_json(self.directory / "metadata.json")
        if not self.meta.get("training_completed"):
            raise ValueError("Checkpoint is not marked trained.")
        self.device = device_for(device)
        self.model = build_model(
            self.meta["model"], len(self.meta["labels"]), False
        ).to(self.device)
        self.model.load_state_dict(
            torch.load(
                self.directory / "weights.pt",
                map_location=self.device,
                weights_only=True,
            )
        )
        self.model.eval()
        self.tf = transform(False, self.meta["image_size"])

    def probabilities(self, image):
        x = self.tf(decode(image)).unsqueeze(0).to(self.device)
        with torch.inference_mode():
            p = (self.model(x) / self.meta["temperature"]).softmax(1)[0].cpu().numpy()
        return p

    def predict(self, image):
        return prediction(self.probabilities(image), self.meta)

    def gradcam(self, image):
        im = decode(image)
        activation = []
        gradients = []

        def hook(module, args, out):
            activation.append(out)
            out.register_hook(lambda g: gradients.append(g))

        handle = self.model.features.register_forward_hook(hook)
        try:
            self.model.zero_grad(set_to_none=True)
            logits = self.model(self.tf(im).unsqueeze(0).to(self.device))
            label = int(logits.argmax(1))
            logits[0, label].backward()
            cam = (
                (activation[0] * gradients[0].mean((2, 3), keepdim=True))
                .sum(1)
                .relu()[0]
            )
            cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
            heat = Image.fromarray(np.uint8(cam.detach().cpu().numpy() * 255)).resize(
                im.size
            )
            from matplotlib import colormaps

            rgb = Image.fromarray(
                np.uint8(colormaps["jet"](np.asarray(heat) / 255)[..., :3] * 255)
            )
            return Image.blend(im, rgb, 0.35)
        finally:
            handle.remove()
            self.model.zero_grad(set_to_none=True)


def prediction(p, meta):
    p = np.asarray(p)
    idx = int(p.argmax())
    score = float(p[idx])
    threshold = meta.get("threshold", 0.7)
    return {
        "status": "ok" if score >= threshold else "uncertain",
        "label": meta["labels"][idx],
        "confidence": score,
        "probabilities": dict(zip(meta["labels"], map(float, p))),
        "model": meta["model"],
        "task": meta["task"],
        "note": "Model probability, not diagnostic certainty; unsupported inputs can still receive high scores.",
    }


class EnsemblePredictor:
    def __init__(self, path, device="auto"):
        path = Path(path)
        self.meta = read_json(path)
        self.members = [
            ImagePredictor(path.parent / p, device) for p in self.meta["members"]
        ]
        if any(m.meta["labels"] != self.meta["labels"] for m in self.members):
            raise ValueError("Ensemble label mismatch.")

    def probabilities(self, image):
        im = decode(image)
        w = self.meta["weight"]
        return w * self.members[0].probabilities(im) + (1 - w) * self.members[
            1
        ].probabilities(im)

    def predict(self, image):
        return prediction(self.probabilities(image), self.meta)

    def gradcam(self, image):
        index = 0 if self.meta["weight"] >= 0.5 else 1
        return self.members[index].gradcam(image)
