import torch
from PIL import Image
from torchvision import models, transforms


def build_model(num_classes: int = 38) -> torch.nn.Module:
    model = models.mobilenet_v2(weights=None)
    model.classifier[1] = torch.nn.Linear(model.last_channel, num_classes)
    return model


def transform_image(image: Image.Image, image_size: int = 224) -> torch.Tensor:
    transform = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
    ])
    return transform(image.convert("RGB"))
