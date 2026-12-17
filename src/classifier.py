"""ResNet50 crop classifier."""
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image


def load_classifier(checkpoint_path, device=None):
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    class_to_idx = checkpoint["class_to_idx"]
    class_names = [name for name, _ in sorted(class_to_idx.items(), key=lambda x: x[1])]
    model = models.resnet50(weights=None)
    model.fc = nn.Linear(model.fc.in_features, len(class_names))
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device).eval()

    weights = models.ResNet50_Weights.DEFAULT
    mean, std = weights.transforms().mean, weights.transforms().std
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std),
    ])
    return model, class_names, transform, device


@torch.inference_mode()
def classify_pil(model, image: Image.Image, transform, class_names, device):
    tensor = transform(image.convert("RGB")).unsqueeze(0).to(device)
    probabilities = torch.softmax(model(tensor), dim=1)[0]
    confidence, index = probabilities.max(dim=0)
    return class_names[int(index)], float(confidence), probabilities.cpu().tolist()
