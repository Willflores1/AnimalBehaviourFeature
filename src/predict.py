import json
import argparse
from pathlib import Path

import torch
import torch.nn as nn
from PIL import Image
from torchvision import models, transforms

from src.config import MODELS_DIR, IMAGE_SIZE


def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_class_names():
    class_names_path = MODELS_DIR / "cow_behavior_class_names.json"
    with open(class_names_path, "r") as f:
        class_names = json.load(f)
    return class_names


def build_model(num_classes):
    model = models.resnet18(weights=None)
    in_features = model.fc.in_features
    model.fc = nn.Linear(in_features, num_classes)
    return model


def get_prediction_transform():
    return transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
    ])


def load_model_and_classes():
    device = get_device()
    class_names = load_class_names()

    model = build_model(num_classes=len(class_names))
    model_path = MODELS_DIR / "cow_behavior_resnet18.pth"
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.to(device)
    model.eval()

    return model, class_names, device


def predict_pil_image(image, model, class_names, device):
    transform = get_prediction_transform()
    image_tensor = transform(image).unsqueeze(0).to(device)

    with torch.no_grad():
        outputs = model(image_tensor)
        probabilities = torch.softmax(outputs, dim=1)[0]

    predicted_idx = torch.argmax(probabilities).item()
    predicted_class = class_names[predicted_idx]
    confidence = probabilities[predicted_idx].item()

    per_class_probs = {
        class_names[i]: float(probabilities[i].item())
        for i in range(len(class_names))
    }

    return predicted_class, confidence, per_class_probs


def predict_image(image_path):
    model, class_names, device = load_model_and_classes()
    image = Image.open(image_path).convert("RGB")
    return predict_pil_image(image, model, class_names, device)


def main():
    parser = argparse.ArgumentParser(
        description="Predict cow behavior from a cropped cow image."
    )
    parser.add_argument("--image", type=str, required=True, help="Path to the input image")
    args = parser.parse_args()

    image_path = Path(args.image)

    if not image_path.exists():
        raise FileNotFoundError(f"Image not found: {image_path}")

    predicted_class, confidence, per_class_probs = predict_image(image_path)

    print(f"\nImage: {image_path}")
    print(f"Predicted class: {predicted_class}")
    print(f"Confidence: {confidence:.4f}")
    print("\nClass probabilities:")
    for class_name, prob in per_class_probs.items():
        print(f"  {class_name}: {prob:.4f}")


if __name__ == "__main__":
    main()