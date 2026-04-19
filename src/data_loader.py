from collections import Counter
from pathlib import Path

import torch
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms

from src.config import DATA_DIR, IMAGE_SIZE, BATCH_SIZE, RANDOM_SEED


def get_transforms():
    train_transform = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(10),
        transforms.ToTensor(),
    ])

    eval_transform = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
    ])

    return train_transform, eval_transform


def create_dataloaders(train_ratio=0.7, val_ratio=0.15, test_ratio=0.15):
    if abs(train_ratio + val_ratio + test_ratio - 1.0) > 1e-6:
        raise ValueError("train_ratio + val_ratio + test_ratio must equal 1.0")

    train_transform, eval_transform = get_transforms()

    full_dataset = datasets.ImageFolder(root=DATA_DIR)
    class_names = full_dataset.classes

    total_size = len(full_dataset)
    train_size = int(total_size * train_ratio)
    val_size = int(total_size * val_ratio)
    test_size = total_size - train_size - val_size

    generator = torch.Generator().manual_seed(RANDOM_SEED)

    train_subset, val_subset, test_subset = random_split(
        full_dataset,
        [train_size, val_size, test_size],
        generator=generator
    )

    train_dataset = datasets.ImageFolder(root=DATA_DIR, transform=train_transform)
    eval_dataset = datasets.ImageFolder(root=DATA_DIR, transform=eval_transform)

    train_indices = train_subset.indices
    val_indices = val_subset.indices
    test_indices = test_subset.indices

    train_dataset = torch.utils.data.Subset(train_dataset, train_indices)
    val_dataset = torch.utils.data.Subset(eval_dataset, val_indices)
    test_dataset = torch.utils.data.Subset(eval_dataset, test_indices)

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)

    return train_loader, val_loader, test_loader, class_names


def get_class_counts():
    dataset = datasets.ImageFolder(root=DATA_DIR)
    counts = Counter()

    for _, label in dataset.samples:
        class_name = dataset.classes[label]
        counts[class_name] += 1

    return counts, dataset.classes


def print_dataset_summary():
    counts, class_names = get_class_counts()

    print("Cow behavior class counts:")
    for class_name in class_names:
        print(f"{class_name}: {counts[class_name]}")


def get_class_weights():
    counts, class_names = get_class_counts()

    total_samples = sum(counts.values())
    num_classes = len(class_names)

    weights = []
    for class_name in class_names:
        class_count = counts[class_name]
        weight = total_samples / (num_classes * class_count)
        weights.append(weight)

    return torch.tensor(weights, dtype=torch.float32)