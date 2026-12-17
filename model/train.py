import copy
import os
import random
import time

import numpy as np
from sklearn.model_selection import StratifiedShuffleSplit
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets, models, transforms

# Configuration
DATA_DIR = os.path.join("data")  # Expects 'Training' (5,712) and 'Testing' (1,311)
MODEL_SAVE_PATH = "brain_tumor_resnet18.pth"
CHECKPOINT_FILE = "checkpoint.pth"
BATCH_SIZE = 16
NUM_EPOCHS = 10
LEARNING_RATE = 0.001
VAL_FRACTION = 0.15
SEED = 42
CLASSES = ["glioma", "meningioma", "notumor", "pituitary"]


def set_seed(seed: int = SEED) -> None:
    """Fix RNG seeds across Python, NumPy, and PyTorch for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class SubsetWithTransform(Dataset):
    """Wrap an ImageFolder subset with split-specific torchvision transforms."""

    def __init__(self, base_dataset: datasets.ImageFolder, indices: np.ndarray, transform):
        self.base_dataset = base_dataset
        self.indices = indices
        self.transform = transform

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, idx: int):
        path, target = self.base_dataset.samples[self.indices[idx]]
        img = self.base_dataset.loader(path)
        if self.transform is not None:
            img = self.transform(img)
        return img, target


def build_resnet18(num_classes: int = len(CLASSES), pretrained: bool = True) -> nn.Module:
    weights = models.ResNet18_Weights.DEFAULT if pretrained else None
    model = models.resnet18(weights=weights)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model


def train_model() -> None:
    set_seed(SEED)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    train_transforms = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(15),
        transforms.ColorJitter(brightness=0.1, contrast=0.1),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])

    eval_transforms = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])

    train_root = os.path.join(DATA_DIR, "Training")
    test_root = os.path.join(DATA_DIR, "Testing")
    if not os.path.exists(train_root) or not os.path.exists(test_root):
        raise FileNotFoundError(f"Expected both '{train_root}' and '{test_root}' to exist.")

    base_train = datasets.ImageFolder(train_root)
    targets = np.array(base_train.targets)
    splitter = StratifiedShuffleSplit(n_splits=1, test_size=VAL_FRACTION, random_state=SEED)
    train_idx, val_idx = next(splitter.split(np.zeros(len(targets)), targets))

    train_dataset = SubsetWithTransform(base_train, train_idx, train_transforms)
    val_dataset = SubsetWithTransform(base_train, val_idx, eval_transforms)
    test_dataset = datasets.ImageFolder(test_root, eval_transforms)

    dataloaders = {
        "train": DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0),
        "val": DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0),
    }
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    dataset_sizes = {"train": len(train_dataset), "val": len(val_dataset), "test": len(test_dataset)}
    print(
        f"Split counts -> Train: {dataset_sizes['train']}, "
        f"Val (stratified 15%): {dataset_sizes['val']}, "
        f"Held-out Test: {dataset_sizes['test']}"
    )

    model = build_resnet18(num_classes=len(CLASSES), pretrained=True).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=7, gamma=0.1)

    since = time.time()
    best_model_wts = copy.deepcopy(model.state_dict())
    best_acc = 0.0
    start_epoch = 0

    if os.path.exists(CHECKPOINT_FILE):
        print(f"Found checkpoint: {CHECKPOINT_FILE}. Resuming training...")
        checkpoint = torch.load(CHECKPOINT_FILE, map_location=device)
        model.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        start_epoch = checkpoint["epoch"] + 1
        best_acc = checkpoint["best_acc"]
        if os.path.exists(MODEL_SAVE_PATH):
            best_model_wts = copy.deepcopy(torch.load(MODEL_SAVE_PATH, map_location=device))
        else:
            best_model_wts = copy.deepcopy(model.state_dict())
        if "scheduler_state_dict" in checkpoint:
            scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        print(f"Resuming from Epoch {start_epoch}")

    for epoch in range(start_epoch, NUM_EPOCHS):
        print(f"Epoch {epoch}/{NUM_EPOCHS - 1}\n" + "-" * 10)
        for phase in ["train", "val"]:
            model.train() if phase == "train" else model.eval()
            running_loss = 0.0
            running_corrects = 0

            for inputs, labels in dataloaders[phase]:
                inputs, labels = inputs.to(device), labels.to(device)
                optimizer.zero_grad()

                with torch.set_grad_enabled(phase == "train"):
                    outputs = model(inputs)
                    _, preds = torch.max(outputs, 1)
                    loss = criterion(outputs, labels)
                    if phase == "train":
                        loss.backward()
                        optimizer.step()

                running_loss += loss.item() * inputs.size(0)
                running_corrects += torch.sum(preds == labels.data)

            if phase == "train":
                scheduler.step()

            epoch_loss = running_loss / dataset_sizes[phase]
            epoch_acc = running_corrects.double().item() / dataset_sizes[phase]
            print(f"{phase} Loss: {epoch_loss:.4f} Acc: {epoch_acc:.4f}")

            if phase == "val" and epoch_acc > best_acc:
                best_acc = epoch_acc
                best_model_wts = copy.deepcopy(model.state_dict())
                torch.save(model.state_dict(), MODEL_SAVE_PATH)
                print(f"New Best Val Model Saved! ({best_acc:.4f})")

        torch.save(
            {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "best_acc": best_acc,
            },
            CHECKPOINT_FILE,
        )

    time_elapsed = time.time() - since
    print(f"Training complete in {time_elapsed // 60:.0f}m {time_elapsed % 60:.0f}s")
    print(f"Best Val Acc: {best_acc:.4f}")

    # Final single pass on strictly held-out Testing set
    model.load_state_dict(best_model_wts)
    model.eval()
    test_corrects = 0
    with torch.no_grad():
        for inputs, labels in test_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            _, preds = torch.max(outputs, 1)
            test_corrects += torch.sum(preds == labels.data)
    test_acc = test_corrects.double().item() / dataset_sizes["test"]
    print(f"Held-out Testing Acc: {test_acc:.4f}")


if __name__ == "__main__":
    train_model()
