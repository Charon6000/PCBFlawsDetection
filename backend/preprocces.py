import numpy as np
import config, torch
import matplotlib.pyplot as plt
import torchvision.transforms.v2 as T
from torchvision.io import ImageReadMode, decode_image
from torchvision.transforms.v2 import functional as F
from torch.utils.data import DataLoader, TensorDataset, random_split
from pathlib import Path

def get_Images_Labels():
    print("Collecting data...")

    all_images = []
    all_labels= []

    image_files = sorted(
        (f for f in config.IMAGES_PATH.iterdir() if f.suffix.lower() == ".jpg"),
        key=lambda f: int(f.stem.split("_")[0]),
    )

    # Geting every Image label and Matrix
    for img_path in image_files:
        label_path = config.LABELS_PATH / f"{img_path.stem}.txt"
        if not label_path.exists():
            print(f"No label for: {img_path.name}")
            continue

        image_matrix = decode_image(str(img_path), mode=ImageReadMode.RGB)
        all_images.append(image_matrix)

        with open(label_path, "r", encoding="utf-8") as k:
            labels = k.read().strip().split('\n')
            label = []
            for i in labels:
                label.append(i.split(' '))
            all_labels.append(label)
    return all_images, all_labels

def train_test_valid_Tensors(img_size=(512, 512)):
    toTensor = T.Compose([
        T.ToImage(),
        T.Resize(img_size, antialias=True),
        T.RandomHorizontalFlip(p=0.5),
        T.RandomVerticalFlip(p=0.5),
        T.ToDtype(torch.float32, scale=True),
        T.ToPureTensor()
    ])

    X_raw, Y_raw = get_Images_Labels()

    processed = [toTensor(img) for img in X_raw]

    X = torch.stack(processed)
    Y = torch.tensor([int(float(rows[0][0])) for rows in Y_raw], dtype=torch.long)

    return X, Y

def split_data(train_ratio=0.75, valid_ratio=0.15):
    # Spliting data into train, test, val datasets
    X, Y = train_test_valid_Tensors()
    full_dataset = TensorDataset(X, Y)

    # shuffeling the data
    total = len(full_dataset)
    train_len = int(total * train_ratio)
    valid_len = int(total * valid_ratio)
    test_len = total - train_len - valid_len

    generator = torch.Generator().manual_seed(42)
    return random_split(full_dataset, [train_len, valid_len, test_len], generator=generator)

def train_valid_test_Loaders(train_data=None, valid_data=None, test_data=None):
    if train_data is None or valid_data is None or test_data is None:
        train_data, valid_data, test_data = split_data()

    # Loaders for smaller and more random training per epoch
    train_loader = DataLoader(train_data, batch_size = 32, shuffle=True)
    valid_loader = DataLoader(valid_data, batch_size = 32)
    test_loader = DataLoader(test_data, batch_size = 32)
    return train_loader, valid_loader, test_loader