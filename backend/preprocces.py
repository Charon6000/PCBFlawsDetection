import numpy as np
import config, torch
import matplotlib.pyplot as plt
import torchvision.transforms.v2 as T
from torchvision.io import ImageReadMode, decode_image
from pathlib import Path

def get_Images_Labels():
    all_images = []
    all_labels= []

    image_files = sorted(
        (f for f in config.IMAGES_PATH.iterdir() if f.suffix.lower() == ".jpg"),
        key=lambda f: int(f.stem.split("_")[0]),
    )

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
