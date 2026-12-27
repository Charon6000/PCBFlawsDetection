import numpy as np
import config, torch, math, csv
import torch.nn as nn
from torchvision.io import ImageReadMode, decode_image
from torchvision.transforms.v2 import functional as F
from torch.utils.data import DataLoader, Dataset
from pathlib import Path

# Returns a list of (class_id, cx, cy, w, h) from a YOLO label file. Coordinates are normalized (0-1).
def read_label_file(path):
    boxes = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f.read().strip().splitlines():
            parts = line.split()
            if len(parts) != 5:
                # segm poligon
                continue
            cls = int(float(parts[0]))
            if not 0 <= cls < config.NUM_CLASSES:
                raise ValueError(f"{path} class id {cls} outside of 0..{config.NUM_CLASSES - 1}")
            cx, cy, w, h = (float(v) for v in parts[1:])
            boxes.append((cls, cx, cy, w, h))
    return boxes

# Cuts a square window around the bounding box from the uint8 image [3, H, W].
# The window is crop_size px wide in the original image (the defect keeps its real scale).
# If the box is bigger than that, the window grows and it is resized down to crop_size.
# The window is shifted to stay inside of the image
def crop_defect(image, cx, cy, w, h, crop_size = config.CROP_SIZE, context=config.CROP_CONTEXT):
    _, H, W = image.shape
    side = max(crop_size, math.ceil(max(w * W, h * H) * context))
    side = min(side, H, W)

    left = int(round(cx * W - side / 2))
    left = min(max(left, 0), W-side)
    top = int(round(cy * H - side / 2))
    top = min(max(top, 0), H-side)

    crop = image[:, top:top+side, left:left + side]
    if side != crop_size:
        crop = F.resize(crop, [crop_size, crop_size], antialias=True)
    return crop

def load_groups():
    if not config.MANIFEST_PATH.exists():
        return None
    with open(config.MANIFEST_PATH, "r", encoding="utf-8") as f:
        return {row["new_name"]: row["group"] for row in csv.DictReader(f)}
    
# Reads all image-label pairs and returns:
# X      - uint8 tensor [N, 3, crop_size, crop_size] with the cropped defects
# Y      - long tensor [N] with the class of every defect
# groups - long tensor [N] with the index of the source image (used to split data without leaking)
def get_crops(crop_size = config.CROP_SIZE):
    print("Collecting data...")

    group_of = load_groups()
    if group_of is None:
        print(f"WARNING: no {config.MANIFEST_PATH.name} found, splitting per file. Copies of one photo can end up in train and test at the same time. Run sort.py again to create the manifest.")

    group_ids ={}

    image_files = sorted(
        (f for f in config.IMAGES_PATH.iterdir() if f.suffix.lower() == ".jpg"),
        key=lambda f : int(f.stem.split("_")[0]),
    )

    crops, labels, groups = [],[],[]
    skipped = 0

    for img_path in image_files:
        label_path = config.LABELS_PATH / f"{img_path.stem}.txt"
        if not label_path.exists():
            print(f"Haven't found label for: {img_path.name}")
            skipped +=1
            continue

        boxes = read_label_file(label_path)
        if not boxes:
            skipped +=1 
            continue

        group_key = group_of.get(img_path.stem, img_path.stem) if group_of else img_path.stem
        group_id = group_ids.setdefault(group_key, len(group_ids))

        image = decode_image(str(img_path), mode=ImageReadMode.RGB)
        for cls, cx, cy, w, h in boxes:
            crops.append(crop_defect(image, cx, cy, w, h, crop_size))
            labels.append(cls)
            groups.append(group_id)

    if not crops:
        raise RuntimeError(f"Haven't found samples in {config.IMAGES_PATH}. You should run sort.py first.")
    print(f"Collected {len(crops)} defects from {len(image_files) - skipped} images and skipped {skipped}.")
    return (torch.stack(crops), torch.tensor(labels, dtype=torch.long), torch.tensor(groups, dtype=torch.long))

class CropDataset(Dataset):
    def __init__(self, X, Y, augment=False):
        self.X = X
        self.Y = Y
        self.augment = augment

    def __len__(self):
        return len(self.Y)

    def __getitem__(self, index):
        x = self.X[index]
        if self.augment:
            if torch.rand(1).item() < 0.5:
                x = x.flip(-1)
            if torch.rand(1).item() < 0.5:
                x = x.flip(-2)
            x = torch.rot90(x, int(torch.randint(0, 4, (1,)).item()), dims=(-2,-1))
        return x.float().div(255.0), self.Y[index]

def split_data(train_ratio=0.75, valid_ratio=0.15, seed = config.SEED):
    # Spliting data into train, test, val datasets
    X, Y, groups = get_crops()
    n_images = int(groups.max().item())+1
    generator = torch.Generator().manual_seed(seed)
    order = torch.randperm(n_images, generator=generator)

    train_len = int(n_images * train_ratio)
    valid_len = int(n_images * valid_ratio)

    # 0-train, 1-valid, 2-test
    splits = torch.empty(n_images, dtype=torch.long)
    splits[order[:train_len]] = 0
    splits[order[train_len:train_len + valid_len]] = 1
    splits[order[train_len + valid_len:]] = 2
    splits = splits[groups]

    datasets = []
    for split_id, augment in ((0, True), (1, False), (2, False)):
        mask = splits == split_id
        ds = CropDataset(X[mask], Y[mask], augment=augment)
        counts = torch.bincount(ds.Y, minlength=config.NUM_CLASSES).tolist()
        print(f"{['train', 'valid', 'test'][split_id]}: {len(ds)} defects, samples per class: {counts}")
        datasets.append(ds)
    return tuple(datasets)

def train_valid_test_Loaders(train_data=None, valid_data=None, test_data=None, batch_size = 32):
    if train_data is None or valid_data is None or test_data is None:
        train_data, valid_data, test_data = split_data()

    # Loaders for smaller and more random training per epoch
    train_loader = DataLoader(train_data, batch_size = batch_size, shuffle=True)
    valid_loader = DataLoader(valid_data, batch_size = batch_size)
    test_loader = DataLoader(test_data, batch_size = batch_size)
    return train_loader, valid_loader, test_loader

# standarization layer
class Standarize(nn.Module):
    def __init__(self, mean, std):
        super().__init__()
        self.register_buffer("mean", mean.reshape(1, -1, 1, 1))
        self.register_buffer("std", std.reshape(1, -1, 1, 1).clamp_min(1e-6))

    @classmethod
    def from_data(cls, X_uint8, chunk=1024):
        n_pixels = X_uint8.shape[0] * X_uint8.shape[2] * X_uint8.shape[3]
        total = torch.zeros(X_uint8.shape[1], dtype=torch.float64)
        total_sq = torch.zeros(X_uint8.shape[1], dtype=torch.float64)
        for i in range(0, X_uint8.shape[0], chunk):
            part = X_uint8[i:i + chunk].double().div(255.0)
            total += part.sum(dim = (0,2,3))
            total_sq += part.pow(2).sum(dim = (0,2,3))
        mean = total / n_pixels
        std = (total_sq / n_pixels - mean.pow(2)).clamp_min(0).sqrt()
        return cls(mean.float(), std.float())


    def forward(self, X):
        return (X-self.mean)/self.std