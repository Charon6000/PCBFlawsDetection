from pathlib import Path

# Folder with images and labels from dataset
DATA = Path(__file__).resolve().parent / "data"
MODELS = Path(__file__).resolve().parent / "models"

# folders with images and labels
IMAGES_PATH = DATA / "images"
LABELS_PATH = DATA / "labels"

# The way of spliting standard dataset
SPLITS = [
    DATA / "test" / "images",
    DATA / "test" / "labels",
    DATA / "train" / "images",
    DATA / "train" / "labels",
    DATA / "val" / "images",
    DATA / "val" / "labels",
    # subfolders should be above cause of the removing process
    DATA / "test",
    DATA / "train",
    DATA / "val"
]