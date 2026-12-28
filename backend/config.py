from pathlib import Path
import torch

NUM_CLASSES = 6

# Folder with images and labels from dataset
DATA = Path(__file__).resolve().parent / "data"
MODELS = Path(__file__).resolve().parent / "models"
MANIFEST_PATH = DATA / "manifest.csv"
GROUP_PATTERN = r"(?P<board>\d+)_(?P<defect>spurious_copper|missing_hole|mouse_bite|open_circuit|short|spur)_(?P<photo>\d+)"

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

SPLIT_NAMES = ["test", "train", "val"]

SEED = 42
VALID_RATIO = 0.15
TRAIN_RATIO = 0.75

CROP_SIZE = 128
CROP_CONTEXT = 1.2
RAISE_LR = 0.3

# "photo" = all copies and tiles of one photo stay together (minimum needed to avoid leaks),
# "board" = all photos of one physical board stay together (stricter, but only a few boards exist, so the validation and test sets are small and uneven)
GROUP_LEVEL = "photo"

# Checking for the most optiml device to train
def get_device():
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"

CLASS_NAMES = [
    "mouse bite",
    "spur",
    "missing hole",
    "short",
    "open circuit",
    "spurious copper",
]