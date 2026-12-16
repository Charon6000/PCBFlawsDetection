import shutil
from pathlib import Path

DATA = Path(__file__).resolve().parent.parent / "data"
IMAGES_PATH = DATA / "images"
LABELS_PATH = DATA / "labels"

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


def sort_data():
    IMAGES_PATH.mkdir(parents=True, exist_ok=True)
    LABELS_PATH.mkdir(parents=True, exist_ok=True)

    labels = 0
    images = 0

    for split_dir in SPLITS:
        if not split_dir.exists():
            continue

        print("Sorting:", split_dir)

        for file in split_dir.iterdir():
            if not file.is_file():
                continue

            if file.suffix.lower() == ".txt":
                labels += 1
                shutil.copy(file, LABELS_PATH / f"{labels}_pcb.txt")
                file.unlink(missing_ok=True) # deleting label
            elif file.suffix.lower() == ".jpg":
                images += 1
                shutil.copy(file, IMAGES_PATH / f"{images}_pcb.jpg")
                file.unlink(missing_ok=True) # deleting photo

        # deleting directory
        if split_dir.exists():
            split_dir.rmdir()

    print(f"Copied {images} images and {labels} labels.")


if __name__ == "__main__":
    sort_data()
