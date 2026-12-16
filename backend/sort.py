import shutil
import config
from pathlib import Path

def sort_data():
    config.IMAGES_PATH.mkdir(parents=True, exist_ok=True)
    config.LABELS_PATH.mkdir(parents=True, exist_ok=True)

    labels = 0
    images = 0

    for split_dir in config.SPLITS:
        if not split_dir.exists():
            continue

        print("Sorting:", split_dir)

        for file in split_dir.iterdir():
            if not file.is_file():
                continue

            if file.suffix.lower() == ".txt":
                labels += 1
                shutil.copy(file, config.LABELS_PATH / f"{labels}_pcb.txt")
                file.unlink(missing_ok=True) # deleting label
            elif file.suffix.lower() == ".jpg":
                images += 1
                shutil.copy(file, config.IMAGES_PATH / f"{images}_pcb.jpg")
                file.unlink(missing_ok=True) # deleting photo

        # deleting directory
        if split_dir.exists():
            split_dir.rmdir()

    print(f"Copied {images} images and {labels} labels.")


if __name__ == "__main__":
    sort_data()
