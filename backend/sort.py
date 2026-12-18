import shutil
import config

def sort_data():
    config.IMAGES_PATH.mkdir(parents=True, exist_ok=True)
    config.LABELS_PATH.mkdir(parents=True, exist_ok=True)

    n = 0
    skipped_label = 0

    for split in config.SPLIT_NAMES:
        img_dir, lbl_dir = config.DATA / split / "images", config.DATA / split / "labels"
        if not img_dir.exists() or not lbl_dir.exists():
            continue

        print("Sorting: ", config.DATA / split)

        for img in sorted(img_dir.iterdir()):
            if not img.is_file() or img.suffix.lower() != ".jpg":
                continue

            lbl = lbl_dir / f"{img.stem}.txt"
            if not lbl.exists():
                print(f"Haven't found label for: {img.name}")
                skipped_label +=1
                continue

            n += 1
            shutil.copy(img, config.IMAGES_PATH / f"{n}_pcb.jpg")
            shutil.copy(lbl, config.LABELS_PATH / f"{n}_pcb.txt")

    print(f"Sorted {n} images and {n} labels. And skipped {skipped_label} labels.")

if __name__ == "__main__":
    sort_data()
