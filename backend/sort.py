import shutil, re, csv, argparse
from collections import defaultdict, Counter
import config

# Cuts the Roboflow export suffix, e.g. "01_missing_hole_01_jpg.rf.3f2a9c" -> "01_missing_hole_01"
ROBOFLOW_SUFFIX = re.compile(r"_(?:jpg|jpeg|png)\.rf\.[0-9a-fA-F]+$")

# Returns the key of the ORIGINAL photo
def group_key(stem):
    match = re.search(config.GROUP_PATTERN, stem)
    if match is None:
        return ROBOFLOW_SUFFIX.sub("", stem)
    if config.GROUP_LEVEL == "board":
        return match["board"]
    return f"{match["board"]}_{match["defect"]}_{match["photo"]}"

def sort_data():
    config.IMAGES_PATH.mkdir(parents=True, exist_ok=True)
    config.LABELS_PATH.mkdir(parents=True, exist_ok=True)

    n = 0
    skipped_label = 0
    manifest = []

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

            manifest.append({"new_name": f"{n}_pcb", "original_name": img.name, "split": split, "group":group_key(img.stem)})
    with open(config.MANIFEST_PATH, "w", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["new_name", "original_name", "split", "group"])
        writer.writeheader()
        writer.writerows(manifest)

    groups = len({row["group"] for row in manifest})

    print(f"Sorted {n} images and {n} labels. And skipped {skipped_label} labels.")
    print(f"Found {groups} original photos groups. Manifest saved to {config.MANIFEST_PATH}")
    if groups == n and n >0:
        print("Every file is its own group. If the dataset has copies of the same photo, check GROUP_PATTERN in config.py (python sort.py --inspect).")

# Shows how the file names look and whether copies of one photo are spread over train / val / test.
# Works on the ORIGINAL folders.
def inspect_data():
    rows=[]
    for split in config.SPLIT_NAMES:
        img_dir = config.DATA / split / "images"
        if img_dir.exists():
            rows += [(split, f.name, f.stem) for f in sorted(img_dir.iterdir()) if f.suffix.lower() == ".jpg"]
    if not rows:
        print(f"No images found in {config.DATA}")
        return

    total = len(rows)
    matched = sum(re.search(config.GROUP_PATTERN, stem) is not None for _, _, stem in rows)
    groups = defaultdict(list)
    for split, name, stem in rows:
        groups[group_key(stem)].append((split, name))

    def share(count):
        return f"{count} ({count / total:.0%})"

    print(f"Images: {total}  (per split: {dict(Counter(s for s, _, _ in rows))})")
    print(f"Names matching GROUP_PATTERN: {share(matched)}")
    print(f"Names with 'rotation_': {share(sum('rotation_' in n for _, n, _ in rows))}, "
          f"'light_': {share(sum('light_' in n for _, n, _ in rows))}, "
          f"Roboflow '.rf.': {share(sum('.rf.' in n for _, n, _ in rows))}")
    print(f"Original photos (groups, GROUP_LEVEL='{config.GROUP_LEVEL}'): {len(groups)}, "
          f"files per group: mean {total / len(groups):.1f}, max {max(len(v) for v in groups.values())}")

    spread = {k: v for k, v in groups.items() if len({s for s, _ in v}) > 1}
    in_spread = sum(len(v) for v in spread.values())
    print(f"Groups that are spread over more than one split: {len(spread)} of {len(groups)} "
          f"({in_spread} files = {in_spread / total:.0%} of all images)")
    
    if spread:
        print("-> copies of the same photo are in different splits: the original split of the dataset leaks, "
              "so train/val/test scores are too optimistic. The split in this project is done per group, so it is not affected.")
    else:
        print("-> no group is spread over several splits.")

    print("\nExamples (file name -> group):")
    for split, name, stem in rows[:: max(1, total // 8)][:8]:
        print(f"  [{split}] {name} -> {group_key(stem)}")
    
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--inspect", action="store_true", help="only show the file name patterns and the groups, do not copy anything")
    args = parser.parse_args()
    if args.inspect:
        inspect_data()
    else:
        sort_data()
