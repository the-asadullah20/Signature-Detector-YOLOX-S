import re
import sys
import os
import shutil
import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"

SIGNATURE_CATEGORY = {"id": 1, "name": "signature", "supercategory": "none"}


def _normalize(name):
    return re.sub(r"[^a-z0-9]", "", str(name).lower())


def _is_signature_category(cat):
    """
    Roboflow COCO exports include a root/placeholder category (supercategory
    "none") alongside real leaf classes -- and leaf ids/names differ across
    sources (some have "stamp", one has a non-signature logo category, one
    leaf is uselessly named "0"). We only ever want the single "signature"
    class, mapped to one canonical id, regardless of what each source calls it.
    """
    supercategory = cat.get("supercategory", "none")
    if supercategory == "none":
        # This is the root placeholder itself, never a usable leaf class.
        return False

    name = _normalize(cat.get("name", ""))
    if "signat" in name:
        return True

    # A leaf named something useless like "0" carries no signal -- fall back
    # to the supercategory name (often the dataset name, e.g. "Signature-Detection").
    if not name or name.isdigit():
        return "signat" in _normalize(supercategory)

    return False


def link_data(src, dst):
    if not dst.exists():
        try:
            dst.symlink_to(src, target_is_directory=True)
            print(f"Created symlink: {dst} -> {src}")
        except OSError:
            # Fallback for Windows vs. Linux hosts
            if sys.platform == "win32":
                os.system(f'mklink /D "{dst}" "{src}"')
            else:
                os.system(f'ln -s "{src}" "{dst}"')
            print(f"Created symlink via system shell: {dst} -> {src}")


def merge_split(dataset_dir, split_prefix, output_dir, output_ann_file):
    # Find all subdirectories matching split_prefix*
    subdirs = list(dataset_dir.glob(f"{split_prefix}*"))
    if not subdirs:
        print(f"No subdirectories found matching {split_prefix}* in {dataset_dir}")
        return {"images": 0, "positives": 0, "negatives": 0}

    print(
        f"Found {len(subdirs)} subdirectories for prefix {split_prefix}: {[d.name for d in subdirs]}"
    )

    # Single canonical output class -- source category ids/names never
    # dictate the output categories (see _is_signature_category).
    merged_data = {"images": [], "annotations": [], "categories": [SIGNATURE_CATEGORY]}

    next_image_id = 1
    next_ann_id = 1

    # Track which images have annotations
    images_with_annotations = set()

    # Ensure output image directory exists
    os.makedirs(output_dir, exist_ok=True)

    for subdir in subdirs:
        ann_file = subdir / "_annotations.coco.json"
        if not ann_file.exists():
            print(
                f"Warning: Annotation file {ann_file} not found. Skipping subdirectory."
            )
            continue

        with open(ann_file, "r") as f:
            coco_data = json.load(f)

        # Classify each source category as signature or not -- root
        # placeholders, "stamp", and any other non-signature category are
        # dropped rather than merged in as their own class.
        is_signature_cat_id = {
            cat["id"]: _is_signature_category(cat)
            for cat in coco_data.get("categories", [])
        }

        # Merge images and copy them
        image_id_map = {}
        skipped_images = 0
        for img in coco_data.get("images", []):
            old_id = img["id"]
            old_filename = img["file_name"]
            src_img_path = subdir / old_filename

            # Only merge and copy if the file exists on disk
            if src_img_path.exists():
                new_id = next_image_id
                image_id_map[old_id] = new_id

                new_filename = f"{subdir.name}_{old_filename}"
                dst_img_path = output_dir / new_filename

                shutil.copy2(src_img_path, dst_img_path)

                new_img = img.copy()
                new_img["id"] = new_id
                new_img["file_name"] = new_filename
                merged_data["images"].append(new_img)

                next_image_id += 1
            else:
                skipped_images += 1

        if skipped_images > 0:
            print(
                f"Note: Skipped {skipped_images} images in {subdir.name} because they were not downloaded."
            )

        # Merge annotations -- drop any whose category isn't signature rather
        # than keeping them under some other class id. An image that loses
        # all its annotations this way is a legitimate negative sample.
        dropped_non_signature = 0
        for ann in coco_data.get("annotations", []):
            old_img_id = ann["image_id"]
            if old_img_id not in image_id_map:
                continue
            if not is_signature_cat_id.get(ann["category_id"], False):
                dropped_non_signature += 1
                continue

            new_img_id = image_id_map[old_img_id]
            images_with_annotations.add(new_img_id)

            new_ann = ann.copy()
            new_ann["id"] = next_ann_id
            new_ann["image_id"] = new_img_id
            new_ann["category_id"] = SIGNATURE_CATEGORY["id"]
            merged_data["annotations"].append(new_ann)

            next_ann_id += 1

        if dropped_non_signature > 0:
            print(
                f"Note: Dropped {dropped_non_signature} non-signature annotations "
                f"in {subdir.name}."
            )

    # Save merged annotations
    os.makedirs(output_ann_file.parent, exist_ok=True)
    with open(output_ann_file, "w") as f:
        json.dump(merged_data, f, indent=4)

    total_imgs = len(merged_data["images"])
    positives = len(images_with_annotations)
    negatives = total_imgs - positives

    return {"images": total_imgs, "positives": positives, "negatives": negatives}


def main():
    dataset_dir = DATA_DIR / "asad.v1.coco"
    if not dataset_dir.exists():
        # Search for any subdirectory in DATA_DIR ending in .coco
        coco_dirs = list(DATA_DIR.glob("*.coco"))
        if coco_dirs:
            dataset_dir = coco_dirs[0]
        else:
            print(
                f"Dataset directory {dataset_dir} does not exist and no .coco directories found in {DATA_DIR}."
            )
            sys.exit(0)

    print(f"Using dataset directory: {dataset_dir}")

    output_base_dir = DATA_DIR / "merged"

    # Configure target split setups
    targets = {
        "train": {
            "prefix": "trainasad",
            "dir": "train2017",
            "file": "instances_train2017.json",
        },
        "val": {
            "prefix": "valasad",
            "dir": "val2017",
            "file": "instances_val2017.json",
        },
        "test": {
            "prefix": "testasad",
            "dir": "test2017",
            "file": "instances_test2017.json",
        },
    }

    for target_name, config in targets.items():
        prefix = config["prefix"]
        if target_name == "val":
            # Check if validasad exists instead of valasad
            val_dirs = list(dataset_dir.glob("validasad*"))
            if val_dirs:
                prefix = "validasad"

        output_dir = output_base_dir / config["dir"]
        output_ann = output_base_dir / "annotations" / config["file"]

        split_totals = merge_split(dataset_dir, prefix, output_dir, output_ann)

        # ZeroDivisionError conditional guards
        num_images = split_totals["images"]
        positives = split_totals["positives"]
        negatives = split_totals["negatives"]

        pct_pos = (positives / num_images * 100) if num_images > 0 else 0
        pct_neg = (negatives / num_images * 100) if num_images > 0 else 0

        print(f"Split: {target_name}")
        print(f"Total images: {num_images}")
        print(f"Positive images: {positives} ({pct_pos:.1f}%)")
        print(f"Negative images: {negatives} ({pct_neg:.1f}%)")
        print("-" * 40)

    # Link output_base_dir to datasets/coco
    datasets_dir = PROJECT_ROOT / "datasets"
    os.makedirs(datasets_dir, exist_ok=True)
    coco_link = datasets_dir / "coco"
    link_data(output_base_dir, coco_link)


if __name__ == "__main__":
    main()
