import sys
import json
import pandas as pd
import great_expectations as ge
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MERGED_DIR = PROJECT_ROOT / "data" / "merged"


def validate_split(ann_file_path):
    print(f"Validating {ann_file_path.name}...")

    if not ann_file_path.exists():
        print(f"File {ann_file_path} does not exist.")
        return False

    try:
        with open(ann_file_path, "r") as f:
            data = json.load(f)
    except Exception as e:
        print(f"Failed to parse JSON file {ann_file_path}: {e}")
        return False

    images = data.get("images", [])
    annotations = data.get("annotations", [])
    categories = data.get("categories", [])

    # 0. Exactly one category, and every annotation must reference it -- this
    # is what a training config with num_classes=1 requires. merge_coco.py is
    # supposed to guarantee this by construction; this check exists so a
    # regression there (or a hand-edited/foreign annotation file) fails here
    # instead of surfacing as a training crash inside YOLOX's one_hot.
    if len(categories) != 1:
        print(
            f"Validation failed: expected exactly 1 category, found {len(categories)}: "
            f"{[c.get('name') for c in categories]}."
        )
        return False

    expected_category_id = categories[0]["id"]

    if annotations:
        df_cat = pd.DataFrame(annotations)[["category_id"]]
        ge_cat = ge.from_pandas(df_cat)
        res_cat = ge_cat.expect_column_values_to_be_in_set(
            "category_id", [expected_category_id]
        )
        if not res_cat.success:
            print(
                f"Validation failed: all annotation category_id values must equal "
                f"{expected_category_id} (the single '{categories[0]['name']}' category)."
            )
            return False

    if not images:
        print("Warning: No images found in annotation file.")
        return True

    # 1. Image dimension bounds (width and height > 0)
    df_images = pd.DataFrame(images)
    ge_images = ge.from_pandas(df_images)

    res_w = ge_images.expect_column_values_to_be_between("width", min_value=1)
    res_h = ge_images.expect_column_values_to_be_between("height", min_value=1)

    if not (res_w.success and res_h.success):
        print("Validation failed: Image dimensions (width/height) must be > 0.")
        return False

    if not annotations:
        print("No annotations found. All samples are negative samples (valid).")
        return True

    # 2. Annotation bounding boxes fitting within image boundaries
    df_ann = pd.DataFrame(annotations)

    # Expand bbox [x_min, y_min, width, height]
    df_ann["x_min"] = df_ann["bbox"].apply(
        lambda b: b[0] if isinstance(b, list) and len(b) >= 4 else 0.0
    )
    df_ann["y_min"] = df_ann["bbox"].apply(
        lambda b: b[1] if isinstance(b, list) and len(b) >= 4 else 0.0
    )
    df_ann["bbox_w"] = df_ann["bbox"].apply(
        lambda b: b[2] if isinstance(b, list) and len(b) >= 4 else 0.0
    )
    df_ann["bbox_h"] = df_ann["bbox"].apply(
        lambda b: b[3] if isinstance(b, list) and len(b) >= 4 else 0.0
    )

    # Merge with image dimensions to obtain boundaries
    df_merged = df_ann.merge(
        df_images[["id", "width", "height"]],
        left_on="image_id",
        right_on="id",
        suffixes=("", "_img"),
    )

    df_merged["x_max"] = df_merged["x_min"] + df_merged["bbox_w"]
    df_merged["y_max"] = df_merged["y_min"] + df_merged["bbox_h"]

    df_merged["x_max_fits"] = df_merged["x_max"] <= df_merged["width"]
    df_merged["y_max_fits"] = df_merged["y_max"] <= df_merged["height"]
    df_merged["coords_non_negative"] = (
        (df_merged["x_min"] >= 0)
        & (df_merged["y_min"] >= 0)
        & (df_merged["bbox_w"] >= 0)
        & (df_merged["bbox_h"] >= 0)
    )

    ge_ann = ge.from_pandas(df_merged)

    res_x_fits = ge_ann.expect_column_values_to_be_in_set("x_max_fits", [True])
    res_y_fits = ge_ann.expect_column_values_to_be_in_set("y_max_fits", [True])
    res_non_neg = ge_ann.expect_column_values_to_be_in_set(
        "coords_non_negative", [True]
    )

    if not (res_x_fits.success and res_y_fits.success and res_non_neg.success):
        print(
            "Validation failed: Annotation bounding boxes must fit within image boundaries and be non-negative."
        )
        return False

    print(f"Validation successful for {ann_file_path.name}.")
    return True


def main():
    ann_dir = MERGED_DIR / "annotations"

    ann_files = list(ann_dir.glob("*.json"))
    if not ann_files:
        # No silent fallback to the raw, un-merged per-source files here: those
        # legitimately have multiple categories (merge_coco.py's whole job is
        # to normalize that away), so "validating" them would either report a
        # false pass on the wrong data or -- with the category checks above --
        # fail for a reason that has nothing to do with real data quality.
        print(
            f"No annotation files found in {ann_dir}. Run scripts/merge_coco.py first."
        )
        sys.exit(1)

    all_success = True
    for ann_file in ann_files:
        success = validate_split(ann_file)
        if not success:
            all_success = False

    if not all_success:
        print("Data integrity check failed!")
        sys.exit(1)
    else:
        print("All data integrity checks passed.")


if __name__ == "__main__":
    main()
