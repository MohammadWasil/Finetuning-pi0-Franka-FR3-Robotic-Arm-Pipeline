import argparse
import json
from pathlib import Path
import numpy as np
from PIL import Image
from pycocotools import mask as mask_utils
from tqdm import tqdm

CATEGORIES = [
    {"id": 1, "name": "scalpel", "supercategory": "surgical_instrument"},
    {"id": 2, "name": "tweezers", "supercategory": "surgical_instrument"},
    {"id": 3, "name": "needle_holder", "supercategory": "surgical_instrument"},
    {"id": 4, "name": "langenbeck_retractor", "supercategory": "surgical_instrument"},
    {"id": 5, "name": "clamp", "supercategory": "surgical_instrument"},
    {"id": 6, "name": "transfer_tray", "supercategory": "container"},
    {"id": 7, "name": "instrument_mayo_table", "supercategory": "furniture"},
    {"id": 8, "name": "destination_mayo_table", "supercategory": "furniture"},
]


def build_coco_json(dataset_root: Path, out_json: Path, cameras: list[str]):
    coco = {
        "info": {
            "description": "Franka FR3 Surgical Scrub Nurse Instance Segmentation",
            "version": "1.0",
        },
        "categories": CATEGORIES,
        "images": [],
        "annotations": [],
    }

    img_id = 1
    ann_id = 1

    mask_files = []
    for cam in cameras:
        mask_folder = f"{cam}_mask" if not cam.endswith("_mask") else cam
        mask_files.extend(dataset_root.glob(f"episode_*/{mask_folder}/frame_*.png"))
    mask_files = sorted(set(mask_files))

    if not mask_files:
        print(f"No mask PNGs found under {dataset_root} for cameras: {cameras}")
        return

    for mask_path in tqdm(mask_files, desc="Converting Masks to COCO JSON"):
        episode_dir = mask_path.parent.parent
        mask_folder = mask_path.parent.name              # "wrist_mask" or "topdown_mask"
        rgb_folder = mask_folder.replace("_mask", "_image")
        rgb_path = episode_dir / rgb_folder / mask_path.name

        id_mask = np.array(Image.open(mask_path), dtype=np.uint8)
        h, w = id_mask.shape

        coco["images"].append({
            "id": img_id,
            "file_name": rgb_path.relative_to(dataset_root).as_posix(),
            "mask_file_name": mask_path.relative_to(dataset_root).as_posix(),
            "width": w,
            "height": h,
            "camera": rgb_folder,
            "episode": episode_dir.name,
        })

        for class_id in range(1, 9):
            binary_mask = (id_mask == class_id).astype(np.uint8)
            if not np.any(binary_mask):
                continue

            rle = mask_utils.encode(np.asfortranarray(binary_mask))
            if isinstance(rle, list):
                rle = rle[0]
            rle["counts"] = rle["counts"].decode("utf-8")

            coco["annotations"].append({
                "id": ann_id,
                "image_id": img_id,
                "category_id": class_id,
                "segmentation": rle,
                "area": float(mask_utils.area(rle)),
                "bbox": mask_utils.toBbox(rle).tolist(),  # [x_min, y_min, width, height]
                "iscrowd": 0,
            })
            ann_id += 1

        img_id += 1

    out_json.parent.mkdir(parents=True, exist_ok=True)
    with open(out_json, "w") as f:
        json.dump(coco, f)

    print(f"Saved {out_json} ({len(coco['images'])} images, {len(coco['annotations'])} annotations)")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Convert single-channel uint8 segmentation PNGs into COCO JSON."
    )
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=Path("/mnt/d/ML/RobotLearning/dataset_surgery_fr3_pick_place"),
        help="Root directory containing episode_XXXXX folders.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output COCO JSON path (defaults to <dataset-root>/coco_annotations.json).",
    )
    parser.add_argument(
        "--cameras",
        nargs="+",
        default=["wrist", "topdown"],
        help="Camera prefixes to include (default: wrist topdown).",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    output_path = args.output or (args.dataset_root / "coco_annotations.json")
    build_coco_json(args.dataset_root, output_path, args.cameras)
