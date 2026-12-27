import argparse
import copy
import json
import random
from pathlib import Path

def split_coco_by_episode(coco_path: Path, val_ratio: float = 0.2, seed: int = 42):
    coco = json.loads(coco_path.read_text())

    # Get all unique episode names (e.g., "episode_00491", "episode_00492", ...)
    episodes = sorted({img["episode"] for img in coco["images"]})
    rng = random.Random(seed)
    shuffled = episodes.copy()
    rng.shuffle(shuffled)

    val_count = max(1, int(round(len(episodes) * val_ratio)))
    val_episodes = set(shuffled[:val_count])
    train_episodes = set(shuffled[val_count:])

    # Group annotations by their original image_id for fast O(1) lookup
    anns_by_img = {}
    for ann in coco["annotations"]:
        anns_by_img.setdefault(ann["image_id"], []).append(ann)

    for split_name, ep_set in [("train_coco.json", train_episodes), ("val_coco.json", val_episodes)]:
        raw_images = [img for img in coco["images"] if img["episode"] in ep_set]
        
        split_images = []
        split_annotations = []
        new_img_id = 1
        new_ann_id = 1

        for img in raw_images:
            old_img_id = img["id"]
            new_img = copy.deepcopy(img)
            new_img["id"] = new_img_id
            split_images.append(new_img)

            for ann in anns_by_img.get(old_img_id, []):
                new_ann = copy.deepcopy(ann)
                new_ann["id"] = new_ann_id
                new_ann["image_id"] = new_img_id
                split_annotations.append(new_ann)
                new_ann_id += 1

            new_img_id += 1

        out_data = {
            "info": coco.get("info", {}),
            "categories": coco["categories"],
            "images": split_images,
            "annotations": split_annotations,
        }

        out_path = coco_path.parent / split_name
        out_path.write_text(json.dumps(out_data))
        print(
            f"{split_name}: {len(ep_set)} episodes | "
            f"{len(split_images)} images (IDs 1..{len(split_images)}) | "
            f"{len(split_annotations)} annotations (IDs 1..{len(split_annotations)})"
        )

    print(f"\nValidation episodes ({len(val_episodes)}): {sorted(val_episodes)}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Split COCO JSON by episode with sequential IDs.")
    parser.add_argument(
        "--coco",
        type=Path,
        default=Path("/mnt/d/ML/RobotLearning/dataset_surgery_fr3_pick_place/coco_annotations.json"),
        help="Path to combined coco_annotations.json",
    )
    parser.add_argument("--val-ratio", type=float, default=0.2, help="Fraction of episodes for validation.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for episode shuffling.")
    args = parser.parse_args()

    split_coco_by_episode(args.coco, args.val_ratio, args.seed)

"""
train_coco.json: 15 episodes | 1678 images (IDs 1..1678) | 12627 annotations (IDs 1..12627)
val_coco.json: 4 episodes | 440 images (IDs 1..440) | 3306 annotations (IDs 1..3306)

Validation episodes (4): ['episode_00004', 'episode_00009', 'episode_00013', 'episode_00014']
"""