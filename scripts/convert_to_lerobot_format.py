import json
import shutil
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm
import tyro
from huggingface_hub import HfApi
from lerobot.datasets.lerobot_dataset import HF_LEROBOT_HOME, LeRobotDataset


def main(
    data_dir: str = "/mnt/d/ML/RobotLearning/dataset_surgery_fr3_pick_place",
    repo_id: str = "wasil11/Franka-FR3-Surgical-Scrub-Nurse-Simulation-Unity3D",
    push_to_hub: bool = True,
    private: bool = False,
):
    raw_dir = Path(data_dir)
    with open(raw_dir / "dataset_info.json", "r", encoding="utf-8") as f:
        meta = json.load(f)

    fps = int(meta.get("fps", 15))
    default_prompt = meta.get(
        "prompt", "pick up the red ball and place it on the green platform"
    )

    episode_dirs = sorted(raw_dir.glob("episode_*"))
    print(f"Found {len(episode_dirs)} episodes in {raw_dir}")
    if not episode_dirs:
        raise FileNotFoundError(f"No episode_* folders found in {raw_dir}")

    sample_ep = episode_dirs[0]

    # 1. Read 8D (ball) vs 12D (surgery) state dimension directly from dataset_info.json
    state_dim = int(meta.get("state_dim", 8))
    has_12d_state = state_dim == 12

    state_cols = [f"state_j{i}" for i in range(7)] + ["state_gripper"]
    if has_12d_state:
        state_cols += ["state_x_tool", "state_y_tool", "state_x_tray", "state_y_tray"]

    action_cols = [f"action_j{i}" for i in range(7)] + ["action_gripper"]
    print(f"Loaded {state_dim}D state vector ({'Surgical' if has_12d_state else 'Ball'} mode)")

    # 2. Auto-detect image resolutions and optional 3rd top-down camera
    image_size = meta.get("image_size", [])
    if image_size:
        ext_w, ext_h = image_size
        wrist_w, wrist_h = image_size
    else:
        with Image.open(sample_ep / "exterior_image" / "frame_00000.png") as im:
            ext_w, ext_h = im.size
        with Image.open(sample_ep / "wrist_image" / "frame_00000.png") as im:
            wrist_w, wrist_h = im.size

    has_topdown = (sample_ep / "topdown_image" / "frame_00000.png").exists()
    if has_topdown:
        with Image.open(sample_ep / "topdown_image" / "frame_00000.png") as im:
            td_w, td_h = im.size

    features = {
        "image": {
            "dtype": "image",
            "shape": (ext_h, ext_w, 3),
            "names": ["height", "width", "channel"],
        },
        "wrist_image": {
            "dtype": "image",
            "shape": (wrist_h, wrist_w, 3),
            "names": ["height", "width", "channel"],
        },
        "state": {
            "dtype": "float32",
            "shape": (state_dim,),
            "names": ["state"],
        },
        "actions": {
            "dtype": "float32",
            "shape": (8,),
            "names": ["actions"],
        },
    }

    if has_topdown:
        features["topdown_image"] = {
            "dtype": "image",
            "shape": (td_h, td_w, 3),
            "names": ["height", "width", "channel"],
        }

    output_path = HF_LEROBOT_HOME / repo_id
    if output_path.exists():
        shutil.rmtree(output_path)

    dataset = LeRobotDataset.create(
        repo_id=repo_id,
        robot_type="franka_fr3",
        fps=fps,
        features=features,
        image_writer_threads=8,
        image_writer_processes=4,
    )

    episode_prompt_records = []
    saved_ep_idx = 0
    has_clinical_prompts = False

    for ep_dir in tqdm(episode_dirs, desc="Converting episodes"):
        csv_path = ep_dir / "trajectory.csv"
        if not csv_path.exists():
            continue

        df = pd.read_csv(csv_path)
        if len(df) < 5:
            continue

        # Read unique per-episode task.txt (and optional clinical_task.txt)
        task_file = ep_dir / "task.txt"
        clinical_file = ep_dir / "clinical_task.txt"

        canonical_prompt = (
            task_file.read_text(encoding="utf-8").strip()
            if task_file.exists()
            else default_prompt
        )
        clinical_prompt = (
            clinical_file.read_text(encoding="utf-8").strip()
            if clinical_file.exists()
            else None
        )
        if clinical_prompt is not None:
            has_clinical_prompts = True

        states = df[state_cols].to_numpy(dtype=np.float32)
        actions = df[action_cols].to_numpy(dtype=np.float32)

        for step_idx in range(len(df)):
            frame_name = f"frame_{step_idx:05d}.png"
            ext_img = np.asarray(
                Image.open(ep_dir / "exterior_image" / frame_name).convert("RGB")
            )
            wrist_img = np.asarray(
                Image.open(ep_dir / "wrist_image" / frame_name).convert("RGB")
            )

            frame_dict = {
                "image": ext_img,
                "wrist_image": wrist_img,
                "state": states[step_idx],
                "actions": actions[step_idx],
                "task": canonical_prompt,
            }

            if has_topdown:
                td_img = np.asarray(
                    Image.open(ep_dir / "topdown_image" / frame_name).convert("RGB")
                )
                frame_dict["topdown_image"] = td_img

            dataset.add_frame(frame_dict)

        dataset.save_episode()

        if clinical_prompt is not None:
            episode_prompt_records.append(
                {
                    "episode_index": saved_ep_idx,
                    "canonical_prompt": canonical_prompt,
                    "clinical_prompt": clinical_prompt,
                }
            )
        saved_ep_idx += 1

    dataset.finalize()

    prompts_jsonl_path = output_path / "meta" / "clinical_prompts.jsonl"
    if has_clinical_prompts:
        with open(prompts_jsonl_path, "w", encoding="utf-8") as f:
            for rec in episode_prompt_records:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    if push_to_hub:
        print(f"Uploading to Hugging Face Hub: {repo_id} ...")
        tags = (
            ["franka", "fr3", "unity", "surgical-robotics", "scrub-nurse", "openpi", "smolvla"]
            if has_12d_state
            else ["franka", "fr3", "unity", "pick-and-place", "openpi"]
        )
        license_id = "cc-by-nc-4.0" if has_12d_state else "apache-2.0"

        dataset.push_to_hub(
            tags=tags,
            private=private,
            push_videos=False,
            license=license_id,
        )
        if has_clinical_prompts:
            HfApi().upload_file(
                path_or_fileobj=str(prompts_jsonl_path),
                path_in_repo="meta/clinical_prompts.jsonl",
                repo_id=repo_id,
                repo_type="dataset",
            )
        print(f"Uploaded! View your dataset at: https://huggingface.co{repo_id}")


if __name__ == "__main__":
    tyro.cli(main)
