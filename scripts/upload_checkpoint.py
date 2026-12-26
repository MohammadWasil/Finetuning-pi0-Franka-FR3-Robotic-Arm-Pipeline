from pathlib import Path
import shutil
import tempfile
from typing import Literal
import tyro
from huggingface_hub import HfApi


def main(
    target_dir: Path = Path("checkpoints/pi0_fr3_unity_low_mem_finetune/fr3_v1"),
    repo_id: str = "wasil11/pi0-franka-fr3-pick-and-place-lora",
    repo_type: Literal["model", "dataset"] = "model",
    step: int | None = None,
    include_train_state: bool = False,
    train_log: Path = Path("train.log"),
    private: bool = False,
) -> None:
    """Upload a model checkpoint or dataset directory to Hugging Face Hub."""
    if not target_dir.exists():
        raise FileNotFoundError(f"Directory not found: {target_dir}")

    if repo_type == "model":
        if step is None:
            step_dirs = [d for d in target_dir.iterdir() if d.is_dir() and d.name.isdigit()]
            if not step_dirs:
                raise FileNotFoundError(f"No numbered checkpoint folders found in {target_dir}")
            upload_src = max(step_dirs, key=lambda d: int(d.name))
        else:
            upload_src = target_dir / str(step)
            if not upload_src.exists():
                raise FileNotFoundError(f"Requested checkpoint step not found: {upload_src}")
        path_in_repo = upload_src.name
    else:
        upload_src = target_dir
        path_in_repo = "."

    print(f"Preparing '{upload_src}' for upload to Hugging Face ({repo_type})")

    api = HfApi()
    api.create_repo(repo_id=repo_id, repo_type=repo_type, private=private, exist_ok=True)

    with tempfile.TemporaryDirectory() as tmp_dir:
        staged_dir = Path(tmp_dir) / upload_src.name
        ignore = None if include_train_state else shutil.ignore_patterns("train_state", "*_mask", "exterior_image")
        shutil.copytree(upload_src, staged_dir, ignore=ignore)

        url_prefix = "datasets/" if repo_type == "dataset" else ""
        print(f"Uploading to https://huggingface.co{url_prefix}{repo_id}")
        api.upload_folder(
            folder_path=str(staged_dir),
            path_in_repo=path_in_repo,
            repo_id=repo_id,
            repo_type=repo_type,
            commit_message=f"Upload {upload_src.name} ({repo_type})",
        )

    if repo_type == "model" and train_log.exists():
        api.upload_file(
            path_or_fileobj=str(train_log),
            path_in_repo="train.log",
            repo_id=repo_id,
            repo_type="model",
            commit_message="Upload training log",
        )

    print(f"Done! Verify at: https://huggingface.co{url_prefix}{repo_id}/tree/main")


if __name__ == "__main__":
    tyro.cli(main)
