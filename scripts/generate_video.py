import io, json, subprocess
from pathlib import Path
import pandas as pd
from PIL import Image

dataset_dir = Path("dataset")
info_path = dataset_dir / "meta/info.json"
info = json.loads(info_path.read_text())
fps = info["fps"]
cam_keys = ["image", "wrist_image"]

parquet_files = sorted(dataset_dir.glob("data/chunk-000/episode_*.parquet"))
print(f"Converting {len(parquet_files)} episodes to H.264 mp4 at {fps} FPS...")

for pq_path in parquet_files:
    chunk_name = pq_path.parent.name
    ep_stem = pq_path.stem
    df = pd.read_parquet(pq_path)

    for cam in cam_keys:
        out_mp4 = dataset_dir / "videos" / chunk_name / cam / f"{ep_stem}.mp4"
        out_mp4.parent.mkdir(parents=True, exist_ok=True)
        first_img = Image.open(io.BytesIO(df[cam].iloc[0]["bytes"])).convert("RGB")
        w, h = first_img.size

        cmd = [
            "ffmpeg", "-y", "-loglevel", "error",
            "-f", "rawvideo", "-vcodec", "rawvideo",
            "-s", f"{w}x{h}", "-pix_fmt", "rgb24", "-r", str(fps),
            "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", str(out_mp4)
        ]
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        for item in df[cam]:
            img = Image.open(io.BytesIO(item["bytes"])).convert("RGB")
            proc.stdin.write(img.tobytes())
        proc.stdin.close()
        proc.wait()

    df.drop(columns=cam_keys).to_parquet(pq_path, index=False)

for cam in cam_keys:
    info["features"][cam]["dtype"] = "video"
info["total_videos"] = len(parquet_files) * len(cam_keys)
info_path.write_text(json.dumps(info, indent=4))
print("Done! Converted all episodes to MP4 and updated info.json.")