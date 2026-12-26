# Robotic Arm VLA Pipeline

A simulator-agnostic end-to-end training/inference pipeline, including converting robotic manipulation trajectories into **LeRobot** format, publishing datasets to **Hugging Face**, fine-tuning **π₀/π₀.₅ (`openpi`)** Vision-Language-Action (VLA) models, and executing closed-loop inference.

## Prerequisites

### Cloud GPU Server (Training & Policy Server)
* **Hardware:** NVIDIA GPU with CUDA support
  * **Fine-Tuning (LoRA):** ≥ 22 GiB VRAM (tested on RTX 4090) and ~50 GiB free disk space
  * **Fine-Tuning (Full):** ≥ 80 GiB VRAM (tested on A100) and ~100 GiB free disk space
  * **Inference Server:** ≥ 11 GiB VRAM (tested on RTX 4090) and ~50 GiB free disk space
* **OS & Tools:** Linux (Ubuntu 20.04/22.04 recommended), `git`, `bash`, and [Poetry](https://python-poetry.org) (or standard Python virtual environment tools)
* **Accounts:** A [Hugging Face](https://huggingface.co) account & access token (required for downloading/pushing datasets and checkpoints)

### Local Machine (Closed-Loop Unity Inference Only)
* **OS:** Windows 10/11 (no local GPU/CUDA required)
* **Software:** Python `3.10+`, `git`, and an SSH client (for port-forwarding to the cloud server)
* **Simulation Environment:** [Unity3d-Franka-FR3-Robotics-Simulation-VLA](https://github.com/MohammadWasil/Unity3d-Franka-FR3-Robotics-Simulation-VLA) installed and ready to run in Unity `2022.1+`.

## Dataset

Dataset Generation steps: https://github.com/MohammadWasil/Unity3d-Franka-FR3-Robotics-Simulation-VLA

| Dataset Version | LeRobot version | HuggingFace Link |
| -------- | -------- | -------- |
| v1.0    | LeRobot v2.1     | [Data](https://huggingface.co/datasets/wasil11/Franka-FR3-Unity3d-Simulation-Ball-Pick-And-Place)     |
| v1.1    | LeRobot v3.0     | [Data](https://huggingface.co/datasets/wasil11/Franka-FR3-Unity3d-Simulation-Ball-Pick-And-Place-v1.1)     |

## Results

### Training Results

The model was trained for 10K iterations.

<table>
  <thead>
    <tr>
      <th>Model</th>
      <th align="center">Mode</th>
      <th align="center">Dataset</th>
      <th>Hardware</th>
      <th>Loss</th>
      <th>Batch Size</th>
      <th>Duration</th>
      <th>Cost</th>
      <th>Hugging Face</th>
      <th>Loss Curve</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>π₀</td>
      <td align="center">Fine-Tuning (LoRA)</td>
      <td>v1.0</td>
      <td><b>RTX 4090</b><br>22 GiB VRAM<br>50 GiB Disk</td>
      <td>0.013962</td>
      <td>8</td>
      <td>3.5 Hours</td>
      <td>$2.41</td>
      <td><a href="https://huggingface.co/wasil11/pi0-franka-fr3-pick-and-place-lora">HuggingFace</a></td>
      <td><img src="media/pi0-lora-finetuning.png" width="800" alt="pi0 LoRA Fine-Tuning"></td>
    </tr>
    <tr>
      <td>π₀</td>
      <td align="center">Fine-Tuning (Full)</td>
      <td>v1.0</td>
      <td><b>1x A100</b><br>80 GB VRAM</b><br>100 GB Disk</td>
      <td>0.012886</td>
      <td>16</td>
      <td>~5 Hours</td>
      <td>$5.80</td>
      <td><a href="https://huggingface.co/wasil11/pi0-franka-fr3-pick-and-place-full">HuggingFace</a></td>
      <td><img src="media/pi0-full-finetuning.png" width="800" alt="pi0 Full Fine-Tuning"></td>
    </tr>
    <tr>
      <td>π₀.₅</td>
      <td align="center">Fine-Tuning (LoRA)</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>π₀.₅</td>
      <td align="center">Fine-Tuning (Full)</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>SmolVLA</td>
      <td align="center">Fine-Tuning (Full: Vision + VLM + Expert)</td>
      <td>v1.1</td>
      <td> <b>1x RTX 3090</b> <Br/> 24 GiB VRAM <Br/> 25 GiB Disk</td>
      <td>0.047</td>
      <td>16</td>
      <td>2.2 Hours</td>
      <td>$1.23</td>
      <td><a href="https://huggingface.co/wasil11/smolvla-franka-fr3-full_finetune_pick-and-place_bs16">HuggingFace</a></td>
      <td><img src="media/smolVLA-full-finetune-Vision-VLM-Expert-bs16.png" width="800" alt="pi0 Full Fine-Tuning"></td>
    </tr>
    <tr>
      <td>SmolVLA</td>
      <td align="center">Only Action Expert FineTuning, Frozen Vision + VLM</td>
      <td>v1.1</td>
      <td> <b>1x RTX 3090</b> <Br/> 24 GiB VRAM <Br/> 25 GiB Disk</td>
      <td>0.041</td>
      <td>64</td>
      <td>3 Hours</td>
      <td>~$1.00</td>
      <td><a href="https://huggingface.co/wasil11/smolvla-franka-fr3-action_expert_only_finetune_pick-and-place_bs64">HuggingFace</a></td>
      <td><img src="" width="800" alt=""></td>
    </tr>
    <tr>
      <td>GR00T N1.7</td>
      <td align="center">Fine-Tuning (Full)</td>
      <td>v1.0</td>
      <td> <b> 1x RTX A6000 </b> <Br/> 48.0 GB VRAM <Br/> 80.0 GB Disk</td>
      <td>0.0291</td>
      <td>32</td>
      <td>2 Hours</td>
      <td>~$2.00</td>
      <td> <a href="https://huggingface.co/wasil11/gr00t-n1.7-franka-fr3-ball-pick-and-place">HuggingFace</a> </td>
      <td><img src="media/nvidia-gr00t-finetuning.png" width="800" alt="gr00t Fine-Tuning"></td>
    </tr>
  </tbody>
</table>

### Inference Results

To evaluated over a fixed number of randomized episodes - 20 trials.

To ensure a fair, reproducible comparison across models without allowing indefinite random trial-and-error, all policies are evaluated under a fixed closed-loop benchmark protocol in Unity3D:

- **Evaluation Setup:** **20 randomized rollouts** per model with novel ball spawn positions, running at a **15 Hz** control loop (`66.7 ms` per step).
- **Episode Horizon (`Max Steps`):** Each trial is capped at **300 steps (20 seconds)** (~2–3x the average demonstration length). If the ball is not placed in the target zone within the limit, or if it is knocked out of the workspace, the trial is recorded as a **Failure**.
- **Grasp Success Rate (`X / 20`):** Trials where the Franka FR3 successfully reaches, closes on, and lifts the ball cleanly off the surface.
- **Full Pick & Place (`X / 20`):** Trials where the robot completes the entire task—grasping the ball and releasing it inside the target zone before the timeout.
- **Avg Completion Time (`s`):** Mean wall-clock duration across successful trials, measuring trajectory efficiency and decisiveness.

<table>
  <thead>
    <tr>
      <th>Model</th>
      <th align="center">Mode</th>
      <th>Hardware</th>
      <th>Grasp Success Rate </th>
      <th>Full Pick & Place</th>
      <th>Avg Completion Time</th>
      <th>Inference Rollout</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>π₀</td>
      <td align="center">Inference (LoRA)</td>
      <td><b>RTX 4090</b><br>11 GiB VRAM<br>50 GiB Disk</td>
      <td>In Progress</td>
      <td>In Progress</td>
      <td>In Progress</td>
      <td><img src="media/pi0_lora_finetuning_inference_01.gif" width="600" alt="pi0 LoRA Inference"></td>
    </tr>
    <tr>
      <td>π₀</td>
      <td align="center">Inference (Full)</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>π₀.₅</td>
      <td align="center">Inference (LoRA)</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>π₀.₅</td>
      <td align="center">Inference (Full)</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
  </tbody>
</table>

## Setup and Usage 

### Convert Raw Trajectories to LeRobot & Push to Hugging Face
To Convert synchronized multi-camera frames and 8-DOF joint state/action trajectories from Unity3D into LeRobot v2.1 format:

```bash
poetry run python scripts/1_convert_to_lerobot.py \
  --data_dir "DATA_PATH/dataset_fr3_pick_place" \
  --repo_id "wasil11/Franka-FR3-Unity3d-Simulation-Ball-Pick-And-Place" \
  --robot_type "franka_fr3"
```

### Closed-Loop Training and Inference Guide (Cloud GPU + Local Windows Unity)

#### Part 1: Cloud GPU Server (Linux / Vast.ai)

1. Clone Repository & Install Dependencies in your server where you want to train and run inference on your VLA architecture
```bash
cd /workspace
git clone git@github.com:MohammadWasil/Finetuning-pi0-Franka-FR3-Robotic-Arm-Pipeline.git
cd Finetuning-pi0-Franka-FR3-Robotic-Arm-Pipeline
```

For training openpi models:
```bash
bash environments/openpi/installation.sh
source .venv/openpi/bin/activate
```

For training SmolVLA models:
```bash
bash environments/smolvla/installation.sh
source .venv/smolvla/bin/activate
```

2. Authenticate with Hugging Face (required to download and upload models or datasets from a private Hugging Face repository)
```bash
huggingface-cli login
```

3. Compute normalization statistics (Only once per dataset)
```bash
cd third_party/openpi
python scripts/compute_norm_stats.py --config-name pi0_fr3_unity_low_mem_finetune
```

4. Fine-tune π₀ (add WANDB_MODE=disabled if not logging into W&B)
```bash
XLA_PYTHON_CLIENT_MEM_FRACTION=0.9 python scripts/train.py pi0_fr3_unity_low_mem_finetune --exp-name=fr3_pick_place --overwrite
```

4. Fine-tune SmolVLA
```bash
# Map wrist, external camera, state and action must be mapped to SmolVLA's expected LeRobot names 
python -c "from lerobot.datasets.lerobot_dataset import LeRobotDatasetMetadata; meta = LeRobotDatasetMetadata('wasil11/Franka-FR3-Unity3d-Simulation-Ball-Pick-And-Place'); print(meta.camera_keys)"

# `openpi` uses LeRobot v2.1 datasets, whereas the latest `lerobot` (`main`) requires v3.0. Convert the dataset locally (without overwriting the original v2.1 repo on Hugging Face) before training SmolVLA:

python -m lerobot.scripts.convert_dataset_v21_to_v30 \
  --repo-id=wasil11/Franka-FR3-Unity3d-Simulation-Ball-Pick-And-Place \
  --push-to-hub=false

lerobot-train \
  --policy.path=lerobot/smolvla_base \
  --policy.device=cuda \
  --policy.use_amp=true \
  --policy.freeze_vision_encoder=false \
  --policy.train_expert_only=false \
  --policy.empty_cameras=1 \
  --policy.push_to_hub=true \
  --policy.repo_id="wasil11/smolvla-franka-fr3-full_finetune_pick-and-place_bs16" \
  --dataset.repo_id="wasil11/Franka-FR3-Unity3d-Simulation-Ball-Pick-And-Place" \
  --rename_map='{"image": "observation.images.camera1", "wrist_image": "observation.images.camera2"}' \
  --batch_size=16 \
  --steps=10000 \
  --save_freq=5000 \
  --log_freq=100 \
  --num_workers=4 \
  --output_dir="outputs/train/smolvla-franka-fr3-full_finetune_pick-and-place_bs16" \
  --job_name="smolvla_full_bs16_unfrozen" \
  --trackio.enable=true
```

4. Fine-tune Nvidia GR00T N1.7
```bash
# Download the dataset:
hf auth login
hf download --repo-type dataset wasil11/Franka-FR3-Unity3d-Simulation-Ball-Pick-And-Place --local-dir dataset/

# setup WandB:
wandb login

# Nvidia GR00T requires video files.
# launch_finetune.py will immediately fail with FileNotFoundError when torchcodec looks for dataset/videos/chunk-000/image/episode_000000.mp4.
python scripts/generate_video.py

# Additional Step:
# create configs/gr00t/modality.json and their coresponding python file: configs/gr00t/config.py.
# make sure to place it inside the dataset.
mv configs/gr00t/modality.json /dataset/meta
# Take help from [nvidia-gr00t-n17-data_config](https://github.com/MohammadWasil/Isaac-GR00T/blob/main/getting_started/data_config.md)

# Verify dataset + modality config by computing dataset stats (Optional) 
python third_party/gr00t/gr00t/data/stats.py --dataset-path dataset/ --embodiment-tag NEW_EMBODIMENT --modality-config-path configs/gr00t/config.py

# Launch 10K-step fine-tuning (48 GB A6000/L40S, frozen LLM)
export CUDA_HOME=/usr/local/cuda
export NUM_GPUS=1

CUDA_VISIBLE_DEVICES=0 python \
    third_party/gr00t/gr00t/experiment/launch_finetune.py \
    --base-model-path nvidia/GR00T-N1.7-3B \
    --dataset-path dataset \
    --embodiment-tag NEW_EMBODIMENT \
    --modality-config-path configs/gr00t/config.py \
    --num-gpus $NUM_GPUS \
    --output-dir checkpoints/gr00t_n17_fr3 \
    --save-total-limit 5 \
    --save-steps 5000 \
    --max-steps 10000 \
    --use-wandb \
    --global-batch-size 32 \
    --dataloader-num-workers 4
```

Training Segmentation SAM3-Lora:

```bash
# Download the dataset from huggingface
hf download wasil11/Franka-FR3-Surgical-Instrument-Segmentation-COCO --repo-type dataset --local-dir data/
python3 scripts/segmentation/sam3_lora/train_sam3_lora.py --config scripts/segmentation/sam3_lora/sam3_lora.yaml
```

Stop here if you only want to train the model. The remaining steps cover running inference in the Unity3D simulation environment.

5. Download Checkpoint (if not already downloaded) & Launch the WebSocket Policy Server (Port 8000)
```bash
cd /workspace/Finetuning-pi0-Franka-FR3-Robotic-Arm-Pipeline
python scripts/serve_fr3_policy.py
```

This downloads the fine-tuned 9999 LoRA checkpoint from wasil11/pi0-fr3-unity-ball-pick-place-lora and starts openpi's WebSocket policy server on 0.0.0.0:8000.

#### Part 2: Local Windows Machine (Bridge & Unity3D)

1. One-Time Lightweight Client Installation (No CUDA/JAX Required) <Br/>
Activate your local Windows Python virtual environment (.venv), install the minimal bridge dependencies, and install openpi-client without submodules:

```bash
pip install "websockets>=13.0" msgpack msgpack-numpy numpy pillow tyro
git clone --depth 1 git@github.com:MohammadWasil/openpi.git %TEMP%\temp_openpi && pip install --no-deps %TEMP%\temp_openpi\packages\openpi-client && rmdir /s /q %TEMP%\temp_openpi
```

2. Terminal 1 : Open SSH Port-Forwarding Tunnel to Cloud Server.<Br/>
Forward cloud port 8000 to localhost:8000 (replace YOUR_VAST_PORT and YOUR_VAST_HOST with your instance's SSH details):
```bash
ssh -p YOUR_VAST_PORT root@YOUR_VAST_HOST -L 8000:localhost:8000 -N
```
(Leave this terminal running silently in the background.)

3. Terminal 2 : Start the Local Unity TCP-to-WebSocket Bridge (Port 5005)<Br/>
Once this runs, start the simulation  in unity3d.
```bash
.venv\Scripts\activate
python scripts/unity_inference_client.py
```
Wait ~30 seconds for the initial JAX JIT warm-up to complete and print "Server warmed up and ready!" and "Waiting for Unity simulation on 127.0.0.1:5005 ..." . Press Play in the Unity Editor to begin 15 Hz closed-loop inference.

4. Launch Closed-Loop Control (in Unity3D)<Br/>
- Disable EpisodeManager, DataLogger, Controller, OpenIKArticulationBridge, and the fr3 (Ghosting) rig.
- Ensure VLAInferenceClient is attached to an active scene object with fr3_link1..fr3_link7, fr3_leftfinger, fr3_rightfinger, exteriorCamera, and wristCamera assigned.

## Related Resources
- **Simulation Environment:** Unity 3D Franka FR3 Physics & IK Simulation [Unity3d-Franka-FR3-Robotics-Simulation-VLA](https://github.com/MohammadWasil/Unity3d-Franka-FR3-Robotics-Simulation-VLA)
- **Dataset:** The final dataset is uploaded on Hugging Face repo: https://huggingface.co/datasets/wasil11/Franka-FR3-Unity3d-Simulation-Ball-Pick-And-Place
