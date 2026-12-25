import os
import re
import time
import base64
from pathlib import Path
from openai import OpenAI  # Or replace with your Telekinesis LLM client

# 1. Configure your dataset path and LLM client
DATASET_DIR = Path("/mnt/d/ML/RobotLearning/dataset_surgery_fr3_pick_place")
client = OpenAI(os.environ.get("OPENAI_API_KEY"))

# Keep a rolling window of recent outputs per tool so the LLM avoids repeating phrasing across 491 episodes
recent_prompts_by_tool = {
    "tweezers": [],
    "needle holder": [],
    "langenbeck retractor": [],
    "clamp": [],
    "scalpel": [],
}

STYLE_MODES = [
    (
        "STYLE: CLINICAL INTENT (IMPLICIT TOOL). "
        "State the exact surgical step you are about to perform (e.g., 'I'm ready to make the skin incision', "
        "'We need to hold back the wound edges', 'Time to place a few sutures', 'Need to clamp this bleeder', "
        "'Let's grasp this delicate tissue flap') and directly ask the nurse to put the appropriate instrument on your tray. "
        "DO NOT say the tool's name, and NEVER say 'prep the tray'."
    ),
    (
        "STYLE: VISUAL DESCRIPTION ONLY (IMPLICIT TOOL). "
        "Describe ONLY how the instrument looks in the attached overhead photo (e.g., gold finger loops, "
        "open ring handle with curved hook, wide blocky clamp, slender pointed tips, narrow flat blade) "
        "and ask for it on the transfer tray. DO NOT say the tool's name."
    ),
    (
        "STYLE: TERSE URGENT OR COMMAND. "
        "Speak like a busy surgeon mid-operation: short, crisp, urgent 4–8 word command naming the tool "
        "and the transfer tray (no 'could you please' or 'kindly')."
    ),
    (
        "STYLE: SURGICAL WORKFLOW + TOOL NAME. "
        "Mention the current stage of the operation and explicitly ask for the named instrument to be placed on the tray."
    ),
    (
        "STYLE: NATURAL CONVERSATIONAL HANDOFF. "
        "Speak naturally to your scrub nurse as you finish one step and transition to the next, "
        "naming the instrument and asking for it on your tray."
    ),
]

SYSTEM_PROMPT = (
    "You are a lead surgeon in an operating room speaking aloud to your robotic scrub nurse. "
    "Look at the attached overhead image of the 5 instruments on the blue Mayo stand and the grey transfer tray. "
    "Follow the exact STYLE instruction given in the user message to produce ONE realistic spoken surgical request (1-2 sentences).\n"
    "CRITICAL RULES:\n"
    "1. Refer strictly to the Target Instrument shown in the image—never mix up the 5 tools.\n"
    "2. Always indicate that it should be placed on the surgeon's transfer tray.\n"
    "3. NEVER use repetitive filler like 'Could you please grab...' or 'kindly put...'.\n"
    "4. Output ONLY the spoken surgeon quote with no labels, quotes, or commentary."
)

def encode_image_base64(image_path: str) -> str:
    with open(image_path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")

def extract_instrument_name(canonical_prompt: str) -> str:
    """Extracts the instrument name from 'Pick up the <tool> and place it on the tray'."""
    match = re.search(r"Pick up the (.+?) and place it on the tray", canonical_prompt, re.IGNORECASE)
    if match:
        return match.group(1).strip().lower()
    return canonical_prompt.strip().lower()

def generate_clinical_prompt(canonical_prompt: str, tool_name: str, episode_idx: int) -> str:
    # Load once before the 491-episode loop (e.g., your top-down frame showing all 5 tools)
    REFERENCE_IMAGE_B64 = encode_image_base64("/mnt/d/ML/RobotLearning/robotic-arm-VLA-pipeline/data/surgery_items.png")

    recent = recent_prompts_by_tool.get(tool_name, [])[-10:]
    avoid_clause = ""
    if recent:
        avoid_clause = "\nDo NOT reuse sentence structures or phrasing from these recent examples:\n- " + "\n- ".join(recent)

    assigned_style = STYLE_MODES[episode_idx % len(STYLE_MODES)]

    user_message = (
        f"Target Instrument: {tool_name}\n"
        f"Canonical Action: {canonical_prompt}\n"
        f"{assigned_style}"
        f"{avoid_clause}"
    )

    response = client.chat.completions.create(
        model="gpt-4o-mini",
        temperature=1.0,
        max_tokens=90,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": user_message},
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:image/png;base64,{REFERENCE_IMAGE_B64}",
                            "detail": "low",
                        },
                    },
                ],
            },
        ],
    )
    clinical_text = response.choices[0].message.content.strip().strip('"')
    recent_prompts_by_tool.setdefault(tool_name, []).append(clinical_text)
    return clinical_text

def main():
    episode_dirs = sorted([d for d in DATASET_DIR.iterdir() if d.is_dir() and d.name.startswith("episode_")])
    print(f"Found {len(episode_dirs)} episodes in {DATASET_DIR}")

    generated_count = 0
    for idx, ep_dir in enumerate(episode_dirs):
        task_file = ep_dir / "task.txt"
        clinical_file = ep_dir / "clinical_task.txt"

        if not task_file.exists():
            print(f"[SKIP] {ep_dir.name}: missing task.txt")
            continue

        # Resume support: skip if already generated
        if clinical_file.exists() and clinical_file.stat().st_size > 0:
            existing = clinical_file.read_text(encoding="utf-8").strip()
            tool = extract_instrument_name(task_file.read_text(encoding="utf-8"))
            recent_prompts_by_tool.setdefault(tool, []).append(existing)
            continue

        canonical_prompt = task_file.read_text(encoding="utf-8").strip()
        tool_name = extract_instrument_name(canonical_prompt)

        clinical_prompt = generate_clinical_prompt(canonical_prompt, tool_name, idx)
        clinical_file.write_text(clinical_prompt + "\n", encoding="utf-8")

        generated_count += 1
        print(f"[{idx + 1}/{len(episode_dirs)}] {ep_dir.name} ({tool_name}) -> {clinical_prompt}")
        time.sleep(0.1)  # Gentle pacing to avoid API rate limits

        #break

    print(f"\nDone! Generated {generated_count} new clinical_task.txt files.")

if __name__ == "__main__":
    main()
