import json
from collections import Counter

coco = json.load(open("/mnt/d/ML/RobotLearning/dataset_surgery_fr3_pick_place/coco_annotations.json"))
id_to_name = {c["id"]: c["name"] for c in coco["categories"]}
counts = Counter(id_to_name[a["category_id"]] for a in coco["annotations"])
print("Total images:", len(coco["images"]))
print("Annotations per class:", dict(counts))

"""
Total images: 2118
Annotations per class: {'scalpel': 1883, 'tweezers': 1931, 'needle_holder': 2118, 'langenbeck_retractor': 2097, 'clamp': 1890, 'transfer_tray': 2025, 'instrument_mayo_table': 2118, 'destination_mayo_table': 1871}
"""