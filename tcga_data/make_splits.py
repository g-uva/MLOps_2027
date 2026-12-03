import csv
import json
import pickle
import random
from collections import defaultdict
from pathlib import Path

data = Path(__file__).resolve().parent
seed = 42

# Load the trusted course pickle to get the patient IDs with slide embeddings.
with (data / "tcga_titan_embeddings.pkl").open("rb") as f:
    visual_ids = set(pickle.load(f))

with (data / "tcga_reports.jsonl").open(encoding="utf-8") as f:
    reports = (json.loads(line) for line in f if line.strip())
    text_ids = {row["pid"] for row in reports if (row.get("report") or "").strip()}

labels = {}
with (data / "tcga_patient_to_cancer_type.csv").open(newline="", encoding="utf-8") as f:
    for row in csv.DictReader(f):
        pid, label = row["patient_id"], row["cancer_type"]
        if pid in labels and labels[pid] != label:
            raise ValueError(f"Conflicting labels for {pid}")
        labels[pid] = label

# Only use patients with both modalities and a known label.
matched_ids = visual_ids & text_ids & labels.keys()
by_class = defaultdict(list)
for pid in sorted(matched_ids):
    by_class[labels[pid]].append(pid)

if not by_class:
    raise ValueError("No patients have a slide embedding, report, and label")

class_to_idx = {label: idx for idx, label in enumerate(sorted(by_class))}
missing_classes = sorted(set(labels.values()) - class_to_idx.keys())
print(f"Matched {len(matched_ids)} patients across {len(class_to_idx)} classes")
if missing_classes:
    print(f"Classes without paired data: {', '.join(missing_classes)}")

# Stratify by cancer type while assigning each patient to exactly one split.
rng = random.Random(seed)
splits = {"train": [], "val": [], "test": []}
for label, patients in sorted(by_class.items()):
    rng.shuffle(patients)
    if len(patients) < 3:
        print(f"{label}: {len(patients)} patient(s), assigned to train only")
        splits["train"].extend(patients)
        continue
    held_out = max(1, round(0.1 * len(patients)))
    splits["val"].extend(patients[:held_out])
    splits["test"].extend(patients[held_out : 2 * held_out])
    splits["train"].extend(patients[2 * held_out :])

assigned_ids = [pid for patient_ids in splits.values() for pid in patient_ids]
if len(assigned_ids) != len(matched_ids) or set(assigned_ids) != matched_ids:
    raise RuntimeError("The splits must contain each matched patient exactly once")

manifest = {"seed": seed, "class_to_idx": class_to_idx, "splits": splits}
(data / "patient_splits.json").write_text(json.dumps(manifest, indent=2) + "\n")
print({name: len(ids) for name, ids in splits.items()})
