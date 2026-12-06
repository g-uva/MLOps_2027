import argparse
import json
from urllib.request import Request, urlopen

import numpy as np
from huggingface_hub import hf_hub_download
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import normalize

parser = argparse.ArgumentParser()
parser.add_argument("--port", type=int, required=True)
parser.add_argument("--limit", type=int, default=64, help="0 uses the full splits")
args = parser.parse_args()


def get_json(url):
    with urlopen(url, timeout=60) as response:
        return json.load(response)


def embed(texts):
    vectors = []
    for start in range(0, len(texts), 32):
        batch = texts[start:start + 32]
        request = Request(
            f"http://127.0.0.1:{args.port}/v1/embeddings",
            data=json.dumps({
                "model": "Qwen/Qwen3-Embedding-0.6B",
                "input": batch,
            }).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urlopen(request, timeout=300) as response:
            rows = sorted(json.load(response)["data"], key=lambda row: row["index"])
        vectors.extend(row["embedding"] for row in rows)
        print(f"  Qwen encoded {len(vectors)}/{len(texts)} questions")
    return normalize(np.asarray(vectors, dtype=np.float32))


print("Loading ScienceQA questions, split IDs, and ResNet features")
base = "https://raw.githubusercontent.com/lupantech/ScienceQA/main/data/scienceqa"
problems = get_json(f"{base}/problems.json")
splits = get_json(f"{base}/pid_splits.json")
image_rows = get_json(
    "https://raw.githubusercontent.com/amazon-science/mm-cot/main/data/name_map.json"
)
images = np.load(hf_hub_download("cooelf/vision_features", "resnet.npy"))


def load_split(split):
    ids = [qid for qid in splits[split] if qid in image_rows]
    if args.limit:
        ids = ids[:args.limit]
    rows = [problems[qid] for qid in ids]
    texts = [
        f"Question: {row['question']}\nHint: {row['hint']}\nChoices:\n"
        + "\n".join(row["choices"])
        for row in rows
    ]
    print(f"{split}: encoding {len(ids)} questions with Qwen")
    text_vectors = embed(texts)
    image_vectors = normalize(images[[int(image_rows[qid]) for qid in ids]])
    features = np.concatenate([image_vectors, text_vectors], axis=1)
    print(f"{split}: joined image and text vectors, shape {features.shape}")
    return features, np.array([row["answer"] for row in rows]), np.array(
        [len(row["choices"]) for row in rows]
    )


features, labels, _ = load_split("train")
print("Training the late-fusion MLP")
model = MLPClassifier(hidden_layer_sizes=(64,), max_iter=100, random_state=0)
model.fit(features, labels)

for split in (("val",) if args.limit else ("val", "test")):
    features, labels, choice_counts = load_split(split)
    scores = model.predict_proba(features)
    scores[model.classes_[None, :] >= choice_counts[:, None]] = -np.inf
    predictions = model.classes_[scores.argmax(axis=1)]
    print(f"{split} accuracy on image questions: {(predictions == labels).mean():.1%}")