from huggingface_hub import snapshot_download
from pathlib import Path

# Ensuring that the folder can be created in case it does not exist.
Path("data/scienceqa").mkdir(parents=True, exist_ok=True)

snapshot_download(
    repo_id="derek-thomas/ScienceQA",
    repo_type="dataset",
    local_dir="data/scienceqa",
)