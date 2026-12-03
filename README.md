# MLOps UvA Bachelor AI Course: Medical Image Classification Skeleton Code

![Python](https://img.shields.io/badge/python-3.10%2B-blue.svg)
![Build Status](https://github.com/yourusername/mlops_course/actions/workflows/ci.yml/badge.svg)
![Code Style: Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)

A repo exemplifing **MLOps best practices**: modularity, reproducibility, automation, and experiment tracking.

This project implements a standardized workflow for training neural networks on medical data (PCAM/TCGA). 

The idea is that you fill in the repository with the necessary functions so you can execute the ```train.py``` function. Please also fill in this ```README.md``` clearly to setup, install and run your code. 

Don't forget to setup CI and linting!

---

## 🚀 Quick Start

### 1. Installation
Clone the repository and set up your isolated environment.

```bash
# 1. Create a virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# 2. Install the package in "Editable" mode
pip install -e .

# 3. Install pre-commit hooks
pre-commit install
```

### 2. Verify Setup
```bash
pytest tests/
```

### 3. Run an Experiment
```bash
python experiments/train.py --config experiments/configs/train_config.yaml
```

---

## 📂 Project Structure

```text
.
├── src/ml_core/          # The Source Code (Library)
│   ├── data/             # Data loaders and transformations
│   ├── models/           # PyTorch model architectures
│   ├── solver/           # Trainer class and loops
│   └── utils/            # Loggers and experiment trackers
├── experiments/          # The Laboratory
│   ├── configs/          # YAML files for hyperparameters
│   ├── results/          # Checkpoints and logs (Auto-generated)
│   └── train.py          # Entry point for training
├── scripts/              # Helper scripts (plotting, etc)
├── tests/                # Unit tests for QA
├── pyproject.toml        # Config for Tools (Ruff, Pytest)
└── setup.py              # Package installation script
```

## Assignments 1 and 2 · minimal TA reference

### Setup and first training run

Use the same Python module on the Snellius login and compute nodes. With the repo open at its root, create the environment once:

```bash
module load 2025
module load Python/3.13.1-GCCcore-14.2.0
python -m venv .venv
source .venv/bin/activate
python -m pip install -e .
python -m pytest tests/
```

Place all six course HDF5 files under `data/pcam` or set `data.data_path` in `experiments/configs/train_config.yaml`. The loader uses the supplied train, valid, and test splits.

The HDF5 files currently installed in this checkout have 262,144 balanced training tiles (131,072 per class) stored as uint8. The Assignment 2 handout describes a different, poisoned float32 training split with an approximately 80/20 class balance. Point the config at the course release before collecting assignment results.

The GPU job requests the course partition by default. Use the partition and account assigned to you if they differ.

```bash
sbatch jobs/train.job
squeue -u "$USER"
sacct -j JOB_ID --format=JobID,Submit,Start,End,Elapsed,State
```

Each run prints its artifact directory. Run these report commands with the resulting path in `RUN`, using a compute node for full-dataset evaluation:

```bash
python scripts/pcam_audit.py --output experiments/results/pcam_audit
python scripts/plotting/plot_results_csv.py "$RUN"
python experiments/inference.py --checkpoint "$RUN/best_model.pt" --split test
python experiments/inference.py --checkpoint "$RUN/best_model.pt" --index 0
```

To repeat a run, point `--config` at its saved `config.yaml`. Use `--data-path` if the dataset was moved. Run on the same hardware and Python environment for the closest comparison. The resolved configuration, code commit and dirty status, runtime metadata, step/epoch CSVs and checkpoint are stored together. For offline handover include the source commit, matching dependency wheels or environment image, the HDF5 split files, the saved config, and the checkpoint.

### Assignment 2 sweeps

```bash
sbatch --array=0-2 jobs/sweep.job seeds
sbatch jobs/sweep.job grid
python scripts/plotting/plot_results_csv.py experiments/results/seeds-JOB_ID-*
python scripts/plotting/summarize_sweep.py experiments/results/grid-JOB_ID-* --output experiments/results/grid_report

sbatch --partition=thin_course jobs/benchmark.job cpu
sbatch --partition=gpu_course --gpus-per-node=1 jobs/benchmark.job cuda
sbatch --partition=gpu_course --gpus-per-node=1 --array=0-5%2 jobs/benchmark.job cuda
sbatch --partition=gpu_course --gpus-per-node=1 --array=0-5%2 jobs/benchmark.job cuda --big
sbatch --partition=gpu_course --gpus-per-node=1 --array=5 jobs/benchmark.job cuda --big --gpu-memory-snapshot
```

The forward-only benchmark times a resident batch after warm-up, synchronising CUDA around the timed work. This isolates model execution. Use a pipeline profile to diagnose loader, transfer, backward or tracker overhead. The final benchmark command also logs `nvidia-smi` after the model and batch are resident.

### Question map

| Assignment | Question | Reference implementation |
| --- | --- | --- |
| 1 | Q4 · Slurm | `jobs/train.job` activates the environment, requests GPU resources and logs the job ID, host and training output. Use `sacct` to verify completion and queue wait. |
| 1 | Q5 · Reproducibility | Preserve dataset version, run config and environment. Control the Python, NumPy and PyTorch seeds, loader worker seeds and sampler generator. Changing software or hardware can still change results. |
| 1 | Q6 · Package checks | Editable install from `pyproject.toml` and `tests/test_imports.py` check the package exports. |
| 1 | Q7 · PCam | `pcam.py` lazily reads HDF5 per worker and clips values before casting to uint8. `loader.py` samples inversely to class frequency in training only. An 80/20 split yields about 6.4 positives per 32 without the sampler and 16 in expectation with it. `scripts/pcam_audit.py` plots balance and intensity and counts sampled invalid tiles. |
| 1 | Q8 · MLP | The supplied MLP flattens 3×96×96 to 27,648 features and returns two logits. The provided tests check output shape and backpropagation. |
| 1 | Q9 · Training | `train.py` and `Trainer` run three configured epochs, log train and validation loss, and produce epoch and batch loss plots via `plot_results_csv.py`. |
| 2 | Q1 · Repeatability | `logging.py` seeds Python, NumPy and PyTorch. `loader.py` uses independent seeded generators for training sampling and loader workers. `train.py` enables deterministic algorithms through YAML. Compare the CSVs from two runs with the same saved config. |
| 2 | Q2 · Splits and leakage | Preserve the official HDF5 splits. The fixed pixel scaling uses no fitted mean or variance. The audit reports class counts, dtype, file size and sampled exact duplicates. Patch-only HDF5 inputs cannot establish patient disjointness. Float32 needs four bytes per stored pixel before compression, versus one for uint8. |
| 2 | Q3 · Configuration | `train_config.yaml` stores the training, data and model settings. Sweep overrides appear in each run’s saved effective config. |
| 2 | Q4 · Gradients and LR | `Trainer` records per-step global gradient norms for the first three epochs and the LR used at each epoch. A StepLR scheduler reduces the LR after the second epoch. The three-seed array produces the comparison inputs. |
| 2 | Q5 · Tracking and model selection | A local CSV tracker records runs. An eight-point grid varies batch size, learning rate and first hidden width. The summary ranks runs by validation average precision, a PR summary. The best checkpoint carries the threshold selected on validation using F2. Evaluate that checkpoint once on test and compare with the majority baseline. |
| 2 | Q6 · Slice analysis | `inference.py` reports F2 and counts for dark, middle and bright tiles and plots up to five false positives and five false negatives when available. |
| 2 | Q7 · CI | The workflow installs CPU PyTorch and runs package tests and lint on assignment code. A real group PR and hosted Actions run provide the collaboration evidence. |
| 2 | Q8 · Benchmarking | `benchmark.py` and `jobs/benchmark.job` cover batch size 1 on CPU/GPU, six GPU batch sizes for each model, parameter counts and peak PyTorch GPU allocation. |
| 2 | Q9 · Handover | Use the saved YAML and best checkpoint to reproduce training and run a test split or single-tile prediction. |
