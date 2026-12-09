# PCAM — Assignments 1 and 2

This repository contains a PyTorch MLP pipeline for PatchCamelyon, with lazy HDF5 loading, numerical cleaning, weighted sampling, reproducible training, checkpoint inference anps -p 1046693 -o comm,stat,wchan:30; echo "$TMPDIR"; df -h /tmp /dev/shm; ls -d /tmp/tmp.*/pyarrow 2>/dev/null | tail -3
d recorded experiment artefacts.

## Installation

On Snellius, from the repository root:

```bash
module load 2025
module load Python/3.13.1-GCCcore-14.2.0
python -m venv .venv-assignments
source .venv-assignments/bin/activate
python -m pip install torch==2.8.0 torchvision==0.23.0
python -m pip install -e '.[dev]'
```

A different cluster needs its own compatible Python module and NVIDIA driver. An existing virtual environment retains the Python interpreter used at creation; loading a new module does not upgrade it. The pre-existing `.venv` is retained; assignment jobs use `.venv-assignments`.

For exact package versions, use `assignments/requirements-snellius.txt` (when exported) or the `requirements.txt` stored with each run. CPU-only CI installs PyTorch from its CPU index. GPU training must run on a compute allocation.

## Data setup

Place the six decompressed `.h5` files under `data/pcam/`:

```text
camelyonpatch_level_2_split_train_x.h5
camelyonpatch_level_2_split_train_y.h5
camelyonpatch_level_2_split_valid_x.h5
camelyonpatch_level_2_split_valid_y.h5
camelyonpatch_level_2_split_test_x.h5
camelyonpatch_level_2_split_test_y.h5
```

Alternatively change `data.data_path` in `assignments/assignment_2/config.yaml`. `data/` is excluded from Git. Current files are original balanced uint8 PCAM; the handouts describe a different poisoned float32 release. Audit the actual release and do not assume the handout's 80/20 training distribution.

## Assignment organisation

- `assignments/assignment_1/Assignment_1.ipynb`: question-based notebook, with configuration, answers and evidence alongside it.
- `assignments/assignment_2/Assignment_2.ipynb`: question-based notebook, with model, configurations, answers and evidence alongside it.
- `src/ml_core/`: shared dataset, loaders, MLP, trainer and separate experiment tracker.
- `experiments/`: reusable training, checkpoint evaluation and benchmark entry points.
- `tests/`: fixture-based numerical cleaning, sampling, shapes, backpropagation, worker and checkpoint checks.
- `lectures_files/`: chapter-based lecture notebooks and local requirements.
- `archive/`: superseded scripts, earlier notebook versions and generated teaching artifacts.

See [the assignment notebook guide](assignments/README.md).

## Checks and exploratory analysis

Open Assignment 1's notebook for executable checks and recorded PCAM plots. The shared test suite can also be run with `python -m pytest tests/` from the repository root.

## Training and model selection

Inside an appropriate compute allocation, for the Assignment 1 three-epoch run:

```bash
python experiments/train.py --config assignments/assignment_1/config.yaml --data-path data/pcam --device cuda
```

For all Assignment 2 training experiments:

```bash
python assignments/run_experiments.py --config assignments/assignment_2/config.yaml
```

The suite uses three seeds, one identical seed-42 repeat and an eight-point grid over learning rate, batch size and hidden width. Validation AP selects the checkpoint and champion; validation F2 selects its threshold. Test data is evaluated after selection. Runs save resolved YAML, epoch/step CSVs, code/environment information and model weights. `source.zip` captures uncommitted assignment code too.

Monitor with `squeue --all -u "$USER"`; verify with `sacct -j JOB_ID --format=JobID,Submit,Start,End,Elapsed,State,ExitCode`.

The generated [Assignment 2 execution results](assignments/assignment_2/execution_results.md) state observed validation/test metrics and remaining evidence. No expected performance is asserted before training completes. To reproduce a particular run, recover its `source.zip` and environment, use the same dataset, then:

```bash
python experiments/train.py --config RUN_DIRECTORY/config.yaml --data-path data/pcam --device cuda
```

## Inference

After the suite has exported its selected champion:

```bash
python experiments/inference.py \
  --checkpoint assignments/assignment_2/model/best_model.pt \
  --data-path data/pcam --split test --index 0
```

Omit `--index 0` to evaluate the complete test split. Use a compute allocation for full evaluation. Only load trusted checkpoints. The model path exists only after a successful training suite and export.

## Throughput

Use Assignment 2, Q8 to view the recorded throughput tables and regenerate the plots. `experiments/benchmark.py` remains the reusable benchmark entry point; run `python experiments/benchmark.py --help` for configuration options. Cluster work requires an appropriate compute allocation. Original assignment-specific jobs are historical references in `archive/notebook_sources/assignments/`.

## Collaboration and offline handover

The GitHub workflow runs fixture tests and linting without the dataset. Hosted CI and real team reviews must be checked on GitHub; local success does not prove a hosted run passed. No source changes have been automatically merged or published.

An offline handover needs code, resolved config, data, checkpoint, dependency wheels or an environment image, Python/runtime compatibility details and expected outputs. A requirements file without package distributions is insufficient on an offline cluster.

## Current allocation (6 December 2026)

The account currently has standard `rome` and GPU budgets but no budget linked to `thin_course` or `gpu_course`. The submitted execution commands therefore override the partition with `--partition=rome` or `--partition=gpu_h100`. The job files retain course defaults for use when the course allocation is available. These standard-partition measurements are not presented as course-partition measurements. Submission IDs and commands are in `assignments/assignment_2/evidence/submissions.json`; the completed jobs have regenerated the execution reports.

To retrain the exported champion after the job's temporary data copy has been removed:

```bash
python experiments/train.py --config assignments/assignment_2/model/config.yaml --data-path data/pcam --device cuda
```

The `--data-path` override is required when replaying a run whose saved configuration records a temporary `/dev/shm` path. `data.source_data_path` retains the original storage location.

<!-- MEASURED_RESULTS_START -->
## Measured champion results

Selected run: `experiments/results/assignment_runs/grid-3-30277471-20261206T180641.821068Z`. Hidden widths: [64, 32]; batch size: 32; initial learning rate: 0.01.

Validation AP: 0.769490; validation F2: 0.866162. Held-out test AP: 0.721439; test F2: 0.817540. The fixed threshold 0.239044 was selected on validation.

Retrain with `python experiments/train.py --config assignments/assignment_2/model/config.yaml --data-path data/pcam --device cuda`. These results use the original balanced PCAM release and H100 hardware, not the poisoned course release. They do not establish clinical suitability.
<!-- MEASURED_RESULTS_END -->

## Interpretation and review status

The validation-selected model's test F2 is 0.817540, below the always-positive baseline's 0.833215. Its test AP is 0.721439. The results therefore demonstrate a working experiment workflow and some ranking discrimination, while revealing an operating-point/generalisation limitation. The test threshold was not retuned after evaluation. See the answer document for the precision/recall trade-off and the poor bright-tile slice.

Inference automatically tries the recorded original data location after temporary job memory has been removed. For direct training replay, keep the documented `--data-path` override. The staging helper reads the configured path and checks it against the Slurm memory allowance.

Local Ruff, pre-commit, package-build and inference checks passed. Hosted CI and real team reviews remain unverified until the changes are published and reviewed. The review handover is `assignments/assignment_2/review_handover.md`.

In a Git clone, enable the validated local commit hooks with `pre-commit install`.
