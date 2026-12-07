# PCAM assignment scripts

Run commands from the **repository root**. Keep the underlying implementation in `src/ml_core`; the numbered `.py` files expose one task each without copying model/training logic. Original lecture snippets are retained as reference material.

## Assignment 1: Q7–Q9

```bash
sbatch --partition=rome assignments/assignment_1/run_checks.job
sbatch --partition=gpu_h100 assignments/assignment_1/run_training.job
python assignments/assignment_1/q07_exploratory_analysis.py --output assignments/assignment_1/evidence/eda
python assignments/assignment_1/q08_check_mlp.py
python assignments/assignment_1/q09_plot_losses.py RUN_DIRECTORY --output assignments/assignment_1/evidence/training
```

Answers: `assignment_1/answers.md`; measured evidence: `assignment_1/execution_results.md`.

## Assignment 2: Q1–Q9

```bash
sbatch --partition=gpu_h100 assignments/assignment_2/run_training.job
sbatch --partition=rome assignments/assignment_2/q08_benchmark_cpu.job
sbatch --partition=gpu_h100 assignments/assignment_2/q08_benchmark_gpu.job
sbatch --partition=gpu_h100 assignments/assignment_2/q08_benchmark_array.job
python assignments/build_results.py
```

The training suite includes three seeds, an identical seed-42 repeat and an eight-point hyperparameter grid. It saves the selected champion before opening test data. Job scripts request bounded course resources. They use `.venv-assignments`, separate from the pre-existing `.venv`.

Answers: `assignment_2/answers.md`; measured evidence: `assignment_2/execution_results.md`. Follow each numbered file's `--help` for individual tasks. Group-member repeat runs, genuine PR review and hosted CI evidence require the group; they are marked explicitly in the answers.

## Current allocation (6 December 2026)

The account currently has standard `rome` and GPU budgets but no budget linked to `thin_course` or `gpu_course`. The submitted execution commands therefore override the partition with `--partition=rome` or `--partition=gpu_h100`. The job files retain course defaults for use when the course allocation is available. These standard-partition measurements are not presented as course-partition measurements. Submission IDs and commands are in `assignments/assignment_2/evidence/submissions.json`; the completed jobs have regenerated the execution reports.
