# Assignment notebooks

- `assignment_1/Assignment_1.ipynb`: Q1–Q9.
- `assignment_2/Assignment_2.ipynb`: Q1–Q9, including both parts of Q5 and the appendices.

Use Python 3.13. From the repository root, install `python -m pip install -r assignments/requirements-notebooks.txt`, then select that environment in VS Code. Keep the complete repository layout. Set PCAM_DATA_PATH for real-data cells.

Notebooks are the primary entry points. They contain tasks, answers, executable examples and recorded results. The numbered scripts and assignment-specific shell/Slurm scripts are archived under `archive/notebook_sources/assignments/`. They retain their original contents and paths as historical records; use the notebooks and shared implementations for current work.

Shared code remains in `src/ml_core/`, `experiments/`, `scripts/` and `tests/`. Existing YAML configurations, measured evidence, selected model and Markdown answers remain in their assignment directories. Full training is explicitly controlled and is not launched by default Run All. Personal/group details, actual PR reviews and hosted CI evidence remain participant responsibilities.
