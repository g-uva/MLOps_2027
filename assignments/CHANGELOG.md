# Changes for Assignments 1 and 2

- Retained original lecture snippets as reference; added separate numbered task entry points.
- Added finite-value cleaning before training tile filtering, binary-label/shape checks, per-worker HDF5 loading with spawn workers, and persistent worker reuse.
- Added actual per-step finite-loss checks, validation PR-AUC and accuracy, explicit optimiser options, and environment/source capture.
- Added test coverage for NaNs, worker loading, optimisation, checkpoint round-trip and inference.
- Added labelled EDA images and quantified sample-quality checks.
- Added separately named CPU/GPU and six-size/two-model array jobs, with machine-readable throughput and GPU memory evidence.
- Added complete conceptual answers and generated appendices that distinguish real measurements from missing external evidence.
- Created .venv-assignments using Python 3.13.1. The pre-existing .venv has Python 3.9 and is not used by these jobs.
- Moved unused exploration dependencies to an optional extra; CI uses the runtime dependencies plus dev tools.
- Preserved pre-existing user edits to first_job.job and requirements.txt; no commit, push or merge was performed.

The GPU suite is asynchronous: consult evidence/submissions.json and the remote execution reports for its current outcome. Source code and test success do not establish that training or hosted CI completed.
