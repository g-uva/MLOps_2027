# Team review handover — not yet published

Proposed PR title: Complete the PCAM data and experiment workflows

The change adds worker-safe HDF5 loading, numerical cleaning, class-balanced training sampling, model checks, repeatable training, independent experiment tracking, checkpoint evaluation, a validation-only search and CPU/GPU benchmarks. Numbered task scripts and answer documents replace the need to run mixed lecture snippets.

Validation evidence is stored under `assignments/assignment_1/evidence/` and `assignments/assignment_2/evidence/`: nine tests passed; the command-line smoke checks and pre-commit lint/format checks passed. Full-data experiment results are in the generated execution reports.

The installed data is the original balanced PCAM release. These measurements do not certify performance on the course's poisoned release. Standard `rome` and `gpu_h100` partitions were used because the account has no budget linked to the course partitions.

Before treating the collaboration questions as complete, the group must identify its chosen foundation and members, open a real feature-to-dev/main PR, obtain comments from two different members, and verify hosted CI. Reviewers should inspect image/label contracts, numerical cleaning, sampling, checkpoint/threshold selection, and the separation between validation selection and final test evaluation. No PR, approval, hosted pass or merge is claimed by this draft.

Existing user changes to `first_job.job` and `requirements.txt` are outside this implementation and should be reviewed separately when preparing a commit.
