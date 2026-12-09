> Organisation update: the original numbered scripts and assignment-specific jobs mentioned below are archived in `archive/notebook_sources/assignments/`. Use `Assignment_2.ipynb` as the current question-based entry point. Recorded results remain unchanged.

# Assignment 2 — Answers and implementation

Author: Gonçalo Ferreira (`scur0961`). Repository: https://github.com/g-uva/MLOps_2027.
Group number, student IDs and other members: to be supplied by the group.

This implementation continues the existing repository. The chosen group foundation and genuine team reviews cannot be inferred. [execution_results.md](execution_results.md) contains measured results where available and marks absent evidence explicitly. The installed dataset is the original Zenodo PCAM release; the poisoned course release has not been verified here.

## Q1 — Reproducibility audit

1–2. Python/NumPy random operations are controlled by `random.seed` and `np.random.seed`. Weight initialisation and dropout use `torch.manual_seed`. Weighted sampling and worker ordering use separate seeded PyTorch generators; `seed_worker` seeds Python and NumPy from each worker's PyTorch seed. CUDA algorithm selection is constrained by `torch.use_deterministic_algorithms(True)`, `cudnn.benchmark=False` and `CUBLAS_WORKSPACE_CONFIG=:4096:8`. Package versions, hardware and data contents can still change; every run records the environment and code snapshot. Exact equality across GPU architectures or PyTorch releases is not promised.

3. The concrete implementations are in `src/ml_core/utils/logging.py`, `src/ml_core/data/loader.py` and `experiments/train.py`:

```python
seed_everything(config["seed"])
torch.use_deterministic_algorithms(training.get("deterministic", False))
torch.backends.cudnn.benchmark = False
# sampler generator: torch.Generator().manual_seed(seed)
# worker generator: torch.Generator().manual_seed(seed + 1)
```

4. `q01_compare_reproducibility.py` compares full epoch and per-step CSVs for seed 42 against an independent repeat. Results are in `evidence/reproducibility.json`. Only the authorised account is used; repeating from each group member's login remains genuine group work and is not claimed here.

## Q2 — Data partitioning and leakage

1. The six existing HDF5 files preserve the supplied train/validation/test assignment, without shuffling samples between splits. Original PCAM has 262,144 training, 32,768 validation and 32,768 test tiles (80/10/10 by count). Exact observed label counts appear in the audit.

2. Input scaling is the fixed physical mapping `uint8 / 255`, not a mean/std fitted on all splits. No test statistics enter fitting. Hyperparameters and the classification threshold are selected on validation only; the champion is evaluated on test after selection. Sampled exact-duplicate checks cannot establish slide/patient independence. That requires source-slide/patient metadata, which these six HDF5 files alone do not provide.

3. For this computational exercise, the predefined large hold-out splits offer a practical estimate with low training cost. Nested group-aware cross-validation would provide a stronger estimate of the full tuning procedure, with patient/slide groups kept separate; it multiplies training costs. 'Best' depends on bias, uncertainty, independence and available compute. Repeatedly choosing configurations on the test set would invalidate its final estimate.

4. A float32 pixel occupies four bytes versus one for uint8; fewer images can therefore occupy more uncompressed space. Compression and HDF5 layout also affect disk size. The uint8 intermediate uses less CPU array memory, but ToTensor converts it back to float32: this pipeline does not reduce GPU input memory through that intermediate cast. It also does not shrink the original HDF5 file on disk. A separate, validated cleaned export would be needed to reduce disk storage; retain the raw data and provenance.

5. The handout describes extreme values, NaNs, black/white tiles, corner markers, brightness shifts and class imbalance. These are hypotheses about the course release, not observed facts about our original files. The audit measures label balance, numeric ranges and sample images. Class-conditioned visual inspection would be needed to support marker/brightness hypotheses. Clipping fixes numeric range, not a misleading red marker or incorrect label; robust augmentation or cropping must be justified and evaluated on validation data. No fabricated poisoning observations are reported.

## Q3 — Configuration management

1–2. Seed, dataset path/version, batch size, worker count, hidden widths, dropout, epoch count, learning rate, device, LR decay, F-beta and output directory are centralised in `config.yaml`. `q03_show_configuration.py` displays them. `experiments/train.py` loads YAML and applies explicit command-line overrides, then saves the resolved configuration for every run.

3. This preserves the exact experiment settings, exposes comparison differences and permits colleagues to reproduce a run without editing training logic.

4. Configurations do not freeze data contents, software, hardware, undocumented code edits or external services. Environment capture and the archived source mitigate these risks; data versioning and immutable releases remain necessary.

## Q4 — Gradients and scheduler

1. The trainer records the global L2 norm after backpropagation and before the optimiser update for every batch in the first three epochs. `q04_plot_gradients_scheduler.py` overlays seeds 42, 43 and 44 in one plot. Per-step recording exposes spikes hidden by epoch means. Spikes can reflect outliers, difficult batches, unstable optimisation or scale differences; the curve alone does not identify poisoning. See the measured gradient ranges in the execution appendix.

2. StepLR uses `step_size=2`, `gamma=0.5`; with initial LR 0.01, epochs 1–3 use 0.01, 0.01 and 0.005. The LR is logged before the scheduler advances. Smaller late updates can stabilise convergence, but do not guarantee reaching a global optimum.

## Q5 — Part 1: tracking and evaluation

1. We record a precision–recall curve, trapezoidal PR-AUC and average precision (AP), plus F2. AP and trapezoidal PR-AUC are distinct summaries and are named separately. Precision/recall reveals positive-detection quality when class balance changes. F2 weights recall more heavily than precision, appropriate for an educational carcinoma-detection task where missed positives matter; it does not establish clinical suitability. Validation F2 selects the threshold; validation AP selects the checkpoint/configuration.

2. Three independent seeds use the same baseline configuration. Their best-validation AP, PR-AUC and F2 mean and sample standard deviation appear in the execution appendix. These describe variation of this configuration, not an unbiased test estimate after a large hyperparameter search.

3. Print statements and filenames cannot reliably join parameters, source version, metrics and model artefacts across many runs. The separate `ExperimentTracker` stores them together under a unique run directory.

4–5. `Trainer` explicitly initialises `ExperimentTracker(experiment_name, config, save_dir)` and calls `log_step` and `log_metrics`. Each run stores `config.yaml`, `environment.json` (including host/job), `requirements.txt`, `working_changes.patch`, `source.zip`, `metrics.csv`, `steps.csv`, `validation_pr.csv` and `best_model.pt`. The plotting script turns these measurements into saved figures. The source archive records the actual implementation even when HEAD is dirty.

6. To reproduce a run: locate it in `evidence/runs.json`; read its config and environment; recover its recorded commit plus changes or its `source.zip`; recreate matching Python/dependencies; restore the same dataset; run `python experiments/train.py --config RUN/config.yaml --data-path data/pcam --device cuda`. Compare the numerical CSVs with `q01_compare_reproducibility.py`. Reproducing solely from HEAD would omit uncommitted changes.

7. To use its checkpoint: `python experiments/inference.py --checkpoint RUN/best_model.pt --data-path data/pcam --split test --index 0`. The checkpoint contains model configuration, weights and the validation-selected threshold. Use the same input cleaning/scaling. Load only trusted checkpoints.

8. Potential deployment problems: (i) stain/scanner shift — monitor representative slices and validate/recalibrate on independent target-domain data; (ii) changed prevalence or false-negative costs — monitor precision/recall and calibration, and revise thresholds on labelled validation data rather than production test outcomes; (iii) inconsistent packages or preprocessing — distribute a versioned environment, source, input contract and regression checks. Latency and memory must also be assessed on the intended hardware.

## Q5 — Part 2: search and model selection

1. An eight-point grid crosses batch sizes `[32,128]`, learning rates `[0.001,0.01]` and first hidden widths `[32,64]`; the second hidden width is 32. The grid explores update noise, step size and capacity at manageable cost, with three full epochs per run and fixed seed 42.

2. `q05_summarise_search.py` writes ranked validation metrics and a correlation heatmap. A small grid supports descriptive comparison, not strong causal conclusions about hyperparameters.

3. The highest best-epoch validation AP chooses the champion; no test score is used for this choice. `evidence/runs.json`, the search CSV, and the execution appendix identify the actual settings. The test confusion matrix and PR curve are generated only after selection.

4. The threshold maximising validation F2 is stored in the checkpoint and held fixed for test. A lower threshold often trades more false positives for fewer false negatives, but its actual value must be measured and depends on calibration. The default 0.5 is reported as a comparison; we do not assert that a lower threshold is automatically optimal.

5. The majority class is determined from training labels. Evaluation reports its F2 and accuracy alongside the champion; constant-score AP equals test prevalence. With our balanced original data, the majority baseline is approximately 50% accurate, not the 80% in the modified-training-data example. See the measured improvements in the execution appendix.

## Q6 — Errors and data slices

1. `q06_error_and_slice_analysis.py` plots up to five false positives and five false negatives, retaining true labels and image indices. If fewer errors exist it shows only those available. Visual patterns must be checked in the generated image rather than invented.

2. Brightness is the mean cleaned/scaled RGB value. Fixed slices are dark `<0.25`, middle `[0.25,0.75]`, bright `>0.75`; these do not use test-fitted quantiles. The report gives sample counts, positive counts and F2 for each slice alongside global F2. Very small or single-class slices warrant cautious interpretation.

3. An aggregate score can conceal poor sensitivity in a rare staining or tissue group. Monitoring slice sample sizes, prevalence and error rates helps identify such failures. Brightness is an observable technical slice, not a proxy proving patient-level fairness.

## Q7 — Collaboration and CI

1. This work extends the single existing `g-uva/MLOps_2027` checkout on `goncalo_working_branch`. No other student's codebase has been merged. The group's chosen foundation and rationale must be supplied by the group.

2. A genuine feature-to-dev/main PR with reviews by two different members and passing hosted checks remains required. No review comments, approvals or merge history are manufactured.

3. `.github/workflows/ci.yml` installs CPU PyTorch because shape/backpropagation tests require no GPU and CUDA dependencies waste runner storage/download time. Ruff and pytest run in separate jobs. Fixture-based data tests check clipping, filtering, labels and weighted sampling; model tests check output shape and actual updates. Requiring those checks through repository branch protection is separate from defining the workflow.

4. No complex merge conflict was observed during this work. Existing uncommitted files were preserved. Do not claim a fictional conflict.

5. `q07_collect_git_evidence.sh` saves the actual graph. Both a reviewed linear/rebased history and explicit merge commits can support disciplined collaboration; graph shape alone does not prove a review happened.

## Q8 — Benchmarking

1. `q08_benchmark_throughput.py` measures resident-batch float32 inference after five warm-up passes. `torch.cuda.synchronize()` brackets timed GPU work; throughput is `batch_size × iterations / elapsed`. Excluded: HDF5 loading, host-to-device transfer, backward pass, optimiser and tracker overhead. This isolates forward capacity but cannot predict training throughput. float16 may improve bandwidth/Tensor Core use, but requires a measured comparison and numerical checks. Shared CPU load, GPU sharing or filesystem congestion can change end-to-end results.

2. The CPU and GPU jobs both use batch size 1; measured hardware, job IDs and img/s are saved as `benchmark_cpu_1.json` and `benchmark_gpu_1.json`.

3. `q08_benchmark_array.job` uses 12 tasks: six batches `[8,16,32,128,256,512]` for each of the small `[64,32]` and big `[512,256,128]` MLPs. Parameter counts and peak CUDA allocated memory accompany every result. The big/512 task captures `nvidia-smi` while the model and batch are resident. PyTorch allocation and total device/driver memory are different measurements. Saturation and OOM are empirical results, not assumed outcomes.

Observed standard-partition results: CPU batch 1 reached 4,181 img/s (job 30276909); H100 batch 1 reached 12,892 img/s (job 30277040). The small model has 1,771,682 parameters; the big model has 14,320,770 (about 8.08 times as many). Both models increased throughput across all six tested batch sizes, with no observed plateau or OOM in this range. At batch 512, the small model reached approximately 3,544,454 img/s and the big model 955,071 img/s. These high values measure resident-batch forward passes, not complete training. The big/512 task reported 150,082,560 bytes (143.1 MiB) of peak PyTorch allocation; `nvidia-smi` showed 837 MiB device use out of 95,830 MiB, including context/driver overhead. The complete snapshot is in `evidence/gpu_memory_profile.txt`.

4. HDF5 access and CPU preprocessing are the first suspects: the initial workers showed I/O waits on GPFS, whereas the staged run progressed through full epochs. Resident forward throughput is far higher than end-to-end training throughput, although backward passes, gradient-norm synchronisation and logging also add work. This operational evidence motivates staging; it is not a controlled component-level profile proving which stage is slowest.

## Q9 — Handover

1. README URL: https://github.com/g-uva/MLOps_2027/blob/goncalo_working_branch/README.md (new local changes require publication before this URL reflects them).

2. The updated root README documents installation, data placement, full training, champion selection and single-image inference. The execution appendix supplies actual validation/test metrics and the champion location. The export script copies the champion into `assignments/assignment_2/model/best_model.pt`; publishing this file and the final README to the group repository remains a separate step.

3. Offline handover requires the source snapshot, checkpoint, resolved YAML, compatible Python runtime, all matching dependency wheels or an Apptainer image, input data, preprocessing instructions and a compatible NVIDIA driver/GPU if using CUDA. Include provenance, expected sample outputs and hardware information. `requirements.txt` alone cannot install packages without access to their distributions.

## References

- PyTorch reproducibility: https://docs.pytorch.org/docs/2.8/notes/randomness.html
- PyTorch data loading: https://docs.pytorch.org/docs/2.8/data.html
- Scikit-learn AP definition: https://scikit-learn.org/stable/modules/generated/sklearn.metrics.average_precision_score.html

## Interpretation of the completed experiment

The selected configuration is SGD with initial LR 0.01, batch size 32, hidden widths `[64,32]`, dropout 0.2 and seed 42. Its best validation checkpoint is epoch 3: AP 0.769490 and F2 0.866162. The fixed validation threshold is 0.239044. On the untouched test split, AP is 0.721439 and F2 0.817540. The drop is evidence of imperfect generalisation/calibration; this experiment does not identify a unique cause.

At that threshold the test confusion matrix is `[[4879,11512],[1322,15055]]` (rows: true 0/1; columns: predicted 0/1). Positive recall is 0.919277 and precision 0.566680. At threshold 0.5, recall is 0.395860 and precision 0.777059. The validation-selected threshold therefore gains 52.34 percentage points of recall while losing 21.04 points of precision on test. This creates a substantial false-positive workload.

The training-class-count baseline breaks the 50/50 tie towards class 0 and obtains test F2 0 and accuracy 0.500214. The selected model improves those figures, but the always-positive baseline obtains F2 0.833215, exceeding the model's 0.817540. Thus the search has not established a useful test improvement over that recall-heavy baseline. Test AP does exceed the constant-score AP of approximately 0.4998, indicating some ranking discrimination. No threshold was retuned on test after observing this result.

The five displayed false positives span pale and dark/densely textured images; the five false negatives are mostly purple/blue textured patches. These few examples do not establish a single cause or label corruption. [PCAM labels refer to the central 32×32 region](https://github.com/basveeling/pcam#labeling), so peripheral appearance alone cannot invalidate a label.

The bright slice contains 7,750 tiles (1,497 positives), with F2 0.595813 versus global F2 0.817540. The middle slice has F2 0.844588. Different slice prevalences also affect F2, so this is a measured operational weakness, not proof that brightness causes errors. The dark slice has only 24 tiles and no positives: its conventionally reported F2 of 0 is not an estimate of sensitivity to dark positive tissue.

These results use original balanced PCAM and standard Snellius partitions. The remaining group identities, reviews, published checkpoint and hosted CI evidence require real group action; the local pre-commit checks and clean package build are recorded in the evidence directory.
