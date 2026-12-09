> Organisation update: the original numbered scripts and assignment-specific jobs mentioned below are archived in `archive/notebook_sources/assignments/`. Use `Assignment_1.ipynb` as the current question-based entry point. Recorded results remain unchanged.

# Assignment 1 — Questions 7–9

Author: Gonçalo Ferreira. Account: `scur0961`. Repository: https://github.com/g-uva/MLOps_2027.
Student ID: to be supplied by the author.

## Dataset and evidence

The installed files are the original PCAM release downloaded from Zenodo, not a confirmed copy of the course's poisoned release. All observed counts and plots refer to these files. The pipeline nevertheless handles synthetic corruptions in the supplied tests. Numerical results and job evidence are collected in [execution_results.md](execution_results.md). A successful local test is not evidence that hosted GitHub Actions passed.

## Q7 — Data pipeline

1. `src/ml_core/data/pcam.py` implements `PCAMDataset`. Construction reads the image shape and labels, but not the complete image array. Each process opens its own HDF5 handles on first sample access. `__getitem__` reads `x[row]` and the scalar `y[row]`, replaces NaNs, clips to `[0,255]`, and only then casts to `uint8`. This prevents out-of-range values wrapping during integer conversion. With the loader's `ToTensor`, images become float32 `(3,96,96)` tensors scaled to `[0,1]`; labels are scalar `torch.long` values. Without a transform, the class returns float32 values on the original `[0,255]` scale. Optional training filtering rejects fully black or white tiles after numerical cleaning. Validation and test samples are retained.

```python
image = images["x"][row]
label = labels["y"][row].item()
image = np.clip(np.nan_to_num(image, nan=0.0), 0, 255).astype(np.uint8)
if self.transform is not None:
    image = self.transform(image)
else:
    image = torch.from_numpy(image).permute(2, 0, 1).float()
return image, torch.tensor(label, dtype=torch.long)
```

2. The exact test output is saved in `evidence/pytest.txt` by `run_checks.job`. During setup, `h5py` was initially missing, and the original `.venv` used Python 3.9 despite the project's `>=3.10` requirement. A separate `.venv-assignments` was created using the Python 3.13.1 module. No personal debugging experiences or previous failures are inferred from the handout.

3. `.github/workflows/ci.yml` runs linting and pytest in independent jobs on pushes and pull requests. The CPU PyTorch build avoids unnecessary CUDA downloads. Hosted success must be verified at https://github.com/g-uva/MLOps_2027/actions. Local/CI differences may arise from Python or package versions, absolute dataset paths, missing dependencies, or GPU assumptions. Tests use small temporary HDF5 fixtures, so CI does not download the full dataset.

4. Without resampling, the expected positive count in a batch of 32 is `32 × p`, where `p` is the measured training positive fraction. For the handout's 20% positive split this is 6.4; inverse-frequency sampling gives 16 in expectation. Our original training file has 131,072 samples per class, so both schemes give 16 in expectation. Individual batches fluctuate; weighting does not guarantee exactly 16.

5. `q07_exploratory_analysis.py` records exact label counts and file dtypes, plus sampled intensity ranges, NaN/outlier counts, black/white tiles, and sampled duplicate overlaps. It produces [class and intensity plots](evidence/eda/pcam_audit.png) and [labelled image examples](evidence/eda/sample_tiles.png). Sampling cannot prove absence of rare artefacts or patient leakage. A lack of numerical corruption in original uint8 data does not contradict the course's modified float32 data.

## Q8 — Model

1. `src/ml_core/models/mlp.py` flattens each `(3,96,96)` image to `3 × 96 × 96 = 27,648` inputs. With hidden widths `[64,32]`, dropout 0.2 and two output logits, the model has 1,771,682 parameters. `q08_check_mlp.py` demonstrates the shapes and a real weight update. No earlier shape mismatch is claimed unless captured in the execution log.

2. A finite loss alone does not establish that gradients reach the trainable parameters or that the optimiser updates them. The backpropagation test compares a parameter before and after `backward()` and `step()`, detecting detached graphs or a disconnected optimiser.

3. See `evidence/pytest.txt` for `tests/test_model_shapes.py` and `evidence/mlp_check.txt` for the standalone check.

## Q9 — Training and losses

1. `run_training.job` requests one `gpu_course` GPU, two CPU cores and 16 GB RAM. `q09_train_model.py` trains for three complete epochs; the same implementation also underpins the three-seed Assignment 2 runs. Each run stores its actual hostname, Slurm ID, resolved configuration, environment, source snapshot, checkpoint, and epoch/per-step CSVs. The execution appendix records the actual allocation and completion state.

2. [Epoch losses, gradients, LR and PR curve](evidence/training/learning_curves.png) and [batch training loss](evidence/training/batch_loss.png) come from the recorded CSVs. A broadly declining validation loss supports learning, while step fluctuations reflect heterogeneous sampled batches, dropout and stochastic optimisation. A widening training/validation gap may indicate overfitting. Clipping protects against numerical outliers, but it does not fix label errors or spurious visual cues. Training loss includes active dropout, whereas validation uses `model.eval()` with dropout disabled and a different split; lower validation loss here does not by itself establish leakage. Interpret the actual values in the execution appendix.

3. The concrete setup errors above were found while making the pipeline runnable. The earlier batch job `30270550` also contains `import: command not found` and a shell syntax error near `10`: Python statements had been placed in a shell job without invoking Python. The new `.job` files contain shell setup and invoke separate `.py` files. The exact earlier log is in `evidence/earlier_job_error_30270550.txt`.
